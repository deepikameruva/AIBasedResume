"""
AI-Based Resume Ranking & Candidate Filtering Platform
Backend: Python Flask + AWS Boto3 (DynamoDB, SNS, IAM, EC2 ready)
Auth: JWT (PyJWT) + bcrypt password hashing
AI/NLP: Resume text extraction (PDF/DOCX/TXT), skill extraction,
        TF-IDF cosine similarity + weighted candidate scoring & ranking,
        and context-aware recruitment chatbot assistant.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import uuid
import zipfile
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import wraps
from typing import Any
from xml.etree import ElementTree

import bcrypt
import boto3
import jwt
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

load_dotenv()

# ---------------------------------------------------------------------------
# Application Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_DB_PATH = os.path.join(BASE_DIR, "local_data.json")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB max upload

JWT_SECRET = os.environ.get("JWT_SECRET", "dev-secret-change-in-production-ec2")
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_HOURS = int(os.environ.get("JWT_EXPIRY_HOURS, "24"))

AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
USE_AWS_DYNAMODB = os.environ.get("USE_AWS_DYNAMODB", "auto").strip().lower()
SNS_TOPIC_ARN = os.environ.get("SNS_TOPIC_ARN", "").strip()

# DynamoDB Table Names (must match tables created in AWS Console)
TABLE_USERS = os.environ.get("DDB_USERS_TABLE", "ResumeAI_Users")
TABLE_JOBS = os.environ.get("DDB_JOBS_TABLE", "ResumeAI_Jobs")
TABLE_ANALYSES = os.environ.get("DDB_ANALYSES_TABLE", "ResumeAI_Analyses")
TABLE_CHATS = os.environ.get("DDB_CHATS_TABLE", "ResumeAI_ChatHistory")


# ---------------------------------------------------------------------------
# Helpers: DynamoDB Decimal Conversion & UTC Timestamps
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_dynamo(value: Any) -> Any:
    """Recursively convert floats to Decimal for Boto3 DynamoDB compatibility."""
    if isinstance(value, float):
        return Decimal(str(round(value, 4)))
    if isinstance(value, dict):
        return {k: to_dynamo(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_dynamo(v) for v in value]
    return value


def from_dynamo(value: Any) -> Any:
    """Recursively convert DynamoDB Decimals back to int/float for JSON."""
    if isinstance(value, Decimal):
        return int(value) if value % 1 == 0 else float(value)
    if isinstance(value, dict):
        return {k: from_dynamo(v) for k, v in value.items()}
    if isinstance(value, list):
        return [from_dynamo(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# Storage Layer: Amazon DynamoDB via Boto3 (with automatic local JSON fallback)
# ---------------------------------------------------------------------------
class DataStore:
    """Unified persistence wrapper supporting AWS DynamoDB and local JSON fallback."""

    def __init__(self) -> None:
        self.mode = "local"
        self.aws_error: str | None = None
        self.dynamodb = None
        self._init_storage()

    def _init_storage(self) -> None:
        if USE_AWS_DYNAMODB == "false":
            self.mode = "local"
            self.aws_error = "USE_AWS_DYNAMODB=false (running in local demo storage mode)"
            self._ensure_local_file()
            return

        try:
            session = boto3.Session(region_name=AWS_REGION)
            creds = session.get_credentials()
            if creds is None:
                raise NoCredentialsError()

            ddb_resource = session.resource("dynamodb", region_name=AWS_REGION)
            ddb_client = session.client("dynamodb", region_name=AWS_REGION)

            required_tables = [TABLE_USERS, TABLE_JOBS, TABLE_ANALYSES, TABLE_CHATS]
            existing = set(ddb_client.list_tables().get("TableNames", []))
            missing = [t for t in required_tables if t not in existing]
            if missing:
                raise RuntimeError(f"Missing DynamoDB tables: {', '.join(missing)}")

            self.dynamodb = ddb_resource
            self.mode = "dynamodb"
            self.aws_error = None
        except Exception as exc:
            if USE_AWS_DYNAMODB == "true":
                # Keep mode as dynamodb_error so user sees exact AWS issue
                self.mode = "local"
                self.aws_error = f"DynamoDB forced but unavailable ({exc}); using local fallback"
            else:
                self.mode = "local"
                self.aws_error = str(exc)
            self._ensure_local_file()

    def _ensure_local_file(self) -> None:
        if not os.path.exists(LOCAL_DB_PATH):
            initial = {"users": {}, "jobs": {}, "analyses": {}, "chats": {}}
            with open(LOCAL_DB_PATH, "w", encoding="utf-8") as f:
                json.dump(initial, f, indent=2)

    def _read_local(self) -> dict[str, Any]:
        self._ensure_local_file()
        with open(LOCAL_DB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write_local(self, data: dict[str, Any]) -> None:
        with open(LOCAL_DB_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    # ---- Users (Partition Key: email) ----
    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        email = email.strip().lower()
        if self.mode == "dynamodb":
            resp = self.dynamodb.Table(TABLE_USERS).get_item(Key={"email": email})
            item = resp.get("Item")
            return from_dynamo(item) if item else None
        data = self._read_local()
        return data["users"].get(email)

    def put_user(self, user: dict[str, Any]) -> None:
        user["email"] = user["email"].strip().lower()
        if self.mode == "dynamodb":
            self.dynamodb.Table(TABLE_USERS).put_item(Item=to_dynamo(user))
            return
        data = self._read_local()
        data["users"][user["email"]] = user
        self._write_local(data)

    # ---- Jobs (Partition Key: job_id) ----
    def list_jobs(self) -> list[dict[str, Any]]:
        if self.mode == "dynamodb":
            items = self.dynamodb.Table(TABLE_JOBS).scan().get("Items", [])
            jobs = [from_dynamo(i) for i in items]
        else:
            jobs = list(self._read_local()["jobs"].values())
        return sorted(jobs, key=lambda j: j.get("created_at", ""), reverse=True)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        if self.mode == "dynamodb":
            resp = self.dynamodb.Table(TABLE_JOBS).get_item(Key={"job_id": job_id})
            item = resp.get("Item")
            return from_dynamo(item) if item else None
        return self._read_local()["jobs"].get(job_id)

    def put_job(self, job: dict[str, Any]) -> None:
        if self.mode == "dynamodb":
            self.dynamodb.Table(TABLE_JOBS).put_item(Item=to_dynamo(job))
            return
        data = self._read_local()
        data["jobs"][job["job_id"]] = job
        self._write_local(data)

    # ---- Analyses (Partition Key: analysis_id) ----
    def list_analyses(self) -> list[dict[str, Any]]:
        if self.mode == "dynamodb":
            items = self.dynamodb.Table(TABLE_ANALYSES).scan().get("Items", [])
            return [from_dynamo(i) for i in items]
        return list(self._read_local()["analyses"].values())

    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        if self.mode == "dynamodb":
            resp = self.dynamodb.Table(TABLE_ANALYSES).get_item(Key={"analysis_id": analysis_id})
            item = resp.get("Item")
            return from_dynamo(item) if item else None
        return self._read_local()["analyses"].get(analysis_id)

    def put_analysis(self, analysis: dict[str, Any]) -> None:
        if self.mode == "dynamodb":
            self.dynamodb.Table(TABLE_ANALYSES).put_item(Item=to_dynamo(analysis))
            return
        data = self._read_local()
        data["analyses"][analysis["analysis_id"]] = analysis
        self._write_local(data)

    def update_analysis_status(self, analysis_id: str, status: str) -> dict[str, Any] | None:
        item = self.get_analysis(analysis_id)
        if not item:
            return None
        item["status"] = status
        item["updated_at"] = utc_now_iso()
        self.put_analysis(item)
        return item

    def delete_analysis(self, analysis_id: str) -> bool:
        if self.mode == "dynamodb":
            self.dynamodb.Table(TABLE_ANALYSES).delete_item(Key={"analysis_id": analysis_id})
            return True
        data = self._read_local()
        existed = analysis_id in data["analyses"]
        data["analyses"].pop(analysis_id, None)
        self._write_local(data)
        return existed

    # ---- Chat History (Partition Key: chat_id) ----
    def put_chat(self, chat: dict[str, Any]) -> None:
        if self.mode == "dynamodb":
            self.dynamodb.Table(TABLE_CHATS).put_item(Item=to_dynamo(chat))
            return
        data = self._read_local()
        data["chats"][chat["chat_id"]] = chat
        self._write_local(data)

    def list_chats_for_user(self, email: str) -> list[dict[str, Any]]:
        email = email.strip().lower()
        if self.mode == "dynamodb":
            items = self.dynamodb.Table(TABLE_CHATS).scan().get("Items", [])
            chats = [from_dynamo(i) for i in items if i.get("user_email") == email]
        else:
            chats = [
                c for c in self._read_local()["chats"].values()
                if c.get("user_email") == email
            ]
        return sorted(chats, key=lambda c: c.get("created_at", ""))[-20:]


store = DataStore()


# ---------------------------------------------------------------------------
# Amazon SNS & AWS IAM Helpers
# ---------------------------------------------------------------------------
def publish_sns_notification(subject: str, message: str) -> dict[str, Any]:
    """Publish recruitment alert to Amazon SNS topic if configured."""
    if not SNS_TOPIC_ARN:
        return {
            "sent": False,
            "mode": "simulated",
            "detail": "SNS_TOPIC_ARN not set; alert logged locally.",
            "subject": subject,
        }
    try:
        sns = boto3.client("sns", region_name=AWS_REGION)
        resp = sns.publish(
            TopicArn=SNS_TOPIC_ARN,
            Subject=subject[:100],
            Message=message,
        )
        return {
            "sent": True,
            "mode": "aws_sns",
            "message_id": resp.get("MessageId"),
            "subject": subject,
        }
    except (BotoCoreError, ClientError, NoCredentialsError) as exc:
        return {
            "sent": False,
            "mode": "error",
            "detail": str(exc),
            "subject": subject,
        }


def get_iam_identity() -> dict[str, Any]:
    """Check active AWS IAM credentials (EC2 Instance Profile or IAM User)."""
    try:
        sts = boto3.client("sts", region_name=AWS_REGION)
        ident = sts.get_caller_identity()
        return {
            "connected": True,
            "account": ident.get("Account"),
            "arn": ident.get("Arn"),
        }
    except Exception as exc:
        return {
            "connected": False,
            "detail": str(exc),
        }


# ---------------------------------------------------------------------------
# Seed Demo Accounts, Jobs, and Sample Candidate Analyses
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


def seed_initial_data() -> None:
    """Populate starter demo accounts, job postings, and sample resumes on first run."""
    if not store.get_user_by_email("hr@demo.com"):
        store.put_user({
            "user_id": "usr_hr_demo",
            "email": "hr@demo.com",
            "full_name": "Priya Nair (HR Lead)",
            "password_hash": hash_password("Demo@123"),
            "role": "hr",
            "created_at": utc_now_iso(),
        })

    if not store.get_user_by_email("candidate@demo.com"):
        store.put_user({
            "user_id": "usr_cand_demo",
            "email": "candidate@demo.com",
            "full_name": "Aarav Sharma",
            "password_hash": hash_password("Demo@123"),
            "role": "candidate",
            "created_at": utc_now_iso(),
        })

    if not store.list_jobs():
        starter_jobs = [
            {
                "job_id": "job_cloud_ai_01",
                "title": "Cloud & AI Backend Engineer",
                "department": "Platform Engineering",
                "description": (
                    "Build scalable AI-driven microservices using Python, Flask, AWS DynamoDB, "
                    "Amazon SNS, AWS IAM, EC2, REST APIs, NLP, and machine learning pipelines."
                ),
                "required_skills": ["Python", "Flask", "AWS", "DynamoDB", "REST API", "SQL", "Git"],
                "preferred_skills": ["Amazon SNS", "AWS IAM", "Amazon EC2", "Docker", "Machine Learning", "NLP"],
                "min_experience_years": 2,
                "created_by": "hr@demo.com",
                "created_at": utc_now_iso(),
            },
            {
                "job_id": "job_fullstack_02",
                "title": "Full-Stack Web Developer",
                "department": "Product Engineering",
                "description": (
                    "Develop modern responsive web applications using HTML, CSS, JavaScript, React, "
                    "Python Flask/Node.js, REST APIs, cloud databases, and CI/CD."
                ),
                "required_skills": ["HTML", "CSS", "JavaScript", "Python", "REST API", "SQL"],
                "preferred_skills": ["React", "Tailwind CSS", "Flask", "AWS", "Docker", "Git"],
                "min_experience_years": 1,
                "created_by": "hr@demo.com",
                "created_at": utc_now_iso(),
            },
            {
                "job_id": "job_ml_nlp_03",
                "title": "Junior ML & NLP Engineer",
                "department": "Applied AI",
                "description": (
                    "Design resume parsing, text classification, TF-IDF similarity, and conversational "
                    "AI chatbots using Python, Scikit-Learn, Pandas, NLP, and cloud APIs."
                ),
                "required_skills": ["Python", "Machine Learning", "NLP", "Scikit-Learn", "Pandas"],
                "preferred_skills": ["TensorFlow", "PyTorch", "Flask", "AWS", "Docker", "SQL"],
                "min_experience_years": 1,
                "created_by": "hr@demo.com",
                "created_at": utc_now_iso(),
            },
        ]
        for job in starter_jobs:
            store.put_job(job)

    if not store.list_analyses():
        sample_analyses = [
            {
                "analysis_id": "res_sample_001",
                "candidate_email": "candidate@demo.com",
                "candidate_name": "Aarav Sharma",
                "phone": "+91-9876543210",
                "education": "B.Tech in Computer Science",
                "job_id": "job_cloud_ai_01",
                "job_title": "Cloud & AI Backend Engineer",
                "filename": "Aarav_Sharma_Cloud_AI_Resume.pdf",
                "extracted_skills": ["Python", "Flask", "AWS", "DynamoDB", "Amazon SNS", "AWS IAM", "Amazon EC2", "REST API", "SQL", "Git", "NLP"],
                "missing_skills": [],
                "preferred_matched": ["Amazon SNS", "AWS IAM", "Amazon EC2", "NLP"],
                "experience_years": 3.0,
                "match_score": 93.5,
                "skill_match_score": 100.0,
                "preferred_score": 80.0,
                "experience_score": 100.0,
                "text_similarity_score": 76.0,
                "status": "Shortlisted",
                "summary": "Strong match for Cloud & AI Backend Engineer with 3.0 years experience and full coverage of Python, Flask, and AWS services.",
                "recommendations": [
                    "Add containerization metrics (Docker/ECS) to highlight deployment scale.",
                    "Quantify API latency or cost improvements on AWS DynamoDB."
                ],
                "resume_excerpt": "Cloud & Python Backend Engineer with 3 years of experience building Flask APIs on AWS EC2, DynamoDB, SNS, IAM, and NLP pipelines.",
                "uploaded_at": utc_now_iso(),
            },
            {
                "analysis_id": "res_sample_002",
                "candidate_email": "ananya.verma@example.com",
                "candidate_name": "Ananya Verma",
                "phone": "+91-9811223344",
                "education": "M.Tech in Data Science",
                "job_id": "job_cloud_ai_01",
                "job_title": "Cloud & AI Backend Engineer",
                "filename": "Ananya_Verma_Resume.pdf",
                "extracted_skills": ["Python", "Flask", "AWS", "SQL", "Git", "Machine Learning", "NLP", "Scikit-Learn", "Pandas", "Docker"],
                "missing_skills": ["DynamoDB", "REST API"],
                "preferred_matched": ["Docker", "Machine Learning", "NLP"],
                "experience_years": 2.5,
                "match_score": 78.2,
                "skill_match_score": 71.4,
                "preferred_score": 65.0,
                "experience_score": 100.0,
                "text_similarity_score": 71.0,
                "status": "Screened",
                "summary": "Solid AI & Python background with 2.5 years experience; missing explicit DynamoDB and REST API project details.",
                "recommendations": [
                    "Highlight NoSQL/DynamoDB schema design and REST API endpoints built.",
                    "Mention AWS IAM role security practices used in cloud deployments."
                ],
                "resume_excerpt": "ML & Backend Engineer skilled in Python, Flask, Scikit-Learn, Pandas, Docker, and AWS deployment.",
                "uploaded_at": utc_now_iso(),
            },
            {
                "analysis_id": "res_sample_003",
                "candidate_email": "rohan.mehta@example.com",
                "candidate_name": "Rohan Mehta",
                "phone": "+91-9765432109",
                "education": "B.E. in Information Technology",
                "job_id": "job_fullstack_02",
                "job_title": "Full-Stack Web Developer",
                "filename": "Rohan_Mehta_FullStack.docx",
                "extracted_skills": ["HTML", "CSS", "JavaScript", "React", "Tailwind CSS", "Python", "Flask", "REST API", "SQL", "Git"],
                "missing_skills": [],
                "preferred_matched": ["React", "Tailwind CSS", "Flask", "Git"],
                "experience_years": 2.0,
                "match_score": 90.4,
                "skill_match_score": 100.0,
                "preferred_score": 82.0,
                "experience_score": 100.0,
                "text_similarity_score": 72.0,
                "status": "Screened",
                "summary": "Excellent Full-Stack match with React, Tailwind CSS, HTML/CSS/JS, Python Flask, and SQL.",
                "recommendations": [
                    "Include cloud deployment links (AWS EC2 or Docker) to stand out further."
                ],
                "resume_excerpt": "Full-Stack Developer experienced in HTML, CSS, JavaScript, React, Tailwind CSS, Python Flask REST APIs, and SQL.",
                "uploaded_at": utc_now_iso(),
            },
            {
                "analysis_id": "res_sample_004",
                "candidate_email": "kabir.singh@example.com",
                "candidate_name": "Kabir Singh",
                "phone": "+91-9123456780",
                "education": "B.Sc. in Computer Applications",
                "job_id": "job_cloud_ai_01",
                "job_title": "Cloud & AI Backend Engineer",
                "filename": "Kabir_Singh_CV.pdf",
                "extracted_skills": ["Python", "SQL", "HTML", "CSS", "Git"],
                "missing_skills": ["Flask", "AWS", "DynamoDB", "REST API"],
                "preferred_matched": [],
                "experience_years": 0.8,
                "match_score": 41.6,
                "skill_match_score": 42.9,
                "preferred_score": 0.0,
                "experience_score": 48.0,
                "text_similarity_score": 45.0,
                "status": "Screened",
                "summary": "Entry-level profile with Python & SQL fundamentals; needs hands-on AWS, Flask, and DynamoDB experience.",
                "recommendations": [
                    "Build and deploy a Flask REST API backed by AWS DynamoDB on EC2.",
                    "Learn AWS IAM fundamentals and Amazon SNS event notifications."
                ],
                "resume_excerpt": "Junior Python developer familiar with SQL, HTML, CSS, and Git version control.",
                "uploaded_at": utc_now_iso(),
            },
        ]
        for item in sample_analyses:
            store.put_analysis(item)


# ---------------------------------------------------------------------------
# JWT Authentication Middleware
# ---------------------------------------------------------------------------
def create_jwt_token(user: dict[str, Any]) -> str:
    payload = {
        "sub": user["email"],
        "user_id": user["user_id"],
        "full_name": user["full_name"],
        "role": user["role"],
        "exp": datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRY_HOURS),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def auth_required(roles: list[str] | None = None):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            header = request.headers.get("Authorization", "")
            if not header.startswith("Bearer "):
                return jsonify({"error": "Missing or invalid Authorization Bearer token"}), 401
            token = header.split(" ", 1)[1].strip()
            try:
                decoded = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
            except jwt.ExpiredSignatureError:
                return jsonify({"error": "Session expired. Please log in again."}), 401
            except jwt.InvalidTokenError:
                return jsonify({"error": "Invalid authentication token."}), 401

            if roles and decoded.get("role") not in roles:
                return jsonify({"error": f"Access denied. Required role: {', '.join(roles)}"}), 403
            request.user = decoded
            return fn(*args, **kwargs)

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# AI Resume Parsing, Skill Extraction & Scoring Engine
# ---------------------------------------------------------------------------
SKILL_CATALOG: dict[str, list[str]] = {
    "Python": ["python", "python3"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js", "ecmascript"],
    "TypeScript": ["typescript", "ts"],
    "C++": ["c++", "cpp"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "React": ["react", "reactjs", "react.js"],
    "Tailwind CSS": ["tailwind", "tailwindcss", "tailwind css"],
    "Vite": ["vite"],
    "Node.js": ["node.js", "nodejs", "node js"],
    "Flask": ["flask"],
    "Django": ["django"],
    "FastAPI": ["fastapi"],
    "REST API": ["rest api", "restful", "rest apis", "api gateway"],
    "SQL": ["sql", "mysql", "postgresql", "postgres", "sqlite"],
    "MongoDB": ["mongodb", "mongo"],
    "AWS": ["aws", "amazon web services"],
    "DynamoDB": ["dynamodb", "amazon dynamodb"],
    "Amazon S3": ["amazon s3", "s3", "aws s3"],
    "AWS Lambda": ["aws lambda", "lambda"],
    "Amazon SNS": ["amazon sns", "sns", "aws sns"],
    "AWS IAM": ["aws iam", "iam"],
    "Amazon EC2": ["amazon ec2", "ec2", "aws ec2"],
    "CloudWatch": ["cloudwatch", "aws cloudwatch"],
    "AWS SAM": ["aws sam", "serverless application model"],
    "Boto3": ["boto3"],
    "Docker": ["docker", "containers"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Git": ["git", "github", "gitlab"],
    "CI/CD": ["ci/cd", "cicd", "github actions", "jenkins"],
    "Machine Learning": ["machine learning", "ml"],
    "NLP": ["nlp", "natural language processing", "spacy", "nltk"],
    "Scikit-Learn": ["scikit-learn", "sklearn", "scikit learn"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "JWT": ["jwt", "json web token"],
    "bcrypt": ["bcrypt"],
    "Linux": ["linux", "ubuntu", "bash"],
    "Agile": ["agile", "scrum", "jira"],
}


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> str:
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()

    if ext == ".docx":
        if DocxDocument is not None:
            doc = DocxDocument(io.BytesIO(raw_bytes))
            return "\n".join(p.text for p in doc.paragraphs).strip()
        # Pure-Python XML fallback if python-docx is unavailable
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            xml_bytes = zf.read("word/document.xml")
        tree = ElementTree.fromstring(xml_bytes)
        texts = [elem.text for elem in tree.iter() if elem.text]
        return " ".join(texts).strip()

    # .txt / .md / fallback
    return raw_bytes.decode("utf-8", errors="ignore").strip()


def extract_skills(text: str) -> list[str]:
    lowered = text.lower()
    found: list[str] = []
    for canonical, aliases in SKILL_CATALOG.items():
        for alias in aliases:
            escaped = re.escape(alias)
            pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
            if re.search(pattern, lowered):
                found.append(canonical)
                break
    return found


def extract_candidate_profile(text: str, fallback_name: str, fallback_email: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    # Email
    email_match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
    email = email_match.group(0).lower() if email_match else fallback_email

    # Phone
    phone_match = re.search(r"(\+?\d{1,3}[\s-]?)?\(?\d{3,5}\)?[\s-]?\d{3,5}[\s-]?\d{4}", text)
    phone = phone_match.group(0).strip() if phone_match else "Not provided"

    # Candidate Name heuristic (first short non-header line without email/digits)
    candidate_name = fallback_name
    for line in lines[:5]:
        if "@" in line or any(ch.isdigit() for ch in line):
            continue
        words = line.split()
        if 2 <= len(words) <= 4 and all(w.replace(".", "").isalpha() for w in words):
            candidate_name = line.title()
            break

    # Education heuristic
    edu_patterns = [
        r"(Ph\.?D\.?[^\n,;]*)",
        r"(M\.?Tech[^\n,;]*|Master of [^\n,;]*|M\.?S\.?\s+in[^\n,;]*|MBA[^\n,;]*)",
        r"(B\.?Tech[^\n,;]*|B\.?E\.?[^\n,;]*|Bachelor of [^\n,;]*|B\.?Sc\.?[^\n,;]*|BCA[^\n,;]*)",
    ]
    education = "Not specified"
    for pat in edu_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            education = m.group(1).strip()[:80]
            break

    # Experience years heuristic
    exp_years = 0.0
    explicit_matches = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", text, re.IGNORECASE)
    if explicit_matches:
        exp_years = max(float(x) for x in explicit_matches)
    else:
        # Check year spans like 2021 - 2024 or 2022 - Present
        current_year = datetime.now(timezone.utc).year
        spans = re.findall(r"(20\d{2})\s*[-–to]+\s*(20\d{2}|present|current)", text, re.IGNORECASE)
        total = 0
        for start_s, end_s in spans:
            start_y = int(start_s)
            end_y = current_year if end_s.lower() in {"present", "current"} else int(end_s)
            if 0 < end_y - start_y <= 15:
                total += (end_y - start_y)
        if total > 0:
            exp_years = float(min(total, 20))

    return {
        "candidate_name": candidate_name,
        "parsed_email": email,
        "phone": phone,
        "education": education,
        "experience_years": round(exp_years, 1),
    }


def compute_tfidf_similarity(resume_text: str, job: dict[str, Any]) -> float:
    job_corpus = " ".join([
        job.get("title", ""),
        job.get("description", ""),
        " ".join(job.get("required_skills", [])),
        " ".join(job.get("preferred_skills", [])),
    ]).strip()

    if not resume_text.strip() or not job_corpus:
        return 0.0
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vec.fit_transform([resume_text, job_corpus])
        sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
        # Scale realistic TF-IDF overlap (0.05..0.55) smoothly onto 0..100
        scaled = min(100.0, max(0.0, (math.sqrt(sim) * 115.0)))
        return round(scaled, 1)
    except Exception:
        return 0.0


def analyze_resume_against_job(
    resume_text: str,
    filename: str,
    job: dict[str, Any],
    user_name: str,
    user_email: str,
) -> dict[str, Any]:
    profile = extract_candidate_profile(resume_text, user_name, user_email)
    extracted_skills = extract_skills(resume_text)
    extracted_lower = {s.lower() for s in extracted_skills}

    req_skills = job.get("required_skills", [])
    pref_skills = job.get("preferred_skills", [])

    req_matched = [s for s in req_skills if s.lower() in extracted_lower]
    missing_skills = [s for s in req_skills if s.lower() not in extracted_lower]
    pref_matched = [s for s in pref_skills if s.lower() in extracted_lower]

    skill_match_score = (len(req_matched) / len(req_skills) * 100.0) if req_skills else 100.0
    preferred_score = (len(pref_matched) / len(pref_skills) * 100.0) if pref_skills else 100.0

    min_exp = float(job.get("min_experience_years", 0) or 0)
    cand_exp = float(profile["experience_years"])
    if min_exp <= 0:
        experience_score = 100.0
    else:
        experience_score = min(100.0, (cand_exp / min_exp) * 100.0)

    text_sim_score = compute_tfidf_similarity(resume_text, job)

    # Weighted Overall Match Score (0 - 100)
    overall = (
        0.55 * skill_match_score
        + 0.15 * preferred_score
        + 0.15 * experience_score
        + 0.15 * text_sim_score
    )
    match_score = round(min(100.0, max(0.0, overall)), 1)

    recommendations: list[str] = []
    if missing_skills:
        recommendations.append(
            f"Acquire or highlight hands-on projects using missing core skills: {', '.join(missing_skills[:4])}."
        )
    if cand_exp < min_exp:
        recommendations.append(
            f"Role expects {min_exp:g}+ yrs experience (detected {cand_exp:g} yrs); emphasize internships, freelance work, or cloud deployments."
        )
    if text_sim_score < 55:
        recommendations.append(
            "Tailor resume bullet points with measurable outcomes matching the job description keywords."
        )
    if not recommendations:
        recommendations.append("Strong alignment! Prepare system-design and project deep-dive examples for interviews.")

    summary = (
        f"Matched {len(req_matched)}/{len(req_skills)} required skills "
        f"and {len(pref_matched)}/{len(pref_skills)} preferred skills for {job['title']}. "
        f"Detected {cand_exp:g} yrs experience and {profile['education']}."
    )

    excerpt = re.sub(r"\s+", " ", resume_text).strip()[:280]

    return {
        "analysis_id": f"res_{uuid.uuid4().hex[:10]}",
        "candidate_email": user_email.lower(),
        "candidate_name": profile["candidate_name"],
        "phone": profile["phone"],
        "education": profile["education"],
        "job_id": job["job_id"],
        "job_title": job["title"],
        "filename": filename,
        "extracted_skills": extracted_skills,
        "missing_skills": missing_skills,
        "preferred_matched": pref_matched,
        "experience_years": cand_exp,
        "match_score": match_score,
        "skill_match_score": round(skill_match_score, 1),
        "preferred_score": round(preferred_score, 1),
        "experience_score": round(experience_score, 1),
        "text_similarity_score": text_sim_score,
        "status": "Screened",
        "summary": summary,
        "recommendations": recommendations,
        "resume_excerpt": excerpt,
        "uploaded_at": utc_now_iso(),
    }


# ---------------------------------------------------------------------------
# AI Chatbot Assistant Engine (Role-Aware: HR vs Candidate)
# ---------------------------------------------------------------------------
def generate_chatbot_reply(message: str, user: dict[str, Any]) -> tuple[str, list[str]]:
    msg = message.strip()
    lower = msg.lower()
    role = user.get("role", "candidate")
    email = user.get("sub", "").lower()
    analyses = store.list_analyses()

    if role == "hr":
        ranked = sorted(analyses, key=lambda a: float(a.get("match_score", 0)), reverse=True)
        suggestions = [
            "Who are the top 3 candidates?",
            "Find candidates with Python and AWS",
            "Compare top 2 candidates",
            "Show shortlisted candidates",
        ]

        if not ranked:
            return "No candidate resumes have been uploaded yet. Once candidates upload resumes, I can rank, filter, and compare them for you.", suggestions

        if "shortlist" in lower:
            shortlisted = [a for a in ranked if a.get("status") == "Shortlisted"]
            if not shortlisted:
                return "No candidates are currently marked as Shortlisted. You can shortlist top performers directly from the leaderboard.", suggestions
            lines = [f"- {a['candidate_name']} ({a['job_title']}) — {a['match_score']}% match" for a in shortlisted]
            return f"Currently Shortlisted ({len(shortlisted)}):\n" + "\n".join(lines), suggestions

        if "compare" in lower:
            if len(ranked) < 2:
                return "Need at least 2 analyzed candidates to compare.", suggestions
            a, b = ranked[0], ranked[1]
            reply = (
                f"Comparison of Top 2 Candidates:\n"
                f"1) {a['candidate_name']} ({a['match_score']}%) — {a['experience_years']} yrs exp | "
                f"Skills: {', '.join(a.get('extracted_skills', [])[:6])}\n"
                f"2) {b['candidate_name']} ({b['match_score']}%) — {b['experience_years']} yrs exp | "
                f"Skills: {', '.join(b.get('extracted_skills', [])[:6])}\n"
                f"Recommendation: {a['candidate_name']} leads by {round(float(a['match_score']) - float(b['match_score']), 1)} points."
            )
            return reply, suggestions

        # Check if HR is asking for specific skills
        asked_skills = extract_skills(msg)
        if asked_skills:
            asked_set = {s.lower() for s in asked_skills}
            matched = [
                a for a in ranked
                if asked_set.issubset({s.lower() for s in a.get("extracted_skills", [])})
            ]
            if not matched:
                return (
                    f"No candidates have all of [{', '.join(asked_skills)}]. "
                    f"Try searching for a single skill or lower your filter threshold."
                ), suggestions
            lines = [
                f"#{idx+1} {a['candidate_name']} — {a['match_score']}% ({a['experience_years']} yrs) [{a['status']}]"
                for idx, a in enumerate(matched[:5])
            ]
            return f"Candidates matching {', '.join(asked_skills)}:\n" + "\n".join(lines), suggestions

        if "missing" in lower or "gap" in lower:
            gap_counts: dict[str, int] = {}
            for a in ranked:
                for sk in a.get("missing_skills", []):
                    gap_counts[sk] = gap_counts.get(sk, 0) + 1
            if not gap_counts:
                return "Great news — current candidates cover all required skills for their target roles!", suggestions
            top_gaps = sorted(gap_counts.items(), key=lambda x: x[1], reverse=True)[:5]
            formatted = ", ".join(f"{k} ({v} candidates)" for k, v in top_gaps)
            return f"Most common missing skills across the pool: {formatted}.", suggestions

        if "experience" in lower or "year" in lower:
            exp_sorted = sorted(ranked, key=lambda a: float(a.get("experience_years", 0)), reverse=True)[:3]
            lines = [f"- {a['candidate_name']}: {a['experience_years']} yrs ({a['match_score']}% match)" for a in exp_sorted]
            return "Most experienced candidates:\n" + "\n".join(lines), suggestions

        # Default HR summary / Top candidates
        top_n = ranked[:3]
        lines = [
            f"#{i+1} {a['candidate_name']} ({a['job_title']}) — {a['match_score']}% | "
            f"{a['experience_years']} yrs | Status: {a['status']}"
            for i, a in enumerate(top_n)
        ]
        avg_score = round(sum(float(a.get("match_score", 0)) for a in ranked) / len(ranked), 1)
        return (
            f"Pool Overview: {len(ranked)} total candidates (Avg Score: {avg_score}%).\nTop Ranked:\n"
            + "\n".join(lines)
        ), suggestions

    # ---- Candidate Assistant ----
    my_analyses = sorted(
        [a for a in analyses if a.get("candidate_email") == email],
        key=lambda a: a.get("uploaded_at", ""),
        reverse=True,
    )
    cand_suggestions = [
        "What is my latest match score?",
        "Which skills am I missing?",
        "How can I improve my resume?",
        "Summarize my extracted skills",
    ]
    if not my_analyses:
        return (
            "You haven't uploaded a resume yet! Upload a PDF, DOCX, or TXT resume above and I'll explain your AI match score, missing skills, and improvement tips."
        ), cand_suggestions

    latest = my_analyses[0]
    if "missing" in lower or "gap" in lower:
        missing = latest.get("missing_skills", [])
        if not missing:
            return f"You matched 100% of required skills for {latest['job_title']}! Keep refining project impact metrics.", cand_suggestions
        return f"For {latest['job_title']}, you are missing: {', '.join(missing)}. Adding real projects with these skills will boost your rank.", cand_suggestions

    if "improve" in lower or "tip" in lower or "recommend" in lower:
        recs = "\n".join(f"- {r}" for r in latest.get("recommendations", []))
        return f"AI Recommendations for your {latest['job_title']} application:\n{recs}", cand_suggestions

    if "skill" in lower:
        skills = ", ".join(latest.get("extracted_skills", [])) or "None detected"
        return f"Extracted skills from {latest['filename']}:\n{skills}", cand_suggestions

    return (
        f"Your latest analysis ({latest['filename']} for {latest['job_title']}) scored {latest['match_score']}% "
        f"(Skill Match: {latest['skill_match_score']}%, Experience: {latest['experience_years']} yrs, Status: {latest['status']}).\n"
        f"Summary: {latest['summary']}"
    ), cand_suggestions


# ---------------------------------------------------------------------------
# Web Page Routes (Templates Only — No static/ Folder)
# ---------------------------------------------------------------------------
@app.route("/")
def page_index():
    return render_template("index.html")


@app.route("/auth")
def page_auth():
    return render_template("auth.html")


@app.route("/candidate")
def page_candidate():
    return render_template("candidate.html")


@app.route("/hr")
def page_hr():
    return render_template("hr_dashboard.html")


# ---------------------------------------------------------------------------
# System Health & AWS Status Endpoints
# ---------------------------------------------------------------------------
@app.route("/health")
def health_check():
    return jsonify({
        "status": "healthy",
        "service": "ai-resume-ranking-platform",
        "storage_mode": store.mode,
        "region": AWS_REGION,
        "timestamp": utc_now_iso(),whr
    })


@app.route("/api/aws-status")
def aws_status():
    iam = get_iam_identity()
    return jsonify({
        "storage_mode": store.mode,
        "dynamodb_tables": [TABLE_USERS, TABLE_JOBS, TABLE_ANALYSES, TABLE_CHATS],
        "dynamodb_note": "Connected to AWS DynamoDB" if store.mode == "dynamodb" else (store.aws_error or "Local JSON fallback active"),
        "sns_configured": bool(SNS_TOPIC_ARN),
        "sns_topic_arn": SNS_TOPIC_ARN or "Not configured (simulated mode)",
        "iam_identity": iam,
        "region": AWS_REGION,
    })


# ---------------------------------------------------------------------------
# Authentication API (Register & Login with bcrypt + JWT)
# ---------------------------------------------------------------------------
@app.route("/api/auth/register", methods=["POST"])
def api_register():
    body = request.get_json(silent=True) or {}
    full_name = (body.get("full_name") or "").strip()
    email = (body.get("email") or "").strip().lower()
    password = body.get("password") or ""
    role = (body.get("role") or "candidate").strip().lower()

    if not full_name or not email or len(password) < 6:
        return jsonify({"error": "Full name, valid email, and password (6+ chars) are required."}), 400
    if role not in {"candidate", "hr"}:
        return jsonify({"error": "Role must be either 'candidate' or 'hr'."}), 400
    if store.get_user_by_email(email):
        return jsonify({"error": "An account with this email already exists."}), 409

    user = {
        "user_id": f"usr_{uuid.uuid4().hex[:10]}",
        "email": email,
        "full_name": full_name,
        "password_hash": hash_password(password),
        "role": role,
        "created_at": utc_now_iso(),
    }
    store.put_user(user)
    token = create_jwt_token(user)

    return jsonify({
        "message": "Registration successful.",
        "token": token,
        "user": {
            "user_id": user["user_id"],
            "email": user["email"],
            "full_name": user["full_name"],
            "role": user["role"],
        },
    }), 201


@app.route("/api/auth/login", methods=["POST"])
def api_login():
    body = request.get_json(silent=True) or {}
    email = (body.get("email") or "").strip().lower()
    password = body.get("password") or ""

    user = store.get_user_by_email(email)
    if not user or not verify_password(password, user["password_hash"]):
        return jsonify({"error": "Invalid email or password."}), 401

    token = create_jwt_token(user)
    return jsonify({
        "message": "Login successful.",
        "token": token,
        "user": {
            "user_id": user["user_id"],
            "email": user["email"],
            "full_name": user["full_name"],
            "role": user["role"],
        },
    })


@app.route("/api/auth/me", methods=["GET"])
@auth_required()
def api_me():
    return jsonify({"user": request.user})


# ---------------------------------------------------------------------------
# Jobs API
# ---------------------------------------------------------------------------
@app.route("/api/jobs", methods=["GET"])
def api_list_jobs():
    return jsonify({"jobs": store.list_jobs()})


@app.route("/api/jobs", methods=["POST"])
@auth_required(roles=["hr"])
def api_create_job():
    body = request.get_json(silent=True) or {}
    title = (body.get("title") or "").strip()
    department = (body.get("department") or "Engineering").strip()
    description = (body.get("description") or "").strip()
    required_skills = [s.strip() for s in (body.get("required_skills") or []) if s.strip()]
    preferred_skills = [s.strip() for s in (body.get("preferred_skills") or []) if s.strip()]
    min_exp = float(body.get("min_experience_years") or 0)

    if not title or not required_skills:
        return jsonify({"error": "Job title and at least one required skill are needed."}), 400

    job = {
        "job_id": f"job_{uuid.uuid4().hex[:8]}",
        "title": title,
        "department": department,
        "description": description or f"Role for {title} requiring {', '.join(required_skills)}.",
        "required_skills": required_skills,
        "preferred_skills": preferred_skills,
        "min_experience_years": min_exp,
        "created_by": request.user["sub"],
        "created_at": utc_now_iso(),
    }
    store.put_job(job)
    return jsonify({"message": "Job role created.", "job": job}), 201


# ---------------------------------------------------------------------------
# Resume Upload & AI Analysis API (Candidate & HR)
# ---------------------------------------------------------------------------
@app.route("/api/resumes/analyze", methods=["POST"])
@auth_required()
def api_analyze_resume():
    if "resume" not in request.files:
        return jsonify({"error": "Please upload a resume file (.pdf, .docx, or .txt)."}), 400

    file = request.files["resume"]
    job_id = (request.form.get("job_id") or "").strip()
    if not file or not file.filename:
        return jsonify({"error": "No file selected."}), 400

    ext = os.path.splitext(file.filename.lower())[1]
    if ext not in {".pdf", ".docx", ".txt"}:
        return jsonify({"error": "Unsupported format. Please upload PDF, DOCX, or TXT."}), 400

    job = store.get_job(job_id) if job_id else (store.list_jobs()[0] if store.list_jobs() else None)
    if not job:
        return jsonify({"error": "Target job role not found."}), 404

    raw_bytes = file.read()
    try:
        resume_text = extract_text_from_upload(file.filename, raw_bytes)
    except Exception as exc:
        return jsonify({"error": f"Could not parse resume file: {exc}"}), 400

    if len(resume_text.strip()) < 20:
        return jsonify({"error": "Uploaded file appears empty or unreadable (scanned image PDFs need selectable text)."}), 400

    # Persist original upload locally (optional audit copy)
    safe_name = f"{uuid.uuid4().hex[:8]}_{os.path.basename(file.filename)}"
    with open(os.path.join(UPLOAD_DIR, safe_name), "wb") as f:
        f.write(raw_bytes)

    analysis = analyze_resume_against_job(
        resume_text=resume_text,
        filename=file.filename,
        job=job,
        user_name=request.user.get("full_name", "Candidate"),
        user_email=request.user.get("sub", "candidate@example.com"),
    )
    store.put_analysis(analysis)

    sns_result = publish_sns_notification(
        subject=f"New Resume Screened: {analysis['candidate_name']} ({analysis['match_score']}%)",
        message=(
            f"Candidate: {analysis['candidate_name']} ({analysis['candidate_email']})\n"
            f"Target Role: {analysis['job_title']}\n"
            f"Match Score: {analysis['match_score']}%\n"
            f"Experience: {analysis['experience_years']} yrs\n"
            f"Skills: {', '.join(analysis['extracted_skills'])}\n"
            f"Summary: {analysis['summary']}"
        ),
    )

    return jsonify({
        "message": "Resume parsed and analyzed successfully.",
        "analysis": analysis,
        "sns_notification": sns_result,
    }), 201


@app.route("/api/resumes/my-history", methods=["GET"])
@auth_required()
def api_my_history():
    email = request.user["sub"].lower()
    items = [
        a for a in store.list_analyses()
        if a.get("candidate_email", "").lower() == email
    ]
    items.sort(key=lambda a: a.get("uploaded_at", ""), reverse=True)
    return jsonify({"history": items})


# ---------------------------------------------------------------------------
# HR Ranking, Filtering, Comparison & Shortlist API
# ---------------------------------------------------------------------------
@app.route("/api/hr/candidates", methods=["GET"])
@auth_required(roles=["hr"])
def api_hr_candidates():
    job_id = (request.args.get("job_id") or "").strip()
    min_score = float(request.args.get("min_score") or 0)
    min_exp = float(request.args.get("min_exp") or 0)
    skill_filter = (request.args.get("skill") or "").strip().lower()
    status_filter = (request.args.get("status") or "").strip()
    query = (request.args.get("q") or "").strip().lower()

    all_items = store.list_analyses()
    # Rank globally or per job before filtering so rank stays meaningful
    all_items.sort(key=lambda a: float(a.get("match_score", 0)), reverse=True)

    filtered: list[dict[str, Any]] = []
    for idx, item in enumerate(all_items, start=1):
        enriched = dict(item)
        enriched["rank"] = idx

        if job_id and enriched.get("job_id") != job_id:
            continue
        if float(enriched.get("match_score", 0)) < min_score:
            continue
        if float(enriched.get("experience_years", 0)) < min_exp:
            continue
        if status_filter and enriched.get("status") != status_filter:
            continue
        if skill_filter:
            skills_lower = [s.lower() for s in enriched.get("extracted_skills", [])]
            if not any(skill_filter in s for s in skills_lower):
                continue
        if query:
            haystack = " ".join([
                enriched.get("candidate_name", ""),
                enriched.get("candidate_email", ""),
                enriched.get("education", ""),
                enriched.get("job_title", ""),
                " ".join(enriched.get("extracted_skills", [])),
            ]).lower()
            if query not in haystack:
                continue
        filtered.append(enriched)

    # Re-index filtered rank sequentially
    for pos, item in enumerate(filtered, start=1):
        item["filtered_rank"] = pos

    avg_score = round(sum(float(i.get("match_score", 0)) for i in filtered) / len(filtered), 1) if filtered else 0.0
    shortlisted_count = sum(1 for i in filtered if i.get("status") == "Shortlisted")

    return jsonify({
        "candidates": filtered,
        "stats": {
            "total": len(filtered),
            "avg_score": avg_score,
            "shortlisted": shortlisted_count,
            "top_score": float(filtered[0]["match_score"]) if filtered else 0.0,
        },
    })


@app.route("/api/hr/compare", methods=["POST"])
@auth_required(roles=["hr"])
def api_hr_compare():
    body = request.get_json(silent=True) or {}
    ids = body.get("analysis_ids") or []
    if not isinstance(ids, list) or len(ids) < 2:
        return jsonify({"error": "Select at least 2 candidates to compare."}), 400

    selected = [store.get_analysis(aid) for aid in ids[:4]]
    selected = [s for s in selected if s is not None]
    if len(selected) < 2:
        return jsonify({"error": "Could not find at least 2 valid candidate records."}), 404

    selected.sort(key=lambda c: float(c.get("match_score", 0)), reverse=True)
    leader = selected[0]
    return jsonify({
        "candidates": selected,
        "winner": {
            "analysis_id": leader["analysis_id"],
            "candidate_name": leader["candidate_name"],
            "match_score": leader["match_score"],
            "reason": (
                f"{leader['candidate_name']} ranks highest ({leader['match_score']}%) "
                f"with {leader['experience_years']} yrs experience and {len(leader.get('extracted_skills', []))} detected skills."
            ),
        },
    })


@app.route("/api/hr/candidates/<analysis_id>/status", methods=["PATCH"])
@auth_required(roles=["hr"])
def api_update_status(analysis_id: str):
    body = request.get_json(silent=True) or {}
    status = (body.get("status") or "").strip()
    if status not in {"Screened", "Shortlisted", "Rejected"}:
        return jsonify({"error": "Status must be Screened, Shortlisted, or Rejected."}), 400

    updated = store.update_analysis_status(analysis_id, status)
    if not updated:
        return jsonify({"error": "Candidate record not found."}), 404

    sns_result = None
    if status == "Shortlisted":
        sns_result = publish_sns_notification(
            subject=f"Candidate Shortlisted: {updated['candidate_name']}",
            message=(
                f"HR Shortlist Alert!\n"
                f"Candidate: {updated['candidate_name']} ({updated['candidate_email']})\n"
                f"Role: {updated['job_title']}\n"
                f"AI Match Score: {updated['match_score']}%\n"
                f"Actioned By: {request.user['sub']}"
            ),
        )

    return jsonify({
        "message": f"Candidate marked as {status}.",
        "candidate": updated,
        "sns_notification": sns_result,
    })


@app.route("/api/hr/candidates/<analysis_id>", methods=["DELETE"])
@auth_required(roles=["hr"])
def api_delete_candidate(analysis_id: str):
    if not store.delete_analysis(analysis_id):
        return jsonify({"error": "Candidate record not found."}), 404
    return jsonify({"message": "Candidate analysis deleted."})


# ---------------------------------------------------------------------------
# Chatbot Assistant API
# ---------------------------------------------------------------------------
@app.route("/api/chat", methods=["POST"])
@auth_required()
def api_chat():
    body = request.get_json(silent=True) or {}
    message = (body.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    reply, suggestions = generate_chatbot_reply(message, request.user)
    chat_record = {
        "chat_id": f"chat_{uuid.uuid4().hex[:10]}",
        "user_email": request.user["sub"].lower(),
        "role": request.user["role"],
        "user_message": message,
        "bot_reply": reply,
        "created_at": utc_now_iso(),
    }
    store.put_chat(chat_record)

    return jsonify({
        "reply": reply,
        "suggestions": suggestions,
        "chat": chat_record,
    })


@app.route("/api/chat/history", methods=["GET"])
@auth_required()
def api_chat_history():
    history = store.list_chats_for_user(request.user["sub"])
    return jsonify({"history": history})


# ---------------------------------------------------------------------------
# Entrypoint (Local & EC2 Deployment)
# ---------------------------------------------------------------------------
seed_initial_data()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print(f"[ResumeAI] Storage Mode: {store.mode.upper()} | Region: {AWS_REGION} | Port: {port}")
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
