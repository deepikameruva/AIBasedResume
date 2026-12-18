# AI-Based Resume Ranking & Candidate Filtering Platform — Complete Project Documentation

## 1. Project Overview
**ResumeAI** is a cloud-based, AI-driven recruitment platform that automates resume screening, skill extraction, candidate scoring, ranking, and filtering. Built with **Python Flask**, **HTML/CSS/JavaScript**, and **AWS Boto3**, it enables:
- **Candidates** to register and log in securely (JWT + bcrypt), upload resumes (`.pdf`, `.docx`, `.txt`) against open job roles, receive instant AI-generated match scores, extracted skills, missing skill gaps, improvement tips, and view upload history.
- **HR Recruiters** to create job postings, view automatically ranked candidates, filter by job role, required skills, minimum score, experience, and status, compare top candidates side-by-side, shortlist finalists with **Amazon SNS** alerts, and query the candidate pool using an **AI Chatbot Assistant**.

---

## 2. System Architecture

```mermaid
flowchart LR
    U[Candidate / HR Browser<br/>HTML + CSS + JS] -->|HTTPS / REST + JWT| F[Python Flask Backend<br/>app.py on Amazon EC2]
    F -->|Auth: bcrypt + PyJWT| F
    F -->|NLP + TF-IDF Cosine Similarity| AI[AI Analysis & Chatbot Engine]
    F -->|Boto3 Resource| DDB[(Amazon DynamoDB<br/>4 Tables)]
    F -->|Boto3 Client| SNS[Amazon SNS<br/>HR & Shortlist Alerts]
    IAM[AWS IAM Role / Instance Profile] -->|Authorizes Boto3 Calls| F
```

---

## 3. Folder Structure
This project follows a clean, single-backend / template-only structure with **no `static/` folder** (all CSS and JavaScript live inside the HTML files):

```text
ai-resume-ranker/
├── app.py                      # Complete Python Flask backend + Boto3 + AI Engine
├── requirements.txt            # Python dependencies
├── .env.example                # Sample environment variables for AWS & JWT
├── PROJECT_DOCUMENTATION.md    # Complete documentation & AWS setup guide
└── templates/
    ├── index.html              # Landing page & live AWS status overview
    ├── auth.html               # JWT + bcrypt Login & Registration page
    ├── candidate.html          # Candidate upload, AI report, history & chatbot
    └── hr_dashboard.html       # HR ranking, filters, comparison, SNS & chatbot
```

---

## 4. Technology Stack
| Layer | Technology |
|---|---|
| **Frontend** | HTML5, CSS3, Vanilla JavaScript (inside `templates/`) |
| **Backend** | Python 3, Flask, PyJWT, bcrypt |
| **AI / NLP** | `pypdf`, `python-docx`, Regex NLP Profile Parser, Scikit-Learn `TfidfVectorizer` + `cosine_similarity` |
| **AWS SDK** | `boto3` |
| **AWS Database** | Amazon DynamoDB |
| **AWS Notifications** | Amazon SNS (Simple Notification Service) |
| **AWS Security** | AWS IAM (Roles & Least-Privilege Policies) |
| **Cloud Hosting** | Amazon EC2 (Ubuntu / Amazon Linux 2023 + Gunicorn) |

---

## 5. Amazon DynamoDB Database Design

Four dedicated DynamoDB tables store all platform data:

| # | Table Name | Partition Key (PK) | Key Type | Purpose |
|---|---|---|---|---|
| 1 | `ResumeAI_Users` | `email` | String (`S`) | Candidate and HR accounts, `full_name`, `password_hash` (bcrypt), `role`, `created_at` |
| 2 | `ResumeAI_Jobs` | `job_id` | String (`S`) | Job title, department, description, `required_skills`, `preferred_skills`, `min_experience_years` |
| 3 | `ResumeAI_Analyses` | `analysis_id` | String (`S`) | Candidate upload history, parsed education/experience, extracted/missing skills, AI match scores, `status` |
| 4 | `ResumeAI_ChatHistory` | `chat_id` | String (`S`) | Conversational logs between Candidate/HR users and the AI Chatbot Assistant |

### How to Create the Tables Manually in AWS Console
1. Sign in to the **AWS Management Console** and open **DynamoDB**.
2. Select your target region (e.g., `us-east-1` — N. Virginia) in the top-right bar.
3. Click **Create table** and repeat for each of the 4 tables below:
   - **Table 1:**
     - **Table name:** `ResumeAI_Users`
     - **Partition key:** `email` (Type: **String**)
     - **Sort key:** *(leave blank)*
     - **Table settings:** Default settings (On-demand capacity recommended for student/dev projects) &rarr; **Create table**.
   - **Table 2:**
     - **Table name:** `ResumeAI_Jobs`
     - **Partition key:** `job_id` (Type: **String**)
     - **Table settings:** Default settings &rarr; **Create table**.
   - **Table 3:**
     - **Table name:** `ResumeAI_Analyses`
     - **Partition key:** `analysis_id` (Type: **String**)
     - **Table settings:** Default settings &rarr; **Create table**.
   - **Table 4:**
     - **Table name:** `ResumeAI_ChatHistory`
     - **Partition key:** `chat_id` (Type: **String**)
     - **Table settings:** Default settings &rarr; **Create table**.
4. Wait until all 4 tables show status **Active**.

### How `app.py` Connects to DynamoDB via Boto3
- `app.py` initializes `boto3.Session(region_name=AWS_REGION).resource("dynamodb")`.
- On startup, it verifies all 4 tables exist via `dynamodb_client.list_tables()`.
- Python `float` values (like `93.5`) are automatically converted to `decimal.Decimal` via `to_dynamo()` before `put_item()`, and back to `float`/`int` via `from_dynamo()` when reading.
- **Zero-Friction Local Fallback:** If AWS credentials or tables are not configured yet during local laptop testing (`USE_AWS_DYNAMODB=auto`), `app.py` seamlessly stores data in `local_data.json` so you can test the entire app offline, and switches automatically to DynamoDB once credentials and tables are present.

---

## 6. AWS Service Integration Guides

### A. Amazon SNS (Notifications)
Used to alert HR when a new resume is screened and when a candidate is **Shortlisted**.
1. Open **Amazon SNS** in AWS Console &rarr; **Topics** &rarr; **Create topic**.
2. Choose **Standard**, name it `ResumeAI-Alerts`, and click **Create topic**.
3. Copy the **Topic ARN** (e.g., `arn:aws:sns:us-east-1:123456789012:ResumeAI-Alerts`).
4. Open the topic &rarr; **Create subscription**:
   - **Protocol:** `Email`
   - **Endpoint:** HR's email address
5. Confirm the subscription email sent to your inbox.
6. Set `SNS_TOPIC_ARN=<your-topic-arn>` in `.env`.

### B. AWS IAM (Security & Permissions)
Never hardcode root AWS credentials in code. Use an **IAM Role** on EC2 (or a dedicated IAM User for local testing).

#### Least-Privilege IAM Policy JSON (`ResumeAI-App-Policy`)
Replace `<ACCOUNT_ID>` and `<REGION>` (e.g., `us-east-1`) with your values:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "DynamoDBAccess",
      "Effect": "Allow",
      "Action": [
        "dynamodb:ListTables",
        "dynamodb:GetItem",
        "dynamodb:PutItem",
        "dynamodb:UpdateItem",
        "dynamodb:DeleteItem",
        "dynamodb:Scan",
        "dynamodb:Query"
      ],
      "Resource": [
        "arn:aws:dynamodb:<REGION>:<ACCOUNT_ID>:table/ResumeAI_Users",
        "arn:aws:dynamodb:<REGION>:<ACCOUNT_ID>:table/ResumeAI_Jobs",
        "arn:aws:dynamodb:<REGION>:<ACCOUNT_ID>:table/ResumeAI_Analyses",
        "arn:aws:dynamodb:<REGION>:<ACCOUNT_ID>:table/ResumeAI_ChatHistory"
      ]
    },
    {
      "Sid": "SNSPublishAccess",
      "Effect": "Allow",
      "Action": [
        "sns:Publish"
      ],
      "Resource": "arn:aws:sns:<REGION>:<ACCOUNT_ID>:ResumeAI-Alerts"
    },
    {
      "Sid": "STSIdentityCheck",
      "Effect": "Allow",
      "Action": [
        "sts:GetCallerIdentity"
      ],
      "Resource": "*"
    }
  ]
}
```

#### Attaching IAM Role to EC2
1. Go to **IAM** &rarr; **Policies** &rarr; **Create policy** &rarr; paste the JSON above &rarr; name it `ResumeAI-App-Policy`.
2. Go to **IAM** &rarr; **Roles** &rarr; **Create role** &rarr; **AWS service** &rarr; **EC2** &rarr; attach `ResumeAI-App-Policy` &rarr; name it `ResumeAI-EC2-Role`.
3. In **EC2 Console**, select your instance &rarr; **Actions** &rarr; **Security** &rarr; **Modify IAM role** &rarr; select `ResumeAI-EC2-Role`.

---

## 7. Amazon EC2 Deployment Guide
1. **Launch EC2 Instance:**
   - AMI: **Ubuntu Server 24.04 LTS** (or Amazon Linux 2023), Instance type: `t2.micro` or `t3.small`.
   - Attach IAM Role: `ResumeAI-EC2-Role`.
   - **Security Group Inbound Rules:**
     - SSH (`22`) from Your IP
     - Custom TCP (`5000`) from `0.0.0.0/0` (or HTTP `80` if using Nginx)
2. **SSH into EC2 & Setup Application:**
   ```bash
   sudo apt update && sudo apt install -y python3 python3-pip python3-venv
   cd ~
   # Upload or clone ai-resume-ranker folder here
   cd ai-resume-ranker
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Configure Environment Variables (`.env`):**
   ```env
   AWS_REGION=us-east-1
   USE_AWS_DYNAMODB=true
   SNS_TOPIC_ARN=arn:aws:sns:us-east-1:123456789012:ResumeAI-Alerts
   JWT_SECRET=replace-with-strong-random-64-char-secret
   PORT=5000
   ```
4. **Run in Production with Gunicorn:**
   ```bash
   gunicorn -w 2 -b 0.0.0.0:5000 app:app
   ```
5. **Access the App:** Open `http://<EC2_PUBLIC_IP>:5000` in your browser.

---

## 8. AI Resume Scoring & Ranking Logic
Each uploaded resume is evaluated on four components:
1. **Required Skill Match (55% weight):** Percentage of job's `required_skills` found in the resume using normalized alias matching.
2. **Preferred Skill Match (15% weight):** Percentage of `preferred_skills` matched.
3. **Experience Fit (15% weight):** Extracted years of experience compared against `min_experience_years`.
4. **TF-IDF Cosine Similarity (15% weight):** Lexical & bigram overlap between resume text and job description via `scikit-learn`.

$$\text{MatchScore} = 0.55 \cdot S_{\text{req}} + 0.15 \cdot S_{\text{pref}} + 0.15 \cdot S_{\text{exp}} + 0.15 \cdot S_{\text{tfidf}}$$

---

## 9. REST API Endpoints Reference
| Method | Endpoint | Access | Description |
|---|---|---|---|
| `GET` | `/` | Public | Landing page |
| `GET` | `/auth` | Public | Login & Registration UI |
| `GET` | `/candidate` | Public UI (JWT API) | Candidate Portal |
| `GET` | `/hr` | Public UI (HR JWT API) | HR Ranking & Filtering Dashboard |
| `GET` | `/health` | Public | EC2 health check JSON |
| `GET` | `/api/aws-status` | Public | Live DynamoDB, SNS & IAM status |
| `POST` | `/api/auth/register` | Public | Register user (`bcrypt` hash + JWT) |
| `POST` | `/api/auth/login` | Public | Authenticate user & issue JWT |
| `GET` | `/api/jobs` | Public | List available job roles |
| `POST` | `/api/jobs` | HR (JWT) | Create new job role |
| `POST` | `/api/resumes/analyze` | Authenticated | Upload & AI-analyze PDF/DOCX/TXT resume + SNS |
| `GET` | `/api/resumes/my-history` | Authenticated | Candidate's past upload analyses |
| `GET` | `/api/hr/candidates` | HR (JWT) | Ranked candidates with multi-criteria filters |
| `POST` | `/api/hr/compare` | HR (JWT) | Side-by-side comparison of 2–4 candidates |
| `PATCH` | `/api/hr/candidates/<id>/status` | HR (JWT) | Update status (`Shortlisted` triggers SNS) |
| `POST` | `/api/chat` | Authenticated | Role-aware AI Chatbot Assistant |
