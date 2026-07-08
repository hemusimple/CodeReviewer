# 🤖 Kotlin MR Review Agent

An **agentic AI code reviewer** built in Python that automatically reviews Kotlin
Android MRs/PRs using a local **Ollama Mistral** model.  It acts like a senior
engineer: checking Kotlin idioms, suggesting simplifications, and flagging missing
unit/integration tests.  All comments are posted inline at the exact line.

---

## Features

| What it checks | How |
|---|---|
| Kotlin standards & idioms | `let/run/apply`, null safety, data classes, sealed classes, extension fns |
| Code simplification | Suggests fewer lines, more expressive Kotlin constructs |
| Missing unit tests | Identifies untested public functions & business logic |
| Missing integration tests | Flags new API/DB/IPC boundaries without instrumented tests |
| Inline comments | Posted at the exact file + line on the MR |
| Summary comment | Overall quality rating + top issues grouped by category |

---

## Architecture

```
Webhook (GitLab / GitHub)
         │
         ▼
  FastAPI Server (main.py)
         │  fires background task
         ▼
MRReviewOrchestrator (agent.py)
   │
   ├─ GitLabClient / GitHubClient  ← fetches diff
   │         (git_client.py)
   │
   ├─ KotlinReviewAgent            ← calls Ollama Mistral per file
   │         (analyzer.py)
   │
   └─ Posts inline comments + summary back to MR
```

---

## Quick Start

### 1. Prerequisites

- Python 3.12+
- [Ollama](https://ollama.com) running locally
- Mistral model pulled: `ollama pull mistral`

### 2. Install

**Linux / macOS**

```bash
git clone <this-repo>
cd kotlin-reviewer
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your tokens
```

**Windows (PowerShell)**

```powershell
git clone <this-repo>
cd kotlin-reviewer
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Edit .env with your tokens
```

### 3. Configure `.env`

```env
PLATFORM=gitlab                  # or github
GITLAB_URL=https://gitlab.com
GITLAB_TOKEN=glpat-xxxxxxxxxxxx
WEBHOOK_SECRET=your_secret_here
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=mistral
```

### 4. Run the server

**Linux / macOS**

```bash
python3 main.py
# Server starts at http://0.0.0.0:8000
```

**Windows (PowerShell)**

```powershell
python main.py
# Server starts at http://0.0.0.0:8000
```

### 5. Expose locally with ngrok (for webhook testing)

Same command on both platforms:

```bash
ngrok http 8000
# Copy the https URL → use as webhook URL in GitLab/GitHub
```

---

## Webhook Setup

### GitLab
1. Project → Settings → Integrations → Webhooks
2. URL: `https://<your-ngrok-or-server>/webhook/gitlab`
3. Secret Token: matches `WEBHOOK_SECRET`
4. Trigger: ✅ Merge request events
5. Save

### GitHub
1. Repo → Settings → Webhooks → Add webhook
2. Payload URL: `https://<your-server>/webhook/github`
3. Content type: `application/json`
4. Secret: matches `WEBHOOK_SECRET`
5. Events: ✅ Pull requests
6. Save

---

## Docker Compose (Recommended for Production)

Docker Desktop must be installed and running (Windows, Linux, or macOS). The commands below are identical on all platforms once Docker is set up.

```bash
# Copy and fill in your tokens
# Linux/macOS: cp .env.example .env
# Windows (PowerShell): copy .env.example .env
cp .env.example .env

# Start Ollama + reviewer together
docker compose up -d

# Pull the model inside the Ollama container
docker exec -it ollama ollama pull mistral
```

---

## Local Dry-Run (no GitLab/GitHub needed)

Test the agent against any local `.kt` file:

```bash
# Linux/macOS
python3 test_review.py local app/src/main/java/com/example/MyViewModel.kt

# Windows
python test_review.py local app/src/main/java/com/example/MyViewModel.kt
```

Manual trigger against a live MR (use `python3` instead of `python` on Linux/macOS):

```bash
# GitLab
python test_review.py gitlab --project-id 123 --mr-iid 7

# GitHub
python test_review.py github --repo myorg/myapp --pr 42
```

---

## What a Review Looks Like

### Inline comment on line 47 of `UserRepository.kt`:

> 🟡 **[Kotlin Standard]** _Warning_
>
> Use `?.let { }` instead of an explicit null check followed by a method call.
> This is more idiomatic Kotlin and reduces nesting.
>
> _— 🤖 Kotlin Review Agent (Mistral)_

### Summary comment on the MR:

> ## 🤖 Automated Kotlin Review
> ⭐⭐⭐ (3/5) — Functional but needs polish
>
> **Kotlin Standards (4 issues)**
> – Prefer `when` expression over chained `if-else`
> – Replace `apply { }` + `return this` pattern with builder DSL
>
> **Missing Unit Tests (2 issues)**
> – `UserRepository.getUser()` has no corresponding test
> – `AuthViewModel.login()` error path is untested
>
> **Top 3 Critical:**
> 1. Force-unwrap `!!` on line 23 of `NetworkClient.kt`
> 2. No coroutine exception handler in `DataSyncWorker`
> 3. Integration test missing for Room DAO `insertUser()`
>
> ✅ Clean architecture separation — ViewModel never touches the data layer directly.

---

## Tuning

| Setting | Default | Purpose |
|---|---|---|
| `MAX_FILES_PER_MR` | 20 | Cap files reviewed per MR |
| `MAX_DIFF_LINES` | 500 | Truncate very large diffs |
| `OLLAMA_MODEL` | mistral | Swap to `codellama`, `deepseek-coder`, etc. |
| `POST_SUMMARY` | true | Toggle the MR-level summary |
| `REVIEW_EXTENSIONS` | .kt,.kts | File types to review |

---

## Project Structure

```
kotlin-reviewer/
├── main.py          # FastAPI webhook server + manual trigger endpoint
├── agent.py         # MR orchestrator (fetch → review → post)
├── analyzer.py      # LLM prompts, Ollama calls, JSON parsing
├── git_client.py    # GitLab + GitHub API clients, diff models
├── config.py        # Pydantic settings from .env
├── test_review.py   # CLI for local testing
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```
