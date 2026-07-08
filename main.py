"""
main.py
───────
FastAPI webhook server.

Endpoints:
  POST /webhook/gitlab   – GitLab MR hook
  POST /webhook/github   – GitHub PR hook
  GET  /health           – liveness probe

Configure GitLab webhook:
  Settings → Integrations → Webhooks
  URL: https://<your-server>/webhook/gitlab
  Secret: <WEBHOOK_SECRET>
  Trigger: Merge request events ✓

Configure GitHub webhook:
  Settings → Webhooks → Add webhook
  Payload URL: https://<your-server>/webhook/github
  Content type: application/json
  Secret: <WEBHOOK_SECRET>
  Events: Pull requests ✓
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Header, Request, BackgroundTasks
from loguru import logger

from agent import MRReviewOrchestrator
from config import get_settings
from git_client import (
    GitLabClient,
    GitHubClient,
    verify_gitlab_token,
    verify_github_signature,
)

# ── App lifecycle ─────────────────────────────────────────────────────────────

orchestrator: MRReviewOrchestrator | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global orchestrator
    cfg = get_settings()
    logger.info(f"Starting Kotlin Review Agent | platform={cfg.platform} | model={cfg.ollama_model}")
    orchestrator = MRReviewOrchestrator()
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Kotlin MR Review Agent",
    description="Agentic AI code reviewer for Kotlin Android projects",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    cfg = get_settings()
    return {"status": "ok", "platform": cfg.platform, "model": cfg.ollama_model}


# ── GitLab webhook ────────────────────────────────────────────────────────────

@app.post("/webhook/gitlab")
async def gitlab_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_gitlab_token: str | None = Header(default=None),
    x_gitlab_event: str | None = Header(default=None),
):
    # Verify secret
    if not verify_gitlab_token(x_gitlab_token or ""):
        raise HTTPException(status_code=401, detail="Invalid GitLab token")

    # Only handle MR events
    if x_gitlab_event != "Merge Request Hook":
        return {"status": "ignored", "event": x_gitlab_event}

    payload = await request.json()
    action = payload.get("object_attributes", {}).get("action", "")

    # Trigger on open or update
    if action not in ("open", "reopen", "update"):
        return {"status": "ignored", "action": action}

    mr_iid: int = payload["object_attributes"]["iid"]
    project_id: int = payload["project"]["id"]

    logger.info(f"GitLab MR hook: project={project_id} mr={mr_iid} action={action}")

    # Fetch full context and enqueue review
    async def _run():
        try:
            client = GitLabClient()
            mr_ctx = await client.fetch_mr_context(project_id, mr_iid)
            await orchestrator.handle_mr(mr_ctx)
        except Exception as e:
            logger.exception(f"Review failed for MR!{mr_iid}: {e}")

    background_tasks.add_task(_run)
    return {"status": "queued", "mr_iid": mr_iid}


# ── GitHub webhook ────────────────────────────────────────────────────────────

@app.post("/webhook/github")
async def github_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_hub_signature_256: str | None = Header(default=None),
    x_github_event: str | None = Header(default=None),
):
    body = await request.body()

    # Verify signature
    if not verify_github_signature(body, x_hub_signature_256 or ""):
        raise HTTPException(status_code=401, detail="Invalid GitHub signature")

    if x_github_event != "pull_request":
        return {"status": "ignored", "event": x_github_event}

    payload = await request.json()
    action = payload.get("action", "")

    if action not in ("opened", "reopened", "synchronize"):
        return {"status": "ignored", "action": action}

    pr_number: int = payload["pull_request"]["number"]
    repo: str = payload["repository"]["full_name"]

    logger.info(f"GitHub PR hook: repo={repo} pr={pr_number} action={action}")

    async def _run():
        try:
            client = GitHubClient()
            mr_ctx = await client.fetch_mr_context(repo, pr_number)
            await orchestrator.handle_mr(mr_ctx)
        except Exception as e:
            logger.exception(f"Review failed for PR#{pr_number}: {e}")

    background_tasks.add_task(_run)
    return {"status": "queued", "pr_number": pr_number}


# ── Manual trigger (useful for testing) ──────────────────────────────────────

@app.post("/review/manual")
async def manual_review(
    background_tasks: BackgroundTasks,
    project_id: str = "",
    mr_iid: int = 0,
    repo: str = "",
    pr_number: int = 0,
):
    """
    Manually trigger a review without a webhook.

    GitLab: POST /review/manual?project_id=123&mr_iid=7
    GitHub: POST /review/manual?repo=owner/repo&pr_number=42
    """
    cfg = get_settings()

    async def _run():
        try:
            if cfg.platform == "gitlab" and project_id and mr_iid:
                client = GitLabClient()
                ctx = await client.fetch_mr_context(int(project_id), mr_iid)
            elif cfg.platform == "github" and repo and pr_number:
                client = GitHubClient()
                ctx = await client.fetch_mr_context(repo, pr_number)
            else:
                logger.error("Invalid manual trigger parameters")
                return
            await orchestrator.handle_mr(ctx)
        except Exception as e:
            logger.exception(f"Manual review failed: {e}")

    background_tasks.add_task(_run)
    return {"status": "queued"}


# ── Dev server ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
