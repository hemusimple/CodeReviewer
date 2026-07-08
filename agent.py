"""
agent.py
────────
MR Review Orchestrator for GitHub.

Flow:
  1. Receive MRContext
  2. Run KotlinReviewAgent → ReviewResult
  3. Post inline comments via GitHubClient
  4. Post summary comment on the PR
"""

from __future__ import annotations

import asyncio
import os

from loguru import logger

from analyzer import KotlinReviewAgent, ReviewResult, format_inline_comment
from config import get_settings
from git_client import GitHubClient, MRContext


class MRReviewOrchestrator:
    def __init__(self):
        project_root = os.environ.get("CI_PROJECT_DIR", ".")
        self._agent = KotlinReviewAgent(project_root=project_root)
        self._github = GitHubClient()

    async def handle_mr(self, mr: MRContext) -> None:
        cfg = get_settings()
        logger.info(f"▶ Starting review: PR#{mr.mr_iid} '{mr.title}' ({len(mr.files)} Kotlin file(s))")

        if not mr.files:
            logger.info("No Kotlin files in this PR. Skipping.")
            return

        loop = asyncio.get_event_loop()
        result: ReviewResult = await loop.run_in_executor(
            None, self._agent.review_mr, mr
        )
        logger.info(f"Review complete: {len(result.comments)} comment(s)")

        await self._post_github_comments(mr, result)

        if cfg.post_summary:
            await self._post_summary(mr, result)

        logger.info(f"✅ Review posted for PR#{mr.mr_iid}")

    async def _post_github_comments(self, mr: MRContext, result: ReviewResult) -> None:
        commit_sha = await self._github.get_head_sha(str(mr.project_id), mr.mr_iid)
        file_map = {f.path: f for f in mr.files}

        for comment in result.comments:
            file = file_map.get(comment.file_path)
            if not file:
                logger.warning(f"FileDiff not found for {comment.file_path}, skipping")
                continue

            body = format_inline_comment(comment)
            success = await self._github.post_inline_comment(
                repo=str(mr.project_id),
                pr_number=mr.mr_iid,
                commit_sha=commit_sha,
                file=file,
                requested_line=comment.line,
                body=body,
            )

            if not success:
                # Fallback: post as plain PR comment with file + line in body
                fallback = (
                    f"📌 **Inline comment** (`{comment.file_path}` line {comment.line})\n\n"
                    f"{format_inline_comment(comment)}"
                )
                await self._github.post_mr_comment(str(mr.project_id), mr.mr_iid, fallback)

            await asyncio.sleep(0.3)

    async def _post_summary(self, mr: MRContext, result: ReviewResult) -> None:
        await self._github.post_mr_comment(str(mr.project_id), mr.mr_iid, result.summary)

