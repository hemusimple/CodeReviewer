"""
review_ci.py
────────────
CI-mode entry point for the Kotlin Review Agent.
Works with both GitHub Actions and GitLab CI.

GitHub Actions env vars (set in workflow yaml):
  CI_MERGE_REQUEST_IID          – PR number
  CI_PROJECT_ID                 – owner/repo  e.g. hemusimple/AndroidVideoMotion
  CI_MERGE_REQUEST_SOURCE_BRANCH_NAME
  CI_MERGE_REQUEST_TARGET_BRANCH_NAME
  CI_MERGE_REQUEST_TITLE
  CI_COMMIT_AUTHOR
  CI_PROJECT_DIR                – github.workspace (checkout root)
  REVIEWER_TOKEN                – GitHub personal access token
  OLLAMA_HOST
  OLLAMA_MODEL

Usage:
  python review_ci.py            # reads everything from env
  python review_ci.py --dry-run  # prints comments, does NOT post to GitHub
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))

from analyzer import KotlinReviewAgent, format_inline_comment
from agent import MRReviewOrchestrator
from git_client import FileDiff, MRContext
from config import get_settings


# ── Diff reader ───────────────────────────────────────────────────────────────

def _git_diff_files(target_branch: str, project_dir: str) -> list[FileDiff]:
    cfg = get_settings()

    _run(["git", "fetch", "origin", target_branch], cwd=project_dir)

    result = subprocess.run(
        ["git", "diff", f"origin/{target_branch}...HEAD", "--name-only"],
        cwd=project_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    changed_paths = [p.strip() for p in result.stdout.splitlines() if p.strip()]

    files: list[FileDiff] = []
    for path in changed_paths[: cfg.max_files_per_mr]:
        ext = "." + path.rsplit(".", 1)[-1] if "." in path else ""
        if ext not in cfg.allowed_extensions:
            continue

        diff_result = subprocess.run(
            ["git", "diff", f"origin/{target_branch}...HEAD", "--", path],
            cwd=project_dir,
            capture_output=True,
            text=True,
        )
        diff_text = diff_result.stdout

        status_result = subprocess.run(
            ["git", "diff", f"origin/{target_branch}...HEAD", "--name-status", "--", path],
            cwd=project_dir,
            capture_output=True,
            text=True,
        )
        status_line = status_result.stdout.strip()

        files.append(FileDiff(
            path=path,
            old_path=path,
            diff=diff_text,
            new_file=status_line.startswith("A"),
            deleted_file=status_line.startswith("D"),
            renamed_file=status_line.startswith("R"),
        ))
        logger.debug(f"Collected diff for {path} ({len(diff_text.splitlines())} lines)")

    return files


def _run(cmd: list[str], cwd: str) -> None:
    subprocess.run(cmd, cwd=cwd, capture_output=True)


# ── MRContext from CI env ─────────────────────────────────────────────────────

def _build_mr_context_from_env() -> MRContext:
    env = os.environ
    cfg = get_settings()

    mr_iid_str = env.get("CI_MERGE_REQUEST_IID", "")
    if not mr_iid_str:
        logger.error(
            "CI_MERGE_REQUEST_IID is not set. "
            "Make sure the workflow triggers on pull_request events."
        )
        sys.exit(1)

    project_dir = env.get("CI_PROJECT_DIR", ".")
    target_branch = env.get(
        "CI_MERGE_REQUEST_TARGET_BRANCH_NAME",
        env.get("CI_DEFAULT_BRANCH", "main"),
    )

    # GitHub: project_id is "owner/repo" string
    # GitLab: project_id is a numeric id
    if cfg.platform == "github":
        project_id = env.get("CI_PROJECT_ID", "")   # set to github.repository in workflow
        if not project_id:
            logger.error("CI_PROJECT_ID not set — set it to github.repository in workflow")
            sys.exit(1)
    else:
        project_id_str = env.get("CI_PROJECT_ID", "0")
        project_id = int(project_id_str)

    logger.info(f"Platform: {cfg.platform} | Repo: {project_id} | PR: {mr_iid_str}")
    logger.info(f"Collecting diff: HEAD vs origin/{target_branch}")

    files = _git_diff_files(target_branch, project_dir)
    logger.info(f"Found {len(files)} Kotlin file(s) to review")

    return MRContext(
        platform=cfg.platform,
        project_id=project_id,
        mr_iid=int(mr_iid_str),
        source_branch=env.get("CI_MERGE_REQUEST_SOURCE_BRANCH_NAME", ""),
        target_branch=target_branch,
        title=env.get("CI_MERGE_REQUEST_TITLE", "PR Review"),
        author=env.get("CI_COMMIT_AUTHOR", "unknown"),
        files=files,
    )


# ── Main ──────────────────────────────────────────────────────────────────────

async def main(dry_run: bool) -> None:
    mr = _build_mr_context_from_env()

    if not mr.files:
        logger.info("No Kotlin files changed. Nothing to review.")
        sys.exit(0)

    if dry_run:
        project_dir = os.environ.get("CI_PROJECT_DIR", ".")
        agent = KotlinReviewAgent(project_root=project_dir)
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, agent.review_mr, mr)
        print("\n" + "═" * 70)
        print(f"  DRY RUN — {mr.title}")
        print("═" * 70)
        for c in result.comments:
            print(f"\n  {c.file_path}:{c.line}  [{c.severity.upper()}]  {c.category}")
            print(f"  {c.message[:200]}")
        print("\n" + "SUMMARY ".ljust(70, "═"))
        print(result.summary)
        return

    orch = MRReviewOrchestrator()
    await orch.handle_mr(mr)
    logger.info("✅ Review complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kotlin CI Review Agent")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print review comments to stdout without posting",
    )
    args = parser.parse_args()
    asyncio.run(main(dry_run=args.dry_run))

