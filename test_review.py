"""
test_review.py
──────────────
Quick local test – simulates what happens when a webhook fires.

Usage:
  # GitLab
  python test_review.py --platform gitlab --project-id 123 --mr-iid 7

  # GitHub
  python test_review.py --platform github --repo owner/repo --pr 42

  # Dry-run with a local .kt file (no git platform needed)
  python test_review.py --local app/src/main/java/Foo.kt
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from loguru import logger


async def review_gitlab(project_id: int, mr_iid: int):
    from git_client import GitLabClient
    from agent import MRReviewOrchestrator
    client = GitLabClient()
    ctx = await client.fetch_mr_context(project_id, mr_iid)
    orch = MRReviewOrchestrator()
    await orch.handle_mr(ctx)


async def review_github(repo: str, pr_number: int):
    from git_client import GitHubClient
    from agent import MRReviewOrchestrator
    client = GitHubClient()
    ctx = await client.fetch_mr_context(repo, pr_number)
    orch = MRReviewOrchestrator()
    await orch.handle_mr(ctx)


async def review_local(kt_file: str):
    """
    Dry-run: reads a local .kt file, pretends it's a new file in an MR,
    prints the review comments to stdout without posting anywhere.
    """
    from git_client import FileDiff, MRContext
    from analyzer import KotlinReviewAgent, format_inline_comment

    path = Path(kt_file)
    if not path.exists():
        logger.error(f"File not found: {kt_file}")
        sys.exit(1)

    source = path.read_text(encoding="utf-8")
    # Turn file content into a fake "all added" diff
    diff_lines = [f"+{line}" for line in source.splitlines()]
    fake_diff = f"@@ -0,0 +1,{len(diff_lines)} @@\n" + "\n".join(diff_lines)

    file_diff = FileDiff(
        path=str(path),
        old_path=str(path),
        diff=fake_diff,
        new_file=True,
    )

    mr_ctx = MRContext(
        platform="local",
        project_id="local",
        mr_iid=0,
        source_branch="feature/test",
        target_branch="main",
        title="Local dry-run review",
        author="local-user",
        files=[file_diff],
    )

    loop = asyncio.get_event_loop()
    agent = KotlinReviewAgent()
    result = await loop.run_in_executor(None, agent.review_mr, mr_ctx)

    print("\n" + "═" * 60)
    print(f"  Kotlin Review – {path.name}")
    print("═" * 60)

    if not result.comments:
        print("✅  No issues found!")
    else:
        for c in result.comments:
            print(f"\n{'─'*60}")
            print(f"  Line {c.line} | {c.severity.upper()} | {c.category}")
            print(f"{'─'*60}")
            print(c.message)

    print("\n" + "═" * 60)
    print("SUMMARY")
    print("═" * 60)
    print(result.summary)


def main():
    parser = argparse.ArgumentParser(description="Kotlin MR Review Agent – local runner")
    subp = parser.add_subparsers(dest="cmd")

    gl = subp.add_parser("gitlab")
    gl.add_argument("--project-id", type=int, required=True)
    gl.add_argument("--mr-iid", type=int, required=True)

    gh = subp.add_parser("github")
    gh.add_argument("--repo", required=True, help="owner/repo")
    gh.add_argument("--pr", type=int, required=True)

    loc = subp.add_parser("local")
    loc.add_argument("file", help="path to .kt file")

    args = parser.parse_args()

    if args.cmd == "gitlab":
        asyncio.run(review_gitlab(args.project_id, args.mr_iid))
    elif args.cmd == "github":
        asyncio.run(review_github(args.repo, args.pr))
    elif args.cmd == "local":
        asyncio.run(review_local(args.file))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
