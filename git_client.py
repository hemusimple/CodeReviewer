"""
git_client.py
─────────────
GitHub REST API client + diff utilities.

DiffLineIndex  – maps any line number to the nearest valid diff line so
                 inline comments always land on a real changed/context line.
FileDiff       – one changed file with its diff and line index.
MRContext      – all PR info the agent needs.
GitHubClient   – async wrapper around the GitHub REST API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import httpx
from loguru import logger

from config import get_settings


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class DiffHunk:
    old_start: int
    new_start: int
    lines: list[str]


@dataclass
class DiffLineIndex:
    _lines: dict[int, bool] = field(default_factory=dict)  # line → True if "+"

    @classmethod
    def from_diff(cls, diff_text: str) -> "DiffLineIndex":
        obj = cls()
        new_line = 0
        for raw in diff_text.splitlines():
            hunk = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
            if hunk:
                new_line = int(hunk.group(1))
                continue
            if raw.startswith("---") or raw.startswith("+++"):
                continue
            if raw.startswith("+"):
                obj._lines[new_line] = True
                new_line += 1
            elif raw.startswith("-"):
                pass
            else:
                obj._lines[new_line] = False
                new_line += 1
        return obj

    @property
    def valid_lines(self) -> list[int]:
        return sorted(self._lines.keys())

    @property
    def changed_lines(self) -> list[int]:
        return sorted(k for k, added in self._lines.items() if added)

    def snap(self, requested: int) -> int | None:
        if not self._lines:
            return None
        if self._lines.get(requested) is True:
            return requested
        if requested in self._lines:
            return requested
        nearest_changed = (
            min(self.changed_lines, key=lambda x: abs(x - requested))
            if self.changed_lines else None
        )
        nearest_any = min(self.valid_lines, key=lambda x: abs(x - requested))
        if nearest_changed and abs(nearest_changed - requested) <= 5:
            return nearest_changed
        return nearest_any


@dataclass
class FileDiff:
    path: str
    old_path: str
    diff: str
    new_file: bool = False
    deleted_file: bool = False
    renamed_file: bool = False
    hunks: list[DiffHunk] = field(default_factory=list)
    line_index: DiffLineIndex = field(default_factory=DiffLineIndex)

    def __post_init__(self):
        self.hunks = _parse_hunks(self.diff)
        self.line_index = DiffLineIndex.from_diff(self.diff)

    def snap_line(self, requested: int) -> int | None:
        return self.line_index.snap(requested)


@dataclass
class MRContext:
    platform: str           # always "github"
    project_id: str         # "owner/repo"
    mr_iid: int             # PR number
    source_branch: str
    target_branch: str
    title: str
    author: str
    files: list[FileDiff]


# ── Hunk parser ───────────────────────────────────────────────────────────────

def _parse_hunks(diff_text: str) -> list[DiffHunk]:
    hunks: list[DiffHunk] = []
    current: DiffHunk | None = None
    for line in diff_text.splitlines():
        m = re.match(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        if m:
            current = DiffHunk(old_start=int(m.group(1)), new_start=int(m.group(2)), lines=[])
            hunks.append(current)
        elif current is not None:
            current.lines.append(line)
    return hunks


# ── Annotated diff builder ────────────────────────────────────────────────────

def build_annotated_diff(file: FileDiff) -> str:
    """
    Prepend new-file line numbers so the LLM can cite exact lines.

    Example:
        @@ -10,4 +10,6 @@
        10 |   val x = foo()
        11 |+  val y = bar(x)
        12 |+  processResult(y)
        13 |   return x
    """
    result_lines: list[str] = []
    new_line = 0
    for raw in file.diff.splitlines():
        hunk = re.match(r"^(@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@.*)", raw)
        if hunk:
            new_line = int(hunk.group(2))
            result_lines.append(raw)
            continue
        if raw.startswith("---") or raw.startswith("+++"):
            result_lines.append(raw)
            continue
        if raw.startswith("+"):
            result_lines.append(f"{new_line:4d} |+ {raw[1:]}")
            new_line += 1
        elif raw.startswith("-"):
            result_lines.append(f"     |- {raw[1:]}")
        else:
            result_lines.append(f"{new_line:4d} |  {raw[1:] if raw.startswith(' ') else raw}")
            new_line += 1
    return "\n".join(result_lines)


# ── GitHub client ─────────────────────────────────────────────────────────────

class GitHubClient:
    def __init__(self):
        cfg = get_settings()
        self._base = "https://api.github.com"
        self._headers = {
            "Authorization": f"Bearer {cfg.github_token}",
            "Accept": "application/vnd.github.v3+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    async def fetch_mr_context(self, repo: str, pr_number: int) -> MRContext:
        async with httpx.AsyncClient(headers=self._headers, timeout=30) as client:
            pr_resp = await client.get(f"{self._base}/repos/{repo}/pulls/{pr_number}")
            pr_resp.raise_for_status()
            pr = pr_resp.json()

            files_resp = await client.get(
                f"{self._base}/repos/{repo}/pulls/{pr_number}/files",
                params={"per_page": 100},
            )
            files_resp.raise_for_status()
            raw_files: list[dict] = files_resp.json()

        cfg = get_settings()
        files: list[FileDiff] = []
        for f in raw_files[: cfg.max_files_per_mr]:
            ext = "." + f.get("filename", "").rsplit(".", 1)[-1]
            if ext not in cfg.allowed_extensions:
                continue
            files.append(FileDiff(
                path=f.get("filename", ""),
                old_path=f.get("previous_filename", f.get("filename", "")),
                diff=f.get("patch", ""),
                new_file=f.get("status") == "added",
                deleted_file=f.get("status") == "removed",
                renamed_file=f.get("status") == "renamed",
            ))

        return MRContext(
            platform="github",
            project_id=repo,
            mr_iid=pr_number,
            source_branch=pr["head"]["ref"],
            target_branch=pr["base"]["ref"],
            title=pr["title"],
            author=pr["user"]["login"],
            files=files,
        )

    async def post_inline_comment(
        self,
        repo: str,
        pr_number: int,
        commit_sha: str,
        file: FileDiff,
        requested_line: int,
        body: str,
    ) -> bool:
        snapped = file.snap_line(requested_line)
        if snapped is None:
            logger.warning(f"No diff lines in {file.path}")
            return False
        if snapped != requested_line:
            logger.debug(f"Line snapped: {file.path} {requested_line} → {snapped}")

        url = f"{self._base}/repos/{repo}/pulls/{pr_number}/comments"
        payload = {
            "body": body,
            "commit_id": commit_sha,
            "path": file.path,
            "line": snapped,
            "side": "RIGHT",
        }
        async with httpx.AsyncClient(headers=self._headers, timeout=30) as client:
            resp = await client.post(url, json=payload)

        if resp.status_code in (200, 201):
            return True

        logger.warning(
            f"Inline comment rejected [{resp.status_code}] "
            f"{file.path}:{snapped} – {resp.text[:120]}"
        )
        return False

    async def post_mr_comment(self, repo: str, pr_number: int, body: str) -> None:
        url = f"{self._base}/repos/{repo}/issues/{pr_number}/comments"
        async with httpx.AsyncClient(headers=self._headers, timeout=30) as client:
            resp = await client.post(url, json={"body": body})
            resp.raise_for_status()

    async def get_head_sha(self, repo: str, pr_number: int) -> str:
        async with httpx.AsyncClient(headers=self._headers, timeout=30) as client:
            resp = await client.get(f"{self._base}/repos/{repo}/pulls/{pr_number}")
            resp.raise_for_status()
        return resp.json()["head"]["sha"]
