"""
analyzer.py
───────────
Sends Kotlin diffs to Ollama/Mistral and parses structured review comments.

Two-pass analysis per file:
  Pass 1 – General review  (kotlin standards, simplification, tests)
  Pass 2 – Naming analysis (method/class/variable names vs usecase flow)

Pass 2 runs separately because naming requires the LLM to reason about the
WHOLE file's architecture context (layer, class name, what the method does)
rather than just the changed lines.
"""

from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass

import ollama
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config import get_settings
from git_client import FileDiff, MRContext, build_annotated_diff
from validator import CommentValidator
from project_context import ProjectContextBuilder, ProjectContext


# ── Output types ──────────────────────────────────────────────────────────────

@dataclass
class ReviewComment:
    file_path: str
    line: int
    severity: str   # "error" | "warning" | "suggestion" | "nitpick"
    category: str   # see CATEGORY_LABEL below
    message: str


@dataclass
class ReviewResult:
    mr_title: str
    comments: list[ReviewComment]
    summary: str


# ── Layer detector ────────────────────────────────────────────────────────────
# Infer which Clean Architecture layer a file belongs to from its path/name.
# This context is injected into the naming prompt so the LLM knows what
# naming conventions to apply per layer.

def _detect_layer(path: str) -> str:
    p = path.lower()
    if any(x in p for x in ("viewmodel", "viewstate", "uistate", "uievent")):
        return "ViewModel (Presentation layer)"
    if any(x in p for x in ("usecase", "interactor", "use_case")):
        return "UseCase (Domain layer)"
    if any(x in p for x in ("repository", "repo", "datasource", "data_source")):
        return "Repository / DataSource (Data layer)"
    if any(x in p for x in ("dao", "database", "db", "room")):
        return "Room DAO (Data layer – persistence)"
    if any(x in p for x in ("api", "service", "retrofit", "remote")):
        return "Remote API Service (Data layer – network)"
    if any(x in p for x in ("mapper", "converter", "transform")):
        return "Mapper (Data layer)"
    if any(x in p for x in ("model", "entity", "dto", "response", "request")):
        return "Model / Entity (Domain or Data layer)"
    if any(x in p for x in ("fragment", "activity", "screen", "composable", "ui")):
        return "UI / View (Presentation layer)"
    if any(x in p for x in ("worker", "workmanager")):
        return "WorkManager Worker (Background layer)"
    return "Unknown layer"


# ── Prompt: Pass 1 – General review ──────────────────────────────────────────

# ── Prompt: Pass 1 – General review ──────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
You are a senior Kotlin engineer doing a code review.

═══ DIFF FORMAT ════════════════════════════════════════════════════════════
  LINE |+  added      LINE |   context      |-  removed (no line number)
Use ONLY line numbers visible on the left. Never invent one.
════════════════════════════════════════════════════════════════════════════

Review for:
1. UNRESOLVED REFERENCES – method/variable calls that don't match any defined
   name (wrong case, typo, missing definition). This is highest priority.
   e.g. calling `getdata()` when the method is defined as `getData()` is an
   error — Kotlin is case-sensitive, this will NOT compile.
2. KOTLIN STANDARDS  – !! force-unwrap, null safety, scope functions, val>var, smart casts
3. SIMPLIFICATION    – fewer lines, same intent
4. UNIT TESTS        – missing test for new public logic
5. INTEGRATION TESTS – missing instrumented test for DAO/API/Worker

═══ MESSAGE RULES (STRICT) ═════════════════════════════════════════════════
• Max 2 sentences per message. No paragraphs.
• Line 1: what is wrong, in plain words.
• Line 2: the fix — show code snippet inline e.g.  Use: `val x = y ?: return`
• No "you should", "consider", "it is recommended". Be direct.
• Bad:  "This could potentially cause a NullPointerException in some cases..."
• Good: "!! crashes on null. Use: `repo.get(id) ?: return`"
• For unresolved reference: "`getdata()` does not exist. Use: `getData()`"
════════════════════════════════════════════════════════════════════════════

Output: ONLY valid JSON array, no fences, no prose.
[{"file":"path/File.kt","line":11,"severity":"error","category":"kotlin_standard","message":"..."}]
Severity: "error"|"warning"|"suggestion"|"nitpick"
Category: "unresolved_reference"|"kotlin_standard"|"simplification"|"unit_test"|"integration_test"|"general"
If nothing to flag: []
""").strip()


# ── Prompt: Pass 2 – Naming analysis ─────────────────────────────────────────

NAMING_SYSTEM_PROMPT = textwrap.dedent("""
You are a senior Kotlin engineer reviewing naming only.
Check method, class, variable, and parameter names against Clean Architecture conventions.

RULES BY LAYER:
  ViewModel   → onXxx() for events, loadXxx() for data, submitXxx() for forms
  UseCase     → VerbNounUseCase class, operator fun invoke() or execute()
  Repository  → getXxx/fetchXxx/saveXxx/deleteXxx — no business logic names
  DAO         → insertXxx/updateXxx/deleteXxx/getXxx
  All         → booleans: isXxx/hasXxx/canXxx | no vague names: data/info/result/mgr/helper

═══ MESSAGE RULES (STRICT) ═════════════════════════════════════════════════
• 1 sentence max per message.
• State: current name → suggested name + 1-word reason.
• Bad:  "`doStuff` is not a good name because it doesn't describe what it does..."
• Good: "`doStuff` → `processPayment` (describes the business action)"
════════════════════════════════════════════════════════════════════════════

Output: ONLY valid JSON array, no fences, no prose.
[{"file":"path/File.kt","line":15,"severity":"warning","category":"naming","current_name":"doStuff","suggested_names":["processPayment","executeCheckout"],"message":"..."}]
If no naming issues: []
""").strip()


SUMMARY_SYSTEM_PROMPT = textwrap.dedent("""
You are a senior Kotlin engineer. Write a short MR review summary.

FORMAT (strict):
  ⭐ X/5
  Issues: N total (breakdown by category on one line)
  Top issues: max 3 bullet points, one line each
  ✅ One positive note, one line.

Max 10 lines total. No paragraphs. Return only Markdown, no JSON.
""").strip()


# ── Prompt builders ───────────────────────────────────────────────────────────

def _build_review_prompt(file: FileDiff, mr: MRContext, ctx: ProjectContext) -> str:
    cfg = get_settings()
    annotated = build_annotated_diff(file)
    diff_lines = annotated.splitlines()
    if len(diff_lines) > cfg.max_diff_lines:
        diff_lines = diff_lines[: cfg.max_diff_lines] + [
            f"... diff truncated at {cfg.max_diff_lines} lines ..."
        ]
    diff_text = "\n".join(diff_lines)
    changed_hint = ", ".join(
        str(n) for n in file.line_index.changed_lines[:30]
    ) or "none"

    return textwrap.dedent(f"""
MR Title       : {mr.title}
Author         : {mr.author}
Branch         : {mr.source_branch}  →  {mr.target_branch}
File           : {file.path}
Layer          : {_detect_layer(file.path)}
Status         : {"NEW FILE" if file.new_file else "MODIFIED"}
Changed lines  : {changed_hint}{"..." if len(file.line_index.changed_lines) > 30 else ""}

{ctx.to_prompt_section()}

--- ANNOTATED DIFF (line numbers on left) ---
{diff_text}
--- END DIFF ---

Review the diff. Use ONLY line numbers visible on the left.
Use the PROJECT CONTEXT above to avoid false positives:
  - Do NOT flag missing tests if test coverage is already shown above.
  - Do NOT suggest renaming if the name is required by an interface above.
  - Do NOT flag a pattern as wrong if similar files use the same pattern.
Output ONLY the JSON array.
""").strip()


def _build_naming_prompt(file: FileDiff, mr: MRContext, ctx: ProjectContext) -> str:
    cfg = get_settings()
    annotated = build_annotated_diff(file)
    diff_lines = annotated.splitlines()
    budget = min(len(diff_lines), cfg.max_diff_lines + 200)
    diff_text = "\n".join(diff_lines[:budget])

    layer = _detect_layer(file.path)
    names_in_diff = _extract_names_from_diff(file.diff)
    names_hint = ", ".join(f"`{n}`" for n in names_in_diff) if names_in_diff else "none"

    return textwrap.dedent(f"""
MR Title        : {mr.title}
File            : {file.path}
Detected layer  : {layer}
Names in diff   : {names_hint}

{ctx.to_prompt_section()}

--- ANNOTATED DIFF ---
{diff_text}
--- END DIFF ---

Review ONLY naming. Apply the naming rules for the "{layer}" layer.
IMPORTANT — use the PROJECT CONTEXT above:
  - If a name is required by an interface (shown in Inherits), do NOT flag it.
  - Use "Layer naming sample" to ground suggestions in actual project style.
  - If the same name pattern is used across similar files, accept it.
Use ONLY line numbers visible on the left of the diff.
Output ONLY the JSON array.
""").strip()


def _extract_names_from_diff(diff_text: str) -> list[str]:
    """
    Quick regex scan of added lines to collect identifiers that look like
    method/class/property declarations.  Gives the LLM a focused list.
    """
    names: list[str] = []
    patterns = [
        r"^\+\s*(?:suspend\s+)?fun\s+(\w+)",          # fun name
        r"^\+\s*(?:abstract\s+)?(?:override\s+)?fun\s+(\w+)",
        r"^\+\s*(?:data\s+)?(?:sealed\s+)?class\s+(\w+)",  # class Name
        r"^\+\s*(?:val|var)\s+(\w+)\s*[=:]",           # val/var name
        r"^\+\s*(?:private|internal|protected)?\s*(?:suspend\s+)?fun\s+(\w+)",
    ]
    for line in diff_text.splitlines():
        for pat in patterns:
            m = re.search(pat, line)
            if m:
                name = m.group(1)
                if name not in names and not name[0].isupper():  # skip class-level caps
                    names.append(name)
                elif name not in names and name[0].isupper():
                    names.append(name)
    return list(dict.fromkeys(names))  # deduplicate preserving order


# ── LLM call ──────────────────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
def _call_ollama(system: str, user: str) -> str:
    cfg = get_settings()
    client = ollama.Client(host=cfg.ollama_host)
    response = client.chat(
        model=cfg.ollama_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        options={"temperature": 0.2, "num_predict": 2048},
    )
    return response["message"]["content"]


# ── JSON parser ───────────────────────────────────────────────────────────────

def _parse_json_comments(raw: str, file: FileDiff) -> list[ReviewComment]:
    """
    Parse LLM JSON → ReviewComment list.
    Lines are snapped to nearest valid diff line.
    Handles both general review shape and naming shape (current_name / suggested_names).
    """
    file_path = file.path
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        logger.warning(f"No JSON array in LLM response for {file_path}")
        return []

    try:
        items: list[dict] = json.loads(match.group())
    except json.JSONDecodeError as e:
        logger.warning(f"JSON parse error for {file_path}: {e}")
        return []

    comments: list[ReviewComment] = []
    for item in items:
        if not isinstance(item, dict):
            continue

        raw_line = int(item.get("line", 1))
        snapped = file.snap_line(raw_line)
        if snapped is None:
            continue
        if snapped != raw_line:
            logger.debug(f"Line snapped {raw_line}→{snapped} in {file_path}")

        message = item.get("message", "")

        # Enrich naming comments with the suggestion list
        if item.get("category") == "naming":
            current  = item.get("current_name", "")
            suggests = item.get("suggested_names", [])
            if current or suggests:
                suggestion_md = (
                    "\n\n**Suggested alternatives:** "
                    + ", ".join(f"`{s}`" for s in suggests)
                    if suggests else ""
                )
                current_md = f"\n\n**Current name:** `{current}`" if current else ""
                message = message + current_md + suggestion_md

        comments.append(ReviewComment(
            file_path=item.get("file", file_path),
            line=snapped,
            severity=item.get("severity", "suggestion"),
            category=item.get("category", "general"),
            message=message,
        ))

    return comments


# ── Static analyser ──────────────────────────────────────────────────────────

def _static_analysis(file: FileDiff, project_index: dict[str, str]) -> list[ReviewComment]:
    """
    Pass 0 — Pure regex-based static checks that don't need the LLM.
    Catches bugs the LLM often misses or mislabels:

      1. Wrong-case method calls  — getdata() when getData() is defined
      2. Unresolved references    — calling a method not defined anywhere
      3. !! force-unwrap on added lines
      4. Direct Thread.sleep()    — should use delay() in coroutines
    """
    comments: list[ReviewComment] = []

    # Collect ALL method names defined in the full file (from project index)
    full_source = project_index.get(file.path, "")
    defined_methods: set[str] = set(re.findall(r"\bfun\s+(\w+)\s*\(", full_source))

    # Also collect from the diff itself
    for line in file.diff.splitlines():
        m = re.search(r"\bfun\s+(\w+)\s*\(", line)
        if m:
            defined_methods.add(m.group(1))

    # Build annotated line map: line_no → content for added lines only
    added_lines: dict[int, str] = {}
    new_line = 0
    for raw in file.diff.splitlines():
        hunk = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
        if hunk:
            new_line = int(hunk.group(1))
            continue
        if raw.startswith("+++") or raw.startswith("---"):
            continue
        if raw.startswith("+"):
            added_lines[new_line] = raw[1:]
            new_line += 1
        elif not raw.startswith("-"):
            new_line += 1

    for line_no, content in added_lines.items():
        snapped = file.snap_line(line_no)
        if snapped is None:
            continue

        # ── Check 1: wrong-case method call ───────────────────────────────
        # Only check simple unqualified calls e.g. getdata()
        # Skip qualified calls like Log.d(), binding.root, obj.method() etc.
        calls = re.findall(r"(?<![.\w])([a-z]\w+)\s*\(", content)
        for call in calls:
            # Skip known Kotlin/Android built-ins and keywords
            if call in {
                "if", "for", "while", "when", "fun", "val", "var",
                "return", "throw", "catch", "super", "this",
                "println", "print", "require", "check", "error",
                "listOf", "mapOf", "setOf", "arrayOf", "mutableListOf",
                "mutableMapOf", "runBlocking", "launch", "async",
                "withContext", "apply", "let", "run", "also", "with",
            }:
                continue
            if call in defined_methods:
                continue  # exact match — fine
            # Check if a case-insensitive match exists
            lower_call = call.lower()
            matches = [m for m in defined_methods if m.lower() == lower_call and m != call]
            if matches:
                correct = matches[0]
                comments.append(ReviewComment(
                    file_path=file.path,
                    line=snapped,
                    severity="error",
                    category="unresolved_reference",
                    message=(
                        f"`{call}()` doesn't exist — Kotlin is case-sensitive. "
                        f"Use: `{correct}()`"
                    ),
                ))

        # ── Check 2: !! force-unwrap ───────────────────────────────────────
        if "!!" in content and not content.strip().startswith("//"):
            comments.append(ReviewComment(
                file_path=file.path,
                line=snapped,
                severity="error",
                category="kotlin_standard",
                message=(
                    "`!!` will crash on null. "
                    "Use: `?: return`, `?: throw`, or `?.let { }`"
                ),
            ))

        # ── Check 3: Thread.sleep ──────────────────────────────────────────
        if "Thread.sleep" in content:
            comments.append(ReviewComment(
                file_path=file.path,
                line=snapped,
                severity="warning",
                category="kotlin_standard",
                message=(
                    "`Thread.sleep()` blocks the thread. "
                    "Use `delay()` inside a coroutine instead."
                ),
            ))

    return comments


# ── Public agent ──────────────────────────────────────────────────────────────

class KotlinReviewAgent:
    """
    Three-pass review per file with full project context:
      Pass 0 – Static analysis (regex, no LLM — catches unresolved refs, !!, etc.)
      Pass 1 – LLM General review (kotlin standards, simplification, tests)
      Pass 2 – LLM Naming review (method/class/variable names vs usecase flow)
    Each pass runs through CommentValidator before comments are accepted.
    """

    def __init__(self, project_root: str = "."):
        self._validator = CommentValidator()
        self._ctx_builder = ProjectContextBuilder(project_root)

    def review_mr(self, mr: MRContext) -> ReviewResult:
        all_comments: list[ReviewComment] = []
        all_rejected: list[ReviewComment] = []

        for file in mr.files:
            if file.deleted_file:
                logger.info(f"Skipping deleted: {file.path}")
                continue

            # ── Pass 0a: build project context ────────────────────────────
            layer = _detect_layer(file.path)
            ctx = self._ctx_builder.build(
                file_path=file.path,
                layer=layer,
                diff_text=file.diff,
            )
            logger.info(
                f"Context: {ctx.changed_class} | "
                f"implements={ctx.implements} | "
                f"call_sites={len(ctx.call_sites)} | "
                f"tests={'yes' if ctx.test_coverage.test_files else 'none'}"
            )

            # ── Pass 0b: static analysis (no LLM) ─────────────────────────
            logger.info(f"Pass 0 – Static analysis: {file.path}")
            static_comments = _static_analysis(file, self._ctx_builder._index)
            if static_comments:
                logger.info(f"  → {len(static_comments)} static issue(s) found")
                all_comments.extend(static_comments)
            else:
                logger.info(f"  → no static issues found")

            # ── Pass 1: general review ─────────────────────────────────────
            logger.info(f"Pass 1 – General review: {file.path}")
            try:
                raw = _call_ollama(SYSTEM_PROMPT, _build_review_prompt(file, mr, ctx))
                comments = _parse_json_comments(raw, file)
                valid, rejected = self._validator.validate_all(comments, file)
                logger.info(f"  → {len(valid)} valid, {len(rejected)} rejected")
                all_comments.extend(valid)
                all_rejected.extend(rejected)
            except Exception as e:
                logger.error(f"Pass 1 failed for {file.path}: {e}")

            # ── Pass 2: naming review ──────────────────────────────────────
            logger.info(f"Pass 2 – Naming review: {file.path}")
            try:
                raw = _call_ollama(NAMING_SYSTEM_PROMPT, _build_naming_prompt(file, mr, ctx))
                naming_comments = _parse_json_comments(raw, file)
                valid, rejected = self._validator.validate_all(naming_comments, file)
                logger.info(f"  → {len(valid)} valid, {len(rejected)} rejected")
                all_comments.extend(valid)
                all_rejected.extend(rejected)
            except Exception as e:
                logger.error(f"Pass 2 failed for {file.path}: {e}")

        if all_rejected:
            logger.info(
                f"Total rejected: {len(all_rejected)} / "
                f"{len(all_comments) + len(all_rejected)}"
            )

        summary = self._generate_summary(mr, all_comments)
        return ReviewResult(mr_title=mr.title, comments=all_comments, summary=summary)

    def _generate_summary(self, mr: MRContext, comments: list[ReviewComment]) -> str:
        if not comments:
            return (
                "## 🤖 Automated Kotlin Review\n\n"
                "✅ No issues found. The code looks clean and idiomatic!\n"
            )

        digest = "\n".join(
            f"- [{c.severity.upper()}] {c.category} @ {c.file_path}:{c.line} → {c.message[:120]}"
            for c in comments[:40]
        )
        user_msg = f"MR: \"{mr.title}\" by {mr.author}\n\nReview comments:\n{digest}"

        try:
            return _call_ollama(SUMMARY_SYSTEM_PROMPT, user_msg)
        except Exception as e:
            logger.error(f"Summary failed: {e}")
            return f"## 🤖 Automated Kotlin Review\n\n{len(comments)} issue(s) found."


# ── Comment formatting ────────────────────────────────────────────────────────

SEVERITY_EMOJI = {
    "error":      "🔴",
    "warning":    "🟡",
    "suggestion": "🔵",
    "nitpick":    "⚪",
}

CATEGORY_LABEL = {
    "unresolved_reference": "Unresolved Reference",
    "kotlin_standard":  "Kotlin Standard",
    "simplification":   "Simplification",
    "naming":           "Naming",
    "unit_test":        "Unit Test Missing",
    "integration_test": "Integration Test Missing",
    "general":          "General",
}


def format_inline_comment(comment: ReviewComment) -> str:
    emoji = SEVERITY_EMOJI.get(comment.severity, "🔵")
    label = CATEGORY_LABEL.get(comment.category, comment.category.title())
    # Naming comments: append suggestions on same line for compactness
    message = comment.message.strip()
    return f"{emoji} **{label}:** {message}\n\n_— 🤖 Kotlin Review Agent_"
