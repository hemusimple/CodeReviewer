"""
validator.py
────────────
Validates LLM-generated review comments before they are posted to GitLab/GitHub.

Five validation checks (in order):

  1. LINE CONTEXT MATCH   – does the comment actually mention something visible
                            on or near that line in the diff?  Catches comments
                            where the LLM picked the wrong line number.

  2. IDENTIFIER PRESENCE  – if the comment names a specific symbol (method,
                            variable, class), does that symbol exist anywhere
                            in the file's diff?  Filters hallucinated names.

  3. SUGGESTED FIX SYNTAX – if the message contains a code snippet (backtick),
                            does it look like valid Kotlin syntax?  Catches
                            nonsense suggestions.

  4. DUPLICATE FILTER     – is this comment saying the same thing as another
                            comment on the same file within 5 lines?

  5. MINIMUM MESSAGE QUALITY – message must be non-empty, > 10 chars, not just
                            a category label echoed back.

Each check returns a ValidationResult with:
  passed  : bool
  reason  : str   (why it failed, logged for debugging)
  fixed   : bool  (True if the validator auto-corrected instead of rejecting)

Usage:
  validator = CommentValidator()
  valid, rejected = validator.validate_all(comments, file)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from loguru import logger

from git_client import FileDiff


# ── Types ─────────────────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    passed: bool
    check: str
    reason: str = ""


@dataclass
class ValidatedComment:
    """A ReviewComment wrapper that carries its validation trace."""
    comment: object          # ReviewComment (avoid circular import)
    results: list[ValidationResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def failure_reason(self) -> str:
        failed = [r for r in self.results if not r.passed]
        return " | ".join(f"{r.check}: {r.reason}" for r in failed)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_line_content(file: FileDiff, line_no: int, context: int = 4) -> str:
    """
    Return the raw diff text for lines surrounding `line_no`.
    Used to check if the comment is actually about something on that line.
    """
    lines: list[str] = []
    current = 0

    for raw in file.diff.splitlines():
        hunk = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
        if hunk:
            current = int(hunk.group(1))
            continue
        if raw.startswith("---") or raw.startswith("+++"):
            continue
        if raw.startswith("+"):
            if abs(current - line_no) <= context:
                lines.append(raw[1:])
            current += 1
        elif raw.startswith("-"):
            pass
        else:
            if abs(current - line_no) <= context:
                lines.append(raw[1:] if raw.startswith(" ") else raw)
            current += 1

    return "\n".join(lines)


def _extract_backtick_symbols(text: str) -> list[str]:
    """Pull out all `symbol` references from a comment message."""
    return re.findall(r"`([^`]+)`", text)


def _identifiers_in_diff(file: FileDiff) -> set[str]:
    """
    Build a set of all word-like tokens that appear in added lines of the diff.
    Used to verify the LLM is referencing real symbols.
    """
    tokens: set[str] = set()
    for line in file.diff.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            words = re.findall(r"\b[a-zA-Z_]\w+\b", line[1:])
            tokens.update(words)
    return tokens


_KOTLIN_SNIPPET_PATTERNS = [
    # common Kotlin constructs that suggest a valid snippet
    r"\?\.",           # safe call
    r"?:",             # elvis
    r"\.let\s*\{",
    r"\.run\s*\{",
    r"\.apply\s*\{",
    r"\.also\s*\{",
    r"val\s+\w+",
    r"var\s+\w+",
    r"fun\s+\w+",
    r"if\s*\(",
    r"when\s*[({]",
    r"return\b",
    r"::\w+",          # function reference
    r"\?\s*return",    # null guard
]

_OBVIOUSLY_BROKEN = [
    r"^\s*\.\s*$",         # just a dot
    r"^\s*[{}]\s*$",       # lone brace
    r"[^\x00-\x7F]{3,}",  # 3+ non-ASCII in a row (garbled output)
    r"\.\.\.\s*\.\.\.",    # multiple ellipsis = truncated nonsense
]


def _snippet_looks_valid(snippet: str) -> bool:
    """
    Heuristic check: does a backtick snippet look like real Kotlin?
    We don't run a full compiler — just flag obvious garbage.
    """
    # Very short tokens (single words, numbers) are always fine
    if len(snippet) < 20:
        return True

    # Check for obviously broken patterns
    for pat in _OBVIOUSLY_BROKEN:
        if re.search(pat, snippet):
            return False

    # Longer snippets should match at least one Kotlin construct
    for pat in _KOTLIN_SNIPPET_PATTERNS:
        if re.search(pat, snippet):
            return True

    # If it's long but matches nothing Kotlin-like, be suspicious
    return len(snippet) < 40  # short enough to give benefit of the doubt


# ── Individual checks ─────────────────────────────────────────────────────────

def _check_line_context(comment, file: FileDiff) -> ValidationResult:
    """
    Check 1: Does the comment reference something that actually appears
    near the target line in the diff?

    We extract all backtick symbols from the message and check if at least
    one of them (or a close word match) appears in the surrounding diff lines.
    If the comment has no backtick symbols we give it a pass — it may be a
    general structural comment (e.g. "missing unit test for this function").
    """
    symbols = _extract_backtick_symbols(comment.message)
    if not symbols:
        # No specific symbol cited → can't disprove context, pass
        return ValidationResult(passed=True, check="line_context",
                                reason="no symbols to verify")

    context_text = _get_line_content(file, comment.line, context=6)
    context_lower = context_text.lower()

    for sym in symbols:
        # Strip Kotlin punctuation for a loose match
        clean = re.sub(r"[(){}?\[\]:!]", "", sym).strip().lower()
        if clean and clean in context_lower:
            return ValidationResult(passed=True, check="line_context")

    # None of the symbols appear near the line — likely wrong line
    return ValidationResult(
        passed=False,
        check="line_context",
        reason=f"symbols {symbols} not found near line {comment.line} "
               f"(context: {context_text[:80]!r})",
    )


def _check_identifier_presence(comment, file: FileDiff) -> ValidationResult:
    """
    Check 2: If the comment names a specific identifier (method/var/class),
    does that identifier exist ANYWHERE in the diff?
    Catches pure hallucinations like commenting on a method that wasn't changed.
    """
    symbols = _extract_backtick_symbols(comment.message)
    if not symbols:
        return ValidationResult(passed=True, check="identifier_presence",
                                reason="no symbols to verify")

    diff_ids = _identifiers_in_diff(file)

    # At least ONE symbol must exist in the diff (others may be suggestions)
    for sym in symbols:
        clean = re.sub(r"[(){}?\[\]:!.]", "", sym).strip()
        # Allow partial match — e.g. `fetchUser()` matches `fetchUser`
        if any(clean in token or token in clean for token in diff_ids if len(token) > 2):
            return ValidationResult(passed=True, check="identifier_presence")

    # All symbols are absent from the diff — suspicious
    # But for unit_test and integration_test categories, absence is expected
    # (the test doesn't exist yet — that's the point)
    if comment.category in ("unit_test", "integration_test"):
        return ValidationResult(passed=True, check="identifier_presence",
                                reason="test category — absence is expected")

    return ValidationResult(
        passed=False,
        check="identifier_presence",
        reason=f"none of {symbols} found in diff identifiers",
    )


def _check_fix_syntax(comment) -> ValidationResult:
    """
    Check 3: If the message suggests a code fix (has a backtick snippet > 10 chars),
    does the snippet look like valid Kotlin?
    """
    snippets = [s for s in _extract_backtick_symbols(comment.message) if len(s) > 10]
    if not snippets:
        return ValidationResult(passed=True, check="fix_syntax",
                                reason="no long snippets to validate")

    for snippet in snippets:
        if not _snippet_looks_valid(snippet):
            return ValidationResult(
                passed=False,
                check="fix_syntax",
                reason=f"snippet looks invalid: {snippet!r}",
            )

    return ValidationResult(passed=True, check="fix_syntax")


def _check_duplicate(comment, seen: list) -> ValidationResult:
    """
    Check 4: Is this comment essentially a duplicate of one we already accepted?
    Duplicate = same file, within 5 lines, same category.
    """
    for other in seen:
        if (
            other.file_path == comment.file_path
            and other.category == comment.category
            and abs(other.line - comment.line) <= 5
        ):
            return ValidationResult(
                passed=False,
                check="duplicate",
                reason=f"duplicate of comment at line {other.line} "
                       f"(category={comment.category})",
            )
    return ValidationResult(passed=True, check="duplicate")


def _check_message_quality(comment) -> ValidationResult:
    """
    Check 5: Is the message non-trivial?
    Rejects empty messages, single-word messages, and messages that are just
    the category label echoed back.
    """
    msg = comment.message.strip()

    if len(msg) < 10:
        return ValidationResult(passed=False, check="message_quality",
                                reason=f"message too short: {msg!r}")

    # Reject if message is just the category name
    junk_patterns = [
        r"^kotlin\s*standard\s*$",
        r"^simplification\s*$",
        r"^naming\s*$",
        r"^general\s*$",
        r"^null\s*$",
        r"^todo\s*$",
    ]
    for pat in junk_patterns:
        if re.match(pat, msg.lower()):
            return ValidationResult(passed=False, check="message_quality",
                                    reason=f"message is just a label: {msg!r}")

    return ValidationResult(passed=True, check="message_quality")


# ── Public validator ──────────────────────────────────────────────────────────

class CommentValidator:
    """
    Run all validation checks on a list of ReviewComments for one file.
    Returns (valid_comments, rejected_comments).
    """

    def validate_all(
        self, comments: list, file: FileDiff
    ) -> tuple[list, list]:
        valid: list = []
        rejected: list = []

        for comment in comments:
            vc = ValidatedComment(comment=comment)

            vc.results.append(_check_message_quality(comment))
            vc.results.append(_check_line_context(comment, file))
            vc.results.append(_check_identifier_presence(comment, file))
            vc.results.append(_check_fix_syntax(comment))
            vc.results.append(_check_duplicate(comment, valid))

            if vc.passed:
                valid.append(comment)
                logger.debug(f"✓ {comment.file_path}:{comment.line} [{comment.category}]")
            else:
                rejected.append(comment)
                logger.info(
                    f"✗ Rejected {comment.file_path}:{comment.line} "
                    f"[{comment.category}] — {vc.failure_reason}"
                )

        acceptance_rate = len(valid) / len(comments) * 100 if comments else 100
        logger.info(
            f"Validation: {len(valid)}/{len(comments)} passed "
            f"({acceptance_rate:.0f}%) for {file.path}"
        )

        return valid, rejected
