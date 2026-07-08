"""
project_context.py
──────────────────
Scans the full project checkout to build context that the diff alone cannot
provide.  This context is injected into every LLM review prompt so the model
understands the surrounding codebase, not just the changed lines.

What it collects (all done with regex — no compiler needed):

  1. CALL SITES        – who calls the changed methods?
                         Lets the LLM flag if callers pass nullable args, etc.

  2. INTERFACE / BASE  – does the changed class implement an interface or extend
                         a base class?  Prevents wrong naming suggestions when
                         the name is inherited/required by contract.

  3. EXISTING TESTS    – which test files already cover the changed class?
                         Prevents "missing test" comments when tests exist.

  4. SIMILAR PATTERNS  – are there other files that do the same thing better?
                         e.g. another Repository that handles null safely.

  5. DUPLICATE LOGIC   – does a UseCase / method with the same intent already
                         exist somewhere else in the project?

  6. EXISTING NAMING   – what naming conventions does the surrounding codebase
                         actually use?  Grounds the LLM in real project style.

Usage:
    builder = ProjectContextBuilder(project_root="/path/to/checkout")
    ctx = builder.build(file_diff)
    # ctx is a compact string injected into the LLM prompt
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class CallSite:
    file: str
    line: int
    snippet: str       # the calling line, stripped


@dataclass
class TestCoverage:
    test_files: list[str]          # test files that import/reference this class
    existing_test_methods: list[str]  # test method names found


@dataclass
class ProjectContext:
    """
    All project-level context gathered for one FileDiff.
    Serialised to a compact string and injected into the LLM prompt.
    """
    changed_class: str             # e.g. "UserViewModel"
    layer: str                     # detected layer
    implements: list[str]          # interfaces / base classes
    call_sites: list[CallSite]     # who calls the changed methods
    test_coverage: TestCoverage    # existing test files + methods
    similar_files: list[str]       # similar class names in the project
    duplicate_methods: list[str]   # same method names found elsewhere
    project_method_names: list[str]  # sample of method names in same layer
                                     # (grounds naming suggestions in reality)

    def to_prompt_section(self) -> str:
        """Render as a compact prompt section (max ~40 lines)."""
        lines: list[str] = ["═══ PROJECT CONTEXT ════════════════════════════════"]

        lines.append(f"Class      : {self.changed_class}")
        lines.append(f"Layer      : {self.layer}")

        if self.implements:
            lines.append(f"Inherits   : {', '.join(self.implements)}")
            lines.append("  ⚠ Method names may be required by the interface/base class.")

        if self.call_sites:
            lines.append(f"Call sites : {len(self.call_sites)} place(s) call methods in this file")
            for cs in self.call_sites[:5]:   # cap at 5 to keep prompt short
                lines.append(f"  {cs.file}:{cs.line}  {cs.snippet}")
            if len(self.call_sites) > 5:
                lines.append(f"  ... and {len(self.call_sites) - 5} more")
        else:
            lines.append("Call sites : none found in project")

        if self.test_coverage.test_files:
            lines.append(f"Tests      : covered by {', '.join(self.test_coverage.test_files[:3])}")
            if self.test_coverage.existing_test_methods:
                sample = self.test_coverage.existing_test_methods[:5]
                lines.append(f"  Existing tests: {', '.join(sample)}")
            lines.append("  ⚠ Do NOT flag 'missing test' for already-covered methods.")
        else:
            lines.append("Tests      : NO existing test file found for this class")

        if self.similar_files:
            lines.append(f"Similar    : {', '.join(self.similar_files[:4])}")
            lines.append("  ✦ Check these for established patterns before suggesting changes.")

        if self.duplicate_methods:
            lines.append(f"Duplicates : methods also exist elsewhere: {', '.join(self.duplicate_methods[:5])}")
            lines.append("  ⚠ Consider flagging duplicate logic / DRY violation.")

        if self.project_method_names:
            sample = self.project_method_names[:12]
            lines.append(f"Layer naming sample: {', '.join(sample)}")
            lines.append("  ✦ Use these as the baseline for naming suggestions.")

        lines.append("════════════════════════════════════════════════════")
        return "\n".join(lines)


# ── Builder ───────────────────────────────────────────────────────────────────

class ProjectContextBuilder:
    """
    Scans the project directory tree once and caches results per run.
    Pass project_root = CI_PROJECT_DIR (the git checkout root).
    """

    # File extensions to scan
    SCAN_EXTENSIONS = {".kt", ".kts"}

    # Directories to skip entirely
    SKIP_DIRS = {
        ".git", ".gradle", "build", ".idea", "generated",
        "node_modules", "__pycache__", ".cache",
    }

    def __init__(self, project_root: str):
        self._root = Path(project_root)
        self._index: dict[str, str] = {}     # relative_path → file content
        self._built = False

    # ── Index building ────────────────────────────────────────────────────────

    def _ensure_index(self) -> None:
        """Read all Kotlin files into memory (once per run)."""
        if self._built:
            return

        count = 0
        for kt_file in self._root.rglob("*.kt"):
            # Skip build / generated dirs
            if any(skip in kt_file.parts for skip in self.SKIP_DIRS):
                continue
            try:
                rel = str(kt_file.relative_to(self._root))
                self._index[rel] = kt_file.read_text(encoding="utf-8", errors="ignore")
                count += 1
            except Exception:
                pass

        self._built = True
        logger.info(f"Project index built: {count} Kotlin files scanned")

    # ── Public API ────────────────────────────────────────────────────────────

    def build(self, file_path: str, layer: str, diff_text: str) -> ProjectContext:
        """
        Build full ProjectContext for one changed file.
        file_path  – relative path of the changed file e.g. "app/…/UserViewModel.kt"
        layer      – from _detect_layer() in analyzer.py
        diff_text  – raw unified diff for this file
        """
        self._ensure_index()

        class_name = _extract_class_name(file_path)
        changed_methods = _extract_changed_method_names(diff_text)

        implements      = self._find_implements(file_path, class_name)
        call_sites      = self._find_call_sites(class_name, changed_methods, file_path)
        test_coverage   = self._find_test_coverage(class_name)
        similar_files   = self._find_similar_files(class_name, file_path)
        duplicates      = self._find_duplicate_methods(changed_methods, file_path)
        layer_names     = self._sample_layer_names(layer, file_path)

        return ProjectContext(
            changed_class=class_name,
            layer=layer,
            implements=implements,
            call_sites=call_sites,
            test_coverage=test_coverage,
            similar_files=similar_files,
            duplicate_methods=duplicates,
            project_method_names=layer_names,
        )

    # ── Scanners ──────────────────────────────────────────────────────────────

    def _find_implements(self, file_path: str, class_name: str) -> list[str]:
        """Find interfaces or base classes this class extends/implements."""
        content = self._index.get(file_path, "")
        # class Foo : Bar, Baz  OR  class Foo(…) : Bar
        m = re.search(
            rf"class\s+{re.escape(class_name)}\s*(?:\([^)]*\))?\s*:\s*([^\{{]+)",
            content,
        )
        if not m:
            return []
        raw = m.group(1).strip()
        # Split on comma, strip generic params
        parts = [re.sub(r"<[^>]*>", "", p).strip() for p in raw.split(",")]
        return [p for p in parts if p and not p[0].islower()]

    def _find_call_sites(
        self,
        class_name: str,
        method_names: list[str],
        exclude_path: str,
    ) -> list[CallSite]:
        """Find places in the project that call the changed methods."""
        sites: list[CallSite] = []
        if not method_names:
            return sites

        for rel_path, content in self._index.items():
            if rel_path == exclude_path:
                continue
            # Quick pre-filter: does this file mention the class or any method?
            if class_name not in content and not any(m in content for m in method_names):
                continue

            for i, line in enumerate(content.splitlines(), start=1):
                for method in method_names:
                    if method in line and ("." + method in line or
                                           class_name in line):
                        sites.append(CallSite(
                            file=_short_path(rel_path),
                            line=i,
                            snippet=line.strip()[:100],
                        ))
                        break  # one site per line is enough

        return sites[:20]   # cap to keep context compact

    def _find_test_coverage(self, class_name: str) -> TestCoverage:
        """Find test files that reference this class."""
        test_files: list[str] = []
        test_methods: list[str] = []

        for rel_path, content in self._index.items():
            if "test" not in rel_path.lower():
                continue
            if class_name not in content:
                continue

            test_files.append(_short_path(rel_path))
            # Extract @Test method names
            found = re.findall(r"@Test\s+fun\s+(\w+)", content)
            test_methods.extend(found)

        return TestCoverage(
            test_files=test_files,
            existing_test_methods=list(dict.fromkeys(test_methods)),  # dedup
        )

    def _find_similar_files(self, class_name: str, exclude_path: str) -> list[str]:
        """
        Find files with similar class names (same suffix pattern).
        e.g. for UserViewModel → finds ProductViewModel, OrderViewModel etc.
        Helps ground naming and pattern suggestions.
        """
        # Extract the suffix: UserViewModel → ViewModel
        suffix_m = re.search(
            r"(ViewModel|UseCase|Repository|RepositoryImpl|DataSource|"
            r"Dao|Service|Mapper|Fragment|Activity|Worker)$",
            class_name,
        )
        if not suffix_m:
            return []

        suffix = suffix_m.group(1)
        similar: list[str] = []

        for rel_path in self._index:
            if rel_path == exclude_path:
                continue
            basename = Path(rel_path).stem
            if basename.endswith(suffix) and basename != class_name:
                similar.append(basename)

        return similar[:6]

    def _find_duplicate_methods(
        self, method_names: list[str], exclude_path: str
    ) -> list[str]:
        """
        Find method names that also exist in other files of the same layer.
        Flags potential DRY violations.
        """
        if not method_names:
            return []

        duplicates: list[str] = []
        exclude_layer_hint = _layer_hint_from_path(exclude_path)

        for rel_path, content in self._index.items():
            if rel_path == exclude_path:
                continue
            if exclude_layer_hint and exclude_layer_hint not in rel_path.lower():
                continue

            for method in method_names:
                pattern = rf"\bfun\s+{re.escape(method)}\s*\("
                if re.search(pattern, content):
                    if method not in duplicates:
                        duplicates.append(method)

        return duplicates

    def _sample_layer_names(self, layer: str, exclude_path: str) -> list[str]:
        """
        Collect a sample of method names from other files in the same layer.
        These ground the LLM's naming suggestions in actual project conventions.
        """
        hint = _layer_hint_from_path(exclude_path)
        names: list[str] = []

        for rel_path, content in self._index.items():
            if rel_path == exclude_path:
                continue
            if hint and hint not in rel_path.lower():
                continue
            # Only public/internal fun names
            found = re.findall(
                r"(?:^|\n)\s*(?:override\s+)?(?:suspend\s+)?fun\s+(\w+)\s*\(",
                content,
            )
            names.extend(found)
            if len(names) > 60:
                break

        # Deduplicate, filter boilerplate, return a sample
        boring = {"onCreate", "onResume", "onPause", "onDestroy", "onViewCreated",
                  "equals", "hashCode", "toString", "copy", "invoke"}
        unique = list(dict.fromkeys(n for n in names if n not in boring))
        return unique[:15]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_class_name(file_path: str) -> str:
    """UserViewModel.kt → UserViewModel"""
    return Path(file_path).stem


def _extract_changed_method_names(diff_text: str) -> list[str]:
    """Extract method names that appear on added (+) lines in the diff."""
    names: list[str] = []
    for line in diff_text.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        m = re.search(r"(?:suspend\s+)?fun\s+(\w+)\s*\(", line)
        if m:
            name = m.group(1)
            if name not in names:
                names.append(name)
    return names


def _short_path(rel_path: str) -> str:
    """app/src/main/java/com/foo/bar/UserViewModel.kt → …/bar/UserViewModel.kt"""
    parts = Path(rel_path).parts
    if len(parts) > 3:
        return "…/" + "/".join(parts[-2:])
    return rel_path


def _layer_hint_from_path(file_path: str) -> str:
    """Return a lowercase keyword that identifies the layer directory."""
    p = file_path.lower()
    for hint in ("viewmodel", "usecase", "repository", "dao", "service",
                 "mapper", "fragment", "activity", "worker"):
        if hint in p:
            return hint
    return ""
