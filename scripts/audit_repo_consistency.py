"""Fast stdlib-only repository consistency & governance auditor (< 2s).

Checks:
  1. Required governance files exist and are non-empty.
  2. No secrets (kaggle.json, .kaggle/) or large binaries (*.mp4, *.zip, *.pt, *.gguf)
     exist in tracked Git files or inside kaggle_bundle/.
  3. All Python scripts referenced in KAGGLE_WORKFLOW.md exist on disk.
  4. Canonical method/ package structure is intact with valid Python syntax.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "AGENTS.md",
    "CONTRIBUTING.md",
    "CHANGELOG_AGENTS.md",
    "experiments/EXPERIMENT_LEDGER.md",
    "experiments/runs/schema.json",
    "docs/CITATIONS_REGISTRY.md",
    "KAGGLE_WORKFLOW.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/ISSUE_TEMPLATE/01-experiment-proposal.yml",
    ".github/ISSUE_TEMPLATE/02-method-change.yml",
    ".github/ISSUE_TEMPLATE/03-bug-report.yml",
    ".github/ISSUE_TEMPLATE/04-infra-ops-docs.yml",
    ".github/workflows/pr-gate.yml",
    ".githooks/pre-commit",
    ".githooks/commit-msg",
    ".githooks/pre-push",
    "scripts/git_hooks.py",
    "scripts/install_git_hooks.py",
]

REQUIRED_METHOD_FILES = [
    "method/__init__.py",
    "method/config.py",
    "method/method1_decomposer.py",
    "method/tiling_voronoi.py",
    "method/clearclip_extractor.py",
    "method/calibration_bank.py",
    "method/spatial_grounding.py",
    "method/scoring_pipeline.py",
    "method/pipeline.py",
    "method/scripts/preparse_queries.py",
    "method/scripts/build_msrvtt_refbank.py",
    "method/scripts/eval_negbench_msrvtt.py",
    "method/tests/test_method.py",
]

FORBIDDEN_NAMES = {"kaggle.json", ".kaggle"}
FORBIDDEN_SUFFIXES = {".mp4", ".zip", ".pt", ".pth", ".bin", ".gguf"}


def check_required_files() -> List[str]:
    violations: List[str] = []
    for rel in REQUIRED_FILES:
        p = REPO_ROOT / rel
        if not p.exists() or p.stat().st_size == 0:
            violations.append(f"[GOVERNANCE] Missing or empty required file: {rel}")
    return violations


def check_tracked_and_bundle_hygiene() -> List[str]:
    violations: List[str] = []
    try:
        tracked = subprocess.check_output(
            ["git", "ls-files"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
    except Exception:
        tracked = []

    for rel_str in tracked:
        p = Path(rel_str)
        if p.name in FORBIDDEN_NAMES or any(part in FORBIDDEN_NAMES for part in p.parts):
            violations.append(f"[SECURITY] Secret path tracked in git: {rel_str}")
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(f"[HYGIENE] Forbidden binary tracked in git: {rel_str}")

    bundle_dir = REPO_ROOT / "kaggle_bundle"
    if bundle_dir.exists():
        for p in bundle_dir.rglob("*"):
            rel = p.relative_to(REPO_ROOT)
            if p.name in FORBIDDEN_NAMES or any(part in FORBIDDEN_NAMES for part in rel.parts):
                violations.append(f"[SECURITY] Secret path inside kaggle_bundle: {rel}")
            if p.is_file() and p.suffix.lower() in FORBIDDEN_SUFFIXES:
                violations.append(f"[HYGIENE] Forbidden binary inside kaggle_bundle: {rel}")
    return violations


def check_workflow_script_refs() -> List[str]:
    violations: List[str] = []
    wf = REPO_ROOT / "KAGGLE_WORKFLOW.md"
    if not wf.exists():
        return ["[DOCS] Missing KAGGLE_WORKFLOW.md"]
    text = wf.read_text(encoding="utf-8")
    script_re = re.compile(r"\b((?:scripts|method/scripts|kaggle_bundle(?:/kernel)?)/[A-Za-z0-9_.-]+\.py)\b")
    mod_re = re.compile(r"-m\s+(method\.scripts\.[A-Za-z0-9_]+)")

    targets: List[Tuple[str, Path]] = []
    for m in script_re.findall(text):
        targets.append((m, REPO_ROOT / m))
    for m in mod_re.findall(text):
        targets.append((m, REPO_ROOT / (m.replace(".", "/") + ".py")))

    for label, target in sorted(set(targets), key=lambda x: x[0]):
        if not target.exists():
            violations.append(f"[BROKEN-REF] KAGGLE_WORKFLOW.md references missing script: {label}")
    return violations


def check_method_structure() -> List[str]:
    violations: List[str] = []
    for rel in REQUIRED_METHOD_FILES:
        p = REPO_ROOT / rel
        if not p.exists():
            violations.append(f"[METHOD] Missing canonical file: {rel}")
            continue
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            violations.append(f"[METHOD] Syntax error in {rel}: {exc}")
    return violations


def check_kaggle_metadata_cache_source() -> List[str]:
    violations: List[str] = []
    meta_path = REPO_ROOT / "kaggle_bundle" / "kernel" / "kernel-metadata.json"
    if not meta_path.exists():
        return ["[KAGGLE] Missing kaggle_bundle/kernel/kernel-metadata.json"]
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"[KAGGLE] Invalid JSON in kernel-metadata.json: {exc}"]
    sources = meta.get("dataset_sources", [])
    if "thangtran07/mace-vr-msrvtt-cache" not in sources:
        violations.append("[KAGGLE] kernel-metadata.json missing dataset_source 'thangtran07/mace-vr-msrvtt-cache'")
    if "thangtran07/mace-vr-method-code" not in sources:
        violations.append("[KAGGLE] kernel-metadata.json missing dataset_source 'thangtran07/mace-vr-method-code'")

    coco_meta_path = REPO_ROOT / "kaggle_bundle" / "coco_kernel" / "kernel-metadata.json"
    if coco_meta_path.exists():
        try:
            cmeta = json.loads(coco_meta_path.read_text(encoding="utf-8"))
            csources = cmeta.get("dataset_sources", [])
            if "thangtran07/mace-vr-coco-cache" not in csources:
                violations.append("[KAGGLE] coco_kernel/kernel-metadata.json missing 'thangtran07/mace-vr-coco-cache'")
            if "thangtran07/mace-vr-method-code" not in csources:
                violations.append("[KAGGLE] coco_kernel/kernel-metadata.json missing 'thangtran07/mace-vr-method-code'")
        except Exception as exc:
            violations.append(f"[KAGGLE] Invalid JSON in coco_kernel/kernel-metadata.json: {exc}")
    return violations


MANDATORY_REPORT_HEADINGS = [
    "## 1. Provenance",
    "## 2. Executive Summary",
    "## 3. Exact Reproduction",
    "## 4. Standardized Evaluation",
    "## 5. Mathematical Diagnosis",
    "## 6. Reusable Decisions",
]
SHA40_RE = re.compile(r"\b[0-9a-f]{40}\b")
MAX_RUN_JSON_BYTES = 5 * 1024 * 1024


def check_experiment_reports_and_runs() -> List[str]:
    """Enforce the Three-Tier Immutable Experiment Architecture."""
    violations: List[str] = []
    reports_root = REPO_ROOT / "experiments" / "reports"
    runs_root = REPO_ROOT / "experiments" / "runs"

    if not reports_root.exists() or not reports_root.is_dir():
        violations.append("[REPORTING] Missing directory: experiments/reports/")
        return violations
    if not runs_root.exists() or not runs_root.is_dir():
        violations.append("[REPORTING] Missing directory: experiments/runs/")
        return violations

    for run_dir in sorted(reports_root.iterdir()):
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name
        report_path = run_dir / "REPORT.md"
        if not report_path.exists() or report_path.stat().st_size == 0:
            violations.append(f"[REPORTING] Missing or empty REPORT.md for run '{run_id}': experiments/reports/{run_id}/REPORT.md")
            continue

        text = report_path.read_text(encoding="utf-8")
        for heading in MANDATORY_REPORT_HEADINGS:
            if heading not in text:
                violations.append(f"[REPORTING] Report '{run_id}' missing mandatory heading '{heading}'")
        if not SHA40_RE.search(text):
            violations.append(f"[REPORTING] Report '{run_id}' missing 40-char git_commit_sha")

        raw_dir = runs_root / run_id
        if not raw_dir.exists() or not raw_dir.is_dir():
            violations.append(f"[REPORTING] Missing raw run directory for '{run_id}': experiments/runs/{run_id}/")
            continue

        json_files = sorted(raw_dir.glob("*.json"))
        if not json_files:
            violations.append(f"[REPORTING] No .json artifacts found in experiments/runs/{run_id}/")
            continue

        for jf in json_files:
            if jf.stat().st_size > MAX_RUN_JSON_BYTES:
                violations.append(f"[REPORTING] JSON artifact exceeds 5MB limit: {jf.relative_to(REPO_ROOT)}")
                continue
            try:
                json.loads(jf.read_text(encoding="utf-8"))
            except Exception as exc:
                violations.append(f"[REPORTING] Invalid JSON in {jf.relative_to(REPO_ROOT)}: {exc}")

    ledger_path = REPO_ROOT / "experiments" / "EXPERIMENT_LEDGER.md"
    if ledger_path.exists():
        ledger_text = ledger_path.read_text(encoding="utf-8")
        for run_dir in sorted(reports_root.iterdir()):
            if not run_dir.is_dir():
                continue
            run_id = run_dir.name
            if (
                f"experiments/reports/{run_id}/REPORT.md" not in ledger_text
                and f"reports/{run_id}/REPORT.md" not in ledger_text
            ):
                violations.append(
                    f"[REPORTING] experiments/EXPERIMENT_LEDGER.md must index experiments/reports/{run_id}/REPORT.md"
                )
    else:
        violations.append("[REPORTING] Missing experiments/EXPERIMENT_LEDGER.md")

    return violations


CHANGELOG_ENTRY_RE = re.compile(r"^##\s+Entry\s+#([0-9]+[A-Za-z]?)\b", re.MULTILINE)
OBSOLETE_URLS = ("github.com/moha23/NegBench",)


def check_docs_and_changelog_consistency() -> List[str]:
    """Catch duplicate changelog entry IDs and known-dead repository URLs."""
    violations: List[str] = []
    cl_path = REPO_ROOT / "CHANGELOG_AGENTS.md"
    if cl_path.exists():
        ids = CHANGELOG_ENTRY_RE.findall(cl_path.read_text(encoding="utf-8"))
        seen = set()
        for eid in ids:
            if eid in seen:
                violations.append(f"[DOCS] Duplicate CHANGELOG_AGENTS.md heading: Entry #{eid}")
            seen.add(eid)

    for rel in ("README.md", "KAGGLE_WORKFLOW.md"):
        p = REPO_ROOT / rel
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        for dead in OBSOLETE_URLS:
            if dead in text:
                violations.append(f"[BROKEN-REF] {rel} contains obsolete dead URL: {dead}")
    return violations


def main() -> int:
    violations: List[str] = []
    violations.extend(check_required_files())
    violations.extend(check_tracked_and_bundle_hygiene())
    violations.extend(check_workflow_script_refs())
    violations.extend(check_method_structure())
    violations.extend(check_kaggle_metadata_cache_source())
    violations.extend(check_experiment_reports_and_runs())
    violations.extend(check_docs_and_changelog_consistency())

    if violations:
        print(f"AUDIT FAILED - {len(violations)} violation(s) found:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print("AUDIT PASSED - 0 violations found (governance, hygiene, workflow refs, method structure).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
