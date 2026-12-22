"""Cross-platform local Git hook implementation for MACE-VR 2.0-Frame.

Subcommands:
  pre-commit             Block secrets/binaries/>5MB files, py_compile staged .py, run consistency audit
  commit-msg <msg_file>  Enforce Conventional Commits format (ignoring Merge/Revert commits)
  pre-push               Block direct push to main (unless ALLOW_MAIN_PUSH=1), run audit & CPU unit tests
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_NAMES = {"kaggle.json", ".kaggle"}
FORBIDDEN_PREFIXES = ("datasets/", ".kaggle/", "kaggle_results")
FORBIDDEN_SUFFIXES = {
    ".mp4", ".zip", ".tar", ".gz", ".pt", ".pth", ".bin", ".gguf", ".jsonl", ".csv",
}
MAX_FILE_BYTES = 5 * 1024 * 1024

SECRET_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r'"key"\s*:\s*"[a-f0-9]{32}"', re.IGNORECASE),
]

CONVENTIONAL_RE = re.compile(
    r"^(feat|fix|exp|infra|docs|refactor|test|chore)(\([a-z0-9._/-]+\))?: .{5,}"
)


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=str(REPO_ROOT), text=True, stderr=subprocess.DEVNULL
    )


def cmd_pre_commit() -> int:
    try:
        staged = [
            p.strip().replace("\\", "/")
            for p in _git("diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines()
            if p.strip()
        ]
    except subprocess.CalledProcessError:
        staged = []

    errors: List[str] = []
    py_files: List[str] = []

    for rel in staged:
        p = Path(rel)
        if p.name in FORBIDDEN_NAMES or any(part in FORBIDDEN_NAMES for part in p.parts):
            errors.append(f"[SECRET] Refusing to commit forbidden path: {rel}")
            continue
        if any(rel.startswith(pref) for pref in FORBIDDEN_PREFIXES):
            errors.append(f"[HYGIENE] Refusing to commit ignored/data path: {rel}")
            continue
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"[HYGIENE] Refusing to commit binary/data file: {rel}")
            continue

        full = REPO_ROOT / rel
        if full.is_file() and full.stat().st_size > MAX_FILE_BYTES:
            mb = full.stat().st_size / (1024 * 1024)
            errors.append(f"[SIZE] File exceeds 5 MB limit ({mb:.2f} MB): {rel}")

        if p.suffix.lower() == ".py" and full.is_file():
            py_files.append(rel)

    # Scan staged text diff for accidental secrets
    try:
        diff_text = _git("diff", "--cached", "-U0")
        for line in diff_text.splitlines():
            if not line.startswith("+") or line.startswith("+++"):
                continue
            for pat in SECRET_PATTERNS:
                if pat.search(line):
                    errors.append(f"[SECRET] Potential credential/token detected in staged diff matching {pat.pattern}")
                    break
    except subprocess.CalledProcessError:
        pass

    if errors:
        print("PRE-COMMIT BLOCKED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    if py_files:
        rc = subprocess.call([sys.executable, "-m", "py_compile", *py_files], cwd=str(REPO_ROOT))
        if rc != 0:
            print("PRE-COMMIT BLOCKED: py_compile failed on staged Python files.", file=sys.stderr)
            return rc

    rc = subprocess.call(
        [sys.executable, str(REPO_ROOT / "scripts" / "audit_repo_consistency.py")],
        cwd=str(REPO_ROOT),
    )
    if rc != 0:
        print("PRE-COMMIT BLOCKED: scripts/audit_repo_consistency.py failed.", file=sys.stderr)
        return rc

    return 0


def cmd_commit_msg(msg_file: str) -> int:
    raw = Path(msg_file).read_text(encoding="utf-8")
    first_line = ""
    for line in raw.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            first_line = s
            break

    if first_line.startswith("Merge ") or first_line.startswith("Revert "):
        return 0

    if not CONVENTIONAL_RE.match(first_line):
        print("COMMIT-MSG REJECTED: Commit subject must follow Conventional Commits.", file=sys.stderr)
        print(f"  Got: '{first_line}'", file=sys.stderr)
        print("  Format: <type>(<optional-scope>): <description (>=5 chars)>", file=sys.stderr)
        print("  Allowed types: feat, fix, exp, infra, docs, refactor, test, chore", file=sys.stderr)
        print("  Example: infra(workflow): add GitHub PR gates and local git hooks", file=sys.stderr)
        return 1
    return 0


def cmd_pre_push() -> int:
    allow_main = os.environ.get("ALLOW_MAIN_PUSH") == "1"
    stdin_lines = sys.stdin.read().splitlines()
    for line in stdin_lines:
        parts = line.strip().split()
        if len(parts) >= 3:
            remote_ref = parts[2]
            if remote_ref == "refs/heads/main" and not allow_main:
                print("PRE-PUSH BLOCKED: Direct push to 'main' is forbidden.", file=sys.stderr)
                print("  Push a feature branch and open a Pull Request instead.", file=sys.stderr)
                print("  (Emergency override only: ALLOW_MAIN_PUSH=1 git push ...)", file=sys.stderr)
                return 1

    rc = subprocess.call(
        [sys.executable, str(REPO_ROOT / "scripts" / "audit_repo_consistency.py")],
        cwd=str(REPO_ROOT),
    )
    if rc != 0:
        print("PRE-PUSH BLOCKED: scripts/audit_repo_consistency.py failed.", file=sys.stderr)
        return rc

    if importlib.util.find_spec("torch") is not None:
        rc = subprocess.call(
            [sys.executable, "-m", "unittest", "method/tests/test_method.py", "-v"],
            cwd=str(REPO_ROOT),
        )
        if rc != 0:
            print("PRE-PUSH BLOCKED: unit tests failed.", file=sys.stderr)
            return rc
    else:
        print("[pre-push] torch not installed in active Python; skipping unit tests (CI will run them).")

    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python scripts/git_hooks.py <pre-commit|commit-msg|pre-push> [args...]", file=sys.stderr)
        return 2
    sub = sys.argv[1]
    if sub == "pre-commit":
        return cmd_pre_commit()
    if sub == "commit-msg":
        if len(sys.argv) < 3:
            print("commit-msg requires <msg_file> argument", file=sys.stderr)
            return 2
        return cmd_commit_msg(sys.argv[2])
    if sub == "pre-push":
        return cmd_pre_push()
    print(f"Unknown subcommand: {sub}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
