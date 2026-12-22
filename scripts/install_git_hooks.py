"""Install cross-platform local Git hooks from .githooks/."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HOOKS_DIR = REPO_ROOT / ".githooks"
HOOK_NAMES = ("pre-commit", "commit-msg", "pre-push")


def main() -> int:
    if not HOOKS_DIR.exists():
        print(f"ERROR: Missing hooks directory: {HOOKS_DIR}", file=sys.stderr)
        return 1

    for name in HOOK_NAMES:
        hook_path = HOOKS_DIR / name
        if not hook_path.exists():
            print(f"ERROR: Missing hook wrapper: {hook_path}", file=sys.stderr)
            return 1
        try:
            mode = hook_path.stat().st_mode
            hook_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except Exception:
            pass

    subprocess.run(["git", "config", "core.hooksPath", ".githooks"], cwd=str(REPO_ROOT), check=True)
    current = subprocess.check_output(
        ["git", "config", "--get", "core.hooksPath"], cwd=str(REPO_ROOT), text=True
    ).strip()
    print(f"Installed local Git hooks cleanly: core.hooksPath = {current}")
    print(f"Active hooks: {', '.join(HOOK_NAMES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
