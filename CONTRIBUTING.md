# CONTRIBUTING.md — Team & Multi-Agent Engineering Workflow

Every human contributor and AI agent working on **`MACE-VR 2.0-Frame`** MUST follow this workflow. Read [`AGENTS.md`](AGENTS.md) alongside this guide before making any change.

---

## 1. End-to-End Git Workflow (No Direct Pushes to `main`)

1. **Raise a GitHub Issue** using one of the structured templates in `.github/ISSUE_TEMPLATE/`:
   - `[EXP]` (`01-experiment-proposal.yml`) — single isolated hypothesis/ablation
   - `[METHOD]` (`02-method-change.yml`) — changes inside `method/`
   - `[BUG]` (`03-bug-report.yml`) — reproducible defect report
   - `[INFRA]` (`04-infra-ops-docs.yml`) — Kaggle ops, CI/CD, governance, docs
2. **Create a Feature Branch** from an up-to-date `main`:
   - `feat/<issue>-<short-slug>`
   - `fix/<issue>-<short-slug>`
   - `exp/<issue>-<short-slug>`
   - `infra/<issue>-<short-slug>`
   - `docs/<issue>-<short-slug>`
3. **Activate Local Git Hooks** (one-time per clone):
   ```powershell
   python scripts/install_git_hooks.py
   ```
   This enables `.githooks/` (`pre-commit`, `commit-msg`, `pre-push`) via `git config core.hooksPath .githooks`.
4. **Commit Using Conventional Commits:**
   ```text
   <type>(<optional-scope>): <description (>=5 chars)>
   ```
   Allowed types: `feat`, `fix`, `exp`, `infra`, `docs`, `refactor`, `test`, `chore`.
   Example: `infra(workflow): add GitHub PR gates and local git hooks`.
5. **Update `CHANGELOG_AGENTS.md`** using the mandatory English template in [`AGENTS.md`](AGENTS.md#6-mandatory-post-edit-handoff-template-changelog_agentsmd).
6. **Open a Pull Request** targeting `main` using `.github/PULL_REQUEST_TEMPLATE.md` and linking the Issue (`Closes #<id>`).
7. **Wait for Green CI Checks** (`.github/workflows/pr-gate.yml`):
   - `governance-and-hygiene`
   - `unit-tests-cpu`
8. **Merge Policy — Squash & Merge:**
   - Default merge method is **Squash & Merge** to keep `main` linear and clean.
   - Always delete the merged feature branch after merging.
9. **Sync Local `main`:**
   ```powershell
   git checkout main
   git pull origin main
   ```

---

## 2. Repository Admin One-Time Setup (GitHub Branch Protection)

Repository admins should enable the following settings under **Settings → Branches → Branch protection rules → `main`**:
- [x] **Require a pull request before merging**
- [x] **Require status checks to pass before merging**:
  - `governance-and-hygiene`
  - `unit-tests-cpu`
- [x] **Block force pushes**
- [x] **Block deletions**

---

## 3. Mandatory Experiment Reporting & Reusability Standard

Before merging any `[EXP]` or version-upgrade PR, ensure all three tiers from [`AGENTS.md`](AGENTS.md#10-mandatory-experiment-reporting--reusability-rule-three-tier-architecture) are committed and passing `python scripts/audit_repo_consistency.py`:
1. Compact raw JSON outputs (and `per_query_hits.json` when available, `< 5 MB` each) archived in `experiments/runs/<run_id>/`.
2. Standardized 6-section English report saved at `experiments/reports/<run_id>/REPORT.md` with a 40-char `git_commit_sha`.
3. Master ledger updated in `experiments/EXPERIMENT_LEDGER.md` linking both the report and the raw run directory.
