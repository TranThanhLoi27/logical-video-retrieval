# AGENTS.md — Canonical Multi-Agent Governance & Scientific Standard

Every AI agent and human contributor working on **`MACE-VR 2.0-Frame`** MUST read this file and the latest entries in [`CHANGELOG_AGENTS.md`](CHANGELOG_AGENTS.md) **before** making any edit.

---

## 1. Universal English Language Standard

All agents MUST operate, code, comment, log, commit, and write documentation strictly in **English**. Every repository artifact (`AGENTS.md`, `CHANGELOG_AGENTS.md`, `KAGGLE_WORKFLOW.md`, `experiments/`, `docs/`, scripts, comments, commit messages, and technical logs) must remain 100% English.

---

## 2. Single Source of Truth (SSOT) Hierarchy

Never hardcode unlogged metrics, unverified citations, or stale hyperparameter values in prose.

| Domain | Canonical Source of Truth | Derived Artifacts (must match SSOT) |
|---|---|---|
| **Implementation & Active Hyperparameters** | `method/` (`method/config.py`, `method/*.py`) | `README.md`, `report.md`, `KAGGLE_WORKFLOW.md` |
| **Experimental Metrics** | `experiments/EXPERIMENT_LEDGER.md` + `experiments/runs/*.json` | `README.md`, `report.md`, charts, slides |
| **Bibliographic Citations & External Baselines** | `docs/CITATIONS_REGISTRY.md` | `report.md`, charts, paper drafts |

If a derived document conflicts with an SSOT file, the SSOT wins and the conflict must be logged in `CHANGELOG_AGENTS.md`.

---

## 3. Pre-Edit & Scope Protocol

Before modifying any file in this repository:
1. Read `AGENTS.md` and the latest entry in `CHANGELOG_AGENTS.md`.
2. Classify every planned task explicitly using one or more tags:
   - `[BUGFIX]` — Fixing verified code defects without changing intended algorithm semantics.
   - `[ALGO-CHANGE]` — Changing mathematical formulation, scoring logic, or parser behavior.
   - `[HYPERPARAM-TUNING]` — Adjusting validation-tuned thresholds or weights in `method/config.py`.
   - `[INFRA-OPS]` — Kaggle workflow, caching, packaging, CI, or governance tooling.
   - `[DOCS-SYNC]` — Updating documentation, ledgers, or citations to match SSOT.
3. Respect repository boundaries: do NOT alter canonical `method/` files during infrastructure/governance-only tasks. Place standalone governance utilities under `scripts/`.

---

## 4. Scientific Rigor & Anti-Confounding Discipline

1. **One Hypothesis Per Run:** Isolate one change per ablation run. Do NOT bundle multiple un-ablated algorithmic changes into a single evaluation run (as occurred in legacy run `v11`).
2. **Proven Constants vs. Validation-Tuned Hyperparameters:**
   - **Proven / Fixed Constants:** 16:9 center-crop area loss (`43.75%`), normal-consistent MAD scale factor (`1.4826`), Bonferroni multiplicity factors (`L_k` and `2`), trainable vision backbone parameter count (`0`).
   - **Validation-Tuned Hyperparameters:** Any threshold or weight in `method/config.py` (such as `tau_p`, `lambda_penalty`, `alpha_steer`, `top_m_videos`, `v_eval_per_video`, UNSAT gates). Every change requires written justification and logged run evidence.
3. **Zero Data Leakage:** `RefBank` clip IDs MUST be strictly disjoint from evaluation test video IDs (`len(set(train_ids) & set(test_ids)) == 0`).
4. **Zero Fabrication & Venue Integrity:** Never fabricate metrics, ablations, authors, DOIs, or publication venues. Tag any unverified external reference or baseline with `[VERIFY BEFORE PAPER SUBMISSION]` in `docs/CITATIONS_REGISTRY.md`.
5. **Active Evaluated vs. Pluggable Hooks:** Clearly separate active evaluated components (`OpenAI CLIP ViT-B/16` with `ClearCLIP`, `NACLIP`, `Fisher Dual-Scale`, and `Qwen/Qwen2.5-3B-Instruct`) from implemented pluggable hooks that have not yet been benchmarked (e.g., `LanguageBind-Video`, `TransNetV2`).

---

## 5. Local Machine & Cache Policy

- **Allowed locally:**
  - Source inspection and editing, `python -m py_compile`, `python scripts/audit_repo_consistency.py`.
  - Installing Python packages from `method/requirements.txt` via `pip` when needed to execute lightweight CPU unit tests (`python -m unittest method/tests/test_method.py -v`).
  - Storing compact **preprocessed cache artifacts** pulled from Kaggle into gitignored canonical paths:
    - `datasets/cache/parsed_cache.jsonl`
    - `datasets/cache/msrvtt_refbank.pt`
    - `datasets/cache/preprocess_summary.json`
    - `datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv`
    - `datasets/negbench/data/evaluation data/videos/msr_vtt_mcq_rephrased_llama.csv`
- **Strictly forbidden locally:**
  - Downloading raw video datasets (`MSRVTT_Videos.zip`, `*.mp4`).
  - Downloading large pretrained checkpoints (`Qwen2.5`, `CLIP`, `LanguageBind`).
  - Running heavy preprocessing (`preparse_queries`, `build_msrvtt_refbank`) or full evaluation locally.
- **Secrets protection:** `kaggle.json` and `.kaggle/` MUST remain strictly ignored in `.gitignore`, never printed to stdout/logs, and NEVER copied into `kaggle_bundle/` or committed.

---

## 6. Mandatory Post-Edit Handoff Template (`CHANGELOG_AGENTS.md`)

Every agent session that edits the repository MUST append an English entry to [`CHANGELOG_AGENTS.md`](CHANGELOG_AGENTS.md) using this template:

```markdown
## Entry #<N> — <YYYY-MM-DD> | <TASK-TAG(S)>
- **Objective:** <concise statement>
- **Exact File Diffs:**
  - `<path/to/file>`: <summary>
- **Verification Results:**
  - `py_compile`: <PASS/FAIL>
  - `unittest`: <PASS/FAIL, test count>
  - `scripts/audit_repo_consistency.py`: <PASS/FAIL, violation count>
  - `git diff origin/main -- method/`: <empty / summary>
- **Sync Status:**
  - [ ] `README.md`
  - [ ] `experiments/EXPERIMENT_LEDGER.md`
  - [ ] `docs/CITATIONS_REGISTRY.md`
  - [ ] `KAGGLE_WORKFLOW.md`
- **Next Step:** <concise actionable instruction>
```

---

## 7. Version Reproducibility Rule (No `method/` Copies in Outputs)

1. **Never** copy `method/` into `/kaggle/working/`, `mace_cache/`, or result archives.
2. Always **commit all tracked changes before uploading** a Kaggle code dataset (`--upload-dataset`) so `code_provenance.json` records `git_dirty: false`, the exact 40-char `git_commit_sha`, and the deterministic `method_bundle_sha256`.
3. Every `preprocess_summary.json` and `metrics.json` MUST embed the `code_provenance` block so any historical run or cache can be reproduced deterministically via `git checkout <git_commit_sha>`.

---

## 8. Mandatory Git Workflow (No Direct Pushes to `main`)

Every agent and contributor MUST follow [`CONTRIBUTING.md`](CONTRIBUTING.md):
1. Start every task from a GitHub Issue using `.github/ISSUE_TEMPLATE/`.
2. Work on a dedicated feature branch (`feat/`, `fix/`, `exp/`, `infra/`, `docs/`). **NEVER** push directly to `main`.
3. Run `python scripts/install_git_hooks.py` so `pre-commit`, `commit-msg`, and `pre-push` hooks execute automatically.
4. Open a Pull Request using `.github/PULL_REQUEST_TEMPLATE.md` linking `Closes #<issue_id>` and updating `CHANGELOG_AGENTS.md`.
5. Wait for both GitHub Actions CI checks (`governance-and-hygiene`, `unit-tests-cpu`) to pass before **Squash & Merge** into `main`.

---

## 9. Automated Consistency Gate

Before closing any session, run:
```powershell
python scripts/audit_repo_consistency.py
```
Exit code `0` (0 violations) is required prior to handoff.
