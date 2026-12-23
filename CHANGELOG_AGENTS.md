# CHANGELOG_AGENTS.md — Multi-Agent Audit Trail

Chronological English audit log for all agents collaborating on **`MACE-VR 2.0-Frame`**.
Follow the mandatory template in [`AGENTS.md`](AGENTS.md#6-mandatory-post-edit-handoff-template-changelog_agentsmd).

---

## Entry #1 — 2026-12-22 | `[INFRA-OPS]` `[DOCS-SYNC]`
- **Objective:** Synchronize local workspace cleanly with canonical `origin/main` (`6c8108a`, MACE-VR `v15`), install 100% English multi-agent governance and consistency auditing outside `method/`, and fix the Kaggle Pass-1 preprocessing runner and standardized local cache pull (`--pull-cache`).
- **Exact File Diffs:**
  - `method/`: ZERO modifications — restored byte-for-byte to canonical `origin/main` (`6c8108a`).
  - `AGENTS.md` (new): English-only multi-agent governance rulebook, SSOT hierarchy, scope protocol, scientific rigor, local machine/cache policy, and handoff template.
  - `CHANGELOG_AGENTS.md` (new): Initialized English audit log.
  - `experiments/runs/schema.json` & `experiments/EXPERIMENT_LEDGER.md` (new): Standardized run-metadata schema and historical ledger aligned with `origin/main` `README.md` (`v6` through `v15` and fair `4f`/`16f` baseline comparisons).
  - `docs/CITATIONS_REGISTRY.md` (new): English bibliographic and external baseline registry with `[VERIFY BEFORE PAPER SUBMISSION]` markers.
  - `scripts/audit_repo_consistency.py` (new): Stdlib-only `< 2s` auditor checking required governance files, secret/binary hygiene in Git and `kaggle_bundle/`, `KAGGLE_WORKFLOW.md` script references, and `method/` package structure.
  - `kaggle_bundle/kernel/run_mace_vr.py`: Extracted `method/` strictly into `/tmp/mace_code/method/` (zero code pollution in `/kaggle/working/`), installed missing requirements and NLTK resources before running unit tests, defaulted `--mode` to `preprocess`, kept raw downloads/clones strictly in `/tmp/mace_raw/` (flattening nested `.mp4` folders and deleting zip immediately), executed `preparse_queries` (`--batch-size 16`) and `build_msrvtt_refbank` (`--num-clips 2000`) in isolated subprocesses, copied NegBench CSVs into `/kaggle/working/mace_cache/negbench_csvs/`, and wrote `/kaggle/working/mace_cache/preprocess_summary.json` with SHA-256 digests and stats.
  - `kaggle_bundle/kernel/kernel-metadata.json`: Configured `id: "thangtran07/mace-vr-negbench-msrvtt"`, `enable_gpu: true`, `enable_internet: true`, `dataset_sources: ["thangtran07/mace-vr-method-code"]`.
  - `kaggle_bundle/prepare_bundle.py`: Added `--upload-dataset` (canonical `method/` via `--dir-mode zip`) and `--pull-cache` (pulls into `.tmp_kaggle_pull/`, verifies SHA-256 checksums from `preprocess_summary.json`, rejects raw `.mp4`/`.zip`, installs into canonical `datasets/cache/` and `datasets/negbench/data/evaluation data/videos/`, and removes temp folder).
  - `KAGGLE_WORKFLOW.md` (new): English 3-step guide (Pass 1 push, Kaggle Output cloud freeze, standardized `--pull-cache` local backup).
  - `README.md`: Preserved canonical `origin/main` content verbatim and added a concise Governance & Kaggle Workflow links section.
- **Verification Results:**
  - `git diff origin/main -- method/`: Empty (`0` lines changed)
  - `py_compile`: PASS (`scripts/audit_repo_consistency.py`, `kaggle_bundle/prepare_bundle.py`, `kaggle_bundle/kernel/run_mace_vr.py`)
  - `unittest`: PASS (`12/12` tests in `0.907s` using CPU-only `torch` + `nltk`)
  - `scripts/audit_repo_consistency.py`: PASS (`0` violations)
  - `kaggle_bundle/prepare_bundle.py --dry-run`: PASS (`15` canonical files, `168.4 KB`)
  - `kaggle_bundle/prepare_bundle.py --upload-dataset`: PASS (`thangtran07/mace-vr-method-code` status `ready`)
  - `kaggle_bundle/prepare_bundle.py --push`: PASS (`Kernel version 3`, `KernelWorkerStatus.RUNNING`)
  - `git push origin main`: BLOCKED (`403 Permission denied` to `TranThanhLoi27/logical-video-retrieval.git` for local credential `tranquyetthang27`); clean commit remains ready locally.
- **Sync Status:**
  - [x] `README.md`
  - [x] `experiments/EXPERIMENT_LEDGER.md`
  - [x] `docs/CITATIONS_REGISTRY.md`
  - [x] `KAGGLE_WORKFLOW.md`
- **Next Step:** Run local verification checks, push to `origin/main`, upload `thangtran07/mace-vr-method-code`, push Kaggle Pass 1 (`preprocess`), verify startup/status, and run `--pull-cache` once complete.

## Entry #2 — 2026-12-22 | `[BUGFIX]` `[INFRA-OPS]` `[DOCS-SYNC]`
- **Objective:** Fix Kaggle Pass-1 failure caused by obsolete `https://github.com/moha23/NegBench.git` URL (404/auth prompt) and add deterministic `code_provenance.json` fingerprinting embedded in `preprocess_summary.json` and `metrics.json` without copying `method/` into `/kaggle/working/`.
- **Exact File Diffs:**
  - `method/`: ZERO modifications (`git diff origin/main -- method/` remains empty).
  - `kaggle_bundle/prepare_bundle.py`: Added `build_code_provenance()` emitting `code_provenance.json` (`staged_utc`, `git_branch`, `git_commit_sha`, `git_dirty`, `dirty_paths`, `method_bundle_sha256`, `method_files_sha256`, `kaggle_code_dataset`), dirty-tree warning on `--upload-dataset`, and bundling of the two verified official NegBench CSVs into `negbench_csvs/` inside the private Kaggle input dataset (while keeping `*.csv` gitignored).
  - `kaggle_bundle/kernel/run_mace_vr.py`: Replaced dead `moha23/NegBench.git` clone with Priority 1 mounted `/kaggle/input/**` lookup and Priority 2 verified official Google Drive IDs from `m1k2zoo/negbench/datasets.md` (`1yewqsRRY-HPTGTUucYweKeYg-Sg0ebJP` and `1OnT367Pkgh-g1N9wk1RGwjuCF9tFR0eY`); added `load_code_provenance()` + live-hash fallback and embedded `code_provenance` in `preprocess_summary.json` and `metrics.json`.
  - `AGENTS.md` & `KAGGLE_WORKFLOW.md`: Added Version Reproducibility Rule (commit before `--upload-dataset`; never copy `method/` into outputs).
- **Verification Results:**
  - Official NegBench CSVs SHA-256 verified against `RESEARCH_WORKLOG.md`:
    - `msr_vtt_retrieval_rephrased_llama.csv`: `1,218,773 B`, `1000` rows, `c1e4dae44f21e7ff` (EXACT MATCH)
    - `msr_vtt_mcq_rephrased_llama.csv`: `222,222 B`, `1000` rows, `5a0aac7f9d661e18` (EXACT MATCH)
  - `git diff origin/main -- method/`: Empty (`0` lines changed)
  - `py_compile`, `unittest`, `scripts/audit_repo_consistency.py`, `--dry-run`: Executed prior to commit (see session log).
- **Sync Status:**
  - [ ] `README.md` (N/A — no canonical content changes)
  - [ ] `experiments/EXPERIMENT_LEDGER.md` (N/A — pending Pass-1 completion)
  - [ ] `docs/CITATIONS_REGISTRY.md` (N/A — no citation changes)
  - [x] `KAGGLE_WORKFLOW.md`
- **Next Step:** Commit cleanly so `git_dirty: false`, push (or note remote permission status), upload `thangtran07/mace-vr-method-code`, push Kaggle Pass 1, and monitor status.

## Entry #3 — 2026-12-22 | `[INFRA-OPS]` `[DOCS-SYNC]`
- **Objective:** Verify locally pulled Kaggle Pass-1 cache (`thangtran07/mace-vr-msrvtt-cache`), wire it into `kaggle_bundle/kernel/kernel-metadata.json` (without running `mode=eval`), and establish the full team & multi-agent GitHub workflow (Issue/PR templates, cross-platform local Git hooks, GitHub Actions PR CI gate, `CONTRIBUTING.md`, updated `AGENTS.md`, and expanded consistency auditor).
- **Exact File Diffs:**
  - `method/`: ZERO modifications (`git diff origin/main -- method/` remains empty).
  - `kaggle_bundle/kernel/kernel-metadata.json`: Added `"thangtran07/mace-vr-msrvtt-cache"` alongside `"thangtran07/mace-vr-method-code"`.
  - `KAGGLE_WORKFLOW.md`: Documented frozen cache dataset wiring and auto-discovery behavior.
  - `.github/ISSUE_TEMPLATE/{config.yml,01-experiment-proposal.yml,02-method-change.yml,03-bug-report.yml,04-infra-ops-docs.yml}` (new): Structured YAML issue forms (`blank_issues_enabled: false`).
  - `.github/PULL_REQUEST_TEMPLATE.md` (new): Enforceable PR checklist linking `Closes #<id>`.
  - `.github/workflows/pr-gate.yml` (new): CPU-only PR CI gate (`governance-and-hygiene` + `unit-tests-cpu`).
  - `.githooks/{pre-commit,commit-msg,pre-push}`, `scripts/git_hooks.py`, `scripts/install_git_hooks.py` (new): Cross-platform local Git hooks blocking secrets/binaries/`>5MB`, enforcing Conventional Commits, and blocking direct push to `main`.
  - `CONTRIBUTING.md` (new), `AGENTS.md`, `README.md`: Documented end-to-end PR workflow, Squash & Merge policy, and GitHub branch protection setup.
  - `scripts/audit_repo_consistency.py`: Expanded checks to cover workflow files, hooks, CI gate, and `kernel-metadata.json` cache source.
- **Verification Results:**
  - Local cache SHA-256 verification: 4/4 artifacts exact `[MATCH]` (`parsed_cache.jsonl` `1.22 MB`, `msrvtt_refbank.pt` `579.42 MB`, `msr_vtt_retrieval_rephrased_llama.csv` `1.16 MB`, `msr_vtt_mcq_rephrased_llama.csv` `0.21 MB`; `commit=a964d113d4e4`, `dirty=False`).
  - `git diff origin/main -- method/`: Empty (`0` lines changed).
  - `py_compile`, `unittest`, `scripts/audit_repo_consistency.py`, `git_hooks.py pre-commit`, `--dry-run`: Verified before PR merge (see PR checks).
- **Sync Status:**
  - [x] `README.md`
  - [ ] `experiments/EXPERIMENT_LEDGER.md` (N/A — no eval run executed in this phase)
  - [ ] `docs/CITATIONS_REGISTRY.md` (N/A — no citation changes)
  - [x] `KAGGLE_WORKFLOW.md`
- **Next Step:** Open PR closing Issue `#1`, confirm `governance-and-hygiene` and `unit-tests-cpu` pass, Squash & Merge into `main`, then proceed to controlled Kaggle `mode=eval` experiments in a separate `[EXP]` issue.

## Entry #4 — 2026-12-23 | `[INFRA-OPS]` `[DOCS-SYNC]`
- **Objective:** Add full NegBench COCO 2017 (`val2017`, `N = 5,000`) evaluation & baseline benchmarking scripts and log verified frozen `MACE-VR v15` results alongside deduplicated CLIP-family baselines in the SSOT ledger and `README.md`.
- **Exact File Diffs:**
  - Canonical `method/*.py` modules: ZERO modifications (`git diff origin/main -- method/*.py` remains empty).
  - `method/scripts/eval_negbench_coco.py` (new): NegBench COCO 2017 runner strictly reusing frozen `MACE-VR v15` modules with zero-leakage `train2017` RefBank construction, vectorized single-image fast path, live equivalence assertions against `pipeline.retrieve_videos`, and incremental checkpoint saving.
  - `scripts/run_coco_baselines.py` (new): Standalone NegBench COCO 2017 baseline runner evaluating OpenAI CLIP (`B/32`, `B/16`, `L/14`), NegCLIP (`B/32`), ConCLIP (`B/32`, `B/16`), and CC12M-NegFull Drive checkpoints (`parent/name` deduplication fix included).
  - `experiments/runs/coco_v15_results.json` (new): Structured run record conforming to `experiments/runs/schema.json` (`run_id = coco-v15-2026-12-23`).
  - `experiments/EXPERIMENT_LEDGER.md`: Added Section 4 with deduplicated NegBench COCO 2017 Retrieval (`25,013` `R-Neg`, `25,014` `R-Std`) and MCQ (`N = 5,914`) tables.
  - `README.md`: Added Verified Results on NegBench COCO 2017 tables, fairness/cache notes, and updated Repository Structure entries.
- **Verification Results:**
  - Runtime equivalence check (`ViT-B/16` MCQ vs. unmodified `pipeline.retrieve_videos`): `PASSED (max diff = 9.81e-08)`.
  - OpenAI CLIP `ViT-B/32` cross-check against published NegBench CVPR 2025 numbers: `R-Neg@1 24.95%` vs. `25.0%`, `MCQ Overall 39.26%` vs. `39.2%`, `MCQ Neg 6.84%` vs. `6.6%`.
  - Hygiene: Large COCO cache artifacts (`coco_parsed_cache.jsonl` `11 MB`, `coco_refbank_vit-b-32.pt` `196.6 MB`, `coco_refbank_vit-b-16.pt` `773.1 MB`) intentionally excluded from Git per `.gitignore` and `pr-gate.yml` (`< 5 MB`, no binaries).
  - Local CI checks (`py_compile`, `scripts/audit_repo_consistency.py`, `method/tests/test_method.py`): Verified prior to commit.
- **Sync Status:**
  - [x] `README.md`
  - [x] `experiments/EXPERIMENT_LEDGER.md`
  - [ ] `docs/CITATIONS_REGISTRY.md` (N/A — no new citations added)
  - [ ] `KAGGLE_WORKFLOW.md` (N/A — MSR-VTT workflow unchanged)
- **Next Step:** Open a PR from `exp/coco-v15-eval` into `main`, verify green `governance-and-hygiene` and `unit-tests-cpu` checks, Squash & Merge, and publish COCO cache artifacts (`coco_cache/`) via Kaggle Dataset or Google Drive.
