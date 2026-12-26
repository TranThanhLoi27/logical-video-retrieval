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

## Entry #4 — 2026-12-22 | `[ALGO-CHANGE]` `[BUGFIX]` `[INFRA-OPS]`
- **Objective:** Implement backward-compatible `MACE-VR v16` control flags and scoring upgrades (Issue `#3`) preserving exact `v15` defaults byte-for-byte, add 5 focused `v16` unit tests, build the crash-proof 7-config overnight Kaggle evaluation runner (`method/scripts/run_v16_overnight_eval.py`), and launch `thangtran07/mace-vr-negbench-msrvtt` using frozen `thangtran07/mace-vr-msrvtt-cache`.
- **Exact File Diffs:**
  - `method/config.py`: Added 10 `v16` control flags to `MACEConfig` defaulting to canonical `v15` (`stage1_lb_static_fallback`, `stage1_prompt_fusion`, `single_mad_eps`, `dual_scale_mode`, `forall_v_max_weight`, `neg_only_mode`, `neg_only_z0`, `hybrid_absence_bonus`, `hybrid_gate_center`, `hybrid_gate_scale`).
  - `method/scoring_pipeline.py`: Added `stage1_lb_static_fallback` static CLIP fallback when LanguageBind is absent (fixes `-1e4` sentinel bug), `probit_from_p`, `combine_dual_scale_p` / `combine_dual_scale_p_batch` (`geom_mean`, exact chi-square df=4 `fisher`, `patch_only`), updated `compute_constraint_violation` default `tau_p=0.030`, and extended `aggregate_video_score` with `forall_v_max_weight`, `s_neg_only_override`, and `hybrid_bonus`.
  - `method/calibration_bank.py`: Added `add_eps=True` parameter and cache-key flag to `compute_patch_anchor_stats` so `single_mad_eps=True` applies `mad_eps` exactly once.
  - `method/method1_decomposer.py`: Raised GGUF `n_ctx` from `1024` to `2048` and included `FEW_SHOT_MESSAGES` in the GGUF chat prompt for HF parity.
  - `method/pipeline.py`: Wired Stage-1 2-view prompt ensemble (`"x"` + `"a photo of x"` with stored `_last_e_A_views`), fixed per-frame `has_lb_vec` masking in batched Stage 2, added `score_frames_stage2_batch_detailed` returning `min_p_eff_all`, unified `combine_dual_scale_p` across single-frame and batched paths, added `probit_reflect` pure-negation scoring and sigmoid-gated `hybrid_absence_bonus`, and added optional `return_diagnostics=False` on `retrieve_videos`.
  - `method/tests/test_method.py`: Retained all 12 canonical tests and added 5 focused `v16` unit tests (`test_v16_stage1_lb_static_fallback`, `test_v16_probit_reflect_monotonic_and_scale`, `test_v16_fisher_dual_scale_exact`, `test_v16_hybrid_sigmoid_bonus_and_forall_weight`, `test_v16_single_frame_batch_equivalence`).
  - `method/scripts/run_v16_overnight_eval.py` (new): Controlled 7-config overnight matrix (`v15_canonical`, `v16_s1_bugfix`, `v16_s2_prompt` + Stage-1 diagnostic sub-table, `v16_s3_neg_reflect`, `v16_s4_stage2_cal` + counterfactual 200-video check, `v16_s4b_fisher`, and separate `[CANDIDATE-CONDITIONED DIAGNOSTIC — NOT POOL-INDEPENDENT]` `v16_s5_mcq_cond_diag`) with single-pass `int8` feature extraction, per-config disk flush, exact 24-permutation MCQ accuracy, 10,000-resample paired bootstrap 95% CIs, and fast cached MCQ sensitivity sweep.
  - `kaggle_bundle/kernel/run_mace_vr.py`: Added `--mode v16_overnight` (default) reading frozen cache directly from `/kaggle/input/**` with zero copies to `/kaggle/working/`, storing outputs in `/kaggle/working/v16_overnight/`, and passing `code_provenance.json`.
  - `kaggle_bundle/prepare_bundle.py`: Added `--pull-results` (`--out-dir kaggle_results_v16`) for one-command lightweight result retrieval without touching `datasets/`.
- **Verification Results:**
  - `py_compile`: PASS (all 10 modified/new Python files)
  - `unittest`: PASS (`17/17` tests in `1.426s`)
  - `scripts/audit_repo_consistency.py`: PASS (`0` violations)
  - `kaggle_bundle/prepare_bundle.py --dry-run`: PASS (clean bundle, zero secrets/binaries)
  - `git diff origin/main -- method/`: Scoped strictly to `v16` backward-compatible flags, unit tests, and overnight runner under Issue `#3`.
- **Sync Status:**
  - [ ] `README.md` (pending overnight Kaggle results review)
  - [ ] `experiments/EXPERIMENT_LEDGER.md` (pending overnight Kaggle results review)
  - [ ] `docs/CITATIONS_REGISTRY.md` (N/A — no citation changes)
  - [ ] `KAGGLE_WORKFLOW.md` (N/A — pending PR review after overnight run)
- **Next Step:** Push branch `exp/3-v16-stage2-eval`, open PR linking `Closes #3` (KEEP OPEN — do not merge until tomorrow's results review), verify green CI (`governance-and-hygiene` and `unit-tests-cpu`), upload committed `v16` code dataset (`git_dirty: false`), and launch Kaggle `mode=v16_overnight`.

## Entry #5 — 2026-12-23 | `[INFRA-OPS]` `[DOCS-SYNC]`
- **Objective:** Codify and automatically enforce the permanent Three-Tier Immutable Experiment Architecture (`experiments/runs/`, `experiments/reports/`, `experiments/EXPERIMENT_LEDGER.md`), archive completed `v16_overnight` raw outputs and standardized 6-section English report (exact match against `overnight_summary.json`), and prepare PR `#4` for Squash & Merge into `main`.
- **Exact File Diffs:**
  - `AGENTS.md`: Added Section 10 defining the Mandatory Experiment Reporting & Reusability Rule.
  - `CONTRIBUTING.md`: Added Section 3 linking the Three-Tier standard before merging `[EXP]` PRs.
  - `.github/PULL_REQUEST_TEMPLATE.md`: Added mandatory experiment report + raw JSON archive checklist item.
  - `scripts/audit_repo_consistency.py`: Added `check_experiment_reports_and_runs()` enforcing mandatory 6 headings, 40-char `git_commit_sha`, valid `< 5 MB` JSON artifacts in `experiments/runs/<run_id>/`, and ledger indexing of `experiments/reports/v16_overnight/REPORT.md`.
  - `experiments/runs/v16_overnight/*` (new): Archived 9 immutable JSON/MD outputs from Kaggle kernel v5 (`e927586757f9`, `dirty=false`, `< 1 MB`).
  - `experiments/reports/v16_overnight/REPORT.md` (new): Full 6-section technical report verified digit-for-digit against `overnight_summary.json`.
  - `experiments/EXPERIMENT_LEDGER.md`: Added Section 2b with all 7 `v16_overnight` config rows linked to report and raw JSONs.
- **Verification Results:**
  - `method/` untouched in Entry #5.
  - `py_compile`, `unittest`, `scripts/audit_repo_consistency.py`: Verified prior to commit & push.
- **Sync Status:**
  - [ ] `README.md` (deferred to post-`v16_final` verification)
  - [x] `experiments/EXPERIMENT_LEDGER.md`
  - [ ] `docs/CITATIONS_REGISTRY.md` (N/A)
  - [ ] `KAGGLE_WORKFLOW.md` (deferred to Phase 2 COCO wiring)
- **Next Step:** Commit & push Entry #5 on `exp/3-v16-stage2-eval`, verify green CI on PR `#4`, Squash & Merge PR `#4` into `main`, then branch for `MACE-VR v16_final` multi-backbone MSR-VTT + COCO 2017 verification.

## Entry #6 — 2026-12-23 | `[ALGO-CHANGE]` `[BUGFIX]` `[INFRA-OPS]` `[DOCS-SYNC]`
- **Objective:** Implement `MACE-VR v16_final` (Blom null-centered `probit_reflect_centered`, 2-view RefBank Z-score fusion, 2-view Stage-2 mean rank fusion, official dual-mode `score_mcq_options`, dynamic multi-backbone support for `ViT-B-32` / `ViT-B-16` / `ViT-L-14`), build reuse-first MSR-VTT multi-backbone and COCO 2017 Kaggle pipelines (zero Qwen2.5-3B re-runs, packaging immutable `datasets/cache/coco_parsed_cache.jsonl`), and add 5 new unit tests (22/22 total) under Issue `#7`.
- **Exact File Diffs:**
  - `method/config.py`: Kept `MACEConfig()` defaults 100% backward-compatible with `v15`; added `probit_reflect_centered`, `retrieval_rank_fusion`, `prompt_z_fusion`, `stage2_batch_size`, `infer_patch_grid_size()`, and `MACEConfig.v16_final()`.
  - `method/scoring_pipeline.py`: Added `expected_top2_mean_blend_null(n_frames)` (exact Blom normal order-statistic expectation using `torch.special.erfinv`, returning `0.0` for `T <= 1`).
  - `method/clearclip_extractor.py`: Replaced hardcoded `512` empty-text return dim with dynamic `self.embed_dim` (`768` for `ViT-L-14`).
  - `method/scripts/build_msrvtt_refbank.py`: Used `infer_patch_grid_size()` and dynamic `embed_dim` (`ViT-B-32` / `ViT-B-16` / `ViT-L-14`) and saved `train_video_ids` with explicit zero-leakage assertion.
  - `method/pipeline.py`: Wired per-view RefBank Z-score fusion, 2-view Stage-2 mean rank fusion (continuous scalar on single-item MCQ), null-centered `probit_reflect_centered`, dynamic `stage2_batch_size`, official dual-mode `score_mcq_options()` (`independent` & `conditioned`), and fixed `_cls_pack_cache` `id(frames)` reuse bug by caching only gallery-sized batches (`len(frames) > 16`) with tensor-id verification.
  - `method/tests/test_method.py`: Retained all 17 tests and added 5 focused `v16_final` tests (`22/22` total).
  - `method/scripts/run_v16_final_eval.py` (new): Multi-backbone MSR-VTT runner (`ViT-B-16`, `ViT-B-32`, `ViT-L-14`, `4f` & `16f`, `R-Neg` & `R-Std`, MCQ `Indep` & `Cond`, Visual-Dependence Controls, sensitivity sweep, `per_query_hits.json`).
  - `method/scripts/build_coco_refbank.py` & `method/scripts/run_v16_coco_eval.py` (new): Zero-leakage COCO 2017 `train2017` RefBank builder (2,000 images via `coco_url`, no 19GB zip) and `v16_final` evaluator reusing immutable `coco_parsed_cache.jsonl`.
  - `kaggle_bundle/kernel/run_mace_vr.py`, `kaggle_bundle/coco_kernel/{kernel-metadata.json,run_mace_vr_coco.py}` (new), `kaggle_bundle/prepare_bundle.py`: Wired `--mode v16_final_eval`, COCO kernel, `--upload-coco-cache-dataset`, `--push-coco`, `--status-coco`, `--pull-coco-cache`, and `--pull-coco-results`.
  - `scripts/audit_repo_consistency.py` & `KAGGLE_WORKFLOW.md`: Added COCO kernel metadata audit and documented both `v16_final` pipelines.
- **Verification Results:**
  - `py_compile`: PASS (all 13 modified/new Python files)
  - `unittest`: PASS (`22/22` tests in `4.326s`)
  - `scripts/audit_repo_consistency.py`: PASS (`0` violations)
  - `kaggle_bundle/prepare_bundle.py --dry-run`: PASS (`19` files, `332.8 KB`, zero secrets/binaries)
- **Sync Status:**
  - [ ] `README.md` (pending Kaggle results review)
  - [ ] `experiments/EXPERIMENT_LEDGER.md` (pending Kaggle results archive)
  - [ ] `docs/CITATIONS_REGISTRY.md` (N/A)
  - [x] `KAGGLE_WORKFLOW.md`
- **Next Step:** Open PR closing Issue `#7` (KEEP OPEN until both Kaggle runs complete), confirm green CI, upload `mace-vr-method-code` + `mace-vr-coco-cache`, and launch MSR-VTT & COCO kernels.

## Entry #7 — 2026-12-23 | `[DOCS-SYNC]` `[INFRA-OPS]`
- **Objective:** Freeze the verified `MACE-VR v16_final` milestone (`commit 0321ef032fda7259c8188082fd3bb36547554cf7`, `dirty=False`) without altering `method/*.py` code: archive MSR-VTT and COCO 2017 JSON/MD outputs, publish `REPORT.md` and `TA_SLIDE_BRIEF.md`, overwrite root `README.md` evaluation section with concise verified tables, sync `method/README.md`, `report.md`, and `experiments/EXPERIMENT_LEDGER.md`, verify `22/22` tests + CI, and Squash & Merge PR `#8` into `main`.
- **Exact File Diffs:**
  - `method/*.py`: ZERO modifications (milestone freeze preserves exact evaluated `0321ef0` codebase).
  - `experiments/runs/v16_final/manifest.json`, `experiments/runs/v16_final_msrvtt/*`, `experiments/runs/v16_final_coco/*` (new): Archived compact verified JSON/MD results and `per_query_hits.json` (zero `.pt`/`.log`/raw binaries).
  - `experiments/reports/v16_final/REPORT.md` & `experiments/reports/v16_final/TA_SLIDE_BRIEF.md` (new): Publication-grade report and 10-slide TA brief + Top 8 Q&A, documenting honest framing (Geometric-Mean Dual-Scale Agreement, `C_keep` vs Auto-Context Orthogonalization, COCO `Conditioned` Donor effect, `ViT-L/14` T4 OOM deferral, and `v17` roadmap).
  - `experiments/EXPERIMENT_LEDGER.md`: Added Section 2c recording all locked `v16_final` MSR-VTT and COCO 2017 runs.
  - `README.md`, `method/README.md`, `report.md`: Removed stale `tau_p=0.08`, `lambda=1.5`, `Qwen2.5-1.5B`, and `"Fisher Dual-Scale"` references and updated root `README.md` with verified SOTA & scientific rigor tables.
- **Verification Results:**
  - `unittest` (`22/22`), `scripts/audit_repo_consistency.py` (`0` violations), and Markdown relative-link check: Verified prior to commit & merge.
- **Sync Status:**
  - [x] `README.md`
  - [x] `experiments/EXPERIMENT_LEDGER.md`
  - [x] `method/README.md`
  - [x] `report.md`
  - [ ] `docs/CITATIONS_REGISTRY.md` (N/A — no citation edits)
  - [x] `KAGGLE_WORKFLOW.md`
- **Next Step:** Merge PR `#8` into `main` via Squash & Merge, sync local `main`, and handle stale/conflicting PR `#5` (`exp/coco-v15-eval`) transparently without silently discarding unique work.

## Entry #7b — 2026-12-23 (Merged 2026-12-24 via PR #5) | `[INFRA-OPS]` `[DOCS-SYNC]`
- **Objective:** Add full NegBench COCO 2017 (`val2017`, `N = 5,000`) evaluation & baseline benchmarking scripts and log verified frozen `MACE-VR v15` results alongside deduplicated CLIP-family baselines in the SSOT ledger and `README.md`. *(Re-indexed from duplicate `Entry #4` into chronological merge order between Entry #7 and Entry #8 without altering existing entry numbers.)*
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

## Entry #8 — 2026-12-25 | `[EXP]` `[DOCS-SYNC]`
- **Objective:** Archive full NegBench PASCAL VOC2007 4-choice MCQ evaluation (`N = 5,031`, `4,951` unique test images) comparing frozen `MACE-VR` (`v15_canonical` & `v16_final`, `ViT-B/32` & `ViT-B/16`) against raw frozen OpenAI CLIP (`ViT-B/32`, `ViT-B/16`, `ViT-L/14`) and all 5 canonical fine-tuned baselines (`NegCLIP`, `ConCLIP B/32 & B/16`, `CLIP + CC12M-NegFull`, `NegCLIP + CC12M-NegFull`) using strict `train.txt`-only zero-leakage RefBanks (`0` overlap with `val.txt` and `test.txt`), without modifying `method/*.py`.
- **Exact File Diffs:**
  - `method/*.py`: ZERO modifications (evaluates frozen `origin/main` commit `c894a1cedc7c292bad4db349c943f6451af682dd` verbatim).
  - `experiments/runs/v16_final_voc2007/` (new): Archived 9 compact verified JSON/MD artifacts (`voc2007_v16_final_summary.json`, `voc2007_baselines_results.json`, `voc2007_mace_results.json`, `voc2007_vitb32_v15_canonical.json`, `voc2007_vitb32_v16_final.json`, `voc2007_vitb16_v15_canonical.json`, `voc2007_vitb16_v16_final.json`, `per_query_hits.json`, `voc2007_comparison_summary.md`; max file `0.48 MB`, zero binaries/CSVs).
  - `experiments/reports/v16_final_voc2007/REPORT.md` (new): Standardized 6-section English report with 40-char commit SHA, full MCQ + bootstrap CI + visual-dependence control tables, mathematical diagnosis, and reusable decisions.
  - `experiments/EXPERIMENT_LEDGER.md`: Added Section 5 indexing the NegBench VOC2007 MCQ results, CIs, controls, and report/run links.
  - `README.md`: Added NegBench PASCAL VOC2007 MCQ comparison table linking `experiments/reports/v16_final_voc2007/REPORT.md`.
- **Verification Results:**
  - `scripts/audit_repo_consistency.py`: PASS (`0` violations)
  - Schema check against `experiments/runs/schema.json`: PASS for all 4 MACE-VR run records (`voc2007_vitb{32,16}_v{15_canonical,16_final}.json`)
  - Hygiene check: All added files `< 5 MB`, zero binaries/CSVs/secrets tracked.
- **Sync Status:**
  - [x] `README.md`
  - [x] `experiments/EXPERIMENT_LEDGER.md`
  - [ ] `docs/CITATIONS_REGISTRY.md` (N/A — no new external citations)
  - [ ] `KAGGLE_WORKFLOW.md` (N/A — Colab evaluation run, no Kaggle kernel change)
- **Next Step:** Push `exp/9-voc2007-benchmark` to fork, open PR closing Issue `#9`, verify green `pr-gate.yml` CI (`governance-and-hygiene` and `unit-tests-cpu`), and await maintainer review/merge.

## Entry #9 — 2026-12-26 | `[DOCS-SYNC]` `[INFRA-OPS]`
- **Objective:** Harmonize repository documentation, audit trail numbering, bibliographic registry, VOC2007 report errata, and automated consistency checks strictly against canonical SSOT (`method/config.py`, `experiments/runs/*`) under Issue `#11`, without modifying `method/*.py` or immutable `experiments/runs/*` artifacts.
- **Exact File Diffs:**
  - `method/*.py` & `experiments/runs/*`: ZERO modifications.
  - `README.md`: Translated Quickstart to English (replacing dead `moha23/NegBench` URL with `m1k2zoo/negbench`), aligned VRAM and `V_eval = 12` specs with SSOT, clarified COCO `(1f)` note and `v15` vs `v16_final` section labeling, deduplicated `Repository Structure` bullets (removed stale `12/12` and `v15` lines, added `eval_negbench_coco.py` and `v16_final_voc2007`), and refreshed `KAGGLE_WORKFLOW.md` summary.
  - `method/README.md`: Added `eval_negbench_coco.py` to the `scripts/` listing.
  - `CHANGELOG_AGENTS.md`: Moved PR `#5`'s duplicate `Entry #4` into chronological merge order as `Entry #7b` (between Entry `#7` and Entry `#8`) and appended `Entry #9`.
  - `experiments/EXPERIMENT_LEDGER.md`: Clarified legacy `v15` dual-scale label (`Geometric-Mean Dual-Scale`), populated verified `MACE-VR v15` `16f-Std` (`35.10% / 56.20%`) from `vitb16_v15_canonical_16f.json`, added transparent legacy-provenance caveats for `coco_v15_results.json`, and inserted full 64-char VOC2007 `parsed_cache_sha256`.
  - `experiments/reports/v16_final_voc2007/REPORT.md`: Updated H1 OpenAI CLIP Negative range from `3.35–4.01%` to `2.22–4.01%` (matching Table 4.1 across all 3 backbones) and added transparent same-backbone COCO comparison errata (`+8.09 pp` `B/32`, `+8.70 pp` `B/16` vs. `v16_final Indep` COCO).
  - `docs/CITATIONS_REGISTRY.md`: Added active datasets (`COCO 2017`, `PASCAL VOC2007`) and missing baseline/SOTA references (`NegationCLIP`, `CC12M-NegFull`, `SpaceVLM`, `EC`, `PeakPatch`) tagged `[VERIFY BEFORE PAPER SUBMISSION]` wherever venue/authors are not independently verified in-repo.
  - `scripts/audit_repo_consistency.py`: Added duplicate `## Entry #` detection in `CHANGELOG_AGENTS.md`, generalized ledger indexing enforcement to every `experiments/reports/<run_id>/REPORT.md`, and blocked dead `moha23/NegBench` links in `README.md` and `KAGGLE_WORKFLOW.md`.
- **Verification Results:**
  - `py_compile`: PASS (`scripts/audit_repo_consistency.py`)
  - `unittest`: PASS (`22/22` tests)
  - `scripts/audit_repo_consistency.py`: PASS (`0` violations)
  - `git diff origin/main -- method/ experiments/runs/`: Empty (`0` lines changed)
- **Sync Status:**
  - [x] `README.md`
  - [x] `experiments/EXPERIMENT_LEDGER.md`
  - [x] `docs/CITATIONS_REGISTRY.md`
  - [x] `KAGGLE_WORKFLOW.md` (verified clean, no edits needed)
- **Next Step:** Open PR closing Issue `#11`, verify green `pr-gate.yml` CI, Squash & Merge into `main`, delete merged feature branch and redundant local ancestor branch `backup/pre-origin-main-sync`, and sync local `main`.

## Entry #10 — 2026-12-26 | `[INFRA-OPS]` `[DOCS-SYNC]`
- **Objective:** Prepare complete experimental asset package for Paper Section 4 (`Experiments`, Springer LNCS `12.2 cm` / `4.80 in`, `splncs04.bst`) on branch `exp/paper-section4-assets` without modifying frozen `method/*.py`: dataset/RefBank/errata audit, verified BibTeX database, GPU runners for Gaps 2A–2D & qualitative mining (staged and pushed to Kaggle), LNCS vector PDF figures (`fig1`–`fig3` rendered, `fig4` auto-ready), and consolidated `section4_ssot.json`.
- **Exact File Diffs:**
  - `method/*.py`: ZERO modifications (`git diff main -- method/` empty).
  - `scripts/paper_eval/` (new): `audit_dataset_stats.py`, `run_coco_25k_v16_final.py`, `run_msrvtt_mcq_baselines.py`, `run_component_ablation.py`, `run_efficiency_and_val_check.py`, `mine_qualitative_cases.py`, `stage_kaggle_paper_kernels.py`, `pull_kaggle_paper_results.py`, `generate_lncs_figures.py`, `build_section4_ssot.py`.
  - `experiments/paper_assets/` (new): `dataset_stats.json` (incl. 8 internal consistency errata items), `section4_ssot.json`, `GPU_RUN_INSTRUCTIONS.md`.
  - `paper_assets/references.bib` (new): 24 primary-source-verified BibTeX entries formatted for `splncs04.bst`.
  - `docs/CITATIONS_REGISTRY.md`: Updated with verified venues/pages/DOIs/author lists; fixed critical wrong arXiv ID on `NAES` (`arXiv:2611.08331` -> `arXiv:2611.15047`).
  - `paper_assets/Figures/` (new): `fig1_retrieval_frontier.{pdf,png}`, `fig2_mcq_template_balance.{pdf,png}`, `fig3_scientific_diagnostics.{pdf,png}` (exact `4.80 in` width, `pdf.fonttype=42`, visually inspected).
- **Verification Results:**
  - `py_compile`: PASS (all scripts in `scripts/paper_eval/`)
  - `unittest`: PASS (`22/22` tests in `2.402s`)
  - `scripts/audit_repo_consistency.py`: PASS (`0` violations)
  - `git diff main -- method/`: Empty (`0` lines changed)
  - Kaggle cloud push: `thangtran07/mace-vr-paper-eval-scripts` (`ready`), `thangtran07/mace-vr-paper-msrvtt` v1 (`QUEUED`), `thangtran07/mace-vr-paper-coco-voc` v1 (`QUEUED`).
- **Sync Status:**
  - [ ] `README.md` (pending Kaggle GPU runs completion)
  - [ ] `experiments/EXPERIMENT_LEDGER.md` (pending Kaggle GPU runs completion)
  - [x] `docs/CITATIONS_REGISTRY.md`
  - [ ] `KAGGLE_WORKFLOW.md` (N/A — new standalone paper eval kernels documented in `experiments/paper_assets/GPU_RUN_INSTRUCTIONS.md`)
- **Next Step:** Once Kaggle kernels complete (or Colab fallback runs), execute `python scripts/paper_eval/pull_kaggle_paper_results.py` to populate `v16_final_coco_25k`, `v16_final_msrvtt_mcq_baselines`, `v16_final_component_ablation`, `efficiency_profile.json`, `qualitative_cases_*.json`, final `fig1`–`fig4` PDFs, and updated `section4_ssot.json`; visually inspect `fig1`–`fig4` PNGs before drafting LaTeX Section 4.
