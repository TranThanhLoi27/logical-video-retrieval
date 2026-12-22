# KAGGLE_WORKFLOW.md — Standardized Kaggle Pass-1 Preprocessing & Local Cache Sync

All heavy raw data downloads, LLM pre-parsing, and RefBank indexing run on Kaggle GPU (`T4 / P100`).
Only compact preprocessed cache artifacts are pulled back to the local Windows machine (into gitignored `datasets/`).

---

## Step 1 — Commit, Upload Canonical `method/` & Push Pass 1 (`mode=preprocess`)

> **Version Reproducibility Rule:** Always commit tracked changes **before** running `--upload-dataset` so `code_provenance.json` records `git_dirty: false`, the exact `git_commit_sha`, and deterministic `method_bundle_sha256`. Never copy `method/` into result or cache directories; reproduce any past run via `git checkout <git_commit_sha>`.

```powershell
# Verify consistency and inspect bundle + code_provenance.json preview
python scripts/audit_repo_consistency.py
python kaggle_bundle/prepare_bundle.py --dry-run

# Stage & upload canonical origin/main method/ + code_provenance.json + verified NegBench CSVs
# as thangtran07/mace-vr-method-code
python kaggle_bundle/prepare_bundle.py --upload-dataset

# Push Pass-1 preprocessing kernel (thangtran07/mace-vr-negbench-msrvtt)
python kaggle_bundle/prepare_bundle.py --push

# Monitor status until complete
python kaggle_bundle/prepare_bundle.py --status
```

What Pass 1 ([`kaggle_bundle/kernel/run_mace_vr.py`](kaggle_bundle/kernel/run_mace_vr.py)) does:
1. Mounts/extracts `method/` strictly into `/tmp/mace_code/method/` (never into `/kaggle/working/`).
2. Loads `code_provenance.json` from the mounted code dataset (or hashes `/tmp/mace_code/method/` live as fallback) and embeds it in `preprocess_summary.json` and `metrics.json`.
3. Installs missing packages from `method/requirements.txt`, downloads NLTK resources (`wordnet`, `omw-1.4`, `averaged_perceptron_tagger`, `averaged_perceptron_tagger_eng`), and runs `python -m unittest method/tests/test_method.py -v` before downloading datasets.
4. Loads the two NegBench MSR-VTT CSVs directly from `/kaggle/input/**` (bundled inside `thangtran07/mace-vr-method-code/negbench_csvs/`; falls back to official Google Drive IDs from `m1k2zoo/negbench/datasets.md` if unmounted).
5. Downloads `MSRVTT_Videos.zip` strictly into `/tmp/mace_raw/`, flattens `.mp4` files into `/tmp/mace_raw/msrvtt/video/`, and deletes `MSRVTT_Videos.zip` immediately.
6. Runs `python -m method.scripts.preparse_queries --batch-size 16` and `python -m method.scripts.build_msrvtt_refbank --num-clips 2000 --device cuda` in isolated subprocesses so GPU VRAM is released cleanly between stages.
7. Writes `/kaggle/working/mace_cache/` containing:
   - `parsed_cache.jsonl`
   - `msrvtt_refbank.pt`
   - `negbench_csvs/msr_vtt_retrieval_rephrased_llama.csv`
   - `negbench_csvs/msr_vtt_mcq_rephrased_llama.csv`
   - `preprocess_summary.json` (includes `code_provenance`, SHA-256 digests, sizes in MB, parse/RefBank stats, stage timings, peak VRAM)

---

## Step 2 — Cloud Freeze for Fast Future Kaggle Runs

Once Pass 1 completes on Kaggle:
1. Open the finished run of `thangtran07/mace-vr-negbench-msrvtt` → **Output** tab.
2. Click **New Dataset** to freeze `mace_cache/` as a private Kaggle dataset.
3. Attach that dataset slug in [`kaggle_bundle/kernel/kernel-metadata.json`](kaggle_bundle/kernel/kernel-metadata.json) for future `--mode eval` / `--mode full` runs without re-parsing or rebuilding `RefBank`.

---

## Step 3 — Pull & Verify Standardized Local Cache (`--pull-cache`)

```powershell
python kaggle_bundle/prepare_bundle.py --pull-cache
```

This command downloads Kaggle outputs into `.tmp_kaggle_pull/`, verifies every artifact's SHA-256 checksum against `preprocess_summary.json`, rejects any raw `.mp4` or `.zip` files, installs each file into its exact canonical local path (all gitignored), and deletes `.tmp_kaggle_pull/`:
- `datasets/cache/parsed_cache.jsonl`
- `datasets/cache/msrvtt_refbank.pt`
- `datasets/cache/preprocess_summary.json`
- `datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv`
- `datasets/negbench/data/evaluation data/videos/msr_vtt_mcq_rephrased_llama.csv`
