# EXPERIMENT_LEDGER.md — Canonical Experiment Provenance Ledger

Single Source of Truth for **`MACE-VR 2.0-Frame`** experimental metrics.
All new evaluation runs MUST emit a JSON record conforming to [`experiments/runs/schema.json`](runs/schema.json).

---

## 1. Run Record Schema

See [`experiments/runs/schema.json`](runs/schema.json). Required fields: `run_id`, `date_utc`, `git_commit_or_bundle_hash`, `dataset`, `split_size_N`, `config_snapshot`, `parsed_cache_sha256`, `refbank_sha256`, `refbank_zero_leakage_verified`, `active_modalities`, `metrics`, `peak_vram_gb`, `wall_clock_sec`, `notes`.

---

## 2. Historical Runs — NegBench MSR-VTT ($N = 1,000$)

Transcribed from canonical `origin/main` `README.md` and `RESEARCH_WORKLOG.md` (`[Legacy run — pre-ledger]` provenance):

| `run_id` | Configuration Summary | Stage 1 (`R@1 / R@5 / R@10`) | Stage 2 (`R@1 / R@5 / R@10`) | `UNSAT` | MCQ Overall *(Pos / Hybrid / Neg)* | Kaggle T4 Time |
|---|---|---:|---:|---:|---:|---:|
| `legacy-v6` | `Qwen2.5-1.5B` zero-shot | — | `0.00% / 0.50% / 0.80%` | `27.90%` | `30.30%` *(11.94% / 28.21% / 49.58%)* | — |
| `legacy-v7` | `Qwen2.5-3B` + 4-shot + Guard | — | `0.10% / 0.50% / 0.80%` | `98.60%` | `35.40%` *(34.93% / 26.92% / 43.34%)* | — |
| `legacy-v10` | `Uniform 1s + ClearCLIP 1×1` | `24.40% / 41.90% / 51.90%` | `25.80% / 41.60% / 49.00%` | `0.20%` | `53.10%` *(88.36% / 58.65% / 14.73%)* | — |
| `legacy-v11` | `dHash` + Dual-Scale `2*min` *(confounded)* | `18.70% / 33.70% / 41.50%` | `8.80% / 13.70% / 16.90%` | `0.10%` | `44.80%` *(93.13% / 22.44% / 18.70%)* | — |
| `legacy-v12` | `z_A` centered + `min_t` invariant | `19.70% / 33.90% / 42.20%` | `19.00% / 31.40% / 37.20%` | `0.10%` | `60.40%` *(93.13% / 52.88% / 35.98%)* | Ret `30:44` + MCQ `04:47` |
| `legacy-v13` | `16f` + Top-1/3 Stage 1 | `35.00% / 57.30% / 68.40%` | `31.10% / 51.90% / 63.30%` | `0.00%` | — | `60.9m` |
| `legacy-v14` | Vectorized Stage 2 `int8` | `35.00% / 57.30% / 68.40%` | `31.90% / 53.90% / 64.80%` | `0.00%` | — | `16.2m` |
| `legacy-v15` | `NACLIP` + `AutoOrth` + `Fisher` | `34.90% / 56.80% / 68.20%` | **`34.90% / 56.70% / 68.10%`** | `0.00%` | — | `19.0m` |

**Counterfactual Negation Check (`legacy-v15`, $N = 200$):** `Clean max_V = 0.1921` vs. `Violated max_V = 0.7023`, `ScoreDropRate = 92.00%`.

---

## 3. Fair Same-Frame Baseline Comparison (`4f` vs. `16f`, NegBench MSR-VTT Retrieval, $N = 1,000$)

| Method / Model | Backbone | Tuned Weights? | `4f-Neg` (`R@1 / R@5 / R@10`) | `16f-Neg` (`R@1 / R@5 / R@10`) | `16f-Std` (`R@1 / R@5`) |
|---|---|---:|---:|---:|---:|
| OpenAI CLIP (`openai`) | `ViT-B/32` | No | `23.30% / 47.30% / 57.80%` | `25.20% / 49.10% / 59.10%` | `30.60% / 52.00%` |
| OpenAI CLIP (`openai`) | `ViT-B/16` | No | `28.00% / 49.90% / 60.30%` | `28.80% / 50.20% / 60.70%` | `34.00% / 54.80%` |
| OpenAI CLIP (`openai`) | `ViT-L/14` | No | `29.50% / 52.70% / 61.90%` | `29.60% / 53.10% / 62.70%` | `34.40% / 59.30%` |
| ConCLIP (`jaisidhsingh/conclip`) | `ViT-B/32` | Yes | `24.00% / 45.70% / 55.50%` | `25.60% / 46.60% / 56.00%` | `31.80% / 55.30%` |
| ConCLIP (`jaisidhsingh/conclip`) | `ViT-B/16` | Yes | `27.80% / 50.70% / 59.60%` | `29.10% / 50.70% / 59.70%` | `34.10% / 56.30%` |
| CLIP + CC12M-NegFull | `ViT-B/32` | Yes (~70M) | `25.70% / 48.30% / 57.70%` | `27.00% / 49.90% / 59.90%` | `28.70% / 52.70%` |
| NegCLIP + CC12M-NegFull | `ViT-B/32` | Yes (~70M) | `29.70% / 54.70% / 63.90%` | `29.50% / 55.80% / 64.20%` | `33.70% / 57.20%` |
| NegCLIP | `ViT-B/32` | Yes | `30.40% / 53.90% / 65.00%` | `32.20% / 56.00% / 65.10%` | `34.10% / 58.50%` |
| **`MACE-VR v15` (Ours)** | **`ViT-B/16`** | **No (Frozen)** | — | **`34.90% / 56.70% / 68.10%`** | — |
