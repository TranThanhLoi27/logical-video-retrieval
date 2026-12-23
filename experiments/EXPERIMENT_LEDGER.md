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

---

## 4. NegBench COCO 2017 Image Benchmark (`val2017`, `N = 5,000` images)

Run record: [`experiments/runs/coco_v15_results.json`](runs/coco_v15_results.json) (`run_id = coco-v15-2026-12-23`, zero-leakage `train2017` RefBank of `2,000` images with `captions_train2017.json`, `0%` vision training; identical HF/Drive duplicates of `ConCLIP B/32` and `NegCLIP B/32` merged).

### 4.1. Retrieval (`25,013` `R-Neg` & `25,014` `R-Std` queries)

| Method | Backbone | Fine-tuned? | `R-Neg@1` | `R-Neg@5` | `R-Neg@10` | `R-Std@1` | `R-Std@5` | `R-Std@10` | `UNSAT` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenAI CLIP (`openai`) | `ViT-B/32` | No | `24.95%` | `47.98%` | `59.43%` | `30.38%` | `54.78%` | `66.11%` | — |
| OpenAI CLIP (`openai`) | `ViT-B/16` | No | `27.07%` | `50.25%` | `61.32%` | `32.67%` | `57.76%` | `68.22%` | — |
| OpenAI CLIP (`openai`) | `ViT-L/14` | No | `29.06%` | `52.32%` | `63.02%` | `35.36%` | `59.98%` | `70.18%` | — |
| ConCLIP (`WACV 2025`) | `ViT-B/32` | Yes | `26.79%` | `51.17%` | `62.56%` | `30.30%` | `55.69%` | `66.99%` | — |
| ConCLIP (`WACV 2025`) | `ViT-B/16` | Yes | `31.37%` | `55.64%` | `66.22%` | `34.16%` | `59.81%` | `70.20%` | — |
| CLIP + CC12M-NegFull (`CVPR 2025`) | `ViT-B/32` | Yes (~70M) | `30.84%` | `55.78%` | `66.57%` | `33.49%` | `58.50%` | `69.20%` | — |
| NegCLIP (`ICLR 2023`, *COCO FT*) | `ViT-B/32` | Yes | `39.88%` | `67.17%` | `77.32%` | `45.30%` | `72.44%` | `81.82%` | — |
| NegCLIP + CC12M-NegFull (*COCO FT*) | `ViT-B/32` | Yes (~70M) | `41.21%` | `68.08%` | `78.24%` | `44.07%` | `71.37%` | `80.89%` | — |
| `MACE-VR v15` (Stage 1) | `ViT-B/32` | No (Frozen) | `30.19%` | `54.94%` | `66.32%` | `31.22%` | `56.25%` | `67.55%` | — |
| **`MACE-VR v15` (Stage 2)** | **`ViT-B/32`** | **No (Frozen)** | **`30.19%`** | **`54.93%`** | **`66.31%`** | **`31.22%`** | **`56.25%`** | **`67.55%`** | `0.45%` |
| `MACE-VR v15` (Stage 1) | `ViT-B/16` | No (Frozen) | `32.31%` | `57.43%` | `67.87%` | `33.51%` | `58.57%` | `69.15%` | — |
| **`MACE-VR v15` (Stage 2)** | **`ViT-B/16`** | **No (Frozen)** | **`32.34%`** | **`57.42%`** | **`67.87%`** | **`33.51%`** | **`58.57%`** | **`69.15%`** | `0.45%` |

### 4.2. MCQ (`4-choice`, `N = 5,914`)

| Method | Backbone | Fine-tuned? | Overall | Positive (`2,032`) | Negative (`1,870`) | Hybrid (`2,012`) | `Neg Violation ↓` |
|---|---|---:|---:|---:|---:|---:|---:|
| OpenAI CLIP (`openai`) | `ViT-B/32` | No | `39.26%` | `69.14%` | `6.84%` | `39.21%` | `76.38%` |
| OpenAI CLIP (`openai`) | `ViT-B/16` | No | `41.61%` | `72.74%` | `10.32%` | `39.26%` | `74.68%` |
| OpenAI CLIP (`openai`) | `ViT-L/14` | No | `37.94%` | `62.30%` | `7.65%` | `41.50%` | `74.81%` |
| ConCLIP (`WACV 2025`) | `ViT-B/32` | Yes | `23.84%` | `14.37%` | `33.48%` | `24.45%` | `71.20%` |
| ConCLIP (`WACV 2025`) | `ViT-B/16` | Yes | `25.50%` | `17.32%` | `30.64%` | `28.98%` | `70.22%` |
| NegCLIP (`ICLR 2023`, *COCO FT*) | `ViT-B/32` | Yes | `26.53%` | `47.24%` | `14.76%` | `16.55%` | `84.31%` |
| CLIP + CC12M-NegFull (`CVPR 2025`) | `ViT-B/32` | Yes (~70M) | `55.01%` | `72.93%` | `33.90%` | `56.51%` | `54.38%` |
| NegCLIP + CC12M-NegFull (*COCO FT*) | `ViT-B/32` | Yes (~70M) | `56.75%` | `80.07%` | `27.97%` | `59.94%` | `55.46%` |
| **`MACE-VR v15` (Ours)** | **`ViT-B/32`** | **No (Frozen)** | **`62.83%`** | `65.75%` | **`75.72%`** | `47.91%` | **`38.69%`** |
| **`MACE-VR v15` (Ours)** | **`ViT-B/16`** | **No (Frozen)** | **`65.47%`** | `69.73%` | **`77.86%`** | `49.65%` | **`36.76%`** |

*Note: `NegCLIP` and `NegCLIP + CC12M-NegFull` are fine-tuned directly on COCO `train2017` (in-domain), which explains their high COCO retrieval scores; however, on NegBench COCO MCQ, frozen `MACE-VR v15` outperforms every evaluated model (`+6.08 pp` B/32 and `+8.72 pp` B/16 over `NegCLIP + CC12M-NegFull`). Verified runtime equivalence check on `ViT-B/16` MCQ: `max diff = 9.81e-08`.*
