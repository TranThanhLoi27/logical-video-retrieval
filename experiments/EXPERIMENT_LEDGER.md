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
| `legacy-v15` | `NACLIP` + `AutoOrth` + `GeomMean` *(labeled "Fisher" in legacy logs)* | `34.90% / 56.80% / 68.20%` | **`34.90% / 56.70% / 68.10%`** | `0.00%` | — | `19.0m` |

**Counterfactual Negation Check (`legacy-v15`, $N = 200$):** `Clean max_V = 0.1921` vs. `Violated max_V = 0.7023`, `ScoreDropRate = 92.00%`.

---

## 2b. Controlled Ledger Runs — `v16_overnight` (NegBench MSR-VTT, `N = 1,000`, `ViT-B/16` `16f`)

- **Full Report:** [`experiments/reports/v16_overnight/REPORT.md`](reports/v16_overnight/REPORT.md)
- **Raw Immutable JSON:** [`experiments/runs/v16_overnight/`](runs/v16_overnight/) (`commit=e927586757f9`, `dirty=false`, Kaggle kernel `thangtran07/mace-vr-negbench-msrvtt` v5)

| `run_id` / Config | Stage 1 (`R@1 / R@5 / R@10`) | Stage 2 (`R@1 / R@5 / R@10`) | `R@200` | `UNSAT` | MCQ `Perm24` *(Pos / Hybrid / Neg)* | Report & Raw |
|---|---|---:|---:|---:|---:|---|
| `v16_overnight / v15_canonical` | `34.9 / 56.8 / 68.2` | `34.9 / 56.7 / 68.1` | `96.6` | `0.0%` | `70.4` *(84.18 / 66.67 / 60.62)* | [REPORT](reports/v16_overnight/REPORT.md) · [JSON](runs/v16_overnight/v15_canonical.json) |
| `v16_overnight / v16_s1_bugfix` | `34.9 / 56.8 / 68.2` | `34.9 / 56.7 / 68.1` | `96.6` | `0.0%` | `70.4` *(84.18 / 66.67 / 60.62)* | [REPORT](reports/v16_overnight/REPORT.md) · [JSON](runs/v16_overnight/v16_s1_bugfix.json) |
| `v16_overnight / v16_s2_prompt` | `35.5 / 58.0 / 69.2` | `35.5 / 58.3 / 68.9` | `96.9` | `0.0%` | **`71.6`** *(85.97 / 67.95 / 61.19)* | [REPORT](reports/v16_overnight/REPORT.md) · [JSON](runs/v16_overnight/v16_s2_prompt.json) |
| `v16_overnight / v16_s3_neg_reflect` | `35.5 / 58.0 / 69.2` | `35.5 / 58.3 / 68.9` | `96.9` | `0.0%` | `71.2` *(90.45 / 71.79 / 52.41)* | [REPORT](reports/v16_overnight/REPORT.md) · [JSON](runs/v16_overnight/v16_s3_neg_reflect.json) |
| `v16_overnight / v16_s4_stage2_cal` | `35.5 / 58.0 / 69.2` | **`35.9 / 58.4 / 68.5`** | `96.9` | `0.0%` | `70.6` *(90.15 / 70.83 / 51.84)* | [REPORT](reports/v16_overnight/REPORT.md) · [JSON](runs/v16_overnight/v16_s4_stage2_cal.json) |
| `v16_overnight / v16_s4b_fisher` | `35.5 / 58.0 / 69.2` | `35.7 / 57.9 / 68.3` | `96.9` | `0.0%` | `69.7` *(90.75 / 69.87 / 49.58)* | [REPORT](reports/v16_overnight/REPORT.md) · [JSON](runs/v16_overnight/v16_s4b_fisher.json) |
| `v16_overnight / v16_s5_mcq_cond_diag` *(diag)* | — | — | — | — | `79.1` (`neg_only`) / **`80.5`** (`all_opt`) | [REPORT](reports/v16_overnight/REPORT.md) · [JSON](runs/v16_overnight/v16_s5_mcq_cond_diag.json) |

*Stage-1 `two_view_mean_rank_fusion` diagnostic on `v16_s2_prompt`: **`R@1 = 37.1%`**, `R@5 = 58.2%`, `R@10 = 69.1%`, `R@200 = 96.8%`.*

---

## 2c. Frozen Milestone Runs — `v16_final` (MSR-VTT Multi-Backbone & COCO 2017)

- **Milestone Report:** [`experiments/reports/v16_final/REPORT.md`](reports/v16_final/REPORT.md) | **TA Slide Brief:** [`experiments/reports/v16_final/TA_SLIDE_BRIEF.md`](reports/v16_final/TA_SLIDE_BRIEF.md)
- **Provenance:** `commit = 0321ef032fda7259c8188082fd3bb36547554cf7`, `git_dirty = false`, `method_bundle_sha256 = 34d6a1737dbf5ac7e9738f3fdb5e3b16933928d7ed4b35f5984422d096821ace`
- **Official Selected Configuration:** **`vitb16_v16_final_balanced`** (`tau_p=0.035`, `lambda_penalty=0.45`, `forall_v_max_weight=0.35`, `neg_only_mode="probit_reflect_centered"`, `neg_only_z0=2.0`, `hybrid_absence_bonus=0.08`, `alpha_steer=0.0`, `dual_scale_mode="geom_mean"`).
- **Deferred Backbone:** `ViT-L/14` (`16x16x768`) deferred to `v17` due to T4 `14.56 GiB` VRAM OOM in `calibration_bank.py:compute_patch_frame_max_null` (`dequantize_int8` allocating `1.10 GiB` with `12.66 GiB` held by PyTorch / frame-count-capped `_int8_gpu_cache`).

### NegBench MSR-VTT (`N = 1,000`) — [`experiments/runs/v16_final_msrvtt/`](runs/v16_final_msrvtt/)

| Config / Frames | Backbone | S1 `R@1 / R@5 / R@10` | S2 `R@1 / R@5 / R@10 / R@200` | `R-Std@1/5/10` | `CF-200` Drop | MCQ `Indep` *(Pos/Hyb/Neg)* | MCQ `Cond(All)` *(Pos/Hyb/Neg)* | `UNSAT` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `vitb16_v15_canonical_16f` (`16f`) | `ViT-B/16` | `34.9 / 56.8 / 68.2` | `34.9 / 56.7 / 68.1 / 96.6` | `35.1 / 56.2 / 67.2` | `92.0%` | `70.4` *(84.18/66.67/60.62)* | — | `0.0%` |
| **`vitb16_v16_final_balanced` (`16f`, Official)** | **`ViT-B/16`** | `35.2 / 57.5 / 69.0` | **`35.4 / 57.4 / 68.5 / 96.8`** | **`36.2 / 57.4 / 68.5`** | **`93.5%`** | **`72.6`** *(85.97/69.87/62.32)* | **`79.7`** *(88.96/76.60/73.65)* | `0.0%` |
| `vitb16_v16_final_balanced` (`4f`) | `ViT-B/16` | `32.4 / 57.1 / 66.9` | `32.7 / 57.2 / 66.9 / 95.7` | `33.5 / 56.4 / 65.8` | — | — | — | `0.0%` |
| `vitb16_v16_final_s4_params` (`16f`) | `ViT-B/16` | `35.2 / 57.5 / 69.0` | `35.4 / 57.4 / 68.7 / 96.8` | `36.2 / 57.4 / 68.5` | `93.0%` | `72.2` *(85.97/68.91/62.04)* | `79.7` *(88.96/76.60/73.65)* | `0.0%` |
| `vitb32_v16_final_balanced` (`16f`) | `ViT-B/32` | `32.3 / 56.5 / 66.9` | `32.1 / 56.6 / 66.5 / 96.6` | `32.1 / 55.7 / 66.8` | `90.0%` | `69.9` *(84.18/64.74/60.91)* | `75.5` *(84.78/74.68/67.42)* | `0.0%` |
| `vitb32_v16_final_balanced` (`4f`) | `ViT-B/32` | `31.0 / 53.7 / 63.0` | **`30.8 / 53.8 / 62.6 / 95.5`** | `29.1 / 51.5 / 63.0` | — | — | — | `0.0%` |

### NegBench COCO 2017 (`val2017`, `5,000` Ret / `5,914` MCQ) — [`experiments/runs/v16_final_coco/`](runs/v16_final_coco/)

*(Zero-leakage RefBanks: `excluded_val2017_count = 5000`, `overlap = 0`, `num_clips = 2000`, `has_real_captions = true`. Cache hit rate: `100.0%` across `5,000` retrieval + `23,656` MCQ options, `0` heuristic misses.)*

| Config | Backbone | S1 `R@1 / R@5 / R@10` | S2 `R@1 / R@5 / R@10 / R@100` | `R-Std@1/5/10` | MCQ `Indep` *(Pos/Hyb/Neg)* | `NegViol↓` (Indep) | MCQ `Cond(All)` *(Pos/Hyb/Neg)* | `UNSAT` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `coco_vitb32_v16_final` | `ViT-B/32` | `29.74 / 54.10 / 65.14` | `29.82 / 54.22 / 65.22 / 95.78` | `29.80 / 54.34 / 66.48` | `68.38` *(77.51/60.34/67.11)* | `32.89%` | `77.60` *(86.81/73.01/72.51)* | `0.52%` |
| `coco_vitb16_v16_final` | `ViT-B/16` | `31.70 / 56.38 / 66.92` | `31.92 / 56.28 / 66.92 / 96.06` | `32.54 / 56.56 / 67.38` | `70.07` *(79.13/63.22/67.59)* | `32.41%` | `78.47` *(86.22/74.65/74.17)* | `0.52%` |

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
| **`MACE-VR v15` (Ours)** | **`ViT-B/16`** | **No (Frozen)** | — | **`34.90% / 56.70% / 68.10%`** | `35.10% / 56.20%` |

---

## 4. NegBench COCO 2017 Image Benchmark (`val2017`, `N = 5,000` images)

Run record: [`experiments/runs/coco_v15_results.json`](runs/coco_v15_results.json) (`run_id = coco-v15-2026-12-23`, zero-leakage `train2017` RefBank of `2,000` images with `captions_train2017.json`, `0%` vision training; identical HF/Drive duplicates of `ConCLIP B/32` and `NegCLIP B/32` merged).

> **Legacy Provenance Note (Immutable Pre-Three-Tier Record):** `coco_v15_results.json` was archived prior to Three-Tier enforcement (`AGENTS.md` §10) and therefore remains immutable with its original fields: short commit hash (`"b896bcb"`), placeholder off-Git cache digests (`"stored-on-drive-pending-hash"`), `wall_clock_sec: 0`, and legacy label `"Fisher-Dual-Scale"` (which denotes **Geometric-Mean Dual-Scale Agreement** `dual_scale_mode="geom_mean"` in `v15`/`v16_final`). For the official frozen **`v16_final`** COCO 2017 run with full 40-char SHA, `per_query_hits.json`, and visual-dependence controls, see Section 2c above.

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

---

## 5. NegBench PASCAL VOC2007 Image MCQ Benchmark (`test.txt`, `N = 5,031`)

- **Full Report:** [`experiments/reports/v16_final_voc2007/REPORT.md`](reports/v16_final_voc2007/REPORT.md)
- **Raw Immutable JSONs:** [`experiments/runs/v16_final_voc2007/`](runs/v16_final_voc2007/) (`commit = c894a1cedc7c292bad4db349c943f6451af682dd`, strict 3-way split: `RefBank = 2,000 / 2,501` strictly from `VOC2007 train.txt` with XML object captions; `val.txt = 2,510` untouched; `test.txt = 4,952` eval; `0` overlap; `parsed_cache_sha256 = b1d42fe91ba89be4923edb5b897433401a52ae00a0f052f73b55050e00c5c389`, `100.0%` coverage).

| Method | Backbone | Fine-tuned? | `Perm24` Indep | Positive (`682`) | Hybrid (`2,228`) | Negative (`2,121`) | `NegViol↓` (Neg) | `NegViol↓` (N+H) | `Cond(All)` Diag |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenAI CLIP (`openai`) | `ViT-B/32` | No (Frozen) | `38.70%` | `82.55%` | `58.93%` | `3.35%` | `96.65%` | `68.18%` | — |
| OpenAI CLIP (`openai`) | `ViT-B/16` | No (Frozen) | `38.14%` | `86.66%` | `55.79%` | `4.01%` | `95.99%` | `69.46%` | — |
| OpenAI CLIP (`openai`) | `ViT-L/14` | No (Frozen) | `39.10%` | `79.18%` | `61.94%` | `2.22%` | `97.78%` | `67.19%` | — |
| NegCLIP (`ICLR 2023`) | `ViT-B/32` | Yes | `31.23%` | `72.58%` | `43.72%` | `4.81%` | `95.19%` | `75.26%` | — |
| ConCLIP (`WACV 2025`) | `ViT-B/32` | Yes | `38.06%` | `24.63%` | `56.69%` | `22.82%` | `77.18%` | `59.83%` | — |
| ConCLIP (`WACV 2025`) | `ViT-B/16` | Yes | `34.90%` | `23.17%` | `55.43%` | `17.11%` | `82.89%` | `63.26%` | — |
| CLIP + CC12M-NegFull (`CVPR 2025`) | `ViT-B/32` | Yes (~70M) | `60.64%` | `85.04%` | `80.25%` | `32.20%` | `67.80%` | `43.18%` | — |
| NegCLIP + CC12M-NegFull (`CVPR 2025`) | `ViT-B/32` | Yes (~70M) | `58.86%` | `90.76%` | `83.98%` | `22.21%` | `77.79%` | `46.15%` | — |
| `MACE-VR v15_canonical` (Ours) | `ViT-B/32` | No (Frozen) | `76.00%` | `75.95%` | `71.59%` | `80.65%` | `19.35%` | `23.99%` | `79.96%` |
| **`MACE-VR v16_final` (Ours)** | **`ViT-B/32`** | **No (Frozen)** | **`76.47%`** | `84.75%` | `78.05%` | `72.14%` | `27.86%` | `24.83%` | `80.22%` |
| `MACE-VR v15_canonical` (Ours) | `ViT-B/16` | No (Frozen) | **`78.92%`** | `80.21%` | `73.70%` | **`83.99%`** | **`16.01%`** | **`21.28%`** | `83.74%` |
| **`MACE-VR v16_final` (Ours)** | **`ViT-B/16`** | **No (Frozen)** | **`78.77%`** | **`90.03%`** | `80.16%` | `73.69%` | `26.31%` | `22.99%` | **`84.24%`** |

*Paired Bootstrap 95% CIs (`10,000` resamples, `seed=42`): `v16_final` vs. raw frozen OpenAI CLIP = **`+37.77 pp` `[+36.20, +39.34]`** (`ViT-B/32`) and **`+40.63 pp` `[+38.96, +42.24]`** (`ViT-B/16`). Visual-Dependence Controls (`N=500`, `v16_final`): `ViT-B/32` Real `78.00%` / Donor `27.88%` / Zero `20.40%` (`Indep`); `ViT-B/16` Real `81.80%` / Donor `29.16%` / Zero `20.40%` (`Indep`).*
