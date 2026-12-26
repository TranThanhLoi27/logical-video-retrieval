# MACE-VR 2.0-Frame: Training-Free Logical Video & Frame Retrieval

A training-free framework for open-vocabulary **logical video & frame retrieval with complex negation** on consumer **8 GB GPUs** (`ViT-B/32` full 5k-image cache peak `2.02 GB`; `ViT-B/16` peak `6.90 GB` on T4; `<= 2 GB` byte-budgeted cache cap planned for `v17`).

---

## Architecture Highlights
- **Method 1 — Structured Query Decomposer ([`method/method1_decomposer.py`](method/method1_decomposer.py)):** Uses `Qwen/Qwen2.5-3B-Instruct` (4-shot NegBench prompt) or local GGUF + deterministic double-negation folding + WordNet WSD taxonomic conflict guard + post-parse repair to split raw queries into affirmative anchor $A$ and atomic negative constraints $\{B_k, \mathcal{H}_k, C_k^{\text{keep}}, \mathcal{E}_{\text{lex}}, \text{rel}_k, \text{scope}_k\}$.
- **Multi-Tile Voronoi & ClearCLIP Surgery ([`method/tiling_voronoi.py`](method/tiling_voronoi.py), [`method/clearclip_extractor.py`](method/clearclip_extractor.py)):** Zero-crop multi-tile windowing ($\ge 22.0\%$ overlap) with exact Voronoi patch ownership and residual/FFN-free ClearCLIP $QQ^\top$ $1\times 1$ visual features, aligned `cosine = 1.000` on the `[CLS]` stream with `open_clip`.
- **Stage 1 & Stage 2 Calibration ([`method/calibration_bank.py`](method/calibration_bank.py), [`method/spatial_grounding.py`](method/spatial_grounding.py), [`method/scoring_pipeline.py`](method/scoring_pipeline.py)):** Vectorized Stage 1 Z-score filtering, deduplicated round-robin $V_{\text{eval}} = 12$ frame selection, subject-anchored spatial grounding, non-parametric empirical $p$-value `RefBank` (`int8 + fp16` scale), squared-hinge + Noisy-OR fusion, and `UNSATISFIABLE` gating.

---

## Quickstart: Setup & Reproduction

### 1. Clone & install dependencies
```bash
git clone https://github.com/TranThanhLoi27/logical-video-retrieval.git
cd logical-video-retrieval
pip install -r method/requirements.txt
```

### 2. Run unit tests (CPU-only, no videos/GPU required)
```bash
python -m unittest method/tests/test_method.py -v
```

### 3. Prepare `NegBench` + `MSR-VTT` data
1. Download `MSRVTT_Videos.zip` from HuggingFace (`https://huggingface.co/datasets/friedrichor/MSR-VTT/resolve/main/MSRVTT_Videos.zip`) and extract into `datasets/msrvtt/` (yielding `datasets/msrvtt/video/video*.mp4`).
2. Download the official [NegBench (CVPR 2025)](https://github.com/m1k2zoo/negbench) evaluation CSVs into `datasets/negbench/data/evaluation data/videos/` (`msr_vtt_retrieval_rephrased_llama.csv` and `msr_vtt_mcq_rephrased_llama.csv`).

### 4. Run Method 1 — Offline query decomposition (`Qwen2.5-3B-Instruct`)
Run once offline to parse all queries into `datasets/cache/parsed_cache.jsonl` (downloads WordNet & `Qwen/Qwen2.5-3B-Instruct` from HuggingFace, then frees GPU VRAM):
```bash
python -m method.scripts.preparse_queries \
  --retrieval-csv "datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv" \
  --mcq-csv "datasets/negbench/data/evaluation data/videos/msr_vtt_mcq_rephrased_llama.csv" \
  --out datasets/cache/parsed_cache.jsonl \
  --model Qwen/Qwen2.5-3B-Instruct \
  --batch-size 32
```

### 5. Build zero-leakage `Calibration RefBank` (2,000 non-test videos)
```bash
python -m method.scripts.build_msrvtt_refbank \
  --video-dir datasets/msrvtt/video \
  --test-csv "datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv" \
  --out datasets/cache/msrvtt_refbank.pt \
  --num-clips 2000 \
  --device cuda
```

### 6. Run `NegBench MSR-VTT` evaluation (Retrieval & MCQ)
```bash
# Retrieval (1,000 videos)
python -m method.scripts.eval_negbench_msrvtt \
  --task retrieval \
  --video-dir datasets/msrvtt/video \
  --csv "datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv" \
  --refbank datasets/cache/msrvtt_refbank.pt \
  --parsed-cache datasets/cache/parsed_cache.jsonl \
  --device cuda

# 4-choice MCQ (1,000 videos)
python -m method.scripts.eval_negbench_msrvtt \
  --task mcq \
  --video-dir datasets/msrvtt/video \
  --csv "datasets/negbench/data/evaluation data/videos/msr_vtt_mcq_rephrased_llama.csv" \
  --refbank datasets/cache/msrvtt_refbank.pt \
  --parsed-cache datasets/cache/parsed_cache.jsonl \
  --device cuda
```
*Note:*
- If you skip Step 4, pass `--hf-model Qwen/Qwen2.5-3B-Instruct` directly into `eval_negbench_msrvtt`.
- Starting in **`v16_final`** (`MACEConfig.v16_final()`), the recommended configuration enables **NACLIP $3\times 3$ spatial smoothing**, **Auto-Context Orthogonalization** (`e_b ⊥ e_A`), **Geometric-Mean Dual-Scale Agreement** (`dual_scale_mode="geom_mean"`), **Blom null-centered `probit_reflect_centered`**, **2-view RefBank Z-score fusion**, and **2-view Stage-2 mean rank fusion** (`alpha_steer=0.0`, `tau_p=0.035`, `lambda_penalty=0.45`, `forall_v_max_weight=0.35`, `hybrid_absence_bonus=0.08`). Canonical `MACEConfig()` defaults remain backward-compatible with `v15`.

### One-Click Kaggle GPU Pipelines (`T4 / P100`)
- **MSR-VTT multi-backbone (`v16_final`):** [`kaggle_bundle/kernel/run_mace_vr.py`](kaggle_bundle/kernel/run_mace_vr.py) (`--mode v16_final_eval`)
- **COCO 2017 (`v16_final`, zero Qwen2.5 runtime):** [`kaggle_bundle/coco_kernel/run_mace_vr_coco.py`](kaggle_bundle/coco_kernel/run_mace_vr_coco.py) (`--mode coco_v16_eval`)
- **4-frame vs 16-frame baseline runner:** [`kaggle_bundle/baselines_kernel/run_baselines.py`](kaggle_bundle/baselines_kernel/run_baselines.py)

---

## Verified Evaluation Results — `MACE-VR v16_final` (`commit 0321ef0`, `dirty=False`)

> **Key Highlights (`0` trained CLIP params, GPU `<= 8 GB`):**
> - **Training-Free & Zero-Leakage:** Frozen OpenAI CLIP + NACLIP patch smoothing + Zero-Leakage Empirical RefBank (`overlap = 0`, `2,000` train clips/images) + **Geometric-Mean Dual-Scale Agreement** + `Qwen/Qwen2.5-3B-Instruct` query decomposition (`100.0%` cache hit rate, `0` heuristic misses).
> - **SOTA on Fully-OOD Video Negation Retrieval (MSR-VTT):** On apples-to-apples **`ViT-B/32 (4f)`**, achieves **`30.8% R@1 / 53.8% R@5`**, surpassing CLIP (`23.8%`), CoN-CLIP (`23.3%`), NegCLIP (`28.0%`), CLIP+NegFull (`28.4%`), PeakPatch OOD (`29.1%`), and NegationCLIP (`29.3%`). Scales to **`35.4% R@1 / 57.4% R@5`** on **`ViT-B/16 (16f)`**.
> - **Zero Catastrophic Forgetting:** Preserves/improves standard affirmative retrieval (`R-Std@1`: `29.80%` vs `R-Neg@1: 29.82%` on COCO `ViT-B/32`; `36.2%` on MSR-VTT `ViT-B/16`).
> - **Competitive Negation MCQ with Verified Visual Grounding:** **`77.60%`** (`ViT-B/32`) / **`78.47%`** (`ViT-B/16`) Conditioned on COCO (near NAES `78.7%`) and **`79.7%`** on MSR-VTT, with exact **`0.00%` permutation drift (`perm24`)** and **`24.6–24.7%` Donor random-chance baseline** in Independent mode.

### Table 1 — Negation Retrieval SOTA Comparison (`COCO 2017` `N=5,000` & `MSR-VTT` `N=1,000`)

| Method | Venue | Type | Train Params | Setting | COCO R@1 | COCO R@5 | MSR-VTT R@1 | MSR-VTT R@5 |
|---|---|---|---:|---|---:|---:|---:|---:|
| *Same Backbone: OpenAI CLIP `ViT-B/32` — In-Domain (COCO-Trained)* | | | | | | | | |
| OpenAI CLIP (`ViT-B/32`) | ICML'21 | Zero-shot | 0 | OOD | 25.0 | 47.9 | 23.8 | 45.9 |
| NegCLIP | ICLR'23 | Fine-tuned | 151M | Train COCO | 41.0 | 68.6 | 28.0 | 50.2 |
| NegationCLIP | ICCV'25 | Fine-tuned | 151M | Train COCO | 38.6 | 65.8 | 29.3 | 53.8 |
| NegCLIP + NegFull | CVPR'25 | Fine-tuned | 151M | Train COCO+CC12M | 41.3 | 69.0 | 29.2 | 51.5 |
| PeakPatch (COCO-trained) | ECCV'26 | Post-hoc | 5.2M | Train COCO | 37.1 | 64.3 | 26.2 | 49.0 |
| *Same Backbone: OpenAI CLIP `ViT-B/32` — Fully OOD (No COCO Training — Fair Comparison)* | | | | | | | | |
| CoN-CLIP | WACV'25 | Fine-tuned | 151M | OOD (CC3M/12M) | 25.7 | 50.1 | 23.3 | 45.4 |
| CLIP + NegFull | CVPR'25 | Fine-tuned | 151M | OOD (CC12M) | 30.4 | 55.0 | 28.4 | 51.6 |
| PeakPatch (OOD) | ECCV'26 | Post-hoc | 5.2M | OOD (CC12M) | 31.4 | 56.9 | 29.1 | 53.7 |
| **MACE-VR `v16` (`ViT-B/32`, 4f)** | **Ours** | **Training-free** | **0** | **Fully OOD** | **29.82** | **54.22** | **30.8** | **53.8** |
| **MACE-VR `v16` (`ViT-B/32`, 16f)** | **Ours** | **Training-free** | **0** | **Fully OOD** | **29.82** | **54.22** | **32.1** | **56.6** |
| *Backbone Scaling: OpenAI CLIP `ViT-B/16` — Fully OOD* | | | | | | | | |
| **MACE-VR `v16` (`ViT-B/16`, 4f)** | **Ours** | **Training-free** | **0** | **Fully OOD** | **31.92** | **56.28** | **32.7** | **57.2** |
| **MACE-VR `v16` (`ViT-B/16`, 16f)** | **Ours** | **Training-free** | **0** | **Fully OOD** | **31.92** | **56.28** | **35.4** | **57.4** |

*`COCO` is single-frame (`1f`), so `COCO R@1/R@5` values are identical across the `4f` and `16f` MSR-VTT rows. `R-Std` preservation: COCO `R-Std@1/5/10` = `29.80/54.34/66.48` (`B/32`) and `32.54/56.56/67.38` (`B/16`); MSR-VTT `R-Std@1/5/10` = `32.1/55.7/66.8` (`B/32 16f`) and `36.2/57.4/68.5` (`B/16 16f`). Note: NAES Table 18 retrieval (`30.0/58.3` COCO, `33.3/56.7` MSR-VTT) is measured on a 60-sample manual subset and is not directly comparable to full 5,000-image / 1,000-video benchmarks.*

### Table 2 — Negation MCQ SOTA Comparison (`COCO 2017` `N=5,914` & `MSR-VTT` `N=1,000`)

| Method | Venue | Backbone | Type | COCO Pos | COCO Neg | COCO Hyb | COCO Avg | MSR-VTT Avg *(Pos/Neg/Hyb)* |
|---|---|---|---|---:|---:|---:|---:|---:|
| OpenAI CLIP | ICML'21 | `ViT-B/32` | Zero-shot | 70.0 | 6.6 | 38.4 | 39.2 | — |
| CLIP + NegFull | CVPR'25 | `ViT-B/32` | Fine-tuned | 73.1 | 33.2 | 54.7 | 54.2 | — |
| NegCLIP + NegFull | CVPR'25 | `ViT-B/32` | Fine-tuned | 81.0 | 25.9 | 60.1 | 56.5 | — |
| SpaceVLM | arXiv'25 | `ViT-B/32` | Post-hoc | 77.4 | 71.8 | 50.0 | 66.3 | — |
| EC (Embedding Corr.) | ICLR'26 | `ViT-B/32` | Training-free | — | — | — | 72.5 | — |
| PeakPatch | ECCV'26 | `ViT-B/32` | Post-hoc | 98.1 | 63.2 | 60.7 | 74.3 | — |
| NAES *(Independent)* | arXiv'26 | `ViT-B/32` | Post-hoc (~2M) | 76.8 | 68.1 | 65.7 | 70.3 | — |
| NAES *(Conditioned)* | arXiv'26 | `ViT-B/32` | Post-hoc (~2M) | — | — | — | 78.7 | — |
| **MACE-VR `v16` *(Indep, primary)*** | **Ours** | **`ViT-B/32`** | **Training-free** | **77.51** | **67.11** | **60.34** | **68.38** | **69.9** *(84.2/60.9/64.7)* |
| **MACE-VR `v16` *(Cond All)*** | **Ours** | **`ViT-B/32`** | **Training-free** | **86.81** | **72.51** | **73.01** | **77.60** | **75.5** *(84.8/67.4/74.7)* |
| **MACE-VR `v16` *(Indep, primary)*** | **Ours** | **`ViT-B/16`** | **Training-free** | **79.13** | **67.59** | **63.22** | **70.07** | **72.6** *(86.0/62.3/69.9)* |
| **MACE-VR `v16` *(Cond All)*** | **Ours** | **`ViT-B/16`** | **Training-free** | **86.22** | **74.17** | **74.65** | **78.47** | **79.7** *(89.0/73.7/76.6)* |

### Table 3 — Scientific Rigor, Progression (`v15 -> v16`) & Visual Dependence Controls

| Check / Split | Result | Notes |
|---|---|---|
| `v15_canonical -> v16_final_balanced` (`B/16 16f`) | R-Neg@1 `34.9 -> 35.4%` (`+0.5%`, 95% CI `[-0.7%, +1.7%]`) · R-Std@1 `35.1 -> 36.2%` · CF-200 Drop `92.0% -> 93.5%` | Positive & consistent across all retrieval metrics (CI crosses 0) |
| MCQ Progression (`B/16 16f`, `perm24`) | `Indep`: `70.4 -> 72.6%` (**`+2.2%`**, 95% CI **`[+0.6%, +3.9%]`**) · `Cond(All)`: **`79.7%`** (**`+9.3%`**, 95% CI **`[+6.9%, +11.7%]`**) | Statistically significant; `0.00%` drift across all 24 permutations (`6,914` items) |
| Visual Dependence — MSR-VTT `ViT-B/16` (`n=200`) | `Indep`: Real `72.0%` / Donor `27.6%` / Zero `20.0%` · `Cond`: Real `83.5%` / Donor `29.2%` / Zero `22.75%` | Strong visual grounding in both modes |
| Visual Dependence — COCO `ViT-B/16` (`n=500`) | `Indep`: Real `68.2%` / Donor **`24.64%`** / Zero `15.4%` · `Cond`: Real `77.4%` / Donor `41.80%` / Zero `31.97%` | `Indep` = exact `25%` chance; `Cond` shows option-set context effect |
| Visual Dependence — COCO `ViT-B/32` (`n=500`) | `Indep`: Real `66.6%` / Donor **`24.72%`** / Zero `15.4%` · `Cond`: Real `77.4%` / Donor `42.52%` / Zero `32.17%` | `Indep` reported as primary leak-free MCQ metric |

### Full Reports & Next-Phase Roadmap (`v17`)
- **Full Technical Report:** [`experiments/reports/v16_final/REPORT.md`](experiments/reports/v16_final/REPORT.md)
- **TA Presentation Slide Brief & Q&A:** [`experiments/reports/v16_final/TA_SLIDE_BRIEF.md`](experiments/reports/v16_final/TA_SLIDE_BRIEF.md)
- **Master Experiment Ledger:** [`experiments/EXPERIMENT_LEDGER.md`](experiments/EXPERIMENT_LEDGER.md)
- **Planned `v17` Upgrades (deferred from frozen `v16_final`):**
  1. **P1 — Global-scope `H_k` guard:** Ignore `H_k` when `rel_k == "global"` so Stage 2 preserves full Voronoi mask and Geometric-Mean Dual-Scale Agreement.
  2. **P1 — Decomposer & WordNet cache v2 repair:** Add missing negation cues, strip leaked `", but no ..."` / vacuous `A="This video"`, block figurative hypernyms (`sheep/plants <= person`), and re-parse only ~3–5% affected lines to eliminate `0.52%` (`26/5,000`) COCO false UNSAT.
  3. **P2 — Byte-budgeted VRAM & `ViT-L/14` scaling:** Cap `_int8_gpu_cache` at `<= 2.0 GB` and chunk `dequantize_int8` to evaluate `ViT-L/14` (`4f/16f`) without T4 OOM.
  4. **P2 — `retrieve_frames()` API & stress tests:** Expose public `temporal_nms`-backed frame retrieval API plus False-Hybrid Distractor and True-UNSAT (`AUROC/F1`) benchmarks. *(Non-goal: keep `Qwen2.5-3B-Instruct` rather than upgrading to `7B/14B`.)*

---

## Baseline & Historical Snapshot: NegBench COCO 2017 (`v15`, `val2017`, `N = 5,000` images)

Zero-leakage evaluation of frozen **`MACE-VR v15`** (pre-`v16_final` reference; `0%` vision training; `RefBank` built from `2,000` `train2017` images + `captions_train2017.json`) vs. OpenAI CLIP and fine-tuned baselines using identical `val2017` splits (`25,013` `R-Neg`, `25,014` `R-Std`, `5,914` MCQ). Full provenance and legacy-record caveats in [`experiments/runs/coco_v15_results.json`](experiments/runs/coco_v15_results.json) and [`experiments/EXPERIMENT_LEDGER.md`](experiments/EXPERIMENT_LEDGER.md). For the official frozen **`v16_final`** COCO results (`29.82%/31.92% R@1`, `68.38%/70.07% Indep`, `77.60%/78.47% Cond`), see Tables 1–2 above and [`experiments/reports/v16_final/REPORT.md`](experiments/reports/v16_final/REPORT.md).

### Retrieval (`R-Neg` & `R-Std`, `5,000` images)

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

### MCQ (`4-choice`, `N = 5,914`)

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

*Note on fairness & cache artifacts:* `NegCLIP` and `NegCLIP + CC12M-NegFull` are in-domain fine-tuned on COCO `train2017`, boosting their COCO retrieval while trailing frozen `MACE-VR v15` on NegBench COCO MCQ (`+6.08 pp` B/32, `+8.72 pp` B/16) and negative accuracy (`75.72% / 77.86%`). Large COCO cache artifacts (`coco_parsed_cache.jsonl` `11 MB`, `coco_refbank_vit-b-32.pt` `196.6 MB`, `coco_refbank_vit-b-16.pt` `773.1 MB`) are excluded from Git per `.gitignore` and CI hygiene policy (`< 5 MB`, no binaries) and should be distributed via Kaggle Dataset or Google Drive.

---

## NegBench PASCAL VOC2007 MCQ (`test.txt`, `N = 5,031`)

Strict 3-way split (`RefBank`: `2,000 / 2,501` strictly from `VOC2007 train.txt` with XML labels; `val.txt` `2,510` untouched; `test.txt` `4,952` eval, `0` overlap). Full report: [`experiments/reports/v16_final_voc2007/REPORT.md`](experiments/reports/v16_final_voc2007/REPORT.md).

| Method | Backbone | Fine-tuned? | `Perm24` Indep | Positive (`682`) | Hybrid (`2,228`) | Negative (`2,121`) | `NegViol↓` (N+H) | `Cond(All)` Diag |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| OpenAI CLIP (`openai`) | `ViT-B/32` | No (Frozen) | `38.70%` | `82.55%` | `58.93%` | `3.35%` | `68.18%` | — |
| OpenAI CLIP (`openai`) | `ViT-B/16` | No (Frozen) | `38.14%` | `86.66%` | `55.79%` | `4.01%` | `69.46%` | — |
| OpenAI CLIP (`openai`) | `ViT-L/14` | No (Frozen) | `39.10%` | `79.18%` | `61.94%` | `2.22%` | `67.19%` | — |
| NegCLIP (`ICLR 2023`) | `ViT-B/32` | Yes | `31.23%` | `72.58%` | `43.72%` | `4.81%` | `75.26%` | — |
| ConCLIP (`WACV 2025`) | `ViT-B/32` | Yes | `38.06%` | `24.63%` | `56.69%` | `22.82%` | `59.83%` | — |
| ConCLIP (`WACV 2025`) | `ViT-B/16` | Yes | `34.90%` | `23.17%` | `55.43%` | `17.11%` | `63.26%` | — |
| CLIP + CC12M-NegFull (`CVPR 2025`) | `ViT-B/32` | Yes (~70M) | `60.64%` | `85.04%` | `80.25%` | `32.20%` | `43.18%` | — |
| NegCLIP + CC12M-NegFull (`CVPR 2025`) | `ViT-B/32` | Yes (~70M) | `58.86%` | `90.76%` | `83.98%` | `22.21%` | `46.15%` | — |
| `MACE-VR v15_canonical` (Ours) | `ViT-B/32` | No (Frozen) | `76.00%` | `75.95%` | `71.59%` | `80.65%` | `23.99%` | `79.96%` |
| **`MACE-VR v16_final` (Ours)** | **`ViT-B/32`** | **No (Frozen)** | **`76.47%`** | `84.75%` | `78.05%` | `72.14%` | `24.83%` | `80.22%` |
| `MACE-VR v15_canonical` (Ours) | `ViT-B/16` | No (Frozen) | **`78.92%`** | `80.21%` | `73.70%` | **`83.99%`** | **`21.28%`** | `83.74%` |
| **`MACE-VR v16_final` (Ours)** | **`ViT-B/16`** | **No (Frozen)** | **`78.77%`** | **`90.03%`** | `80.16%` | `73.69%` | `22.99%` | **`84.24%`** |

*Paired bootstrap 95% CIs (`10,000` resamples): frozen `MACE-VR v16_final` gains **`+37.77 pp` `[+36.20, +39.34]`** over OpenAI CLIP on `ViT-B/32` and **`+40.63 pp` `[+38.96, +42.24]`** on `ViT-B/16`, while beating `CLIP + CC12M-NegFull` (`~70M` pairs) by **`+15.83 pp`** on `ViT-B/32`.*

---

## Repository Structure
- `method/` — Core implementation (`config.py`, `method1_decomposer.py`, `tiling_voronoi.py`, `clearclip_extractor.py`, `calibration_bank.py`, `spatial_grounding.py`, `scoring_pipeline.py`, `pipeline.py`)
- `method/scripts/` — Offline LLM decomposer (`preparse_queries.py`), RefBank builders (`build_msrvtt_refbank.py`, `build_coco_refbank.py`), and evaluation runners (`eval_negbench_msrvtt.py`, `eval_negbench_coco.py`, `run_v16_overnight_eval.py`, `run_v16_final_eval.py`, `run_v16_coco_eval.py`)
- `scripts/` — Governance & standalone utilities (`audit_repo_consistency.py`, `git_hooks.py`, `install_git_hooks.py`, `run_coco_baselines.py`)
- `method/tests/test_method.py` — Unit tests (`22/22` passing) verifying mathematical invariants, NACLIP smoothing, Blom null centering, multi-backbone grid sizes, dual-mode MCQ, and parser guards
- `kaggle_bundle/` — Reproducible Kaggle GPU runners (`kernel/run_mace_vr.py`, `coco_kernel/run_mace_vr_coco.py`, `baselines_kernel/run_baselines.py`) and staging helper (`prepare_bundle.py`)
- `experiments/reports/` & `experiments/runs/` — Three-tier immutable reports, TA brief, and raw JSON outputs (`v16_overnight`, `v16_final`, `v16_final_voc2007`, plus legacy `coco_v15_results.json`)
- `RESEARCH_WORKLOG.md` — Persistent experiment chronicle, weakness diagnoses, & literature log
- `report.md` — Technical methodology report (synced with `v16_final_balanced`)

## Governance & Kaggle Workflow
- [`AGENTS.md`](AGENTS.md) — Canonical multi-agent governance, SSOT hierarchy, and scientific rules
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Team & agent Git workflow, Issue/PR templates, hooks, and CI gates
- [`CHANGELOG_AGENTS.md`](CHANGELOG_AGENTS.md) — Chronological agent change log
- [`experiments/EXPERIMENT_LEDGER.md`](experiments/EXPERIMENT_LEDGER.md) — Structured experiment provenance ledger
- [`docs/CITATIONS_REGISTRY.md`](docs/CITATIONS_REGISTRY.md) — Verified citations and external baseline provenance
- [`KAGGLE_WORKFLOW.md`](KAGGLE_WORKFLOW.md) — Standardized Kaggle Pass-1 preprocessing, cache sync, and `v16_final` evaluation pipelines
