# Experiment Report: `v16_final_voc2007` — NegBench VOC2007 MCQ Full Backbone & Baseline Comparison

## 1. Provenance & Reproducibility Metadata

| Field | Value |
| :--- | :--- |
| **Run ID** | `v16_final_voc2007` |
| **Git Base Commit SHA** | `c894a1cedc7c292bad4db349c943f6451af682dd` (`main`, `git_dirty: false`) |
| **Execution Window (UTC)** | `2026-12-24T16:14:46Z` -> `2026-12-24T17:18:14Z` (Google Colab GPU runtime) |
| **Benchmark Dataset** | NegBench VOC2007 4-Choice MCQ (`VOC2007_mcq_llama3.1_rephrased.csv`, SHA-256 `666269c3661d29c9`) |
| **Evaluation Split (`N`)** | `5,031` MCQ questions across `4,951` unique `VOCtest` images (`682` Positive / `2,228` Hybrid / `2,121` Negative; `4,882` unique option captions) |
| **Strict 3-Way Data Split** | `train.txt = 2,501` (`2,000` sampled with `seed=42` for RefBank) · `val.txt = 2,510` (100% untouched) · `test.txt = 4,952` (eval only) · `train∩val = train∩test = val∩test = 0` |
| **Method 1 Parsed Cache** | `Qwen/Qwen2.5-3B-Instruct` 4-shot + guards (`voc2007_parsed_cache.jsonl`, SHA-256 `b1d42fe91ba89be4923edb5b897433401a52ae00a0f052f73b55050e00c5c389`, `100.0%` coverage) |
| **Zero-Leakage RefBanks** | `ViT-B/32` (`9837c7183af82747bd0d0aefc6b81dd4ec77126df8dcb00b9b685e6b98a2640b`) & `ViT-B/16` (`0869884304661a227556ad71a5e23cf6ad2899c9060bccacbaf13b2c6168309a`), PASCAL VOC XML object captions + class aliases, `refbank_zero_leakage_verified = true` |
| **Raw JSON Artifacts** | [`experiments/runs/v16_final_voc2007/`](../../runs/v16_final_voc2007/) (`voc2007_v16_final_summary.json`, `voc2007_baselines_results.json`, `voc2007_mace_results.json`, `voc2007_vitb32_v15_canonical.json`, `voc2007_vitb32_v16_final.json`, `voc2007_vitb16_v15_canonical.json`, `voc2007_vitb16_v16_final.json`, `per_query_hits.json`) |

---

## 2. Executive Summary & Hypothesis Verdicts

This experiment completes the full training-free **`MACE-VR 2.0-Frame`** (`v15_canonical` and `v16_final`) evaluation on **NegBench PASCAL VOC2007 MCQ** (`N = 5,031`) across both **`ViT-B/32`** (`7×7`) and **`ViT-B/16`** (`14×14`) backbones, benchmarked apples-to-apples against raw frozen OpenAI CLIP (`ViT-B/32`, `ViT-B/16`, `ViT-L/14`) and all five canonical fine-tuned negation baselines (`NegCLIP`, `ConCLIP B/32 & B/16`, `CLIP + CC12M-NegFull`, `NegCLIP + CC12M-NegFull`). All MACE-VR hyperparameters remain **100% frozen** from MSR-VTT/COCO with **0 trained visual parameters**.

| ID | Hypothesis Tested | Quantitative Outcome (`Perm24 Indep` Primary) | Verdict |
| :--- | :--- | :--- | :---: |
| **H1** | Does frozen `MACE-VR` significantly beat raw OpenAI CLIP backbones on NegBench VOC2007 MCQ? | **`+37.77 pp`** on `ViT-B/32` (`38.70% -> 76.47%`, 95% CI **`[+36.20, +39.34]`**); **`+40.63 pp`** on `ViT-B/16` (`38.14% -> 78.77%`, 95% CI **`[+38.96, +42.24]`**). Pure Negative accuracy jumps from `2.22–4.01%` (`3.35–4.01%` on `B/32 & B/16`) to `72.14–83.99%`. | **PASS (Highly Sig.)** |
| **H2** | Does frozen `MACE-VR` outperform fine-tuned negation baselines trained on ~70M synthetic pairs? | On identical `ViT-B/32`, frozen `MACE-VR v16_final` (`76.47% Indep` / `80.22% Cond`) beats `CLIP + CC12M-NegFull` (`60.64%`, **`+15.83 pp`**), `NegCLIP + CC12M-NegFull` (`58.86%`, **`+17.61 pp`**), `ConCLIP` (`38.06%`), and `NegCLIP` (`31.23%`). | **PASS** |
| **H3** | Does `v16_final` preserve overall accuracy while rebalancing Positive & Hybrid vs. `v15_canonical`? | Overall `Perm24 Indep` is statistically tied (`B/32`: `+0.47 pp` `[-0.32, +1.23]`; `B/16`: `-0.15 pp` `[-0.97, +0.68]`), while `v16_final` boosts **`Positive` (+8.80 to +9.82 pp)** and **`Hybrid` (+6.46 pp)** and leads `Cond(All)` on both backbones (`80.22%` B/32, **`84.24%`** B/16). | **PASS (Rebalanced)** |
| **H4** | Are VOC2007 MCQ predictions order-invariant and visually grounded? | `0.00–0.01%` permutation drift across all `5,031` questions (`24` permutations); `Independent` Donor control stays near chance (`27.88%` B/32, `29.16%` B/16) vs. Real (`78.00%` / `81.80%`), and Zero-image drops to `20.40%`. | **PASS (Report Indep Primary)** |

---

## 3. Exact Reproduction Protocol

1. **Checkout Base Commit & Verify Unit Tests:**
   ```bash
   git checkout c894a1cedc7c292bad4db349c943f6451af682dd
   pip install "open_clip_torch>=2.24.0,<3.0" safetensors gdown tabulate
   python -m unittest method/tests/test_method.py -v  # 22/22 PASS
   ```
2. **Dataset & Split Preparation (0% Leakage):**
   - Download official `VOCtest_06-Nov-2007.tar` (`4,952` test images) and `VOCtrainval_06-Nov-2007.tar` (`2,501` `train.txt` + `2,510` `val.txt`).
   - Download `VOC2007_mcq_llama3.1_rephrased.csv` from official NegBench Drive (`id=1BuB48dS4asJEUdWfTExSe-Wr_5IrtcqH`).
   - Assert `set(train.txt) ∩ set(val.txt) == set(train.txt) ∩ set(test.txt) == set(val.txt) ∩ set(test.txt) == ∅`.
3. **Offline Method 1 & Strict `train.txt` RefBank:**
   - Pre-parse all `4,882` unique captions with `Qwen/Qwen2.5-3B-Instruct` via `QueryDecomposer` (`SYSTEM_PROMPT`, `FEW_SHOT_MESSAGES`, double-negation folding, WordNet guard, post-parse repair).
   - Sample `2,000` images strictly from `ImageSets/Main/train.txt` (`random.Random(42)`), extract ground-truth XML `<object><name>` labels (+ PASCAL class aliases) as `captions`, and build `int8 + fp16` ClearCLIP RefBanks for `ViT-B-32` (`7×7`) and `ViT-B-16` (`14×14`).
4. **Apples-to-Apples Evaluation:**
   - **Baselines:** Standard `Resize(224, BICUBIC) + CenterCrop(224)` single-crop CLIP scoring across all 8 canonical models (`OpenAI CLIP B/32, B/16, L/14`; `NegCLIP B/32`; `ConCLIP B/32, B/16`; `CLIP+CC12M-NegFull B/32`; `NegCLIP+CC12M-NegFull B/32`).
   - **MACE-VR:** Extract Multi-Tile Voronoi (`0%` crop) + `int8` ClearCLIP features once per backbone; run `MACEVRPipeline.score_mcq_options(opts, [frame], mcq_mode="conditioned", conditioned_scope="all_options")` for both `MACEConfig()` (`v15_canonical`) and `MACEConfig.v16_final()` (`v16_final`), plus `N=500` Visual-Dependence Controls and `10,000`-resample paired bootstrap CIs (`seed=42`).

---

## 4. Standardized Evaluation Tables

### 4.1. NegBench VOC2007 4-Choice MCQ (`N = 5,031` — `682` Pos / `2,228` Hyb / `2,121` Neg)

| Method | Backbone | Fine-tuned? | Orig Acc | `Perm24` Indep | Positive (`682`) | Hybrid (`2,228`) | Negative (`2,121`) | `NegViol↓` (Neg) | `NegViol↓` (N+H) | `Cond(All)` Diag | `Cond(NegOnly)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenAI CLIP (`openai`) | `ViT-B/32` | No (Frozen) | `38.70%` | `38.70%` | `82.55%` | `58.93%` | `3.35%` | `96.65%` | `68.18%` | — | — |
| OpenAI CLIP (`openai`) | `ViT-B/16` | No (Frozen) | `38.14%` | `38.14%` | `86.66%` | `55.79%` | `4.01%` | `95.99%` | `69.46%` | — | — |
| OpenAI CLIP (`openai`) | `ViT-L/14` | No (Frozen) | `39.10%` | `39.10%` | `79.18%` | `61.94%` | `2.22%` | `97.78%` | `67.19%` | — | — |
| NegCLIP (`ICLR 2023`) | `ViT-B/32` | Yes | `31.23%` | `31.23%` | `72.58%` | `43.72%` | `4.81%` | `95.19%` | `75.26%` | — | — |
| ConCLIP (`WACV 2025`) | `ViT-B/32` | Yes | `38.06%` | `38.06%` | `24.63%` | `56.69%` | `22.82%` | `77.18%` | `59.83%` | — | — |
| ConCLIP (`WACV 2025`) | `ViT-B/16` | Yes | `34.90%` | `34.90%` | `23.17%` | `55.43%` | `17.11%` | `82.89%` | `63.26%` | — | — |
| CLIP + CC12M-NegFull (`CVPR 2025`) | `ViT-B/32` | Yes (~70M) | `60.64%` | `60.64%` | `85.04%` | `80.25%` | `32.20%` | `67.80%` | `43.18%` | — | — |
| NegCLIP + CC12M-NegFull (`CVPR 2025`) | `ViT-B/32` | Yes (~70M) | `58.86%` | `58.86%` | **`90.76%`** | **`83.98%`** | `22.21%` | `77.79%` | `46.15%` | — | — |
| `MACE-VR v15_canonical` (Ours) | `ViT-B/32` | No (Frozen) | `76.01%` | `76.00%` | `75.95%` | `71.59%` | `80.65%` | `19.35%` | `23.99%` | `79.96%` | `79.96%` |
| **`MACE-VR v16_final` (Ours)** | **`ViT-B/32`** | **No (Frozen)** | **`76.47%`** | **`76.47%`** | `84.75%` | `78.05%` | `72.14%` | `27.86%` | `24.83%` | `80.22%` | `80.78%` |
| `MACE-VR v15_canonical` (Ours) | `ViT-B/16` | No (Frozen) | **`78.93%`** | **`78.92%`** | `80.21%` | `73.70%` | **`83.99%`** | **`16.01%`** | **`21.28%`** | `83.74%` | `83.38%` |
| **`MACE-VR v16_final` (Ours)** | **`ViT-B/16`** | **No (Frozen)** | **`78.77%`** | **`78.77%`** | `90.03%` | `80.16%` | `73.69%` | `26.31%` | `22.99%` | **`84.24%`** | **`84.36%`** |

### 4.2. Paired Bootstrap 95% CIs (`10,000` resamples, `seed = 42`, `Perm24 Indep`)

| Comparison (`Perm24 Indep`) | Mean Delta (pp) | 95% Bootstrap CI | Significant? |
|---|---:|---:|:---:|
| `MACE-VR v15_canonical` vs. Raw OpenAI CLIP (`ViT-B/32`) | `+37.30` | `[+35.67, +38.94]` | **YES** |
| `MACE-VR v16_final` vs. Raw OpenAI CLIP (`ViT-B/32`) | `+37.77` | `[+36.20, +39.34]` | **YES** |
| `MACE-VR v16_final` vs. `v15_canonical` (`ViT-B/32`) | `+0.47` | `[-0.32, +1.23]` | NO |
| `MACE-VR v15_canonical` vs. Raw OpenAI CLIP (`ViT-B/16`) | `+40.78` | `[+39.04, +42.49]` | **YES** |
| `MACE-VR v16_final` vs. Raw OpenAI CLIP (`ViT-B/16`) | `+40.63` | `[+38.96, +42.24]` | **YES** |
| `MACE-VR v16_final` vs. `v15_canonical` (`ViT-B/16`) | `-0.15` | `[-0.97, +0.68]` | NO |

### 4.3. Visual-Dependence Controls (Stratified `N = 500`, `v16_final`)

| Config | `N` | Real `Indep` | Donor (`5s`) `Indep` | Zero `Indep` | Real `Cond(All)` | Donor (`5s`) `Cond(All)` | Zero `Cond(All)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `voc2007_vitb32_v16_final` | `500` | `78.00%` | `27.88%` | `20.40%` | `81.00%` | `36.52%` | `26.17%` |
| `voc2007_vitb16_v16_final` | `500` | `81.80%` | `29.16%` | `20.40%` | `84.00%` | `39.36%` | `26.07%` |

---

## 5. Mathematical Diagnosis

1. **Why Raw CLIP Collapses Even Harder on VOC2007 (`38.14–39.10%`) Than COCO (`39.26–41.61%`):**
   - NegBench VOC2007 is heavily skewed toward negation templates: `86.4%` of items (`2,121` Negative + `2,228` Hybrid) contain at least one negated object, while only `13.6%` (`682`) are pure Positive. Because frozen OpenAI CLIP achieves just `2.22–4.01%` on Negative items (`95.99–97.78%` violation on negative GT), affirmation bias dominates overall accuracy regardless of backbone scale (`ViT-L/14` scores `2.22%` Negative).
2. **Exact Clean XML Labels Unlock High Spatial Selectivity in `RefBank`:**
   - Unlike crowd-sourced captions that omit visible background objects, PASCAL VOC2007 XML `<object><name>` annotations exhaustively label all 20 target classes in every `train.txt` image. Thus `B_ref^(-b)` has almost zero uncaptioned false-negative contamination for VOC classes, yielding clean empirical $p$-value calibration and pushing `MACE-VR` to **`76.47%`** (`B/32`) and **`78.77%`** (`B/16`) pool-independent accuracy (**`+8.09 pp`** on `B/32`: `76.47%` vs. `68.38%`, and **`+8.70 pp`** on `B/16`: `78.77%` vs. `70.07%` over `v16_final Indep` COCO; *errata 2026-12-26: previously cited `+6.4 to +8.7 pp` compared VOC `B/32` against COCO `B/16`*).
3. **`v15_canonical` vs. `v16_final` Polarity Trade-Off on Negation-Heavy VOC2007:**
   - Overall `Indep` accuracy is statistically indistinguishable between `v15_canonical` and `v16_final` (`-0.15 pp` `B/16`, `+0.47 pp` `B/32`), because VOC2007's `42.2%` Negative share rewards `v15_min_p`'s conservative negative scoring (`83.99%` Neg vs. `73.69%` on `B/16`), whereas `v16_final`'s 2-view affirmative prompt fusion + `hybrid_absence_bonus=0.08` + `probit_reflect_centered` (`z0 = 2.0`) delivers massive gains on **`Positive` (`80.21% -> 90.03%`, `+9.82 pp`)** and **`Hybrid` (`73.70% -> 80.16%`, `+6.46 pp`)** and leads **`Cond(All)` (`84.24%` vs. `83.74%`)**.
4. **Honest Visual-Dependence & VRAM Diagnostics:**
   - `Independent` Donor accuracy (`27.88%` B/32, `29.16%` B/16) stays close to `25%` random chance (slight `~3–4 pp` offset reflects VOC's 20-class object base-rate skew when sampling random donor images, e.g., frequent `person` distractors), while `Zero` drops to `20.40%` and `Real` reaches `78.00–81.80%` (`+50 pp` visual lift). As observed on COCO, `Conditioned` mode introduces a disclosed option-set context boost on Donor images (`36.52–39.36%`), reinforcing `Independent` as the primary leak-free metric.
   - Peak batch-eval VRAM during full Colab indexing/caching was `2.023 GB` (`ViT-B/32`) and `6.896 GB` (`ViT-B/16`, reflecting full-gallery `_int8_gpu_cache` retention up to `6,000` frames on T4 15 GB; byte-budgeting `_int8_gpu_cache` in `v17` will keep `ViT-B/16` well below `2 GB` even on 5k-image sweeps).

---

## 6. Reusable Decisions & Next Steps

1. **Freeze VOC2007 Strict 3-Way Protocol as Standard:** Always build VOC2007 `RefBank` strictly from `ImageSets/Main/train.txt` (`2,000 / 2,501`) with exhaustive XML labels so `val.txt` (`2,510`) stays clean for any future calibration ablations and `test.txt` (`4,952`) has verified `0` overlap.
2. **Keep `MACEConfig.v16_final()` as the Unified Cross-Benchmark Default:** Without changing a single hyperparameter from MSR-VTT/COCO, `v16_final` achieves the best balanced Positive/Hybrid/Negative profile (`90.03% / 80.16% / 73.69%` on `ViT-B/16`, `84.24% Cond(All)`) and beats every raw backbone and ~70M-pair fine-tuned baseline by `+15.8 to +40.6 pp`.
3. **Carry Forward to `v17`:**
   - Add a reusable `method/scripts/eval_negbench_voc2007.py` CLI alongside `run_v16_coco_eval.py`.
   - Byte-budget `_int8_gpu_cache` (`<= 2 GB`) so both `ViT-B/16` and `ViT-L/14` stay strictly under `2 GB` peak VRAM even across 5,000-image galleries.
   - Explore adaptive `neg_only_z0` (or `v15`/`v16` hybrid calibration) if higher pure-negative sensitivity is desired without giving up `v16_final`'s `90%` Positive / `80%` Hybrid balance.
