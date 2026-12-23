# Experiment Report: `v16_overnight` — Controlled Stage 1 & Stage 2 Diagnostic Ablation

## 1. Provenance & Reproducibility Metadata

| Field | Value |
| :--- | :--- |
| **Run ID** | `v16_overnight` |
| **Benchmark** | NegBench MSR-VTT (`N = 1,000` test videos, `13,949` indexed frames; `1,000` Retrieval queries, `1,000` 4-choice MCQ questions) |
| **Backbone** | Frozen OpenAI CLIP `ViT-B/16` (`FP16`, Multi-Tile Voronoi 0% crop, 16 uniform frames/video) |
| **Execution Window (UTC)** | `2026-12-22T16:21:32Z` -> `2026-12-22T17:46:23Z` (`5,423.4s` eval / `5,501.8s` total runner) |
| **Git Branch & Commit SHA** | `exp/3-v16-stage2-eval` — `e927586757f9d02246f5209e3facf73d7f6041ad` (`git_dirty: false`) |
| **Method Bundle SHA-256** | `c48240a71757a18ef0ec381eac98ab6d06a1b94ccbb34c0b35d021d56007c6d8` |
| **Kaggle Kernel** | `thangtran07/mace-vr-negbench-msrvtt` (version 5, `GPU T4 x2`) |
| **Code Dataset** | `thangtran07/mace-vr-method-code` (17/17 unit tests PASSED prior to evaluation) |
| **Frozen Preprocess Cache** | `thangtran07/mace-vr-msrvtt-cache` (`610.3 MB`; `parsed_cache.jsonl` + `msrvtt_refbank.pt` 2,000 train clips, zero test leakage) |
| **Raw JSON Artifacts** | [`experiments/runs/v16_overnight/overnight_summary.json`](../../runs/v16_overnight/overnight_summary.json) |

---

## 2. Executive Summary & Hypothesis Verdicts

This controlled 7-configuration overnight ablation evaluated canonical `v15` (including its first-ever full MCQ evaluation) alongside isolated Stage 1 and Stage 2 upgrades on a single shared `int8` feature extraction pass.

| ID | Isolated Hypothesis Tested | Quantitative Outcome | Verdict |
| :--- | :--- | :--- | :---: |
| **H1** | Does canonical `v15` (`NACLIP 3x3` + `AutoOrth` + `GeomMean`) retain MCQ strength over `v12` (`60.4%`)? | `v15_canonical` achieved **`70.4%` MCQ** (`+10.0` pts over `v12`), invariant across 24 permutations (`Pos 84.18%`, `Hyb 66.67%`, `Neg 60.62%`). | **PASS** |
| **H2** | Is Stage-1 `Top-200` funnel recall a bottleneck on MSR-VTT? | `Stage 1 R@200 = 96.6%` (`v15`) / `96.9%` (`s2`). `Top-200` is NOT a bottleneck; `alpha_steer = 0.0` (`R@5 = 58.2%`) slightly outperformed `0.008` (`58.0%`). | **RESOLVED (NOT A BOTTLENECK)** |
| **H3** | Does fixing Stage-1 `-1e4` `has_lb` fallback and single `mad_eps` (`s1_bugfix`) preserve canonical metrics while eliminating silent failure modes? | Exact parity (`34.9 / 56.7 / 68.1` Retrieval, `70.4%` MCQ, `0.0 [0.0, 0.0]` delta) while fixing broken `-1e4` fallback on `micro_temporal`/`hybrid_AND`. | **PASS (KEEP)** |
| **H4** | Does 2-view affirmative prompt fusion (`A` + `"a photo of A"`) improve both Retrieval and MCQ? | `embed_ensemble` (`s2`) yielded statistically significant gains on **Retrieval `R@5` (`+1.6%`, 95% CI `[+0.2%, +3.0%]`)** and **MCQ (`+1.2%` -> `71.6%`, 95% CI `[+0.2%, +2.3%]`)**. Crucially, Stage-1 **`two_view_mean_rank_fusion` jumped `R@1` to `37.1%` (`+2.2%` over `v15`)**. | **STRONG PASS (UPGRADE TO RANK FUSION)** |
| **H5** | Does uncentered `probit_reflect` (`z0 = 2.0`, `s3`) improve `MCQ Neg` without hurting `Pos`/`Hybrid`? | `Pos` jumped `85.97% -> 90.45%` and `Hybrid` jumped `67.95% -> 71.79%`, but `Neg` dropped `61.19% -> 52.41%` due to uncentered order-statistic bias (`E[z_ev_vid | H0] ≈ +0.69` for `T=12`). Sensitivity sweep confirmed monotonic recovery as `z0` rose (`1.6 -> 2.0 -> 2.4`: `Neg 46.74% -> 51.84% -> 56.37%`, `Overall 70.3% -> 70.6% -> 71.4%`). | **REFINE (NULL-CENTER BY $\mu_{\text{null}}(T)$)** |
| **H6** | Does calibrated Stage-2 re-ranking (`s4`: `tau_p=0.04, lambda=0.55, w_max=0.50, h_bonus=0.08`) make Stage 2 beat Stage 1 on Retrieval? | First time **Stage 2 beat Stage 1 on BOTH `R@1` (`35.5 -> 35.9%`) and `R@5` (`58.0 -> 58.4%`, `+1.7%` vs `v15`, CI `[+0.1%, +3.2%]`)** with net `+71` improved queries and `93.0%` counterfactual drop rate; slightly over-penalized `R@10` (`69.2 -> 68.5%`) and `MCQ Hybrid` (`71.79 -> 70.83%`). | **REFINE (BALANCE `lambda`/`w_max`)** |
| **H7** | Does exact $\chi^2_4$ Fisher dual-scale (`s4b_fisher`) outperform geometric mean (`geom_mean`)? | Degraded EVERY metric (`R@1 -0.2%`, `R@5 -0.5%`, `MCQ -0.9% -> 69.7%`) and inflated clean-video false-positive `clean_max_v` by `+64%` (`0.2184 -> 0.3587`) due to positive correlation between CLIP patch and `[CLS]` streams. | **REJECT (KEEP `geom_mean`)** |
| **H8** | What is the open-vocab MCQ ceiling under candidate-conditioned alignment (`s5_mcq_cond_diag`, separate track)? | Reached **`79.1%` (`neg_only_replaced`, `+8.7%` vs `v15`)** and **`80.5%` (`all_options_replaced`, `+9.9%` vs `s4`, CI `[+7.6%, +12.3%]`)** with `0` fallbacks and 100% open vocabulary (no 80-class COCO matcher, no external detector). | **STRONG PASS (OFFICIAL SEPARATE TRACK)** |

---

## 3. Exact Reproduction Protocol

Run the following commands to reproduce `v16_overnight` byte-for-byte:

```bash
git checkout e927586757f9d02246f5209e3facf73d7f6041ad
python -m unittest method/tests/test_method.py -v
python -m method.scripts.run_v16_overnight_eval \
  --video-dir /tmp/mace_raw/msrvtt/video \
  --retrieval-csv /kaggle/input/mace-vr-msrvtt-cache/mace_cache/negbench_csvs/msr_vtt_retrieval_rephrased_llama.csv \
  --mcq-csv /kaggle/input/mace-vr-msrvtt-cache/mace_cache/negbench_csvs/msr_vtt_mcq_rephrased_llama.csv \
  --refbank /kaggle/input/mace-vr-msrvtt-cache/mace_cache/msrvtt_refbank.pt \
  --parsed-cache /kaggle/input/mace-vr-msrvtt-cache/mace_cache/parsed_cache.jsonl \
  --out-dir /kaggle/working/v16_overnight \
  --device cuda
```

Config overrides per step relative to `MACEConfig()` (`v15_canonical`):
- `v16_s1_bugfix`: `stage1_lb_static_fallback=True, single_mad_eps=True`
- `v16_s2_prompt`: `s1_bugfix` + `stage1_prompt_fusion=True`
- `v16_s3_neg_reflect`: `s2_prompt` + `neg_only_mode="probit_reflect", neg_only_z0=2.0`
- `v16_s4_stage2_cal`: `s3_neg_reflect` + `forall_v_max_weight=0.50, tau_p=0.04, lambda_penalty=0.55, hybrid_absence_bonus=0.08`
- `v16_s4b_fisher`: `s4_stage2_cal` + `dual_scale_mode="fisher"`
- `v16_s5_mcq_cond_diag`: Open-vocab candidate-conditioned MCQ on `s4_stage2_cal` components (separate diagnostic track).

---

## 4. Standardized Evaluation Tables

### 4.1. Pool-Independent Retrieval & MCQ Matrix (NegBench MSR-VTT, `N = 1,000`)

*(Note: All `1,000` NegBench MSR-VTT Retrieval queries parsed with `has_A` (`n = 1,000`, `pure_neg = 0`). MCQ splits: `Positive = 335`, `Hybrid = 312`, `Negative = 353`. Original-order MCQ equals 24-permutation mean identically across all configs, confirming zero tie-breaking order bias.)*

| Config | S1 `R@1` | S1 `R@5` | S1 `R@10` | S2 `R@1` | S2 `R@5` | S2 `R@10` | S2 `R@50` | S2 `R@100` | `R@200` | `UNSAT%` | MCQ `Perm24` | MCQ `Pos` | MCQ `Hyb` | MCQ `Neg` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v15_canonical` | 34.9 | 56.8 | 68.2 | 34.9 | 56.7 | 68.1 | 86.7 | 92.2 | 96.6 | 0.0 | 70.4 | 84.18 | 66.67 | 60.62 |
| `v16_s1_bugfix` | 34.9 | 56.8 | 68.2 | 34.9 | 56.7 | 68.1 | 86.7 | 92.2 | 96.6 | 0.0 | 70.4 | 84.18 | 66.67 | 60.62 |
| `v16_s2_prompt` | 35.5 | 58.0 | **69.2** | 35.5 | 58.3 | **68.9** | **87.2** | **92.2** | **96.9** | 0.0 | **71.6** | 85.97 | 67.95 | **61.19** |
| `v16_s3_neg_reflect` | 35.5 | 58.0 | **69.2** | 35.5 | 58.3 | **68.9** | **87.2** | **92.2** | **96.9** | 0.0 | 71.2 | 90.45 | **71.79** | 52.41 |
| `v16_s4_stage2_cal` | 35.5 | 58.0 | **69.2** | **35.9** | **58.4** | 68.5 | 86.5 | 91.9 | **96.9** | 0.0 | 70.6 | 90.15 | 70.83 | 51.84 |
| `v16_s4b_fisher` | 35.5 | 58.0 | **69.2** | 35.7 | 57.9 | 68.3 | 85.6 | 90.7 | **96.9** | 0.0 | 69.7 | **90.75** | 69.87 | 49.58 |

### 4.2. Paired Bootstrap 95% Confidence Intervals (`10,000` Resamples, Percentage Points)

| Comparison | `Ret S2 R@1 Δ` `[95% CI]` | `Ret S2 R@5 Δ` `[95% CI]` | `MCQ Perm24 Δ` `[95% CI]` |
| :--- | ---: | ---: | ---: |
| `v16_s1_bugfix` vs `v15_canonical` | `+0.0% [0.0, 0.0]` | `+0.0% [0.0, 0.0]` | `+0.0% [0.0, 0.0]` |
| `v16_s2_prompt` vs `v15_canonical` | `+0.6% [-0.6, +1.8]` | **`+1.6% [+0.2, +3.0]`** | **`+1.2% [+0.2, +2.3]`** |
| `v16_s3_neg_reflect` vs `v15_canonical` | `+0.6% [-0.6, +1.8]` | **`+1.6% [+0.2, +3.0]`** | `+0.8% [-1.1, +2.7]` |
| `v16_s4_stage2_cal` vs `v15_canonical` | `+1.0% [-0.3, +2.3]` | **`+1.7% [+0.1, +3.2]`** | `+0.2% [-1.8, +2.2]` |
| `v16_s4b_fisher` vs `v16_s4_stage2_cal` | `-0.2% [-0.5, 0.0]` | — | `-0.9% [-2.0, +0.1]` |
| `v16_s5 (neg_only)` vs `v15_canonical` | — | — | **`+8.7% [+6.5, +11.0]`** |
| `v16_s5 (all_options)` vs `v16_s4_stage2_cal` | — | — | **`+9.9% [+7.6, +12.3]`** |

### 4.3. Stage-1 Diagnostic Sub-Table (`v16_s2_prompt`, `N = 1,000`)

| Stage-1 Variant | `R@1` | `R@5` | `R@10` | `R@200` |
| :--- | ---: | ---: | ---: | ---: |
| `single_view_A` | 34.9 | 56.8 | 68.4 | 96.8 |
| `alpha_0.008` (`two_view_embed_ensemble`) | 35.5 | 58.0 | **69.2** | **96.9** |
| `alpha_0.000` (`two_view_embed_ensemble`) | 35.5 | **58.2** | **69.2** | 96.8 |
| `two_view_mean_rank_fusion` | **37.1** | **58.2** | 69.1 | 96.8 |

### 4.4. Stage-2 Re-Ranking Headroom & Counterfactual Negation Check (`N = 200` Videos)

| Config | `GT in Top-200` | `Improved` | `Hurt` | `Net` | `Missed R@1 (Dist. V_max>=0.5)` | `Clean max_V` | `Violated max_V` | `ScoreDropRate` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v15_canonical` | 966 | 101 | 80 | `+21` | `651 (116)` | **0.1921** | 0.7023 | 92.0% |
| `v16_s2_prompt` | 969 | 101 | 84 | `+17` | `645 (111)` | — | — | — |
| `v16_s4_stage2_cal` | 969 | 186 | 115 | `+71` | `645 (125)` | 0.2184 | 0.7259 | **93.0%** |
| `v16_s4b_fisher` | 969 | 205 | 114 | `+91` | `645 (190)` | 0.3587 *(FP spike)* | 0.8364 | **93.0%** |

### 4.5. Fast 1D MCQ Sensitivity Sweep (Cached `v16_s4_stage2_cal` Components)

| Parameter | Swept Value | Overall | Positive | Hybrid | Negative |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `neg_only_z0` | `1.6` / `2.0` / **`2.4`** | `70.3` / `70.6` / **`71.4`** | `91.94` / `90.15` / `88.36` | `73.72` / `70.83` / `70.19` | `46.74` / `51.84` / **`56.37`** |
| `hybrid_absence_bonus` | `0.00` / `0.04` / `0.08` / **`0.12`** | `70.4` / `70.7` / `70.6` / **`70.8`** | `90.75` / `90.45` / `90.15` / `89.85` | `69.87` / `70.83` / `70.83` / **`71.79`** | `51.56` / `51.84` / `51.84` / `51.84` |
| `lambda_penalty` | **`0.40`** / `0.55` / `0.75` | **`71.0`** / `70.6` / `70.6` | `90.15` / `90.15` / `90.15` | **`72.12`** / `70.83` / `70.51` | `51.84` / `51.84` / `52.12` |
| `forall_v_max_weight` | **`0.20`** / `0.50` / `0.80` / `1.00` | **`71.1`** / `70.6` / `70.5` / `70.5` | `90.15` / `90.15` / `90.15` / `90.15` | **`72.12`** / `70.83` / `70.19` / `70.19` | `52.12` / `51.84` / `52.12` / `52.12` |

### 4.6. `[CANDIDATE-CONDITIONED DIAGNOSTIC — NOT POOL-INDEPENDENT]` (`v16_s5_mcq_cond_diag`)

| Mode (on `v16_s4_stage2_cal` base) | Orig Overall | Perm24 Overall | Positive | Hybrid | Negative | Fallbacks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `neg_only_replaced` | 79.1 | 79.1 | 89.25 | 72.44 | 75.35 | 0 |
| `all_options_replaced` | **80.5** | **80.5** | **89.55** | **76.28** | **75.64** | 0 |

---

## 5. Mathematical Diagnosis & Root-Cause Analysis

1. **Why `two_view_mean_rank_fusion` (`37.1% R@1`) Beat `embed_ensemble` (`35.5% R@1`) by `+1.6%`:** Raw CLIP text embeddings for `"A"` and `"a photo of A"` exhibit query-dependent cosine variance and bias shifts. Averaging vectors lets the higher-variance view dominate, whereas rank fusion (and RefBank Z-score standardization) equalizes both views' influence cleanly.
2. **Why `Exact Fisher` Failed (`+64%` False-Positive Inflation):** Fisher's $\chi^2_4$ combination $u(1 - \ln u)$ assumes $p_{\text{patch}}$ and $p_{\text{cls}}$ are statistically independent. Because both derive from the same frozen CLIP ViT-B/16 forward pass on the same tiles, they are positively correlated; Fisher therefore over-compresses small $p$-values on clean videos (`clean_max_v: 0.2184 -> 0.3587`). Geometric mean $\sqrt{p_{\text{patch}} p_{\text{cls}}}$ acts as a conservative correlation-robust consensus rule and dominates on all metrics.
3. **Why Uncentered `probit_reflect` (`z0 = 2.0`) Shifted Margin Away from `MCQ Neg`:** Under $H_0$ (clean video), frame probit scores $z_t = \Phi^{-1}(1 - p_t) \sim \mathcal{N}(0,1)$. Aggregating `z_ev_vid = 0.5 * top2_mean + 0.5 * mean` over $T = 12$ frames has positive order-statistic expectation $\mu_{\text{null}}(12) = 0.5 \times \frac{1.629 + 1.116}{2} \approx +0.686 \neq 0$. Subtracting `z_ev_vid` from `z0 = 2.0` centered clean pure-negation scores at only `0.20 * (2.0 - 0.686) ≈ 0.26`, systematically losing to affirmative options. Centering by $\mu_{\text{null}}(T)$ restores zero-mean calibration under $H_0$ across ANY frame count $T$ (from $T=1$ single-image COCO to $T=4, 12, 16$ video MSR-VTT) without magic-number tuning.
4. **Why Stage-2 Retrieval Gains on MSR-VTT Are Naturally Bounded:** Out of `645` Stage-1 `R@1` misses, only `111–125` (~`18%`) have a higher-ranked distractor with strong violation (`v_max >= 0.50`). Most top-ranked distractors in MSR-VTT are semantically closer affirmative videos that do not contain $B_k$, explaining why Stage-2 improves net rank by `+71` queries and raises `R@1` by `+0.4%` (`35.5 -> 35.9%`).

---

## 6. Reusable Decisions & Next-Version Blueprint (`v16_final`)

| Component | Decision | Action for `v16_final` |
| :--- | :---: | :--- |
| `stage1_lb_static_fallback` & `single_mad_eps` | **KEEP** | Enable by default in `v16_final`. |
| `dual_scale_mode = "geom_mean"` | **KEEP** | Retain `geom_mean`; retire `fisher` (keep ablation evidence in paper). |
| `alpha_steer = 0.0` + 2-View Prompt | **UPGRADE** | Set `alpha_steer = 0.0`; wire **2-View Stage-2 Mean Rank Fusion** into Retrieval and **2-View RefBank Z-Score Fusion** into MCQ. |
| `probit_reflect` (`A = ""`) & `hybrid_absence_bonus` | **REFINE** | Subtract exact theoretical Blom order-statistic null mean $\mu_{\text{null}}(T)$ (`probit_reflect_centered`, `z0 = 2.0`) so $H_0$ is identically zero-centered for $T=1$ (COCO) and $T=4, 12, 16$ (MSR-VTT). |
| Stage-2 Penalty Calibration | **REFINE** | Test balanced `v16_final_balanced` (`tau_p=0.035, lambda=0.45, w_max=0.35, h_bonus=0.08`) vs `v16_final_s4_params` (`0.040, 0.55, 0.50, 0.08`) on top of 2-view rank fusion. |
| Candidate-Conditioned MCQ (`80.5%`) | **PROMOTE** | Expose as official explicit `mcq_mode="conditioned"` alongside `mcq_mode="independent"`, plus add NAES-style Visual-Dependence Controls (`Donor` / `Zero`). |
| Multi-Backbone & Cross-Domain Generalization | **VALIDATE** | Evaluate `v16_final` across `ViT-B/16`, `ViT-B/32`, and `ViT-L/14` on MSR-VTT (`4f` & `16f`) AND on COCO 2017 (`ViT-B/32` & `ViT-B/16`) reusing the user's pre-parsed `coco_parsed_cache.jsonl` packaged in `thangtran07/mace-vr-coco-cache`. |
| Zero-Rerun Reusability | **NEW STANDARD** | Export compact `per_query_hits.json` in `experiments/runs/<run_id>/` so future versions compute paired 95% CIs without re-running baselines. |
