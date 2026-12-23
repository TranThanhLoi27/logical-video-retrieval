# MACE-VR v16 Overnight Evaluation Summary

- **Updated UTC:** `2026-12-22T17:46:23.400354+00:00`
- **Commit SHA:** `e927586757f9d02246f5209e3facf73d7f6041ad` (dirty=`False`)
- **Videos Indexed:** `1000` | **Frames:** `13949`

## 1. Pool-Independent Retrieval & MCQ Matrix (NegBench MSR-VTT, N=1,000)

| Config | S1 R@1 | S1 R@5 | S1 R@10 | S2 R@1 | S2 R@5 | S2 R@10 | UNSAT% | MCQ Orig | MCQ Perm24 | Pos | Hybrid | Neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v15_canonical` | 34.9 | 56.8 | 68.2 | 34.9 | 56.7 | 68.1 | 0.0 | 70.4 | 70.4 | 84.18 | 66.67 | 60.62 |
| `v16_s1_bugfix` | 34.9 | 56.8 | 68.2 | 34.9 | 56.7 | 68.1 | 0.0 | 70.4 | 70.4 | 84.18 | 66.67 | 60.62 |
| `v16_s2_prompt` | 35.5 | 58.0 | 69.2 | 35.5 | 58.3 | 68.9 | 0.0 | 71.6 | 71.6 | 85.97 | 67.95 | 61.19 |
| `v16_s3_neg_reflect` | 35.5 | 58.0 | 69.2 | 35.5 | 58.3 | 68.9 | 0.0 | 71.2 | 71.2 | 90.45 | 71.79 | 52.41 |
| `v16_s4_stage2_cal` | 35.5 | 58.0 | 69.2 | 35.9 | 58.4 | 68.5 | 0.0 | 70.6 | 70.6 | 90.15 | 70.83 | 51.84 |
| `v16_s4b_fisher` | 35.5 | 58.0 | 69.2 | 35.7 | 57.9 | 68.3 | 0.0 | 69.7 | 69.7 | 90.75 | 69.87 | 49.58 |

## 2. Stage-1 Diagnostic Sub-Table (`v16_s2_prompt`, `has_A` subset)

| Variant | R@1 | R@5 | R@10 | R@200 |
|---|---:|---:|---:|---:|
| `alpha_0.000` | 35.5 | 58.2 | 69.2 | 96.8 |
| `alpha_0.008` | 35.5 | 58.0 | 69.2 | 96.9 |
| `single_view_A` | 34.9 | 56.8 | 68.4 | 96.8 |
| `two_view_embed_ensemble` | 35.5 | 58.2 | 69.2 | 96.8 |
| `two_view_mean_rank_fusion` | 37.1 | 58.2 | 69.1 | 96.8 |

## 3. [CANDIDATE-CONDITIONED DIAGNOSTIC — NOT POOL-INDEPENDENT]

| Mode | Orig Overall | Perm24 Overall | Pos | Hybrid | Neg | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| `neg_only_replaced` | 79.1 | 79.1 | 89.25 | 72.44 | 75.35 | 0 |
| `all_options_replaced` | 80.5 | 80.5 | 89.55 | 76.28 | 75.64 | 0 |
