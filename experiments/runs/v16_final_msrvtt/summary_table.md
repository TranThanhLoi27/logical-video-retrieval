# MACE-VR v16_final Multi-Backbone MSR-VTT Evaluation Summary

- **Updated UTC:** `2026-12-23T05:15:30.883367+00:00`
- **Commit SHA:** `0321ef032fda7259c8188082fd3bb36547554cf7` (dirty=`False`)

## 1. Retrieval (`R-Neg` & `R-Std`) and MCQ (`Indep` & `Cond`)

| Config | S1 R@1 | S2 R@1 | S2 R@5 | S2 R@10 | R@200 | R-Std@1/5/10 | MCQ Indep | MCQ Cond(All) | MCQ Cond(NegOnly) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vitb16_v15_canonical_16f` | 34.9 | 34.9 | 56.7 | 68.1 | 96.6 | 35.1/56.2/67.2 | 70.4 | - | - |
| `vitb16_v16_final_balanced` | 35.2 | 35.4 | 57.4 | 68.5 | 96.8 | 36.2/57.4/68.5 | 72.6 | 79.7 | 79.2 |
| `vitb16_v16_final_balanced [4f]` | 32.4 | 32.7 | 57.2 | 66.9 | 95.7 | 33.5/56.4/65.8 | - | - | - |
| `vitb16_v16_final_s4_params` | 35.2 | 35.4 | 57.4 | 68.7 | 96.8 | 36.2/57.4/68.5 | 72.2 | 79.7 | 78.6 |
| `vitb32_v16_final_balanced` | 32.3 | 32.1 | 56.6 | 66.5 | 96.6 | 32.1/55.7/66.8 | 69.9 | 75.5 | 75.4 |
| `vitb32_v16_final_balanced [4f]` | 31.0 | 30.8 | 53.8 | 62.6 | 95.5 | 29.1/51.5/63.0 | - | - | - |
