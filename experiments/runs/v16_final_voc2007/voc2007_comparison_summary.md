# NegBench VOC2007 MCQ — MACE-VR vs. Frozen Backbones & Baselines (N = 5031)

- **Repo Commit SHA:** `c894a1cedc7c292bad4db349c943f6451af682dd`
- **Split Policy:** Strict 3-way (`RefBank`: `2,000 / 2501` `train.txt` only; `val.txt` `2510` untouched; `test.txt` `4952` eval, `0` overlap)

## 1. Main MCQ Comparison Table
| Method                              | Backbone   | Fine-tuned?   | Orig Acc   | Perm24 Indep   | Positive   | Hybrid   | Negative   | NegViol↓ (Neg)   | NegViol↓ (N+H)   | Cond(All) Diag   |
|-------------------------------------|------------|---------------|------------|----------------|------------|----------|------------|------------------|------------------|------------------|
| OpenAI CLIP (Backbone)              | ViT-B-32   | No (Frozen)   | 38.70%     | 38.70%         | 82.55%     | 58.93%   | 3.35%      | 96.65%           | 68.18%           | —                |
| OpenAI CLIP (Backbone)              | ViT-B-16   | No (Frozen)   | 38.14%     | 38.14%         | 86.66%     | 55.79%   | 4.01%      | 95.99%           | 69.46%           | —                |
| OpenAI CLIP (Backbone)              | ViT-L-14   | No (Frozen)   | 39.10%     | 39.10%         | 79.18%     | 61.94%   | 2.22%      | 97.78%           | 67.19%           | —                |
| NegCLIP (ICLR 2023)                 | ViT-B-32   | Yes           | 31.23%     | 31.23%         | 72.58%     | 43.72%   | 4.81%      | 95.19%           | 75.26%           | —                |
| ConCLIP (WACV 2025)                 | ViT-B-32   | Yes           | 38.06%     | 38.06%         | 24.63%     | 56.69%   | 22.82%     | 77.18%           | 59.83%           | —                |
| ConCLIP (WACV 2025)                 | ViT-B-16   | Yes           | 34.90%     | 34.90%         | 23.17%     | 55.43%   | 17.11%     | 82.89%           | 63.26%           | —                |
| CLIP + CC12M-NegFull (CVPR 2025)    | ViT-B-32   | Yes (~70M)    | 60.64%     | 60.64%         | 85.04%     | 80.25%   | 32.20%     | 67.80%           | 43.18%           | —                |
| NegCLIP + CC12M-NegFull (CVPR 2025) | ViT-B-32   | Yes (~70M)    | 58.86%     | 58.86%         | 90.76%     | 83.98%   | 22.21%     | 77.79%           | 46.15%           | —                |
| MACE-VR v15_canonical (Ours)        | ViT-B-32   | No (Frozen)   | 76.01%     | 76.00%         | 75.95%     | 71.59%   | 80.65%     | 19.35%           | 23.99%           | 79.96%           |
| MACE-VR v16_final (Ours)            | ViT-B-32   | No (Frozen)   | 76.47%     | 76.47%         | 84.75%     | 78.05%   | 72.14%     | 27.86%           | 24.83%           | 80.22%           |
| MACE-VR v15_canonical (Ours)        | ViT-B-16   | No (Frozen)   | 78.93%     | 78.92%         | 80.21%     | 73.70%   | 83.99%     | 16.01%           | 21.28%           | 83.74%           |
| MACE-VR v16_final (Ours)            | ViT-B-16   | No (Frozen)   | 78.77%     | 78.77%         | 90.03%     | 80.16%   | 73.69%     | 26.31%           | 22.99%           | 84.24%           |

## 2. Paired Bootstrap 95% CIs (10,000 resamples, seed=42)
| Comparison (Indep Perm24)                       |   Delta (pp) | 95% Bootstrap CI   | Significant?   |
|-------------------------------------------------|--------------|--------------------|----------------|
| MACE-VR v15 vs Raw OpenAI CLIP (ViT-B/32)       |        37.3  | [+35.67, +38.94]   | YES            |
| MACE-VR v16_final vs Raw OpenAI CLIP (ViT-B/32) |        37.77 | [+36.20, +39.34]   | YES            |
| MACE-VR v16_final vs v15_canonical (ViT-B/32)   |         0.47 | [-0.32, +1.23]     | NO             |
| MACE-VR v15 vs Raw OpenAI CLIP (ViT-B/16)       |        40.78 | [+39.04, +42.49]   | YES            |
| MACE-VR v16_final vs Raw OpenAI CLIP (ViT-B/16) |        40.63 | [+38.96, +42.24]   | YES            |
| MACE-VR v16_final vs v15_canonical (ViT-B/16)   |        -0.15 | [-0.97, +0.68]     | NO             |

## 3. Visual-Dependence Controls (Stratified N = 500)
| Config                   |   N | Real Indep   | Donor(5s) Indep   | Zero Indep   | Real Cond   | Donor(5s) Cond   |
|--------------------------|-----|--------------|-------------------|--------------|-------------|------------------|
| voc2007_vitb32_v16_final | 500 | 78.00%       | 27.88%            | 20.40%       | 81.00%      | 36.52%           |
| voc2007_vitb16_v16_final | 500 | 81.80%       | 29.16%            | 20.40%       | 84.00%      | 39.36%           |
