# MACE-VR 2.0-Frame: Training-Free Logical Video & Frame Retrieval

A training-free framework for open-vocabulary **logical video & frame retrieval with complex negation** on consumer **8 GB GPUs** (peak verification VRAM $\le 1.6\text{ GB}$).

---

## Architecture Highlights
- **Method 1 — Structured Query Decomposer ([`method/method1_decomposer.py`](method/method1_decomposer.py)):** Uses `Qwen/Qwen2.5-3B-Instruct` (4-shot NegBench prompt) or local GGUF + deterministic double-negation folding + WordNet WSD taxonomic conflict guard + post-parse repair to split raw queries into affirmative anchor $A$ and atomic negative constraints $\{B_k, \mathcal{H}_k, C_k^{\text{keep}}, \mathcal{E}_{\text{lex}}, \text{rel}_k, \text{scope}_k\}$.
- **Multi-Tile Voronoi & ClearCLIP Surgery ([`method/tiling_voronoi.py`](method/tiling_voronoi.py), [`method/clearclip_extractor.py`](method/clearclip_extractor.py)):** Zero-crop multi-tile windowing ($\ge 22.0\%$ overlap) with exact Voronoi patch ownership and residual/FFN-free ClearCLIP $QQ^\top$ $1\times 1$ visual features, aligned `cosine = 1.000` on the `[CLS]` stream with `open_clip`.
- **Stage 1 & Stage 2 Calibration ([`method/calibration_bank.py`](method/calibration_bank.py), [`method/spatial_grounding.py`](method/spatial_grounding.py), [`method/scoring_pipeline.py`](method/scoring_pipeline.py)):** Vectorized Stage 1 Z-score filtering, deduplicated round-robin $V_{\text{eval}} = 10$ frame selection, subject-anchored spatial grounding, non-parametric empirical $p$-value `RefBank` (`int8 + fp16` scale), squared-hinge + Noisy-OR fusion, and `UNSATISFIABLE` gating.

---

## Quickstart: Hướng dẫn cài đặt & chạy từ đầu

### 1. Clone repo & cài đặt thư viện
```bash
git clone https://github.com/TranThanhLoi27/logical-video-retrieval.git
cd logical-video-retrieval
pip install -r method/requirements.txt
```

### 2. Chạy kiểm thử đơn vị (không cần tải video/GPU)
```bash
python -m unittest method/tests/test_method.py -v
```

### 3. Chuẩn bị dữ liệu `NegBench` + `MSR-VTT`
1. Tải video `MSRVTT_Videos.zip` từ HuggingFace (`https://huggingface.co/datasets/friedrichor/MSR-VTT/resolve/main/MSRVTT_Videos.zip`) và giải nén vào `datasets/msrvtt/` (sao cho có các file `datasets/msrvtt/video/video*.mp4`).
2. Tải repo/CSV đánh giá của [NegBench (CVPR 2025)](https://github.com/moha23/NegBench) đặt vào `datasets/negbench/data/evaluation data/videos/` (`msr_vtt_retrieval_rephrased_llama.csv` và `msr_vtt_mcq_rephrased_llama.csv`).

### 4. Chạy Method 1 — Tách câu truy vấn bằng LLM (`Qwen2.5-3B-Instruct`)
Chạy offline 1 lần để tách toàn bộ câu truy vấn ra `datasets/cache/parsed_cache.jsonl` (tự tải WordNet & model `Qwen/Qwen2.5-3B-Instruct` từ HuggingFace, sau đó giải phóng GPU):
```bash
python -m method.scripts.preparse_queries \
  --retrieval-csv "datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv" \
  --mcq-csv "datasets/negbench/data/evaluation data/videos/msr_vtt_mcq_rephrased_llama.csv" \
  --out datasets/cache/parsed_cache.jsonl \
  --model Qwen/Qwen2.5-3B-Instruct \
  --batch-size 32
```

### 5. Dựng kho hiệu chuẩn `Calibration RefBank` (2,000 video train không rò rỉ test)
```bash
python -m method.scripts.build_msrvtt_refbank \
  --video-dir datasets/msrvtt/video \
  --test-csv "datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv" \
  --out datasets/cache/msrvtt_refbank.pt \
  --num-clips 2000 \
  --device cuda
```

### 6. Chạy đánh giá `NegBench MSR-VTT` (Retrieval & MCQ)
```bash
# Đánh giá Retrieval (1,000 video)
python -m method.scripts.eval_negbench_msrvtt \
  --task retrieval \
  --video-dir datasets/msrvtt/video \
  --csv "datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv" \
  --refbank datasets/cache/msrvtt_refbank.pt \
  --parsed-cache datasets/cache/parsed_cache.jsonl \
  --device cuda

# Đánh giá MCQ 4 lựa chọn (1,000 video)
python -m method.scripts.eval_negbench_msrvtt \
  --task mcq \
  --video-dir datasets/msrvtt/video \
  --csv "datasets/negbench/data/evaluation data/videos/msr_vtt_mcq_rephrased_llama.csv" \
  --refbank datasets/cache/msrvtt_refbank.pt \
  --parsed-cache datasets/cache/parsed_cache.jsonl \
  --device cuda
```
*Mẹo:*
- Nếu không chạy Bước 4 trước, bạn có thể truyền `--hf-model Qwen/Qwen2.5-3B-Instruct` trực tiếp vào `eval_negbench_msrvtt` để LLM tách câu ngay trong lúc chạy.
- Từ **v15**, hệ thống bật mặc định **NACLIP $3\times 3$ smoothing**, **Auto-Context Orthogonal**, **Strict Primary Concept**, và **Fisher Dual-Scale (`1×1` ClearCLIP × `[CLS]`)** cho nhãn toàn cục; có thể tắt từng thành phần để ablation bằng `--no-naclip`, `--no-auto-orth`, `--no-strict-concept`, `--no-dual-scale-cls`, hoặc bật keyframe dHash bằng `--use-dhash --stride-sec 0.5`.

### Chạy trọn gói 1-Click trên Kaggle GPU (`T4 / P100`)
- Pipeline chính: [`kaggle_bundle/kernel/run_mace_vr.py`](kaggle_bundle/kernel/run_mace_vr.py) tự động cài package, tải `MSRVTT_Videos.zip`, chạy `preparse_queries` (nếu chưa có cache), dựng `RefBank`, chạy Retrieval + Counterfactual Negation Check và xuất `results.txt`.
- Đối chứng baseline `4-frame` vs `16-frame`: [`kaggle_bundle/baselines_kernel/run_baselines.py`](kaggle_bundle/baselines_kernel/run_baselines.py) đánh giá `OpenAI CLIP ViT-B/32, ViT-B/16, ViT-L/14`, `NegCLIP`, `ConCLIP` ở cả 4 frame và 16 frame theo đúng chuẩn `UniformFrameSampler + VideoCLIP`.

---

## Verified Results on NegBench MSR-VTT ($N = 1,000$)

| Run / Configuration | Retrieval `R@1` | Retrieval `R@5` | Retrieval `R@10` | `UNSAT` | MCQ Overall | MCQ Pos (`335`) | MCQ Hybrid (`312`) | MCQ Neg (`353`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **v6** (`Qwen2.5-1.5B` zero-shot) | `0.00%` | `0.50%` | `0.80%` | `27.90%` | `30.30%` | `11.94%` | `28.21%` | **`49.58%`** |
| **v7** (`Qwen2.5-3B` + 4-shot + Guard) | `0.10%` | `0.50%` | `0.80%` | `98.60%` | `35.40%` | `34.93%` | `26.92%` | `43.34%` |
| **v10 Stage 1 Coarse** | `24.40%` | `41.90%` | `51.90%` | — | — | — | — | — |
| **v10 (`Uniform 1s + ClearCLIP 1×1`)** | `25.80%` | `41.60%` | `49.00%` | `0.20%` | `53.10%` | `88.36%` | **`58.65%`** | `14.73%` |
| **v11** (`dHash` + Dual-Scale `2*min`) | `8.80%` | `13.70%` | `16.90%` | `0.10%` | `44.80%` | **`93.13%`** | `22.44%` | `18.70%` |
| **v12** (`z_A` centered + `min_t` invariant) | `19.00%` | `31.40%` | `37.20%` | `0.10%` | **`60.40%`** | **`93.13%`** | `52.88%` | `35.98%` |
| **v13** (`16f` + Top-1/3 Stage 1, 60.9m) | `31.10%` | `51.90%` | `63.30%` | `0.00%` | — | — | — | — |
| **v14** (Vectorized Stage 2 `int8`, 16.2m) | `31.90%` | `53.90%` | `64.80%` | `0.00%` | — | — | — | — |
| **v15** (`NACLIP` + `AutoOrth` + `Fisher`, 19.0m) | **`34.90%`** | **`56.70%`** | **`68.10%`** | `0.00%` | — | — | — | — |

*Ở `v15`: Stage 1 đạt `34.90% / 56.80% / 68.20%`; kiểm định phản thực tế trên $200$ video thật đạt `Clean max_V = 0.1921` vs `Violated max_V = 0.7023`, `ScoreDropRate = 92.00%`.*

### Fair Same-Frame Comparison (`16 frames` vs `4 frames` on NegBench MSR-VTT Retrieval, $N = 1,000$)

| Method / Model | Backbone | Tuned Weights? | `4f-Neg` (`R@1 / R@5 / R@10`) | `16f-Neg` (`R@1 / R@5 / R@10`) | `16f-Std` (`R@1 / R@5`) |
|---|---|---:|---:|---:|---:|
| OpenAI CLIP (`openai`) | `ViT-B/32` | No | `23.30% / 47.30% / 57.80%` | `25.20% / 49.10% / 59.10%` | `30.60% / 52.00%` |
| OpenAI CLIP (`openai`) | **`ViT-B/16`** | No | `28.00% / 49.90% / 60.30%` | `28.80% / 50.20% / 60.70%` | `34.00% / 54.80%` |
| OpenAI CLIP (`openai`) | `ViT-L/14` | No | `29.50% / 52.70% / 61.90%` | `29.60% / 53.10% / 62.70%` | `34.40% / 59.30%` |
| ConCLIP (`jaisidhsingh/conclip`) | `ViT-B/32` | Yes | `24.00% / 45.70% / 55.50%` | `25.60% / 46.60% / 56.00%` | `31.80% / 55.30%` |
| ConCLIP (`jaisidhsingh/conclip`) | **`ViT-B/16`** | Yes | `27.80% / 50.70% / 59.60%` | `29.10% / 50.70% / 59.70%` | `34.10% / 56.30%` |
| CLIP + CC12M-NegFull (`CVPR 25`) | `ViT-B/32` | Yes (~70M) | `25.70% / 48.30% / 57.70%` | `27.00% / 49.90% / 59.90%` | `28.70% / 52.70%` |
| NegCLIP + CC12M-NegFull (`CVPR 25`) | `ViT-B/32` | Yes (~70M) | `29.70% / 54.70% / 63.90%` | `29.50% / 55.80% / 64.20%` | `33.70% / 57.20%` |
| NegCLIP (`ICLR 23`) | `ViT-B/32` | Yes | `30.40% / 53.90% / 65.00%` | `32.20% / 56.00% / 65.10%` | `34.10% / 58.50%` |
| **`MACE-VR v15` (Ours)** | **`ViT-B/16`** | **No (Frozen)** | — | **`34.90% / 56.70% / 68.10%`** | — |

---

## Verified Results on NegBench COCO 2017 (`val2017`, `N = 5,000` images)

Zero-leakage evaluation of frozen **`MACE-VR v15`** (`0%` vision training; `RefBank` built from `2,000` `train2017` images + `captions_train2017.json`) vs. OpenAI CLIP and fine-tuned baselines using identical `val2017` splits (`25,013` `R-Neg`, `25,014` `R-Std`, `5,914` MCQ). Full provenance in [`experiments/runs/coco_v15_results.json`](experiments/runs/coco_v15_results.json) and [`experiments/EXPERIMENT_LEDGER.md`](experiments/EXPERIMENT_LEDGER.md).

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

## Repository Structure
- `method/` — Core implementation (`config.py`, `method1_decomposer.py`, `tiling_voronoi.py`, `clearclip_extractor.py`, `calibration_bank.py`, `spatial_grounding.py`, `scoring_pipeline.py`, `pipeline.py`)
- `method/scripts/` — Offline LLM decomposer (`preparse_queries.py`), RefBank builder (`build_msrvtt_refbank.py`), NegBench MSR-VTT runner (`eval_negbench_msrvtt.py`), and NegBench COCO 2017 runner (`eval_negbench_coco.py`)
- `scripts/run_coco_baselines.py` — Standalone NegBench COCO 2017 baseline benchmark runner (OpenAI CLIP, NegCLIP, ConCLIP, and CC12M-NegFull Drive checkpoints)
- `method/tests/test_method.py` — Unit tests (12/12 passing) verifying mathematical invariants, NACLIP smoothing, & parser guards
- `kaggle_bundle/kernel/run_mace_vr.py` — Self-contained Kaggle GPU runner (`v15`)
- `kaggle_bundle/baselines_kernel/run_baselines.py` — NegBench 4-frame vs 16-frame baseline comparison runner
- `RESEARCH_WORKLOG.md` — Persistent experiment chronicle, weakness diagnoses, & literature log
- `report.md` — Full Vietnamese technical methodology report

## Governance & Kaggle Workflow
- [`AGENTS.md`](AGENTS.md) — Canonical multi-agent governance, SSOT hierarchy, and scientific rules
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Team & agent Git workflow, Issue/PR templates, hooks, and CI gates
- [`CHANGELOG_AGENTS.md`](CHANGELOG_AGENTS.md) — Chronological agent change log
- [`experiments/EXPERIMENT_LEDGER.md`](experiments/EXPERIMENT_LEDGER.md) — Structured experiment provenance ledger
- [`docs/CITATIONS_REGISTRY.md`](docs/CITATIONS_REGISTRY.md) — Verified citations and external baseline provenance
- [`KAGGLE_WORKFLOW.md`](KAGGLE_WORKFLOW.md) — Standardized Kaggle Pass-1 preprocessing and `--pull-cache` workflow
