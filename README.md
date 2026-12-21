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
- Các cờ thử nghiệm mở rộng (tắt mặc định để giữ cấu hình đạt `25.80% R@1` ở v10): `--use-dhash --stride-sec 0.5` (tách keyframe theo bit-change `dHash` + lọc nhòe Laplacian) và `--dual-scale-cls` (kết hợp `1×1` ClearCLIP với `[CLS]` ở ràng buộc toàn cục).

### Chạy trọn gói 1-Click trên Kaggle GPU (`T4 / P100`)
Script [`kaggle_bundle/kernel/run_mace_vr.py`](kaggle_bundle/kernel/run_mace_vr.py) tự động cài package, tải `MSRVTT_Videos.zip`, tự chạy `preparse_queries` (nếu chưa có `parsed_cache.jsonl`), dựng `RefBank`, và xuất kết quả ra `results.txt`.

---

## Verified Results on NegBench MSR-VTT ($N = 1,000$)

| Run / Configuration | Retrieval `R@1` | Retrieval `R@5` | Retrieval `R@10` | `UNSAT` | MCQ Overall | MCQ Pos (`335`) | MCQ Hybrid (`312`) | MCQ Neg (`353`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **v6** (`Qwen2.5-1.5B` zero-shot) | `0.00%` | `0.50%` | `0.80%` | `27.90%` | `30.30%` | `11.94%` | `28.21%` | **`49.58%`** |
| **v7** (`Qwen2.5-3B` + 4-shot + Guard) | `0.10%` | `0.50%` | `0.80%` | `98.60%` | `35.40%` | `34.93%` | `26.92%` | `43.34%` |
| **v10 Stage 1 Coarse** | `24.40%` | **`41.90%`** | **`51.90%`** | — | — | — | — | — |
| **v10 (`Uniform 1s + ClearCLIP 1×1`)** | **`25.80%`** | `41.60%` | `49.00%` | `0.20%` | **`53.10%`** | `88.36%` | **`58.65%`** | `14.73%` |
| **v11** (`dHash` + Dual-Scale `[CLS]` + Clean Parser) | `8.80%` | `13.70%` | `16.90%` | **`0.10%`** | `44.80%` | **`93.13%`** | `22.44%` | `18.70%` |

---

## Repository Structure
- `method/` — Core implementation (`config.py`, `method1_decomposer.py`, `tiling_voronoi.py`, `clearclip_extractor.py`, `calibration_bank.py`, `spatial_grounding.py`, `scoring_pipeline.py`, `pipeline.py`)
- `method/scripts/` — Offline LLM decomposer (`preparse_queries.py`), RefBank builder (`build_msrvtt_refbank.py`), and NegBench MSR-VTT runner (`eval_negbench_msrvtt.py`)
- `method/tests/test_method.py` — Unit tests verifying mathematical invariants & parser guards
- `kaggle_bundle/kernel/run_mace_vr.py` — Self-contained Kaggle GPU runner
- `report.md` — Full Vietnamese technical methodology report
