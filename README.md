# MACE-VR 2.0-Frame: Training-Free Logical Video & Frame Retrieval

A training-free framework for open-vocabulary logical video & frame retrieval with complex negation on consumer **8 GB GPUs** (peak VRAM $\le 1.6\text{ GB}$).

## Overview
- **Method 1 ([method/method1_decomposer.py](method/method1_decomposer.py)):** Decomposes natural-language queries via few-shot `Qwen2.5` + deterministic double-negation folding + WordNet WSD taxonomic conflict guard into positive anchor $A$ and atomic negation constraints $\{B_k, \mathcal{H}_k, C_k^{\text{keep}}, \mathcal{E}_{\text{lex}}, \text{rel}_k, \text{scope}_k\}$.
- **Multi-Tile Voronoi & ClearCLIP Surgery ([method/tiling_voronoi.py](method/tiling_voronoi.py), [method/clearclip_extractor.py](method/clearclip_extractor.py)):** Zero-crop multi-tile windowing ($\ge 22.0\%$ overlap) with exact Voronoi patch ownership and residual/FFN-free ClearCLIP $QQ^\top$ $1\times 1$ visual features, aligned `cosine = 1.000` on the `[CLS]` stream with `open_clip`.
- **Stage 1 & Stage 2 Calibration ([method/calibration_bank.py](method/calibration_bank.py), [method/spatial_grounding.py](method/spatial_grounding.py), [method/scoring_pipeline.py](method/scoring_pipeline.py)):** Vectorized Stage 1 Z-score filtering, round-robin $V_{\text{eval}} = 10$ frame selection, subject-anchored spatial grounding, non-parametric empirical $p$-value `RefBank` (`int8 + fp16` scale), squared-hinge + Noisy-OR fusion, and `UNSATISFIABLE` gating.

## Verified Results on NegBench MSR-VTT ($N = 1,000$)

| Run / Configuration | Retrieval `R@1` | Retrieval `R@5` | Retrieval `R@10` | `UNSAT` | MCQ Overall | MCQ Pos (`335`) | MCQ Hybrid (`312`) | MCQ Neg (`353`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **v6** (`Qwen2.5-1.5B` zero-shot) | `0.00%` | `0.50%` | `0.80%` | `27.90%` | `30.30%` | `11.94%` | `28.21%` | **`49.58%`** |
| **v7** (`Qwen2.5-3B` + 4-shot + Guard) | `0.10%` | `0.50%` | `0.80%` | `98.60%` | `35.40%` | `34.93%` | `26.92%` | `43.34%` |
| **v10 Stage 1 Coarse** | `24.40%` | **`41.90%`** | **`51.90%`** | — | — | — | — | — |
| **v10 (`Uniform 1s + ClearCLIP 1×1`)** | **`25.80%`** | `41.60%` | `49.00%` | `0.20%` | **`53.10%`** | `88.36%` | **`58.65%`** | `14.73%` |
| **v11** (`dHash` + Dual-Scale `[CLS]` + Clean Parser) | `8.80%` | `13.70%` | `16.90%` | **`0.10%`** | `44.80%` | **`93.13%`** | `22.44%` | `18.70%` |

*(Default settings in `method/` preserve the verified v10 `Uniform 1.0s` + `ClearCLIP 1×1` retrieval pipeline alongside the cleaned v11 parser guard; `--use-dhash` and `--dual-scale-cls` flags in [method/scripts/eval_negbench_msrvtt.py](method/scripts/eval_negbench_msrvtt.py) remain toggleable for ablations.)*

## Installation & Unit Tests

```bash
pip install -r method/requirements.txt
python -m unittest method/tests/test_method.py -v
```

## Structure
- `method/` — Core implementation (`config.py`, `method1_decomposer.py`, `tiling_voronoi.py`, `clearclip_extractor.py`, `calibration_bank.py`, `spatial_grounding.py`, `scoring_pipeline.py`, `pipeline.py`)
- `method/scripts/` — RefBank builder (`build_msrvtt_refbank.py`) and NegBench MSR-VTT evaluation runner (`eval_negbench_msrvtt.py`)
- `method/tests/test_method.py` — Mathematical & pipeline unit tests
- `kaggle_bundle/kernel/run_mace_vr.py` — Kaggle GPU execution script
- `report.md` — Full Vietnamese technical methodology report
