# MACE-VR 2.0-Frame (`method/`)

Training-free implementation of **`MACE-VR v16_final`** (`vitb16_v16_final_balanced`, `0` trained CLIP parameters, consumer GPU `<= 8 GB`). Canonical `MACEConfig()` defaults remain backward-compatible with `v15`; use `MACEConfig.v16_final()` for the official `v16_final` configuration.

## Module Layout
* `config.py`: `MACEConfig()` (`v15` defaults) and `MACEConfig.v16_final()` (`tau_p=0.035`, `lambda_penalty=0.45`, `forall_v_max_weight=0.35`, `neg_only_mode="probit_reflect_centered"`, `neg_only_z0=2.0`, `hybrid_absence_bonus=0.08`, `alpha_steer=0.0`, `dual_scale_mode="geom_mean"`, `N_ref=2,000`, `chunk=500`, `top_m_videos=200`, `v_eval_per_video=12`).
* `method1_decomposer.py`: `Method 1` (`Qwen/Qwen2.5-3B-Instruct` 4-shot or local GGUF CPU `n_ctx=2048` + double-negation folding + WordNet WSD Taxonomic Guard + post-parse repair).
* `tiling_voronoi.py`: Zero-crop Multi-Tile windowing (`>= 22.0%` overlap) and exact Voronoi patch ownership.
* `clearclip_extractor.py`: Frozen `ClearCLIP` surgery (`ViT-B/32` `7x7`, `ViT-B/16` `14x14`, `ViT-L/14` `16x16`; dynamic `embed_dim`) dropping Residual + FFN, using $QQ^\top$ attention while keeping `out_proj`, `ln_post`, and `proj`.
* `calibration_bank.py`: Zero-leakage `int8 + fp16`-scale `RefBank` (`chunk=500`, caption + WordNet negative filtering + top `5%` `[CLS]` outlier trimming).
* `spatial_grounding.py`: Per-patch `med/MAD` anchor normalization (`single_mad_eps=True`), 2-step 4-neighbor soft max-dilation (`0.75`), `NACLIP 3x3` smoothing, and two-branch fallback.
* `scoring_pipeline.py`: Stage-1 Z-score retrieval (with static fallback when LanguageBind is absent), `probit_from_p`, Blom order-statistic null mean `expected_top2_mean_blend_null`, `combine_dual_scale_p` (`geom_mean` default), Floor-Adjusted Squared Hinge, Noisy-OR, video/image aggregation, Temporal NMS, and `UNSATISFIABLE` gating.
* `pipeline.py`: End-to-end `MACEVRPipeline` with Auto-Context Orthogonalization (`e_b ⊥ e_A`), 2-view RefBank Z-score fusion, 2-view Stage-2 mean rank fusion, and official dual-mode `score_mcq_options()` (`independent` & `conditioned`).
* `scripts/`: `preparse_queries.py`, `build_msrvtt_refbank.py`, `build_coco_refbank.py`, `eval_negbench_msrvtt.py`, `eval_negbench_coco.py`, `run_v16_overnight_eval.py`, `run_v16_final_eval.py`, `run_v16_coco_eval.py`.
* `tests/test_method.py`: Unit test suite (`22/22` passing).

## Run Unit Tests
```powershell
python -m unittest method/tests/test_method.py -v
```

## Full Verified Results
See [`../experiments/reports/v16_final/REPORT.md`](../experiments/reports/v16_final/REPORT.md) and [`../experiments/EXPERIMENT_LEDGER.md`](../experiments/EXPERIMENT_LEDGER.md).
