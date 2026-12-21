# MACE-VR 2.0-Frame (`method/`)

Triển khai đầy đủ kiến trúc **`MACE-VR 2.0-Frame (v21+)`** đã được kiểm toán qua 21 vòng phản biện và tối ưu cho **GPU 8GB** (đỉnh VRAM $\le 1.6\text{ GB}$).

## Cấu trúc Thư mục
* `config.py`: Siêu tham số chốt (`tau_p = 0.08`, `alpha_steer = 0.03`, `lambda = 1.5`, `N_ref = 2,000`, `chunk = 500`, `M = 200`, `M_vid = 50`, `V_eval = 10`).
* `method1_decomposer.py`: `Method 1` (`Qwen2.5-3B-Instruct` 4-shot hoặc GGUF CPU + Khử phủ định kép + WSD Taxonomic Guard + Post-Parse Repair).
* `tiling_voronoi.py`: Multi-Tile ($0\%$ crop, chồng lấn $\ge 22.0\%$) và phân hoạch Voronoi theo tâm tile.
* `clearclip_extractor.py`: Phẫu thuật `ClearCLIP ViT-B/16` (bỏ Residual + FFN, dùng $QQ^\top$, giữ `out_proj`, `ln_post`, `proj`) + `[CLS]` gốc.
* `calibration_bank.py`: `RefBank` lượng tử hóa `int8` kèm per-vector `fp16` scale, chunking `500` frame, lọc âm caption + WordNet + loại top `5%` `[CLS]`.
* `spatial_grounding.py`: Chuẩn hóa per-patch (`med/MAD`), `2-step 4-Neighbor Soft Max-Dilation (0.75)`, lưới `1x1` thô, và Fallback 2 nhánh (cận cảnh vs vắng mặt).
* `scoring_pipeline.py`: Stage 1 Z-score, Round-robin `V_eval`, `scope_k` (`static_frame`, `micro_temporal`, `hybrid_AND`, `hybrid_OR`), `Floor-Adjusted Squared Hinge`, `Noisy-OR`, `S_exists` / `S_forall`, Temporal NMS, và `UNSATISFIABLE`.
* `pipeline.py`: Giao diện `MACEVRPipeline` đầu–cuối.
* `scripts/preparse_queries.py`, `scripts/build_msrvtt_refbank.py`, `scripts/eval_negbench_msrvtt.py`: Các CLI để tách câu truy vấn offline, dựng `RefBank`, và đánh giá trên `NegBench MSR-VTT`.
* `tests/test_method.py`: Bộ kiểm thử đơn vị xác minh toàn bộ công thức toán học.

## Chạy Kiểm thử Đơn vị (Unit Tests)
```powershell
python -m unittest method/tests/test_method.py -v
```
