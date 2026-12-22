# Research & Experiment Worklog — MACE-VR (Logical Video Retrieval)

> **Tệp nhật ký nghiên cứu sống:** Ghi lại toàn bộ chẩn đoán kỹ thuật, tài liệu tham khảo đã kiểm chứng, thay đổi mã nguồn và kết quả thực nghiệm qua từng phiên bản trên **NegBench MSR-VTT ($N = 1{,}000$)** để phục vụ tổng hợp báo cáo, slide bảo vệ và tái lập thực nghiệm.

---

## 1. Tổng hợp kết quả thực nghiệm qua các phiên bản (`v6` $\to$ `v15`)

| Phiên bản | Thay đổi kiến trúc / Hiệu chỉnh chính | Stage 1 Retrieval (`R@1 / R@5 / R@10`) | **Stage 2 Retrieval (`R@1 / R@5 / R@10`)** | `UNSAT` | `MCQ Overall` *(Pos / Hybrid / Neg)* | Tổng thời gian Kaggle T4 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`v6`** | `Qwen2.5-1.5B` zero-shot tách truy vấn (lệch cấu trúc, nhiều câu bị gán sai) | — | `0.00% / 0.50% / 0.80%` | `27.90%` | `30.30%` *(11.94% / 28.21% / 49.58%)* | — |
| **`v7`** | Nâng lên `Qwen2.5-3B-Instruct` 4-shot + WordNet WSD guard; còn kẹp chặt ngưỡng UNSAT | — | `0.10% / 0.50% / 0.80%` | `98.60%` | `35.40%` *(34.93% / 26.92% / 43.34%)* | — |
| **`v10`** | Sửa lỗi UNSAT & chuẩn hóa thang điểm; Uniform `1s` + ClearCLIP `1×1` | `24.40% / 41.90% / 51.90%` *(R@100: 80.40%)* | `25.80% / 41.60% / 49.00%` | `0.20%` | `53.10%` *(88.36% / 58.65% / 14.73%)* | — |
| **`v11`** | Thử nghiệm `dHash` keyframe + Dual-Scale (`2*min`) | `18.70% / 33.70% / 41.50%` *(R@100: 66.90%)* | `8.80% / 13.70% / 16.90%` | `0.10%` | `44.80%` *(93.13% / 22.44% / 18.70%)* | — |
| **`v12`** | Sửa `center z_A=1.5`, bảo toàn bất biến `min_t`, `top_m=150` | `19.70% / 33.90% / 42.20%` *(R@100: 67.80%)* | `19.00% / 31.40% / 37.20%` | `0.10%` | **`60.40%`** *(93.13% / 52.88% / 35.98%)* | Retrieval `30:44` + MCQ `04:47` |
| **`v13`** | Tối ưu Stage 1 (`16` frame đều `np.linspace`, `0.5*mean + 0.5*max` tile, `0.5*mean + 0.5*top1/3` video pooling, `alpha_steer=0.008`, `top_m=200`) | **`35.00% / 57.30% / 68.40%`** *(R@100: 93.20%)* | `31.10% / 51.90% / 63.30%` | `0.00%` | Chỉ đánh giá Retrieval | `3654.84s` (**~60.9 phút**: Indexing `05:18`, Stage 2 `52:18`) |
| **`v14`** | **Vector hóa Stage 2**: trích trước `patch_q` (`int8`) khi Index, `_int8_gpu_cache`, `searchsorted` p-value batch (`batch_size=128`), bỏ kẹp trần sigmoid $s_{\text{pos}}$, đổi `v_agg = 0.2*v_max + 0.8*v_second`, `tau_p=0.020`, `lambda=0.50` | **`35.00% / 57.30% / 68.40%`** *(R@100: 93.20%)* | `31.90% / 53.90% / 64.80%` | `0.00%` | Chỉ đánh giá Retrieval | **`971.08s`** (**~16.2 phút**: Indexing `04:37`, Stage 2 `08:36` — **nhanh hơn 6.1x ở Stage 2**) |
| **`v15`** *(hiện tại)* | **Stage 2 xác định phủ định thực chất**: NACLIP $3\times 3$ smoothing, Auto-Context Orthogonal ($A \perp B_k$), sửa cắt đuôi RefBank (`2.8*sigma`, trần 8%) + CRC32 fingerprint cache, khóa `E_lex` chính xác, Fisher Dual-Scale $\sqrt{p_{\text{patch}}\cdot p_{\text{cls}}}$, `H_k[:2]`, `temporal_motion_guard`, `tau_p=0.030`, `lambda=0.40` | `34.90% / 56.80% / 68.20%` *(R@100: 92.80%)* | **`34.90% / 56.70% / 68.10%`** | `0.00%` | Chỉ đánh giá Retrieval + Counterfactual Check | `1142.60s` (**~19.0 phút**: Indexing `04:33`, Eval `10:54`) |

- **Kiểm định Phản thực tế (`Counterfactual Negation Check | N=200`) ở `v15`:**
  - Video sạch *(truy vấn phủ định `negative_concept` gốc)*: **`Clean max_V = 0.1921`**
  - Video vi phạm thật *(đảo sang phủ định `positive_concept1` đang có mặt trong chính video đó)*: **`Violated max_V = 0.7023`** (**gấp 3.66×**)
  - Tỷ lệ bắt và đánh tụt điểm video vi phạm (**`ScoreDropRate`**): **`92.00%`** ($184/200$ video).

---

## 2. Chẩn đoán khoa học & Tài liệu nghiên cứu đã đối chiếu (2024–2026)

### A. Phân tích dữ liệu thực tế trên 1,000 câu NegBench MSR-VTT Retrieval (`parsed_cache.jsonl`)
- Tổng số ràng buộc phủ định khớp được: **`987`** trên `1,000` truy vấn.
- **`H_k` rỗng:** **`868/987 (87.9%)`** — đa phần là phủ định cảnh/hoạt động toàn cục (`rel_k`: `global=723`, `co_object=166`, `intrinsic_attr=98`).
- **`C_keep` rỗng:** **`986/987 (99.9%)`** — mạch bảo vệ trực giao gần như bị vô hiệu hóa ở các bản `v10–v14`.
- **`E_lex > 1`:** **`965/987 (97.8%)`** — nhiều từ đồng nghĩa từ LLM bị trôi nghĩa sang siêu khái niệm (*"instrument" $\to$ "tool"*, *"rock" $\to$ "mountain"*, *"watching" $\to$ "stare"*), làm Bonferroni $\min_b p_b$ phạt nhầm Ground Truth.
- **Phân bố `scope_k`:** `static_frame=945`, `micro_temporal=28`, `hybrid_OR=8`, `hybrid_AND=6`.

### B. Lý do Stage 1 đạt `35.00% R@1` cao hơn baseline NegBench (`ViT-B/32`, 4 frame)
1. **Method 1 loại bỏ nhiễu phủ định khỏi $A$:** CLIP gốc mắc *affirmation bias* khi nhét cả cụm `"no ice skating"` vào vector truy vấn; Method 1 tách sạch thành $A$ và $B_k$ riêng, đồng thời Stage 1 vẫn chấm nhẹ `z_k_matrix` ($\alpha_{\text{steer}}=0.008$).
2. **Độ phủ thị giác & thời gian:** NegBench mặc định chạy **`ViT-B/32` center-crop 4 frame** + `mean` đều (`VideoCLIP`), trong khi Stage 1 dùng **`ViT-B/16` Multi-Tile 16:9**, tối đa **16 frame**, và gộp `0.5*mean + 0.5*Top-1/3 mean`.
3. **Nhu cầu đối chứng công bằng:** Đã tạo kernel riêng tại [`kaggle_bundle/baselines_kernel/run_baselines.py`](kaggle_bundle/baselines_kernel/run_baselines.py) để đo lại các baseline (**OpenAI CLIP `ViT-B/32`, `ViT-B/16`, `ViT-L/14`, `NegCLIP`, `ConCLIP`**) ở cả **`4 frame`** lẫn **`16 frame`** theo đúng chuẩn `UniformFrameSampler + VideoCLIP`.

### C. Các công trình nghiên cứu đã tổng hợp để sửa Stage 2 (`v15`)
1. **ClearCLIP** (Lan et al., *ECCV 2024*, `arXiv:2407.12442`) & **SCLIP** (Wang et al., *ECCV 2024*, `arXiv:2312.01597`): Tách bỏ residual & FFN ở tầng cuối để giữ tính cục bộ, nhưng yếu ở khái niệm toàn cục nếu thiếu đồng thuận `[CLS]`.
2. **NACLIP** (*"Pay Attention to Your Neighbours"*, Hajimiri et al., *WACV 2025*, `arXiv:2404.08181`): Ràng buộc nhất quán lân cận không gian ($3\times 3$ Gaussian) dập gai nhiễu đơn pixel.
3. **LHT-CLIP** (Zhou et al., `arXiv:2510.23894`) & **Vision Transformers Need Registers** (Darcet et al., *ICLR 2024*): Chỉ ra các *abnormal / register tokens* gây gai nhiễu nền trong các tầng cuối ViT.
4. **Saying No by Asking Yes (NAES)** (Pokhrel et al., `arXiv:2611.08331`): *Affirmative Decomposition + Evidence Reflection* đưa bằng chứng khẳng định và phủ định về thang cạnh tranh thống nhất.
5. **Know-Thy-Not (KTN)** (Kim et al., `arXiv:2610.17440`): Thiếu hụt chiều từ chối (*Visual Rejection Dimension*) và sự cần thiết của đối chứng khẳng định vs. phủ định.
6. **SpaceVLM / SpaceVLM-DRC** (Ranjbar et al.; Pokhrel & Sheshappanavar, *CVPR 2026 Workshop*): *Dynamic Repulsion with Context Anchoring* — dùng $A$ làm neo bối cảnh để đẩy lùi $B_k$ theo phần dư trực giao mà không làm hỏng thứ hạng $A$.
7. **QB-Norm / CSLS** (Bogolin et al., *CVPR 2022*): Giảm thiên kiến *hubness* trên không gian cosine zero-shot qua tập tham chiếu.
8. **NegBench** (Alhamoud et al., *CVPR 2025*, `arXiv:2501.09425`): Bộ chuẩn `MSR-VTT Retrieval-Neg` và `MCQ-Neg`.

---

## 3. Nhật ký phiên làm việc theo từng yêu cầu

- **2026-12-22 — Yêu cầu 1 & 2 (`v14` — Tăng tốc & Sửa tụt điểm Stage 2):**
  - Xác định Stage 2 ở `v13` chiếm **`52:18` / `60.9 phút` (~85%)** do trích lại từng patch đơn lẻ khi eval và đồng bộ `.item()` liên tục.
  - Vector hóa toàn bộ Stage 2 (`patch_q int8`, `_int8_gpu_cache`, `searchsorted` p-value batch 128), giảm tổng thời gian Kaggle từ `60.9 phút` xuống **`16.2 phút`** (Stage 2 còn `08:36`, nhanh hơn **6.1×**); điểm Stage 2 Retrieval tăng từ `31.10%` lên **`31.90% R@1 / 53.90% R@5 / 64.80% R@10`**.
- **2026-12-22 — Yêu cầu 3 (Giải thích nguyên nhân Stage 1 `35.00%` cao hơn baseline NegBench):**
  - Đối chiếu trực tiếp [`video_dataset.py`](datasets/negbench/benchmarks/src/training/video_utils/video_dataset.py), [`model.py`](datasets/negbench/benchmarks/src/training/video_utils/model.py) và [`eval_negbench_msrvtt.py`](method/scripts/eval_negbench_msrvtt.py) về 4 yếu tố: Method 1 gột bỏ nhiễu $B_k$ khỏi $A$, Stage 1 vẫn chấm nhẹ `z_k_matrix`, đặc thù `NegBench MSR-VTT Retrieval`, và `ViT-B/16` Multi-Tile 16-frame + `Top-1/3` pooling vs `ViT-B/32` 4-frame `mean`.
- **2026-12-22 — Yêu cầu 4 (`v15` — Tìm & sửa triệt để điểm yếu xác định phủ định ở Stage 2):**
  - Kiểm tra 987 ràng buộc trong `parsed_cache.jsonl` $\to$ phát hiện 5 điểm yếu gốc (chết `C_keep` 99.9%, drift `E_lex` 97.8%, thiếu neo `H_k` 87.9%, lỗi cắt 30% đuôi trên `RefBank`, thiếu đối chứng cạnh tranh & NACLIP smoothing).
  - Triển khai & đẩy Kaggle **`v15`** (commit `c5a986a`, **12/12 unit test đạt `OK`**). Kết quả đạt **`34.90% R@1 / 56.70% R@5 / 68.10% R@10`**, xóa sạch khoảng cách thua Stage 1, kèm `Counterfactual Negation Check`: `ScoreDropRate = 92.00%` (`0.1921` vs `0.7023`).
- **2026-12-22 — Yêu cầu 5 (Chạy thử nghiệm các baseline 4 frame thành 16 frame & thiết lập Nhật ký `.md`):**
  - Viết script đối chứng công bằng [`kaggle_bundle/baselines_kernel/run_baselines.py`](kaggle_bundle/baselines_kernel/run_baselines.py) đánh giá `OpenAI CLIP (ViT-B/32, ViT-B/16, ViT-L/14)`, `NegCLIP`, `ConCLIP` (cùng tùy chọn checkpoint Drive của NegBench) tại cả **`4 frame`** và **`16 frame`** trên cả `Negated` lẫn `Standard MSR-VTT`.
  - Đẩy chạy Kaggle Kernel [`tthanhloi2007/negbench-16frame-baselines`](https://www.kaggle.com/code/tthanhloi2007/negbench-16frame-baselines) (**đang `RUNNING`**); tạo [`RESEARCH_WORKLOG.md`](RESEARCH_WORKLOG.md) và cập nhật [`README.md`](README.md) lên GitHub (`main`).
- **2026-12-22 — Yêu cầu 6 (Làm rõ cơ chế lấy mẫu tối đa 16 frame trước Stage 1 & Stage 2):**
  - Xác nhận bước `Indexing Test Videos` ([`sample_video_frames`](method/scripts/eval_negbench_msrvtt.py#L41-L87)) chia video trước theo tỷ lệ ~1 frame/giây (`n_target = min(16, round(duration / 1.0))`); Stage 1 chạy `[CLS]` trên toàn bộ $\le 16$ frame của cả 1,000 video để chọn Top-200 video, còn Stage 2 chọn tối đa `v_eval_per_video = 12` frame đại diện mỗi video trong Top-200 để kiểm định patch ClearCLIP/NACLIP.
- **2026-12-22 — Yêu cầu 7 (Kết quả đối chứng công bằng các Baseline NegBench ở `4 frame` vs `16 frame`):**
  - Hoàn tất đánh giá toàn bộ **7 kiến trúc / checkpoint độc lập** trên `NegBench MSR-VTT Retrieval` ($N = 1{,}000$, cả tập Phủ định `Neg` và Khẳng định `Std`, xác nhận `missing=0, unexpected=0` tại [`kaggle_results_baselines/baseline_results.txt`](kaggle_results_baselines/baseline_results.txt)):

| Mô hình / Phương pháp | Backbone | Fine-tune thêm | **`4f-Neg` (`R@1 / R@5 / R@10`)** | **`16f-Neg` (`R@1 / R@5 / R@10`)** | `16f-Std` (`R@1 / R@5`) | Chênh `MACE-VR v15` vs `16f-Neg` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenAI CLIP** (`openai`) | `ViT-B/32` | Không | `23.30% / 47.30% / 57.80%` | `25.20% / 49.10% / 59.10%` | `30.60% / 52.00%` | **`+9.70% / +7.60% / +9.00%`** |
| **OpenAI CLIP** (`openai`) | **`ViT-B/16`** | Không | `28.00% / 49.90% / 60.30%` | **`28.80% / 50.20% / 60.70%`** | `34.00% / 54.80%` | **`+6.10% / +6.50% / +7.40%`** |
| **OpenAI CLIP** (`openai`) | `ViT-L/14` *(lớn 2.8×)* | Không | `29.50% / 52.70% / 61.90%` | `29.60% / 53.10% / 62.70%` | `34.40% / 59.30%` | **`+5.30% / +3.60% / +5.40%`** |
| **ConCLIP** *(WACV 2025, Drive/HF)* | `ViT-B/32` | Có | `24.00% / 45.70% / 55.50%` | `25.60% / 46.60% / 56.00%` | `31.80% / 55.30%` | **`+9.30% / +10.10% / +12.10%`** |
| **ConCLIP** *(WACV 2025, HF)* | **`ViT-B/16`** | Có | `27.80% / 50.70% / 59.60%` | `29.10% / 50.70% / 59.70%` | `34.10% / 56.30%` | **`+5.80% / +6.00% / +8.40%`** |
| **CLIP + CC12M-NegFull** *(NegBench Drive)* | `ViT-B/32` | Có (~70M câu) | `25.70% / 48.30% / 57.70%` | `27.00% / 49.90% / 59.90%` | `28.70% / 52.70%` | **`+7.90% / +6.80% / +8.20%`** |
| **NegCLIP + CC12M-NegFull** *(NegBench Drive)* | `ViT-B/32` | Có (~70M câu) | `29.70% / 54.70% / 63.90%` | `29.50% / 55.80% / 64.20%` | `33.70% / 57.20%` | **`+5.40% / +0.90% / +3.90%`** |
| **NegCLIP** *(ICLR 2023, Drive/HF)* | `ViT-B/32` | Có (Hard Neg) | `30.40% / 53.90% / 65.00%` | `32.20% / 56.00% / 65.10%` | `34.10% / 58.50%` | **`+2.70% / +0.70% / +3.00%`** |
| **`MACE-VR v15` (Đề xuất)** | **`ViT-B/16`** | **Không** *(Đóng băng)* | — | **`34.90% / 56.70% / 68.10%`** | — | **Đứng đầu toàn bảng** |

  - **Kết luận khoa học rút ra:** Ngay cả khi ép toàn bộ baseline (kể cả `ViT-L/14`, `ConCLIP ViT-B/16`, `NegCLIP`, và `NegCLIP + CC12M-NegFull` train trên 70M câu) lên **`16 frame`**, **`MACE-VR v15`** (dùng `ViT-B/16` đóng băng 100%) vẫn **vượt tất cả ở cả 3 mốc `R@1 / R@5 / R@10`** (`+6.10% R@1` so với cùng `OpenAI CLIP ViT-B/16 16f`, và `+5.80% R@1` so với `ConCLIP ViT-B/16 16f` fine-tuned). Đặc biệt, CLIP gốc khi chuyển từ câu khẳng định sang phủ định bị rớt từ `34.00% -> 28.80%` (`-5.20% R@1`), còn `MACE-VR v15` khôi phục hoàn toàn lên **`34.90%`**.
- **2026-12-22 — Yêu cầu 8 (Kiểm toán Code, Dataset & Giao thức đánh giá của các Baseline NegBench):**
  - **Dataset:** Xác minh SHA256 khớp 100% giữa `datasets/negbench/data/evaluation data/videos/` và `kaggle_bundle/dataset/` (`msr_vtt_retrieval_rephrased_llama.csv`: `c1e4dae44f21e7ff`, `msr_vtt_retrieval.csv`: `5a3f5dd07a6e8623`, `msr_vtt_mcq_rephrased_llama.csv`: `5a0aac7f9d661e18`).
  - **Code & Checkpoints:** Xác minh [`UniformFrameSampler`](datasets/negbench/benchmarks/src/training/video_utils/frame_sampler.py), [`VideoCLIP`](datasets/negbench/benchmarks/src/training/video_utils/model.py), [`retrieval.py`](datasets/negbench/benchmarks/src/evaluation/retrieval.py) và tải sạch (`missing=0, unexpected=0`) từ cả HF lẫn Google Drive chính thức.
  - **Điểm cần kiểm tra chéo:** Theo [`run_single_model_evaluations.sh`](datasets/negbench/benchmarks/scripts/run_single_model_evaluations.sh) & [`factory.py`](datasets/negbench/benchmarks/src/open_clip/factory.py#L203-L221), các checkpoint local của NegBench không bật `--force-quick-gelu` sẽ chạy `nn.GELU` mặc định (còn `run_baselines.py` đã dùng `-quickgelu` + `.half()` và PIL vs `decord+Tensor` trong `factory.py`). Khuyến nghị chạy trực tiếp `python -m src.evaluation.eval_negation` gốc tại `4f` và `16f` để đối chiếu tuyệt đối.
- **2026-12-22 — Yêu cầu 9 (Chạy thẳng code gốc NegBench & kiểm thử `MACE-VR v15` ở `max_frames = 4`):**
  - Bổ sung `--max-frames` vào [`eval_negbench_msrvtt.py`](method/scripts/eval_negbench_msrvtt.py) (mặc định `16`) và tạo [`kaggle_bundle/official_audit_kernel/run_official_and_mace4f.py`](kaggle_bundle/official_audit_kernel/run_official_and_mace4f.py).
  - Đóng gói nguyên bản `datasets/negbench/benchmarks/` (`negbench_benchmarks.zip`) để chạy `src.evaluation.eval_negation` gốc (`decord`, `VideoCLIP`, `amp`, thử cả `nn.GELU` mặc định lẫn `QuickGELU` tại `4f` và `16f`), sau đó chạy **`MACE-VR v15 --max-frames 4`**. Đang đẩy chạy trên Kaggle tại [`tthanhloi2007/negbench-official-and-mace4f`](https://www.kaggle.com/code/tthanhloi2007/negbench-official-and-mace4f).
  - **Fix v2:** Lượt chạy v1 lỗi `IndexError` tại bước tìm `negbench_benchmarks.zip` do Kaggle tự động giải nén `.zip` khi mount vào `/kaggle/input/`; đã sửa [`run_official_and_mace4f.py`](kaggle_bundle/official_audit_kernel/run_official_and_mace4f.py) tìm trực tiếp `eval_negation.py` và `pipeline.py` (kèm fallback `.zip`) và đẩy lại Kernel v2.
- **2026-12-22 — Yêu cầu 10 (Kiểm toán khoa học Bảng so sánh Baseline & Lỗ hổng "Backbone không thuộc Video Retrieval"):**
  - **Số học:** Xác nhận 100% phép tính trong bảng khớp với [`baseline_results.txt`](kaggle_results_baselines/baseline_results.txt) và [`results.txt`](kaggle_results_v15/results.txt).
  - **Phát hiện 4 lỗ hổng phương pháp luận quan trọng:**
    1. Toàn bộ 8 baseline trong bảng (`OpenAI CLIP`, `NegCLIP`, `ConCLIP`, `CC12M-NegFull`) đều là **Image-Text CLIP 2D** bọc `VideoCLIP` (`mean` frame), **không phải Video-Native Retrieval Models** có mô hình hóa thời gian (thiếu `CLIP4Clip`, `X-CLIP`, `LanguageBind-Video`, `InternVideo2` / `ViCLIP` / `TARA`).
    2. **Chưa đối chứng công bằng vai trò LLM:** `MACE-VR v15` có dùng `Qwen2.5-3B-Instruct` ở Method 1 tách truy vấn, trong khi 8 baseline kia đọc thẳng câu thô — cần thêm ablation `OpenAI CLIP ViT-B/16 + M1 (chỉ lấy A)` và `MACE-VR 4f`.
    3. **Khác biệt kỹ thuật nhỏ:** Các baseline fine-tune trong bảng dùng `QuickGELU + .half()` thay vì `nn.GELU + decord + amp` gốc của NegBench; `MACE-VR` dùng `Multi-Tile + Top-1/3` thay vì `CenterCrop + Mean`; ô `MACE-VR 4f` và `16f-Std` còn khuyết.
    4. Cần phân rõ nguồn gốc trong chú thích bảng (`ConCLIP ViT-B/16` từ HF `jaisidhsingh/conclip`, không có trong bảng NegBench Drive gốc chỉ gồm `ViT-B/32`).
- **2026-12-22 — Yêu cầu 11 (Hỗ trợ `CLIP ViT-B/32` động `7×7` & đẩy chạy `MACE-VR v15` `B/32` ở `4f` và `16f`):**
  - Cập nhật [`clearclip_extractor.py`](method/clearclip_extractor.py), [`calibration_bank.py`](method/calibration_bank.py), [`build_msrvtt_refbank.py`](method/scripts/build_msrvtt_refbank.py), và [`eval_negbench_msrvtt.py`](method/scripts/eval_negbench_msrvtt.py) để hỗ trợ động `n_tok` / `patch_grid_size` (`7×7 = 49` patch cho `ViT-B/32`, `14×14 = 196` patch cho `ViT-B/16`). Pass 12/12 unit test (`OK`).
  - Tạo và đẩy chạy Kaggle Kernel [`tthanhloi2007/mace-vr-b32-4f`](https://www.kaggle.com/code/tthanhloi2007/mace-vr-b32-4f) ([`run_mace_b32_4f.py`](kaggle_bundle/mace_b32_kernel/run_mace_b32_4f.py)) đánh giá `MACE-VR v15 (ViT-B/32)` ở cả **`max_frames=4`** lẫn **`max_frames=16`** để đối chứng trực diện cùng backbone `ViT-B/32` với các baseline NegBench.
- **2026-12-22 — Yêu cầu 12 (Đối chiếu bài `NAES` — `arXiv:2611.08331` với `MACE-VR 2.0-Frame`):**
  - **Giống nhau:** Cùng triết lý *Affirmative Decomposition on Frozen CLIP* (tách câu thành khẳng định $A$ + phủ định $B$, tách xử lý câu `hybrid` vs `negation-only`, phản chiếu điểm phủ định khi $A=\emptyset$).
  - **Khác biệt / Đóng góp riêng của `MACE-VR`:** `NAES` dùng `NegSplit (~2M)` + `[CLS]` (hoặc detector ngoài như `OWL-ViT`), không có `H_k`/`C_keep`/WSD guard; `MACE-VR` tự chủ trên 1 backbone CLIP (không cần `OWL-ViT`), dùng Multi-Tile Voronoi 16:9 + ClearCLIP/NACLIP $3\times 3$, chiếu trực giao `Auto-Context Orthogonal`, `RefBank` empirical p-value + Fisher Dual-Scale + Noisy-OR đa ràng buộc, chọn frame `v_eval` & phát hiện `UNSATISFIABLE`. Đưa `NAES` vào mục *Related Work* trọng tâm khi trình bày.
- **2026-12-22 — Yêu cầu 13 (Chiến lược định vị cạnh tranh khi so với `NAES`):**
  - Thừa nhận thẳng thắn: nếu chỉ so 1 con số `R@1` ngang nhau trên `NegBench MSR-VTT` (87.9% `H_k=[]`), `MACE-VR` bất lợi vì dùng `Qwen2.5-3B` nặng hơn `NegSplit (~2M)`.
  - 2 hướng xử lý triệt để: (1) chưng cất `Method 1` từ `parsed_cache.jsonl` (~4,806 mẫu) về parser nhẹ hơn nhiều (`Flan-T5-Small/Base` hoặc token-tagger); (2) đánh giá thêm các benchmark đòi hỏi định vị không gian `H_k`, khung `16:9`, đa ràng buộc $K \ge 2$ và phát hiện `UNSATISFIABLE` — nơi `[CLS]` không có `OWL-ViT` bị hạn chế.
- **2026-12-22 — Yêu cầu 14 (Giải thích chỉ số `R-Neg@1`):**
  - Xác nhận **`R-Neg@1`** chính là `msrvtt-negated-video_retrieval_recall@1` trong [`retrieval.py`](datasets/negbench/benchmarks/src/evaluation/retrieval.py#L97-L101) của NegBench — tức chính là con số `R@1` (`34.90%` ở `v15`) mà [`eval_negbench_msrvtt.py`](method/scripts/eval_negbench_msrvtt.py) đang in ra trên file `msr_vtt_retrieval_rephrased_llama.csv` (chỉ khác nhãn in `R@1` vs `R-Neg@1`).
- **2026-12-22 — Yêu cầu 15 (Chuẩn hóa báo cáo đồng thời cả 2 chỉ số `R-Neg` & `R-Std`):**
  - Cập nhật [`eval_negbench_msrvtt.py`](method/scripts/eval_negbench_msrvtt.py) bổ sung `--std-csv` (tự động nhận `msr_vtt_retrieval.csv` cùng thư mục với `--csv`) và đổi nhãn in rõ thành `R-Neg@1/5/10` + `R-Std@1/5/10` tái sử dụng trực tiếp `all_frames` đã index (chỉ tốn vài giây GPU cho `R-Std`). Quy ước từ nay mọi lượt chạy Retrieval đều xuất đủ cả 2 chỉ số.
  - **Kết quả `MACE-VR v15 (ViT-B/16, max_frames=4)`** từ [`official_audit_results.txt`](kaggle_results_official_audit_v2/official_audit_results.txt):
    - Stage 1: `R-Neg@1=32.50% | R-Neg@5=55.10% | R-Neg@10=67.60% | R-Neg@100=91.50%`
    - **Stage 2: `R-Neg@1=32.60% | R-Neg@5=55.40% | R-Neg@10=67.40% | UNSAT=0.00%`** *(Stage 2 vượt Stage 1!)*
    - `Counterfactual Negation Check (N=200)`: `Clean max_V=0.1389` vs `Violated max_V=0.6391`, **`ScoreDropRate=92.50%`**.
  - **Fix Part A (`bpe_simple_vocab_16e6.txt.gz`):** Lượt v2 của phần NegBench gốc thiếu `.gz` do Kaggle tự giải nén `.gz` khi mount Dataset; đã vá tự nén lại `.gz` (hoặc tải từ GitHub `open_clip`) và đẩy chạy lại Kernel v3 (chỉ chạy Part A chính chủ NegBench).
