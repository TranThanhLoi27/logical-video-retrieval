# BÁO CÁO PHƯƠNG PHÁP: `MACE-VR 2.0-FRAME`
## Truy xuất Khung hình & Video Từ vựng Mở với Truy vấn Phủ định Phức hợp (Không Huấn luyện Lại Backbone Thị giác)

> **Mục tiêu tài liệu:** Trình bày hoàn chỉnh hướng tiếp cận, kiến trúc hệ thống, bộ công thức toán học **đã được tối giản ký hiệu để dễ thuyết trình** (nhưng vẫn giữ nguyên tính chặt chẽ sau 21 vòng kiểm toán phản biện), cùng ngân sách tài nguyên tối ưu cho **GPU 8GB**.

---

## 1. Tóm Tắt Ý Tưởng Cốt Lõi (Để Mở Đầu Slide)

Các mô hình đối chiếu Ảnh/Video–Ngôn ngữ như `CLIP` hay `LanguageBind` mắc **thiên kiến khẳng định (*affirmation bias*)**: khi gặp câu *"người đàn ông không đội mũ"*, vector `[CLS]` bị danh từ *"mũ"* kéo về phía các khung hình **có đội mũ**.

**`MACE-VR 2.0-Frame`** giải quyết bài toán này bằng **3 nguyên lý đơn giản** mà không cần huấn luyện lại bất kỳ trọng số nào của CLIP:
> **Note:** Synchronized with the frozen **`MACE-VR v16_final`** milestone (`vitb16_v16_final_balanced`, `commit 0321ef0`). See [`experiments/reports/v16_final/REPORT.md`](experiments/reports/v16_final/REPORT.md) for the authoritative Single Source of Truth on verified metrics.

1. **Tách để trị (`Method 1`):** Dùng LLM nhẹ (`Qwen/Qwen2.5-3B-Instruct` 4-shot, cache offline; hoặc GGUF `n_ctx=2048` trên CPU) tách truy vấn thành **phần khẳng định $A$** và **danh sách ràng buộc cấm $\{B_k\}_{k=1}^K$** kèm thực thể neo $\mathcal{H}_k$ và phạm vi tĩnh/động `scope_k`. CLIP không còn nhìn thấy từ *"không"*.
2. **Đọc chi tiết toàn khung không cắt mép (`Method 2`):** Thay vì `center-crop` làm mất $43.75\%$ hai bên khung hình 16:9, chia khung hình thành các cửa sổ vuông chồng lấn (**Multi-Tile Voronoi**), chạy phẫu thuật `ClearCLIP ViT-B/16` (bỏ Residual + FFN, dùng $QQ^\top$) để lấy bản đồ patch $1\times 1$ sạch nhiễu và neo đúng vào chủ thể $\mathcal{H}_k$. Kết hợp `LanguageBind-Video` đã lập chỉ mục sẵn ở lưới `0.5s` cho các ràng buộc hành động.
3. **Chấm điểm công bằng bằng xác suất nền (`Calibration + Noisy-OR`):** Quy đổi mọi điểm tương đồng thô (từ `ClearCLIP`, `[CLS]`, `LanguageBind`) về **Empirical $p$-value** trên cùng một kho tham chiếu sạch (`RefBank`), chuẩn hóa về $[0, 1]$ bằng `Squared Hinge` và gộp đa ràng buộc bằng `Noisy-OR` để không bị một nhánh lấn át hay phình phạt khi $K$ lớn.

---

## 2. Kiến Trúc Tổng Thể (Pipeline 2 Tầng Trên GPU 8GB)

```text
Truy vấn thô q
   │
   ▼  [METHOD 1 — Offline Cache / CPU RAM] Qwen2.5-3B-Instruct 4-shot + Khử phủ định kép + WSD Guard
Q = (A, {(B_k, H_k, C_k^keep, E_lex(B_k), rel_k, scope_k)}_{k=1..K})
   │
   ▼  [STAGE 1 — Lọc thô siêu tốc < 10 ms] Offline Index lưới 0.5s (CLIP [CLS] + LanguageBind)
Top-M = 200 frame (Frame-level)  hoặc  Top-M_vid = 50 video × 10 frame = 500 frame (Video-level)
   │
   ▼  [METHOD 2 — GPU <= 1.6 GB VRAM] Đọc cache JPEG SSD (< 0.5s) -> ClearCLIP ViT-B/16 On-the-Fly
Khoanh vùng neo H_k (Voronoi Multi-Tile) -> Điểm 1x1 thô -> Hiệu chuẩn p-value trên RefBank -> Noisy-OR
   │
   ▼  [ĐẦU RA KÉP]
• Frame Retrieval: Temporal NMS -> Top-K khung hình I_t (kèm cờ UNSATISFIABLE nếu vô nghiệm)
• Video Retrieval: S_exists(V) (tồn tại) hoặc S_forall(V) (toàn video NegBench)
```

### Ngân sách Tài nguyên Thực tế (An toàn trên Windows GPU 8GB)
* **Trên CPU RAM / SSD:**
  * `Qwen/Qwen2.5-3B-Instruct` (cache offline JSONL `parsed_cache.jsonl` / `coco_parsed_cache.jsonl`; hoặc GGUF `n_ctx=2048` chạy CPU RAM, `0 GB` VRAM khi suy luận).
  * `SSD JPEG Keyframe Cache` (lưới `0.5s`, 60k khung): `~1.8 GB` SSD, đọc/giải mã 300–500 ảnh mất `< 0.5s`.
  * Offline Index (`int8` + scale `fp16`): `CLIP [CLS]` (`~120 MB`) + `LanguageBind-Video` lưới `0.5s` (`~45 MB`).
* **Trên GPU VRAM (Đỉnh $\le 1.6\text{ GB}$):**
  * `ClearCLIP ViT-B/16` (FP16): `0.35 GB`
  * `LanguageBind Text Encoder` (FP16, chỉ nhánh text): `0.25 GB`
  * `Calibration RefBank` (`2,000` clip `train`, `int8`): `~406 MB` (`~400 MB` patch + `2 MB` `[CLS]` + `3.84 MB` `LB-Video`), giải lượng tử theo chunk `500` frame (`~200 MB` `fp16` tạm).

---

## 3. Chi Tiết Từng Module & Bộ Công Thức Dễ Trình Bày

### 3.1. Method 1 — Bộ Phân Tách Truy Vấn (`Query Decomposer`)
Dùng `Qwen/Qwen2.5-3B-Instruct` (4-shot, ép xuất JSON) làm **Front-End cố định dùng chung 100%** cho cả mô hình đề xuất lẫn các cấu hình ablation:
1. **Khử phủ định kép tất định:** Tự động rút gọn chẵn lớp phủ định (ví dụ *"not without sleeves"* $\to$ *"wearing a sleeved shirt"* gộp vào $A$).
2. **WSD Taxonomic Guard:** Dùng WordNet (kèm khử nhập nhằng ngữ cảnh Lesk) bắt mâu thuẫn bao hàm $A \sqsubseteq B_k$ (ví dụ *"cat not animal"*), xử lý riêng `NOUN`/`VERB` (hypernymy) vs `ADJ` (exact/`similar_to`), và bỏ qua danh từ có tính từ phi giao/tạo hình (*toy, fake, statue, wax, drawing...*).
3. **Phân loại phạm vi & quan hệ:**
   * `scope_k` $\in \{\text{static\_frame},\; \text{micro\_temporal},\; \text{hybrid\_AND},\; \text{hybrid\_OR}\}$ (tách biệt *"đứng cạnh bóng không đá"* là `hybrid_AND` khỏi *"không cười"* là `hybrid_OR`).
   * `rel_k` $\in \{\text{intrinsic\_attr},\; \text{co\_object},\; \text{garment\_attr}\}$ kèm chủ thể neo $h_{\text{subj}}$ trích động từ mệnh đề phủ định (hoặc kế thừa từ $A$ nếu hồi chỉ).
   * Mở rộng từ vựng tối đa $L_k = |\mathcal{E}_{\text{lex}}(B_k)| \le 4$ (ví dụ *"bareheaded"* $\mapsto \{\text{hat, cap, helmet, hood}\}$).

---

### 3.2. Offline Indexing & Stage 1 — Lấy Mẫu Toàn Khung & Lọc Thô
* **Multi-Tile không cắt mép ($0\%$ crop, bảo chứng chồng lấn $\ge 22.0\%$):** Với tỷ lệ cạnh dài/ngắn $r = \max(W/H, H/W)$:
  $$N_{\text{tile}} = \begin{cases} 1 & r \le 1.15 \quad (\text{Resize } 224\times 224) \\ \left\lceil \dfrac{r - 0.220}{0.780} \right\rceil & r > 1.15 \quad (\text{16:9, 854x480 và 9:16 đều cho } N_{\text{tile}} = 2) \end{cases}$$
* **Đồng bộ lưới thời gian `0.5s`:** Cả `CLIP [CLS]`, `SSD JPEG Cache`, và `LanguageBind-Video` (cửa sổ `1.0s` căn giữa $[t_g - 0.5\text{s}, t_g + 0.5\text{s}]$ kẹp nội shot `TransNetV2`, bổ sung trung điểm $t_{\text{mid}}$ cho shot $< 0.5\text{s}$) đều nằm trên cùng lưới `0.5s`.
* **Điểm Stage 1 (`alpha_steer = 0.0` trong `v16_final`, hỗ trợ 2-view prompt fusion `"A"` + `"a photo of A"`):**
  1. Với mỗi ràng buộc $k$, tính **điểm rủi ro chuẩn hóa Z-score** $z_k(I_t)$ trên lưới `0.5s` (từ `CLIP [CLS]` cho tĩnh, `LanguageBind` cho động, $\min$ cho `hybrid_AND`, $\max$ cho `hybrid_OR`; riêng `co_object`/`garment_attr` lấy $\min(z_k, z_{h_{\text{subj}}}^{\text{cls}})$ để tránh phạt nhầm vật ở nền).
  2. Mức phạt lọc thô: $P_1(I_t) = \max_{k} [z_k(I_t) - 1]_+$.
  3. Xếp hạng Stage 1:
     $$S_{\text{stage1}}(I_t) = \begin{cases} s_A^{\text{cls}}(I_t) - 0.03\, P_1(I_t) & \text{nếu } A \neq \emptyset \\ -\max_k z_k(I_t) & \text{nếu } A = \emptyset \end{cases}$$
  * *Video-level ($\forall t$):* Lấy Top-$M_{\text{vid}} = 50$ video theo $\max_t s_A^{\text{cls}} - 0.03 \max_t P_1$ (hoặc $-\max_t \max_k z_k$ nếu $A = \emptyset$); mỗi video trích $V_{\text{eval}} = 10$ frame theo **round-robin khử trùng lặp** (Top-2 $A$ + lần lượt từng $k$) để không ràng buộc nào bị bỏ đói.

---

### 3.3. Method 2 — Spatial Grounding Sạch & Hiệu Chuẩn Xác Suất

#### Bước 1: Định vị vùng neo $\Omega_k$ (Không làm mờ, không đếm đúp)
1. **Chuẩn hóa độ tin cậy neo trên từng patch** (bằng trung vị và MAD của tập âm $\mathcal{B}_{\text{ref}}^{(-h)}$):
   $$z_h(j) = \frac{M_h(j) - \text{med}_h}{1.4826 \cdot \text{MAD}_h + 10^{-4}}, \qquad M_h^{\text{norm}}(j) = \sigma\!\big(2(z_h(j) - 1.5)\big) \in (0, 1)$$
2. **Mặt nạ vùng $\Omega_k$:**
   * Nếu $\mathcal{H}_k = \emptyset$: $\Omega_k$ là toàn bộ lưới Voronoi $\mathcal{G}_t$.
   * Nếu `intrinsic_attr`: giữ các patch có $M_h^{\text{norm}}(j) \ge 0.5$.
   * Nếu `co_object` / `garment_attr`: áp dụng **2 bước giãn 4 lân cận** $\tilde{M}^{(m+1)}(j) = \max\big(\tilde{M}^{(m)}(j),\, 0.75 \max_{i \in \mathcal{N}_4(j)} \tilde{M}^{(m)}(i)\big)$ ($m=0,1$), giữ các patch $\ge 0.5$ nằm trong vùng sở hữu **Voronoi của mỗi tile** để không đếm đúp.
   * *Fallback khi $\Omega_k = \emptyset$:* Nếu chủ thể có mặt toàn cục ($\hat{p}_{h_{\text{subj}}}^{\text{cls}} < 0.10$, vd cận cảnh/blur) thì kiểm tra nhánh tĩnh qua `CLIP [CLS]` ($\hat{p}_b^{\text{cls}}$); nếu chủ thể vắng mặt ($\ge 0.10$) thì gán $p_{k,b}^{\text{eff}} = 1.0 \implies v_k = 0$.
3. **Điểm vi phạm thô `1x1`:**
   $$s_b^*(I_t) = \max_{j \in \Omega_k} \langle \mathbf{p}_j, \mathbf{e}_b \rangle$$
   *(Đánh giá trực tiếp `1x1` thô giống hệt `RefBank`, không làm mờ vật thể nhỏ 1–2 patch và không nhân dư $m_{\text{act}}$ hay $N_{\text{tile}}$).*

#### Bước 2: Quy đổi về Xác suất Nền & Gộp Noisy-OR ($\in [0, 1]$)
1. **Empirical $p$-value nội ràng buộc ($L_k \le 4$)** trên `RefBank` (`2,000` clip `train`, lọc caption + loại top `5%` `[CLS]`):
   $$p_{k,b}^{\text{stat}} = \min\!\big(1,\; L_k\, \hat{p}_b^{\text{frame-max}}(s_b^*(I_t))\big), \qquad p_{k,b}^{\text{dyn}} = \min\!\big(1,\; L_k\, \hat{p}_b^{\text{dyn}}(s_b^{\text{LB}}(I_t))\big)$$
2. **Hợp nhất `scope_k` cho từng biến thể $b$:**
   $$p_{k,b}^{\text{eff}}(I_t) = \begin{cases} p_{k,b}^{\text{stat}} & \text{static\_frame} \\ p_{k,b}^{\text{dyn}} & \text{micro\_temporal} \\ \max(p_{k,b}^{\text{stat}},\, p_{k,b}^{\text{dyn}}) & \text{hybrid\_AND} \\ \min\big(1,\, 2\min(p_{k,b}^{\text{stat}},\, p_{k,b}^{\text{dyn}})\big) & \text{hybrid\_OR} \end{cases}$$
3. **Mức vi phạm chuẩn hóa (`v16_final`: `tau_p = 0.035`, $\tau_{p,b}^{\text{eff}} = \max(0.035,\, 1.5\, p_{\min, b})$), Geometric-Mean Dual-Scale Agreement & Noisy-OR:**
   $$p_{k,b}^{\text{stat}} = \min\!\big(1,\; L_k \sqrt{p_{\text{patch}} \cdot p_{\text{cls}}}\big) \;\text{(unanchored global)}, \qquad v_k(I_t) = \max_{b \in \mathcal{E}_{\text{lex}}(B_k)} \left(\text{clip}_{[0,1]}\!\left(\frac{\tau_{p,b}^{\text{eff}} - p_{k,b}^{\text{eff}}(I_t)}{\tau_{p,b}^{\text{eff}} - p_{\min, b}}\right)\right)^2, \qquad V(I_t) = 1 - \prod_{k=1}^K \big(1 - v_k(I_t)\big) \in [0, 1]$$

#### Bước 3: Điểm Xếp hạng Cuối & Cờ `UNSATISFIABLE`
* **Điểm Frame (`v16_final`: `lambda_penalty = 0.45`, `forall_v_max_weight = 0.35`, `neg_only_mode = "probit_reflect_centered"`, `neg_only_z0 = 2.0`, `hybrid_absence_bonus = 0.08`):**
  $$S(I_t) = \tilde{s}_{\text{pos}}(I_t) - \lambda V(I_t), \qquad \text{với } \tilde{s}_{\text{pos}} \text{ dùng } 0.20\, z_A^{\text{fused}} \text{ (khi } A \neq \emptyset\text{) và Blom-centered } 0.20\,(z_0 - (z_{\text{ev}} - \mu_{\text{null}}(T))) \text{ (khi } A = \emptyset\text{)}$$
* **Điểm Video (2 chế độ):**
  * *Tìm khoảnh khắc ($\exists t$):* $S_{\exists}(V) = \max_{I_t \in V_{\text{eval}}} S(I_t)$.
  * *Toàn video ($\forall t$, NegBench):*
    $$S_{\forall}(V) = \text{Agg}_+(A, B) - \lambda \big(0.35\, v_{(1)} + 0.65\, v_{(2)}\big)$$
* **Cờ `UNSATISFIABLE`:** Báo vô nghiệm nếu trong tập ứng viên Test (`Top-200` frame hoặc `Top-50` video) **không tồn tại** ứng viên nào thỏa $V \le 0.05$ (khi $A=\emptyset$) hoặc $\hat{p}_A^{\text{cls}} < 0.02 \land z_A^{\text{cls}} > 3.0 \land V \le 0.05$ (khi $A \neq \emptyset$).

---

## 4. Tóm Tắt Công Thức Dễ Trình Bày (Cheat-Sheet Cho Slide)

Khi thuyết trình trước hội đồng (10–15 phút), bạn **không nên đưa toàn bộ công thức triển khai chi tiết** lên slide vì sẽ bị rối mắt. Hãy dùng đúng **4 khối công thức trực quan** dưới đây — vừa gọn đẹp, vừa chính xác 100% với phần cài đặt ở Mục 3:

### Khối 1 — Phân tách Truy vấn (`Method 1`)
$$q \;\xrightarrow{\text{Parser (CPU)}}\; \Big(A,\; \{B_k, \mathcal{H}_k, \text{scope}_k\}_{k=1}^K\Big)$$
* **Cách nói trên slide:** *"Thay vì để CLIP tự hiểu chữ 'không', chúng tôi tách câu hỏi thành mục tiêu khẳng định $A$ và các điều kiện cấm $B_k$ gắn với chủ thể neo $\mathcal{H}_k$ và phạm vi tĩnh/động `scope_k`."*

### Khối 2 — Định vị Không gian & Kiểm định Sạch (`Method 2`)
$$s_b^*(I_t) = \max_{j \in \Omega_{\mathcal{H}_k}^{\text{vor}}} \langle \mathbf{p}_j, \mathbf{e}_b \rangle$$
* **Cách nói trên slide:** *"Dùng Multi-Tile Voronoi để cứu 100% diện tích 16:9, phẫu thuật `ClearCLIP` lấy patch sạch, khoanh vùng quanh chủ thể $\mathcal{H}_k$ (tránh phạt nhầm tường trắng hay mũ trên bàn), rồi lấy điểm khớp cực đại bên trong vùng neo."*

### Khối 3 — Chuẩn hóa Xác suất & Gộp Đa Ràng Buộc (`Calibration + Noisy-OR`)
$$v_k(I_t) = \text{NormHinge}^2\!\big(p_k^{\text{eff}}(I_t);\; \tau_p = 0.035\big) \in [0, 1], \qquad V(I_t) = 1 - \prod_{k=1}^K \big(1 - v_k(I_t)\big) \in [0, 1]$$
* **Cách nói trên slide:** *"Mọi điểm từ ClearCLIP hay LanguageBind đều được quy về $p$-value thực nghiệm trên kho nền sạch để triệt tiêu thiên lệch khái niệm, sau đó gộp qua hàm Noisy-OR giúp tổng phạt luôn bị chặn trong $[0,1]$ ngay cả khi $K$ lớn."*

### Khối 4 — Chấm điểm Cuối (Frame & Video)
$$S(I_t) = \tilde{s}_{\text{pos}}(I_t) - \lambda V(I_t) \qquad\Big|\qquad S_{\exists}(V) = \max_t S(I_t), \quad S_{\forall}(V) = \text{Agg}_+(\tilde{s}_{\text{pos}}) - \lambda \max_t V(I_t)$$
* **Cách nói trên slide:** *"Điểm cuối cân bằng giữa độ khớp khẳng định và mức độ vi phạm phủ định; đồng thời tách rõ bài toán tìm khoảnh khắc ($\exists t$) và bài toán kiểm tra toàn video ($\forall t$)."*

---

## 5. Giới Hạn Trung Thực (Nên Nêu Ở Slide Cuối)
1. **Ràng buộc quan hệ có hướng & đếm số lượng chính xác** (*"A bên trái B"*, *"không quá 2 người"*): nằm ngoài năng lực đối chiếu của `CLIP`/`LanguageBind` đóng băng.
2. **Truy vấn ghép bất khả thi (Compositional OOD)** (*"quả chuối màu xanh dương"*): `CLIP [CLS]` vẫn có thể kích hoạt mạnh theo thành phần phổ biến (*"chuối"*), làm cờ `UNSATISFIABLE` nhạy hơn với khái niệm đơn vắng mặt.
3. **Ràng buộc âm thanh thuần túy** (*"không có tiếng còi"*): kiến trúc hiện tại chỉ xử lý kênh thị giác.
