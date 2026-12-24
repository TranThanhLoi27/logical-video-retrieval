# TA Presentation Slide Brief — `MACE-VR v16_final`

**Target:** 8–10 crisp slides (10–12 min talk) + anticipated TA Q&A.
**Frozen Milestone:** `commit 0321ef0` (`dirty=False`), `0` trained CLIP parameters, GPU `<= 8 GB`.
**Full Metrics Reference:** [`REPORT.md`](REPORT.md)

---

## Slide-by-Slide Outline (10 Slides)

1. **Title & Motivation** — *MACE-VR: Training-Free Logical Video & Image Retrieval with Negation*
   - Why CLIP fails on negation (bag-of-concepts bias; `6.6%` COCO `MCQ Neg`).
   - Core constraint: **0 trained vision weights**, open-vocabulary, runs on consumer `8 GB` GPUs.
2. **System Architecture Overview**
   - Offline `Qwen2.5-3B-Instruct` 4-shot decomposition → `{A, {B_k, H_k, C_keep, E_lex, rel_k, scope_k}}`.
   - Multi-Tile Voronoi (`0%` crop) + frozen ClearCLIP `QQ^T` + `NACLIP 3x3` smoothing.
   - Zero-leakage `int8` RefBank (`2,000` train clips/images) + **Geometric-Mean Dual-Scale Agreement**.
   - Blom null-centered `probit_reflect_centered` + 2-view Z-score & Stage-2 mean rank fusion.
3. **Key Design Decisions (From `v16_overnight` Ablation)**
   - Why **Geometric Mean** beat Exact Fisher (`clean_max_v: 0.2184` vs `0.3587` FP spike).
   - Why **Auto-Context Orthogonalization (`e_b ⊥ e_A`)** complements `C_keep`.
   - Why **Blom order-statistic centering** bridges `T=1` (COCO) and `T=4/12/16` (MSR-VTT) cleanly.
4. **Main Result 1 — Negation Retrieval SOTA (`MSR-VTT` & `COCO 2017`)**
   - Highlight apples-to-apples **`ViT-B/32 (4f)` Fully-OOD MSR-VTT**: **`30.8% R@1 / 53.8% R@5`** (beats CLIP `23.8%`, CoN-CLIP `23.3%`, NegCLIP `28.0%`, CLIP+NegFull `28.4%`, PeakPatch OOD `29.1%`, NegationCLIP `29.3%`).
   - Scales to **`35.4% R@1 / 57.4% R@5`** (`ViT-B/16 16f`).
   - Zero catastrophic forgetting on `R-Std@1` (`29.80%` COCO `B/32`, `36.2%` MSR-VTT `B/16`).
5. **Main Result 2 — Negation MCQ (`COCO 5,914` & `MSR-VTT 1,000`)**
   - Primary leak-free **Independent:** `68.38%` (`B/32`) / `70.07%` (`B/16`) COCO; `69.9%` / `72.6%` MSR-VTT.
   - Option-pool **Conditioned (parity w/ NAES):** `77.60%` / `78.47%` COCO (vs NAES `78.7%`); **`79.7%`** MSR-VTT.
6. **Progression & Statistical Significance (`v15 -> v16_final_balanced`)**
   - `MCQ Indep`: `70.4% -> 72.6%` (**`+2.2%`, 95% CI `[+0.6%, +3.9%]`**, sig.).
   - `MCQ Cond(All)`: **`79.7%`** (**`+9.3%`, 95% CI `[+6.9%, +11.7%]`**, sig.).
   - `R-Neg@1`: `34.9% -> 35.4%` (`+0.5%`, CI `[-0.7%, +1.7%]`); `R-Std@1`: `35.1% -> 36.2%`; `CF-200 Drop`: `92.0% -> 93.5%`.
7. **Scientific Rigor Controls**
   - Exact `perm24` order invariance: **`0.00%` drift** across all `6,914` MCQ questions.
   - Visual Dependence (`Real / Donor 5-seed / Zero`): `Independent` hits exact chance (`24.6–24.7%` COCO, `27.6%` MSR-VTT).
   - Transparently disclose COCO `Conditioned` Donor (`41.8–42.5%`) → justifies reporting `Independent` as primary.
   - Flat 1D sensitivity plateau (`71.6–72.9%` across all 4 hyperparameters).
8. **Reproducibility & Engineering Hygiene**
   - Three-tier immutable experiment archive (`experiments/runs/`, `REPORT.md`, `EXPERIMENT_LEDGER.md`).
   - Exact provenance SHA, `100.0%` cache hit rate, `0` test-ID leakage verified (`overlap=0`).
   - Automated CI gates (`governance-and-hygiene` + `22/22` CPU unit tests).
9. **Honest Limitations & Verified Failure Analysis**
   - `0.52%` (`26/5,000`) false `UNSAT` on COCO from parser/WordNet edge cases.
   - `ViT-L/14` deferred due to T4 `14.56 GiB` VRAM OOM in `dequantize_int8`.
   - `ViT-B/32` coarse `7x7` patches reduce Stage-2 selectivity vs `ViT-B/16` `14x14`.
10. **Next Phase Roadmap (`v17`)**
    - P1: `rel_k == "global"` `H_k` guard + targeted decomposer/WordNet cache repair (`0.52% -> 0%` false UNSAT).
    - P2: Byte-budgeted `_int8_gpu_cache` (`<= 2 GB`) for `ViT-L/14` (`4f/16f`) + `retrieve_frames()` API + False-Hybrid & True-UNSAT stress tests.
    - Explicit non-goal: keep `Qwen2.5-3B-Instruct` (do not bloat to `7B/14B`).

---

## Top 8 Anticipated TA Q&A

1. **Q: Why stay training-free instead of fine-tuning like NegCLIP, PeakPatch, or NAES?**
   - **A:** Fine-tuned models require `2M–151M` trainable weights and curated negation training corpora; they often degrade outside their training domain or forget affirmative semantics. With `0` trained CLIP parameters, MACE-VR runs on `<= 8 GB` GPUs, preserves `R-Std` completely, and **beats NegCLIP/NegationCLIP/PeakPatch OOD on MSR-VTT (`30.8%` vs `28.0–29.3%`)**.
2. **Q: Why do COCO-trained models score higher on COCO `R@1` (`37–41%`) while MACE-VR wins MSR-VTT OOD (`30.8%`)?**
   - **A:** NegCLIP, NegationCLIP, NegCLIP+NegFull, and COCO PeakPatch are **trained directly on COCO** (`in-domain`). Under the fair **Fully-OOD** comparison (no COCO training), MACE-VR (`29.82%` COCO / `30.8%` MSR-VTT) matches CLIP+NegFull (`30.4%`) and PeakPatch OOD (`31.4%`) on COCO while **leading every single baseline on MSR-VTT**.
3. **Q: Why is the Stage-2 gain smaller on `ViT-B/32` (`7x7`) than on `ViT-B/16` (`14x14`)?**
   - **A:** `ViT-B/32` uses `32x32`-pixel patches, creating a coarse `7x7` grid where small denied objects bleed into neighboring tokens. This lowers `NACLIP 3x3` spatial selectivity (`CF-200 Drop = 90.0%` vs `93.5%` on `ViT-B/16`).
4. **Q: Why is Donor accuracy `41.8–42.5%` in COCO `Conditioned` mode?**
   - **A:** In `Conditioned` mode, centering across the 4 candidate options exposes polarity/shared-concept structure in NegBench COCO's template pool even when the image is swapped. That is precisely why we **report `Independent` (`24.6–24.7%` Donor = exact `25%` chance) as our primary leak-free metric**, and show `Conditioned` only for apples-to-apples comparison with NAES (`78.7%`).
5. **Q: Why is `C_keep` often empty on NegBench?**
   - **A:** `C_keep` is designed for *attribute negation* (e.g., *"wearing a shirt that is not white"* → keep *"shirt"*). NegBench consists of `>98%` *existence negation* queries where **Auto-Context Orthogonalization (`e_b ⊥ e_A`)** automatically prevents penalizing the affirmative anchor.
6. **Q: What causes the `0.52%` (`26/5,000`) `UNSAT` on COCO?**
   - **A:** Verified parser edge cases: a handful of paraphrased negation cues, trailing `", but no ..."` clauses leaking into `A`, vacuous `A="This video"`, and figurative WordNet hypernyms (`sheep/plants <= person`). All fixes are scoped cleanly to `v17` (targeted ~3–5% cache repair).
7. **Q: Why not upgrade `Qwen2.5-3B-Instruct` to `7B` or `14B`?**
   - **A:** Stage-1 `R@200` is already `96.6–96.8%`, `cache_hit_rate` is `100.0%`, and `3B` keeps the entire system comfortably within `8 GB` consumer GPU budgets. Fixing the specific regex/WordNet rules in `v17` eliminates the `0.52%` false UNSAT at zero VRAM cost.
8. **Q: What is planned for `v17`?**
   - **A:** Four targeted, isolated upgrades: (1) `rel_k == "global"` `H_k` guard, (2) targeted decomposer/WordNet cache v2 repair, (3) byte-budgeted `_int8_gpu_cache` (`<= 2 GB`) to benchmark `ViT-L/14` (`4f/16f`), and (4) public `retrieve_frames()` API + False-Hybrid & True-UNSAT stress tests.
