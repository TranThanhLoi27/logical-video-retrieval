# CITATIONS_REGISTRY.md — Verified Bibliographic & External Baseline Registry

Single Source of Truth for all models, datasets, benchmarks, and external references cited in **`MACE-VR 2.0-Frame`**.
Companion Overleaf BibTeX file (formatted for Springer LNCS `splncs04.bst`): [`paper_assets/references.bib`](../paper_assets/references.bib).

Last primary-source bibliographic audit: **`2026-12-26`**. All core and external baseline citations below were verified against primary bibliographic records (CVF OpenAccess, Springer LNCS, PMLR, OpenReview/ICLR, IEEE/DOI, arXiv).

> **Critical Correction Logged (2026-12-26):** Previous registry listed `NAES` as `arXiv:2611.08331`, which resolves to an unrelated electromagnetics/ISAC beamforming paper (*Asimonis et al.*). Corrected to **`arXiv:2611.15047`** (*Pokhrel, Anvekar, Sheshappanavar, 2026*).

---

## 1. Core Backbones, Components & Benchmarks

| BibTeX Key | Authors | Title | Venue, Pages & Identifier | Role in `MACE-VR 2.0-Frame` | Status |
|---|---|---|---|---|---|
| `radford2021clip` | Radford, A., et al. (12 authors) | *Learning Transferable Visual Models From Natural Language Supervision* | ICML 2021, PMLR 139:8748–8763 | Frozen backbone (`ViT-B/32, ViT-B/16`; `ViT-L/14` baseline) | Verified (`references.bib`) |
| `lan2024clearclip` | Lan, M., et al. (6 authors) | *ClearCLIP: Decomposing CLIP Representations for Dense Vision-Language Inference* | ECCV 2024, LNCS 15091:143–160 (`10.1007/978-3-031-72970-6_9`) | Last-block $QQ^\top$ self-attention without residual/FFN | Verified (`references.bib`) |
| `hajimiri2025naclip` | Hajimiri, S., Ben Ayed, I., Dolz, J. | *Pay Attention to Your Neighbours: Training-Free Open-Vocabulary Semantic Segmentation* | WACV 2025, pp. 5061–5071 (`arXiv:2404.08181`) | $3\times 3$ Gaussian spatial smoothing in Stage 2 | Verified (`references.bib`) |
| `qwen2024qwen25` | Yang, A., et al. (Qwen Team) | *Qwen2.5 Technical Report* | `arXiv:2412.15115` (2024) | Method 1 query decomposer (`Qwen/Qwen2.5-3B-Instruct`, 4-shot JSON) | Verified (`references.bib`) |
| `xu2016msrvtt` | Xu, J., Mei, T., Yao, T., Rui, Y. | *MSR-VTT: A Large Video Description Dataset for Bridging Video and Language* | CVPR 2016, pp. 5288–5296 (`10.1109/CVPR.2016.571`) | Video corpus (non-test `RefBank`, test split eval) | Verified (`references.bib`) |
| `lin2014coco` | Lin, T.-Y., et al. (8 authors) | *Microsoft COCO: Common Objects in Context* | ECCV 2014, LNCS 8693:740–755 (`10.1007/978-3-319-10602-1_48`) | Image corpus (`train2017` `RefBank`, `val2017` eval) | Verified (`references.bib`) |
| `everingham2010voc` | Everingham, M., et al. (5 authors) | *The Pascal Visual Object Classes (VOC) Challenge* | IJCV 2010, 88(2):303–338 (`10.1007/s11263-009-0275-4`) | Image corpus (`train.txt` XML `RefBank`, `val.txt` held-out, `test.txt` eval) | Verified (`references.bib`) |
| `alhamoud2025negbench` | Alhamoud, K., et al. (7 authors) | *Vision-Language Models Do Not Understand Negation* | CVPR 2025, pp. 29612–29622 (`10.1109/CVPR52734.2025.02757`) | NegBench benchmark & `CC12M-NegFull` fine-tuned baselines | Verified (`references.bib`) |
| `yuksekgonul2023negclip` | Yüksekgönül, M., et al. (5 authors) | *When and Why Vision-Language Models Behave Like Bags-of-Words, and What to Do About It?* | ICLR 2023 | Fine-tuned compositional/negation baseline (`NegCLIP`) | Verified (`references.bib`) |
| `singh2025conclip` | Singh, J., et al. (5 authors) | *Learning the Power of 'No': Foundation Models with Negations* | WACV 2025, pp. 8002–8012 (`arXiv:2403.20312`) | Fine-tuned negation baseline (`CoN-CLIP`) | Verified (`references.bib`) |
| `park2025negationclip` | Park, J., et al. (6 authors) | *Know 'No' Better: A Data-Driven Approach for Enhancing Negation Awareness in CLIP* | ICCV 2025, pp. 2825–2835 (`10.1109/ICCV51701.2025.00271`) | External fine-tuned baseline (`NegationCLIP`) | Verified metadata *(literature table cells tagged separately in SSOT)* |
| `ranjbar2025spacevlm` | Ranjbar, S. K., Alhamoud, K., Ghassemi, M. | *SpaceVLM: Sub-Space Modeling of Negation in Vision-Language Models* | `arXiv:2511.12331` (2025) | External post-hoc baseline (`SpaceVLM`) | Verified metadata *(sub-scores `[VERIFY IN PDF]` before camera-ready)* |
| `aggarwal2026ec` | Aggarwal, B., More, A., Soni, M., Bhat, S. D. | *Seeing What's Not There: Negation Understanding Needs More Than Training* | ICLR 2026 | External training-free baseline (`EC`, `72.5%` COCO MCQ verified) | Verified (`references.bib`) |
| `lu2026peakpatch` | Lu, C.-Y., Chen, Y.-S., Chaterji, S. | *What CLIP Knows but Cannot Say: Recovering Negation from Frozen Intermediate Features* | ECCV 2026 Oral (`arXiv:2607.23271`) | External post-hoc baseline (`PeakPatch`, `74.3%` COCO MCQ verified; `~5.2M` params) | Verified (`references.bib`; sub-table cells noted in SSOT) |
| `pokhrel2026naes` | Pokhrel, A., Anvekar, T., Sheshappanavar, S. V. | *Negation Through Affirmation: Leveraging Positive Evidence in Vision-Language Models* | `arXiv:2611.15047` (2026) | External baseline (`NAES` / `NegSplit`, `78.7%` Cond COCO MCQ; *ID fixed from `2611.08331`*) | Verified (`references.bib`; param count & Indep sub-scores `[VERIFY IN PDF]`) |
| `zhu2024languagebind` | Zhu, B., et al. (14 authors) | *LanguageBind: Extending Video-Language Pretraining to N-modality by Language-based Semantic Alignment* | ICLR 2024 (`arXiv:2310.01852`) | Pluggable dynamic-action hook (NOT active in evaluated runs) | Verified — pluggable hook only |
| `soucek2020transnetv2` | Souček, T., Lokoč, J. | *TransNet V2: An Effective Deep Network Architecture for Fast Shot Transition Detection* | `arXiv:2008.04838` (2020) | Planned shot-boundary clamping (NOT active in evaluated runs) | Verified — future/pluggable only |
| `lei2021qvhighlights` | Lei, J., Berg, T. L., Bansal, M. | *QVHighlights: Detecting Moments and Highlights in Videos via Natural Language Queries* | NeurIPS 2021, 34:11846–11858 | Planned moment-level (`exists`) benchmark | Verified — future benchmark |

*(Note: `CLIP + CC12M-NegFull` and `NegCLIP + CC12M-NegFull` are introduced in `alhamoud2025negbench` [CVPR 2025], so they share that canonical BibTeX entry rather than duplicating a separate citation.)*

---

## 2. Related Work Citations Verified from `RESEARCH_WORKLOG.md`

| BibTeX Key | Label | Venue / Identifier | Verification Status |
|---|---|---|---|
| `wang2024sclip` | `SCLIP` | Wang, F., Mei, J., Yuille, A., ECCV 2024, LNCS 15065:315–332 (`10.1007/978-3-031-72664-4_18`) | Verified (`references.bib`) |
| `darcet2024registers` | `Vision Transformers Need Registers` | Darcet, T., Oquab, M., Mairal, J., Bojanowski, P., ICLR 2024 (`arXiv:2309.16588`) | Verified (`references.bib`) |
| `bogolin2022qbnorm` | `QB-Norm` | Bogolin, S.-V., Croitoru, I., Jin, H., Liu, Y., Albanie, S., CVPR 2022, pp. 5184–5195 (`10.1109/CVPR52688.2022.00513`) | Verified (`references.bib`) |
| `zhou2025lhtclip` | `LHT-CLIP` | Zhou, J., Jiang, J., Zhu, Z., `arXiv:2510.23894` (2025) | Verified (`references.bib`) |
| `kim2026ktn` | `Know-Thy-Not (KTN)` | Kim, D., Choi, C., Ramírez Rivera, A., Choi, Y., Lee, J.-H., `arXiv:2610.17440` (2026) | Verified (`references.bib`) |
| `pokhrel2026spacevlmdrc` | `SpaceVLM-DRC` | Pokhrel, A., Sheshappanavar, S. V., CVPR Workshops 2026, pp. 11353–11362 | Verified (`references.bib`) |
| `pokhrel2026naes` | `NAES` | Pokhrel, A., Anvekar, T., Sheshappanavar, S. V., `arXiv:2611.15047` *(corrected from wrong `2611.08331`)* | Verified (`references.bib`) |
