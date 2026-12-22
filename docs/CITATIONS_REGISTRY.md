# CITATIONS_REGISTRY.md — Verified Bibliographic & External Baseline Registry

Single Source of Truth for all models, datasets, benchmarks, and external references cited in **`MACE-VR 2.0-Frame`**.
Any reference whose venue, author list, or exact score is not independently verified in this repository is marked **`[VERIFY BEFORE PAPER SUBMISSION]`**.

---

## 1. Core Backbones, Components & Benchmarks

| BibTeX Key | Authors | Title | Venue & Year | Role in `MACE-VR 2.0-Frame` | Status |
|---|---|---|---|---|---|
| `radford2021clip` | Radford, A., et al. | *Learning Transferable Visual Models From Natural Language Supervision* | ICML 2021 | Frozen backbone (`OpenAI CLIP ViT-B/16`) for `[CLS]` and text encoding | Active & evaluated |
| `lan2024clearclip` | Lan, M., et al. | *ClearCLIP: Decomposing CLIP Representations for Dense Vision-Language Inference* | ECCV 2024 (`arXiv:2407.12442`) | Last-block $QQ^\top$ self-attention without residual/FFN for `1×1` patches | Active & evaluated |
| `hajimiri2025naclip` | Hajimiri, S., et al. | *Pay Attention to Your Neighbours: Training-Free Open-Vocabulary Semantic Segmentation* | WACV 2025 (`arXiv:2404.08181`) | $3\times 3$ Gaussian spatial smoothing in Stage 2 (`v15`) | Active & evaluated |
| `qwen2024qwen25` | Qwen Team | *Qwen2.5 Technical Report* | arXiv 2024 (`2412.15115`) | Method 1 query decomposer (`Qwen/Qwen2.5-3B-Instruct`, 4-shot JSON) | Active & evaluated |
| `xu2016msrvtt` | Xu, J., Mei, T., Yao, T., Rui, Y. | *MSR-VTT: A Large Video Description Dataset for Bridging Video and Language* | CVPR 2016 | Source video corpus (non-test split for `RefBank`, test split for evaluation) | Active & evaluated |
| `alhamoud2025negbench` | Alhamoud, K., et al. | *NegBench: Benchmarking Negation Understanding in Vision-Language Models* | CVPR 2025 (`arXiv:2501.09425`) `[VERIFY BEFORE PAPER SUBMISSION]` | Evaluation benchmark (`MSR-VTT Retrieval-Neg` and `MCQ-Neg`, $N=1,000$) | Active & evaluated |
| `yuksekgonul2023negclip` | Yuksekgonul, M., et al. | *When and Why Vision-Language Models Behave Like Bags-of-Words, and What to Do About It?* | ICLR 2023 | Fine-tuned compositional/negation baseline (`NegCLIP`) | Benchmarked baseline |
| `singh2025conclip` | Singh, J., et al. | *ConCLIP* | WACV 2025 `[VERIFY BEFORE PAPER SUBMISSION]` | Fine-tuned negation baseline (`jaisidhsingh/conclip`) | Benchmarked baseline |
| `zhu2024languagebind` | Zhu, B., et al. | *LanguageBind: Extending Video-Language Pretraining to N-modality by Language-based Semantic Alignment* | ICLR 2024 | Optional dynamic-action branch hook (`lb_text_encoder`, `lb_feat`) | Pluggable hook only |
| `soucek2020transnetv2` | Soucek, T., Lokoc, J. | *TransNet V2: An Effective Deep Network Architecture for Fast Shot Transition Detection* | arXiv 2020 (`2008.04838`) | Planned shot-boundary clamping for temporal windows | Pluggable hook / spec |
| `lei2021qvhighlights` | Lei, J., Berg, T. L., Bansal, M. | *QVHighlights: Detecting Moments and Highlights in Videos via Natural Language Queries* | NeurIPS 2021 | Planned moment-level (`exists`) benchmark | Future benchmark |

---

## 2. Recent Related Work Cited in `RESEARCH_WORKLOG.md`

| Label | Venue / Identifier | Verification Status |
|---|---|---|
| `SCLIP` | Wang et al., ECCV 2024 (`arXiv:2312.01597`) | `[VERIFY BEFORE PAPER SUBMISSION]` |
| `Vision Transformers Need Registers` | Darcet et al., ICLR 2024 | `[VERIFY BEFORE PAPER SUBMISSION]` |
| `QB-Norm / CSLS` | Bogolin et al., CVPR 2022 | `[VERIFY BEFORE PAPER SUBMISSION]` |
| `LHT-CLIP` | Zhou et al., `arXiv:2510.23894` | `[VERIFY BEFORE PAPER SUBMISSION]` |
| `NAES` | Pokhrel et al., `arXiv:2611.08331` | `[VERIFY BEFORE PAPER SUBMISSION]` |
| `Know-Thy-Not (KTN)` | Kim et al., `arXiv:2610.17440` | `[VERIFY BEFORE PAPER SUBMISSION]` |
| `SpaceVLM-DRC` | Pokhrel & Sheshappanavar, cited in worklog | `[VERIFY BEFORE PAPER SUBMISSION]` |
