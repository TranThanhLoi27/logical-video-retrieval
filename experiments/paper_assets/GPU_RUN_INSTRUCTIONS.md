# GPU Execution & Retrieval Guide — Paper Section 4 (`Experiments`)

Both crash-proof GPU kernels and the shared script dataset have already been uploaded and pushed to Kaggle (`thangtran07`). As of `2026-12-26T13:07Z`, both kernels are in `KernelWorkerStatus.QUEUED` waiting for Kaggle T4 GPU slots.

## 1. Live Kaggle Resources (Already Pushed)

| Resource | Slug / URL | Contents |
|---|---|---|
| Input Script Dataset | `thangtran07/mace-vr-paper-eval-scripts` | All `scripts/paper_eval/*.py`, `msrvtt_per_query_hits.json`, `coco_per_query_hits.json`, `msr_vtt_retrieval.csv` (`R-Std`), `code_provenance.json` |
| **Kernel 1 (MSR-VTT)** | `thangtran07/mace-vr-paper-msrvtt` | Gap 2B (8 MCQ baselines `4f/16f` + paired CIs), Gap 2C (one-factor ablation `A0`–`A8` + `K=1..4` stress test), WS3 (MSR-VTT qualitative cases + heatmaps), Gap 2D (streaming vs cached VRAM, latency, cold `Qwen2.5-3B-Instruct` parse) |
| **Kernel 2 (COCO + VOC)** | `thangtran07/mace-vr-paper-coco-voc` | Gap 2A (full `25,013` `R-Neg` & `25,014` `R-Std` `v16_final` on `B/32` & `B/16` with live `<1e-4` equivalence assertion), WS3 (COCO MCQ live `CLIP` & `NegCLIP+NegFull` check + WordNet UNSAT failure), Gap 2D (COCO VRAM/latency + untouched `VOC2007 val.txt` XML-template stability sweep) |

*Note: Kernel 2 mounts `kernel_sources: ["thangtran07/mace-vr-negbench-coco"]` to directly reuse the frozen `coco_refbank_vitb32.pt` and `coco_refbank_vitb16.pt` without rebuilding.*

## 2. Monitor & Pull Once Complete

```powershell
# Check status
kaggle kernels status thangtran07/mace-vr-paper-msrvtt
kaggle kernels status thangtran07/mace-vr-paper-coco-voc

# Pull, archive (<5 MB), merge efficiency_profile.json, regenerate all 4 LNCS PDFs & section4_ssot.json
python scripts/paper_eval/pull_kaggle_paper_results.py

# Remove temporary pull folder before committing
Remove-Item -Recurse -Force .tmp_kaggle_paper_pull
```

## 3. Optional Colab L4/A100 Fast Fallback (If Kaggle Queue Is Slow)

If you want faster turnaround on Colab L4/A100:
1. Mount repo + `datasets/cache/` (`parsed_cache.jsonl`, `msrvtt_refbank.pt`, `coco_parsed_cache.jsonl`, `coco_refbank_vitb32.pt`, `coco_refbank_vitb16.pt`) + NegBench CSVs.
2. Run the exact scripts directly with zero edits to `method/*.py`:
   - `python scripts/paper_eval/run_coco_25k_v16_final.py --val-dir ... --neg-ret-csv ... --std-ret-csv ... --parsed-cache ... --refbank-vitb32 ... --refbank-vitb16 ... --out-dir experiments/runs/v16_final_coco_25k --top-m 100`
   - `python scripts/paper_eval/run_msrvtt_mcq_baselines.py --video-dir ... --mcq-csv ... --mace-hits-json experiments/runs/v16_final_msrvtt/per_query_hits.json --out-dir experiments/runs/v16_final_msrvtt_mcq_baselines`
   - `python scripts/paper_eval/run_component_ablation.py --video-dir ... --retrieval-csv ... --std-csv ... --mcq-csv ... --refbank-vitb16 ... --parsed-cache ... --out-dir experiments/runs/v16_final_component_ablation`
   - `python scripts/paper_eval/mine_qualitative_cases.py --mode {msrvtt|coco} ...`
   - `python scripts/paper_eval/run_efficiency_and_val_check.py --mode {msrvtt --profile-qwen | coco_voc --run-voc-val-check} ...`
3. Run `python scripts/paper_eval/generate_lncs_figures.py` and `python scripts/paper_eval/build_section4_ssot.py` locally, then inspect `paper_assets/Figures/*.png`.

## 4. Note on `qualitative_raw/*.npz` and Git Hygiene

Commit `paper_assets/Figures/*.pdf`, `paper_assets/Figures/*.png` (check size `< 5 MB`), `experiments/runs/**`, `experiments/paper_assets/*.json`, and `paper_assets/references.bib`. Do **not** commit `.pt`, `.mp4`, `.zip`, `.csv`, `.jsonl`, or temporary pull directories.
