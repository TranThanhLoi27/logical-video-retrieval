"""Workstream 5: Compile consolidated machine-readable SSOT pack for Paper Section 4.

Emits: `experiments/paper_assets/section4_ssot.json`
Contains every verified number for Tables 1-6 with explicit `source` tags
(`self_reproduced` vs `literature_verified`), pre-computed best/second-best
rankings (`bold` / `underline`) per metric column, paired 95% bootstrap CIs,
and internal consistency errata.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "experiments" / "runs"
ASSETS_DIR = REPO_ROOT / "experiments" / "paper_assets"
OUT_PATH = ASSETS_DIR / "section4_ssot.json"


def _load(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _rank_rows(rows: List[Dict[str, Any]], col: str, higher_is_better: bool = True) -> Dict[str, Any]:
    """Compute exact bold (rank 1) and underline (rank 2) row keys for a metric column."""
    vals: List[Tuple[float, str]] = []
    for r in rows:
        v = r.get(col)
        if v is None:
            continue
        vals.append((float(v), str(r["id"])))
    if not vals:
        return {"bold": [], "underline": []}
    uniq = sorted({v for v, _ in vals}, reverse=higher_is_better)
    best = uniq[0]
    second = uniq[1] if len(uniq) >= 2 else None
    return {
        "bold": [rid for v, rid in vals if abs(v - best) < 1e-9],
        "underline": [rid for v, rid in vals if second is not None and abs(v - second) < 1e-9],
    }


def _build_table2_retrieval() -> Dict[str, Any]:
    """Table 2: Negation Retrieval (MSR-VTT 1k 4f/16f & COCO 2017 25k full + 1-cap cross-check)."""
    ms_sum = _load(RUNS_DIR / "v16_final_msrvtt" / "summary.json")
    co_v15 = _load(RUNS_DIR / "coco_v15_results.json")
    co_25k = _load(RUNS_DIR / "v16_final_coco_25k" / "summary.json")
    co_5k = _load(RUNS_DIR / "v16_final_coco" / "summary.json")

    cb = co_v15["metrics"]["baselines"]
    rows_self: List[Dict[str, Any]] = [
        {"id": "clip_b32", "method": "OpenAI CLIP", "backbone": "ViT-B/32", "tuned": False, "setting": "OOD", "source": "self_reproduced",
         "msrvtt_4f_rneg_r1": 23.30, "msrvtt_4f_rneg_r5": 47.30, "msrvtt_16f_rneg_r1": 25.20, "msrvtt_16f_rneg_r5": 49.10, "msrvtt_16f_rstd_r1": 30.60,
         "coco_25k_rneg_r1": cb["OpenAI-CLIP_ViT-B-32"]["R_Neg"]["R@1"], "coco_25k_rneg_r5": cb["OpenAI-CLIP_ViT-B-32"]["R_Neg"]["R@5"], "coco_25k_rstd_r1": cb["OpenAI-CLIP_ViT-B-32"]["R_Std"]["R@1"]},
        {"id": "clip_b16", "method": "OpenAI CLIP", "backbone": "ViT-B/16", "tuned": False, "setting": "OOD", "source": "self_reproduced",
         "msrvtt_4f_rneg_r1": 28.00, "msrvtt_4f_rneg_r5": 49.90, "msrvtt_16f_rneg_r1": 28.80, "msrvtt_16f_rneg_r5": 50.20, "msrvtt_16f_rstd_r1": 34.00,
         "coco_25k_rneg_r1": cb["OpenAI-CLIP_ViT-B-16"]["R_Neg"]["R@1"], "coco_25k_rneg_r5": cb["OpenAI-CLIP_ViT-B-16"]["R_Neg"]["R@5"], "coco_25k_rstd_r1": cb["OpenAI-CLIP_ViT-B-16"]["R_Std"]["R@1"]},
        {"id": "clip_l14", "method": "OpenAI CLIP", "backbone": "ViT-L/14", "tuned": False, "setting": "OOD", "source": "self_reproduced",
         "msrvtt_4f_rneg_r1": 29.50, "msrvtt_4f_rneg_r5": 52.70, "msrvtt_16f_rneg_r1": 29.60, "msrvtt_16f_rneg_r5": 53.10, "msrvtt_16f_rstd_r1": 34.40,
         "coco_25k_rneg_r1": cb["OpenAI-CLIP_ViT-L-14"]["R_Neg"]["R@1"], "coco_25k_rneg_r5": cb["OpenAI-CLIP_ViT-L-14"]["R_Neg"]["R@5"], "coco_25k_rstd_r1": cb["OpenAI-CLIP_ViT-L-14"]["R_Std"]["R@1"]},
        {"id": "conclip_b32", "method": "CoN-CLIP", "backbone": "ViT-B/32", "tuned": True, "setting": "OOD (CC-Neg)", "source": "self_reproduced",
         "msrvtt_4f_rneg_r1": 24.00, "msrvtt_4f_rneg_r5": 45.70, "msrvtt_16f_rneg_r1": 25.60, "msrvtt_16f_rneg_r5": 46.60, "msrvtt_16f_rstd_r1": 31.80,
         "coco_25k_rneg_r1": cb["ConCLIP_ViT-B-32"]["R_Neg"]["R@1"], "coco_25k_rneg_r5": cb["ConCLIP_ViT-B-32"]["R_Neg"]["R@5"], "coco_25k_rstd_r1": cb["ConCLIP_ViT-B-32"]["R_Std"]["R@1"]},
        {"id": "conclip_b16", "method": "CoN-CLIP", "backbone": "ViT-B/16", "tuned": True, "setting": "OOD (CC-Neg)", "source": "self_reproduced",
         "msrvtt_4f_rneg_r1": 27.80, "msrvtt_4f_rneg_r5": 50.70, "msrvtt_16f_rneg_r1": 29.10, "msrvtt_16f_rneg_r5": 50.70, "msrvtt_16f_rstd_r1": 34.10,
         "coco_25k_rneg_r1": cb["ConCLIP_ViT-B-16"]["R_Neg"]["R@1"], "coco_25k_rneg_r5": cb["ConCLIP_ViT-B-16"]["R_Neg"]["R@5"], "coco_25k_rstd_r1": cb["ConCLIP_ViT-B-16"]["R_Std"]["R@1"]},
        {"id": "clip_negfull_b32", "method": "CLIP + CC12M-NegFull", "backbone": "ViT-B/32", "tuned": True, "setting": "OOD (CC12M)", "source": "self_reproduced",
         "msrvtt_4f_rneg_r1": 25.70, "msrvtt_4f_rneg_r5": 48.30, "msrvtt_16f_rneg_r1": 27.00, "msrvtt_16f_rneg_r5": 49.90, "msrvtt_16f_rstd_r1": 28.70,
         "coco_25k_rneg_r1": cb["CLIP_CC12M-NegFull_ViT-B-32"]["R_Neg"]["R@1"], "coco_25k_rneg_r5": cb["CLIP_CC12M-NegFull_ViT-B-32"]["R_Neg"]["R@5"], "coco_25k_rstd_r1": cb["CLIP_CC12M-NegFull_ViT-B-32"]["R_Std"]["R@1"]},
        {"id": "negclip_b32", "method": "NegCLIP (COCO FT)", "backbone": "ViT-B/32", "tuned": True, "setting": "In-domain COCO", "source": "self_reproduced",
         "msrvtt_4f_rneg_r1": 30.40, "msrvtt_4f_rneg_r5": 53.90, "msrvtt_16f_rneg_r1": 32.20, "msrvtt_16f_rneg_r5": 56.00, "msrvtt_16f_rstd_r1": 34.10,
         "coco_25k_rneg_r1": cb["NegCLIP_ViT-B-32"]["R_Neg"]["R@1"], "coco_25k_rneg_r5": cb["NegCLIP_ViT-B-32"]["R_Neg"]["R@5"], "coco_25k_rstd_r1": cb["NegCLIP_ViT-B-32"]["R_Std"]["R@1"]},
        {"id": "negclip_negfull_b32", "method": "NegCLIP + CC12M-NegFull (COCO FT)", "backbone": "ViT-B/32", "tuned": True, "setting": "In-domain COCO+CC12M", "source": "self_reproduced",
         "msrvtt_4f_rneg_r1": 29.70, "msrvtt_4f_rneg_r5": 54.70, "msrvtt_16f_rneg_r1": 29.50, "msrvtt_16f_rneg_r5": 55.80, "msrvtt_16f_rstd_r1": 33.70,
         "coco_25k_rneg_r1": cb["NegCLIP_CC12M-NegFull_ViT-B-32"]["R_Neg"]["R@1"], "coco_25k_rneg_r5": cb["NegCLIP_CC12M-NegFull_ViT-B-32"]["R_Neg"]["R@5"], "coco_25k_rstd_r1": cb["NegCLIP_CC12M-NegFull_ViT-B-32"]["R_Std"]["R@1"]},
    ]

    m32 = ms_sum["configs"]["vitb32_v16_final_balanced"]
    m16 = ms_sum["configs"]["vitb16_v16_final_balanced"]
    c32_full = co_25k["backbones"].get("coco_vitb32_v16_final_25k") if co_25k else None
    c16_full = co_25k["backbones"].get("coco_vitb16_v16_final_25k") if co_25k else None

    rows_self.extend([
        {"id": "mace_v16_b32", "method": "MACE-VR v16_final (Ours)", "backbone": "ViT-B/32", "tuned": False, "setting": "Fully OOD", "source": "self_reproduced",
         "msrvtt_4f_rneg_r1": m32["retrieval_4f"]["stage2"]["R@1"], "msrvtt_4f_rneg_r5": m32["retrieval_4f"]["stage2"]["R@5"],
         "msrvtt_16f_rneg_r1": m32["retrieval_16f"]["stage2"]["R@1"], "msrvtt_16f_rneg_r5": m32["retrieval_16f"]["stage2"]["R@5"],
         "msrvtt_16f_rstd_r1": m32["r_std_16f"]["R-Std@1"],
         "coco_25k_rneg_r1": c32_full["r_neg_full_25k"]["stage2"]["R@1"] if c32_full else None,
         "coco_25k_rneg_r5": c32_full["r_neg_full_25k"]["stage2"]["R@5"] if c32_full else None,
         "coco_25k_rstd_r1": c32_full["r_std_full_25k"]["R-Std@1"] if c32_full else None,
         "coco_25k_unsat_pct": c32_full["r_neg_full_25k"]["UNSAT%"] if c32_full else None,
         "coco_1cap_5k_rneg_r1": co_5k["backbones"]["coco_vitb32_v16_final"]["retrieval"]["stage2"]["R@1"]},
        {"id": "mace_v16_b16", "method": "MACE-VR v16_final (Ours)", "backbone": "ViT-B/16", "tuned": False, "setting": "Fully OOD", "source": "self_reproduced",
         "msrvtt_4f_rneg_r1": m16["retrieval_4f"]["stage2"]["R@1"], "msrvtt_4f_rneg_r5": m16["retrieval_4f"]["stage2"]["R@5"],
         "msrvtt_16f_rneg_r1": m16["retrieval_16f"]["stage2"]["R@1"], "msrvtt_16f_rneg_r5": m16["retrieval_16f"]["stage2"]["R@5"],
         "msrvtt_16f_rstd_r1": m16["r_std_16f"]["R-Std@1"],
         "coco_25k_rneg_r1": c16_full["r_neg_full_25k"]["stage2"]["R@1"] if c16_full else None,
         "coco_25k_rneg_r5": c16_full["r_neg_full_25k"]["stage2"]["R@5"] if c16_full else None,
         "coco_25k_rstd_r1": c16_full["r_std_full_25k"]["R-Std@1"] if c16_full else None,
         "coco_25k_unsat_pct": c16_full["r_neg_full_25k"]["UNSAT%"] if c16_full else None,
         "coco_1cap_5k_rneg_r1": co_5k["backbones"]["coco_vitb16_v16_final"]["retrieval"]["stage2"]["R@1"]},
    ])

    # Strictly separate literature-reported rows (ViT-B/32, 4f MSR-VTT & COCO 25k)
    rows_lit = [
        {"id": "lit_negationclip_b32", "method": "NegationCLIP (ICCV'25)", "bibkey": "park2025negationclip", "backbone": "ViT-B/32", "setting": "Train COCO", "source": "literature_verified_metadata_verify_table_cells", "coco_r1": 38.6, "coco_r5": 65.8, "msrvtt_4f_r1": 29.3, "msrvtt_4f_r5": 53.8},
        {"id": "lit_peakpatch_ood_b32", "method": "PeakPatch OOD (ECCV'26)", "bibkey": "lu2026peakpatch", "backbone": "ViT-B/32", "setting": "OOD (CC12M, 5.2M)", "source": "literature_verified_metadata_verify_table_cells", "coco_r1": 31.4, "coco_r5": 56.9, "msrvtt_4f_r1": 29.1, "msrvtt_4f_r5": 53.7},
        {"id": "lit_peakpatch_ft_b32", "method": "PeakPatch COCO-FT (ECCV'26)", "bibkey": "lu2026peakpatch", "backbone": "ViT-B/32", "setting": "Train COCO (5.2M)", "source": "literature_verified_metadata_verify_table_cells", "coco_r1": 37.1, "coco_r5": 64.3, "msrvtt_4f_r1": 26.2, "msrvtt_4f_r5": 49.0},
    ]

    ood_rows = [r for r in rows_self if "In-domain" not in r["setting"]]
    ranks_all = {c: _rank_rows(rows_self, c) for c in ("msrvtt_4f_rneg_r1", "msrvtt_16f_rneg_r1", "msrvtt_16f_rstd_r1", "coco_25k_rneg_r1", "coco_25k_rstd_r1")}
    ranks_ood = {c: _rank_rows(ood_rows, c) for c in ("msrvtt_4f_rneg_r1", "msrvtt_16f_rneg_r1", "coco_25k_rneg_r1")}
    return {
        "coco_25k_v16_final_completed": bool(c16_full and c32_full),
        "self_reproduced_rows": rows_self,
        "literature_rows": rows_lit,
        "rankings_all_self_reproduced": ranks_all,
        "rankings_ood_only": ranks_ood,
    }


def _build_table3_mcq() -> Dict[str, Any]:
    ms_sum = _load(RUNS_DIR / "v16_final_msrvtt" / "summary.json")
    ms_base = _load(RUNS_DIR / "v16_final_msrvtt_mcq_baselines" / "summary.json")
    co_v15 = _load(RUNS_DIR / "coco_v15_results.json")
    co_v16 = _load(RUNS_DIR / "v16_final_coco" / "summary.json")
    vo_sum = _load(RUNS_DIR / "v16_final_voc2007" / "voc2007_v16_final_summary.json")

    def _ms_b_entry(cid: str, key: str = "mcq_16f") -> Optional[Dict[str, Any]]:
        if not ms_base or cid not in ms_base.get("models", {}):
            return None
        m = ms_base["models"][cid]
        if m.get("status") != "ok" or key not in m:
            return None
        bt = m[key]["perm24_mean"]["by_template"]
        return {"overall": m[key]["perm24_mean"]["overall"], "pos": bt["positive"], "hyb": bt["hybrid"], "neg": bt["negative"], "neg_viol_neg": m[key]["neg_violation_on_negative_gt_pct"], "neg_viol_nh": m[key]["neg_violation_on_neg_and_hybrid_gt_pct"]}

    cb = co_v15["metrics"]["baselines"]
    vb = vo_sum["baselines"]
    id_map = [
        ("clip_b32", "OpenAI CLIP", "ViT-B/32", "openai_clip_vitb32", "OpenAI-CLIP_ViT-B-32", "openai_clip_vitb32"),
        ("clip_b16", "OpenAI CLIP", "ViT-B/16", "openai_clip_vitb16", "OpenAI-CLIP_ViT-B-16", "openai_clip_vitb16"),
        ("clip_l14", "OpenAI CLIP", "ViT-L/14", "openai_clip_vitl14", "OpenAI-CLIP_ViT-L-14", "openai_clip_vitl14"),
        ("negclip_b32", "NegCLIP", "ViT-B/32", "negclip_vitb32", "NegCLIP_ViT-B-32", "negclip_vitb32"),
        ("conclip_b32", "CoN-CLIP", "ViT-B/32", "conclip_vitb32", "ConCLIP_ViT-B-32", "conclip_vitb32"),
        ("conclip_b16", "CoN-CLIP", "ViT-B/16", "conclip_vitb16", "ConCLIP_ViT-B-16", "conclip_vitb16"),
        ("clip_nf_b32", "CLIP + CC12M-NegFull", "ViT-B/32", "clip_cc12m_negfull_vitb32", "CLIP_CC12M-NegFull_ViT-B-32", "clip_cc12m_negfull_vitb32"),
        ("negclip_nf_b32", "NegCLIP + CC12M-NegFull", "ViT-B/32", "negclip_cc12m_negfull_vitb32", "NegCLIP_CC12M-NegFull_ViT-B-32", "negclip_cc12m_negfull_vitb32"),
    ]
    rows: List[Dict[str, Any]] = []
    for rid, name, bb, k_ms, k_co, k_vo in id_map:
        co_m = cb[k_co]["MCQ"]
        vo_m = vb[k_vo]["mcq"]
        rows.append({
            "id": rid, "method": name, "backbone": bb, "source": "self_reproduced",
            "msrvtt_4f": _ms_b_entry(k_ms, "mcq_4f"),
            "msrvtt_16f": _ms_b_entry(k_ms, "mcq_16f"),
            "coco_overall": co_m["overall"], "coco_pos": co_m["positive"], "coco_hyb": co_m["hybrid"], "coco_neg": co_m["negative"], "coco_neg_viol_nh": co_m["neg_violation"],
            "voc_overall": vo_m["perm24_mean"]["overall"], "voc_pos": vo_m["perm24_mean"]["by_template"]["positive"], "voc_hyb": vo_m["perm24_mean"]["by_template"]["hybrid"], "voc_neg": vo_m["perm24_mean"]["by_template"]["negative"], "voc_neg_viol_neg": vo_m["neg_violation_on_negative_gt_pct"], "voc_neg_viol_nh": vo_m["neg_violation_on_neg_and_hybrid_gt_pct"],
        })

    for rid, bb, k_ms, k_co, k_vo in [
        ("mace_v16_b32_indep", "ViT-B/32", "vitb32_v16_final_balanced", "coco_vitb32_v16_final", "voc2007_vitb32_v16_final"),
        ("mace_v16_b16_indep", "ViT-B/16", "vitb16_v16_final_balanced", "coco_vitb16_v16_final", "voc2007_vitb16_v16_final"),
    ]:
        mm = ms_sum["configs"][k_ms]["mcq_16f"]["independent"]["perm24_mean"]
        cm = co_v16["backbones"][k_co]["mcq"]["independent"]
        vm = vo_sum["mace_vr"][k_vo]["mcq"]["independent"]
        rows.append({
            "id": rid, "method": "MACE-VR v16_final (Indep, primary)", "backbone": bb, "source": "self_reproduced",
            "msrvtt_16f": {"overall": mm["overall"], "pos": mm["by_template"]["positive"], "hyb": mm["by_template"]["hybrid"], "neg": mm["by_template"]["negative"], "neg_viol_neg": round(100.0 - mm["by_template"]["negative"], 2)},
            "coco_overall": cm["perm24_mean"]["overall"], "coco_pos": cm["perm24_mean"]["by_template"]["positive"], "coco_hyb": cm["perm24_mean"]["by_template"]["hybrid"], "coco_neg": cm["perm24_mean"]["by_template"]["negative"], "coco_neg_viol_neg": cm["neg_violation_on_negative_gt_pct"], "coco_neg_viol_nh": cm["neg_violation_on_neg_and_hybrid_gt_pct"],
            "voc_overall": vm["perm24_mean"]["overall"], "voc_pos": vm["perm24_mean"]["by_template"]["positive"], "voc_hyb": vm["perm24_mean"]["by_template"]["hybrid"], "voc_neg": vm["perm24_mean"]["by_template"]["negative"], "voc_neg_viol_neg": vm["neg_violation_on_negative_gt_pct"], "voc_neg_viol_nh": vm["neg_violation_on_neg_and_hybrid_gt_pct"],
            "cond_all_overall": {
                "msrvtt_16f": ms_sum["configs"][k_ms]["mcq_16f"]["conditioned_all_options"]["perm24_mean"]["overall"],
                "coco": co_v16["backbones"][k_co]["mcq"]["conditioned_all_options"]["perm24_mean"]["overall"],
                "voc": vo_sum["mace_vr"][k_vo]["mcq"]["conditioned_all_options"]["perm24_mean"]["overall"],
            },
        })

    lit_mcq = [
        {"id": "lit_ec_b32", "method": "EC (ICLR'26)", "bibkey": "aggarwal2026ec", "backbone": "ViT-B/32", "type": "Training-free", "source": "literature_verified", "coco_overall": 72.5},
        {"id": "lit_peakpatch_b32", "method": "PeakPatch (ECCV'26)", "bibkey": "lu2026peakpatch", "backbone": "ViT-B/32", "type": "Post-hoc (5.2M)", "source": "literature_verified", "coco_overall": 74.3, "voc_overall": 65.5},
        {"id": "lit_spacevlm_b32", "method": "SpaceVLM (arXiv'25)", "bibkey": "ranjbar2025spacevlm", "backbone": "ViT-B/32", "type": "Post-hoc", "source": "literature_verified_metadata_verify_table_cells", "coco_overall": 66.3},
        {"id": "lit_naes_indep_b32", "method": "NAES Indep (arXiv'26)", "bibkey": "pokhrel2026naes", "backbone": "ViT-B/32", "type": "Post-hoc", "source": "literature_verified_metadata_verify_table_cells", "coco_overall": 70.3},
        {"id": "lit_naes_cond_b32", "method": "NAES Cond (arXiv'26)", "bibkey": "pokhrel2026naes", "backbone": "ViT-B/32", "type": "Post-hoc", "source": "literature_verified_metadata_verify_table_cells", "coco_overall": 78.7},
    ]

    return {
        "msrvtt_8baselines_completed": bool(ms_base),
        "self_reproduced_rows": rows,
        "literature_rows": lit_mcq,
        "paired_bootstrap_msrvtt": ms_base.get("paired_bootstrap_vs_mace_v16_final") if ms_base else None,
        "paired_bootstrap_voc2007": vo_sum.get("paired_bootstrap_cis"),
        "rankings": {
            "coco_overall": _rank_rows(rows, "coco_overall"),
            "coco_neg_viol_nh": _rank_rows(rows, "coco_neg_viol_nh", higher_is_better=False),
            "voc_overall": _rank_rows(rows, "voc_overall"),
            "voc_neg_viol_neg": _rank_rows(rows, "voc_neg_viol_neg", higher_is_better=False),
        },
    }


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    ssot = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "scripts/paper_eval/build_section4_ssot.py",
        "table1_datasets": _load(ASSETS_DIR / "dataset_stats.json"),
        "table2_retrieval": _build_table2_retrieval(),
        "table3_mcq": _build_table3_mcq(),
        "table4_component_ablation": _load(RUNS_DIR / "v16_final_component_ablation" / "summary.json"),
        "table5_diagnostics_and_controls": {
            "msrvtt_v16_final": (_load(RUNS_DIR / "v16_final_msrvtt" / "summary.json") or {}).get("configs", {}).get("vitb16_v16_final_balanced"),
            "coco_v16_final_vd": {
                k: v.get("visual_dependence_controls")
                for k, v in ((_load(RUNS_DIR / "v16_final_coco" / "summary.json") or {}).get("backbones", {})).items()
            },
            "voc2007_v16_final_vd": {
                k: v.get("visual_dependence_controls")
                for k, v in ((_load(RUNS_DIR / "v16_final_voc2007" / "voc2007_v16_final_summary.json") or {}).get("mace_vr", {})).items()
            },
        },
        "table6_efficiency_and_val_check": _load(ASSETS_DIR / "efficiency_profile.json"),
        "qualitative_cases": {
            "msrvtt": _load(ASSETS_DIR / "qualitative_cases_msrvtt.json"),
            "coco": _load(ASSETS_DIR / "qualitative_cases_coco.json"),
        },
        "bibtex_database": "paper_assets/references.bib",
        "figures_dir": "paper_assets/Figures/",
    }
    OUT_PATH.write_text(json.dumps(ssot, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote Section 4 SSOT pack -> {OUT_PATH.relative_to(REPO_ROOT)}")
    print(f"  COCO 25k v16_final completed : {ssot['table2_retrieval']['coco_25k_v16_final_completed']}")
    print(f"  MSR-VTT 8-base MCQ completed : {ssot['table3_mcq']['msrvtt_8baselines_completed']}")
    print(f"  Component ablation completed : {ssot['table4_component_ablation'] is not None}")
    print(f"  Efficiency profile completed : {ssot['table6_efficiency_and_val_check'] is not None}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
