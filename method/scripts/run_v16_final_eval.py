"""Multi-backbone MACE-VR v16_final evaluation on NegBench MSR-VTT (4f & 16f).

Design guarantees:
  - Reuses frozen parsed_cache.jsonl and NegBench MSR-VTT CSVs across ALL backbones.
  - Reuses frozen msrvtt_refbank.pt directly for ViT-B-16; builds temporary
    zero-leakage 2,000-clip RefBanks for ViT-B-32 (grid=7) and ViT-L-14 (grid=16)
    inside /tmp/mace_refbanks/ and deletes them immediately after use.
  - Extracts 16f int8 features ONCE per backbone into CPU RAM and derives 4f by
    uniform slicing of the already-extracted 16f frames (zero duplicate decoding).
  - Exports compact per_query_hits.json (< 500 KB) for zero-rerun future comparisons.
  - Flushes JSON + summary_table.md after every config finishes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from method.calibration_bank import CalibrationRefBank
from method.clearclip_extractor import ClearCLIPExtractor
from method.config import MACEConfig, ParsedQuery, infer_patch_grid_size
from method.method1_decomposer import QueryDecomposer
from method.pipeline import FrameItem, MACEVRPipeline
from method.scoring_pipeline import aggregate_video_score, expected_top2_mean_blend_null, probit_from_p, stage1_rank_frames
from method.scripts.eval_negbench_msrvtt import load_refbank, parse_caption_field, resolve_video_path
from method.scripts.run_v16_overnight_eval import (
    _safe_pct,
    build_prepacked_cls,
    compute_perm24_mcq_hit,
    extract_all_video_features,
    paired_bootstrap_ci,
)


def derive_4f_subset(
    all_frames_16: List[FrameItem],
    vid_frames_16: Dict[str, List[FrameItem]],
) -> Tuple[List[FrameItem], Dict[str, List[FrameItem]]]:
    """Derive 4 uniform frames per video directly from already-extracted 16f features."""
    out_all: List[FrameItem] = []
    out_map: Dict[str, List[FrameItem]] = {}
    for vid, items in vid_frames_16.items():
        if len(items) <= 4:
            chosen = list(items)
        else:
            idxs = np.round(np.linspace(0, len(items) - 1, 4)).astype(int).tolist()
            # Deduplicate while preserving order
            seen = set()
            chosen = []
            for i in idxs:
                if i not in seen:
                    seen.add(i)
                    chosen.append(items[i])
        out_map[vid] = chosen
        out_all.extend(chosen)
    return out_all, out_map


def eval_r_std(
    pipe: MACEVRPipeline,
    df_std: pd.DataFrame,
    all_frames: List[FrameItem],
    prepacked_cls: Tuple[torch.Tensor, torch.Tensor],
    video_dir: Path,
    label: str,
) -> Dict[str, float]:
    """Evaluate affirmative R-Std@1/5/10 on the same indexed video frames."""
    path_col = "filepath" if "filepath" in df_std.columns else "image_path"
    cls_all = [f.cls_feats for f in all_frames]
    vid_to_indices: Dict[str, List[int]] = {}
    for idx_f, f in enumerate(all_frames):
        vid_to_indices.setdefault(f.video_id, []).append(idx_f)

    r1 = r5 = r10 = 0
    for _, row in tqdm(df_std.iterrows(), total=len(df_std), desc=f"[{label}] R-Std"):
        gt_vid = resolve_video_path(row[path_col], video_dir).stem
        q_std = parse_caption_field(row["captions"])
        parsed_std = ParsedQuery(raw_query=q_std, A=q_std, constraints=[])
        if pipe.cfg.stage1_prompt_fusion:
            e1 = pipe.extractor.encode_text([q_std])[0]
            e2 = pipe.extractor.encode_text([f"a photo of {q_std}"])[0]
            s1, _, _ = stage1_rank_frames(cls_all, None, parsed_std, e1, [], pipe.cfg, prepacked_cls=prepacked_cls)
            s2, _, _ = stage1_rank_frames(cls_all, None, parsed_std, e2, [], pipe.cfg, prepacked_cls=prepacked_cls)
            m1 = {v: pipe._pool_frame_a_scores(s1[idxs]) for v, idxs in vid_to_indices.items()}
            m2 = {v: pipe._pool_frame_a_scores(s2[idxs]) for v, idxs in vid_to_indices.items()}
            p1 = pipe._average_ranks_desc(m1)
            p2 = pipe._average_ranks_desc(m2)
            ranked = sorted(vid_to_indices.keys(), key=lambda v: 0.5 * (p1[v] + p2[v]))
        else:
            e_a = pipe.extractor.encode_text([q_std])[0]
            s_a, _, _ = stage1_rank_frames(cls_all, None, parsed_std, e_a, [], pipe.cfg, prepacked_cls=prepacked_cls)
            ranked = [
                v for v, _ in sorted(
                    ((v, pipe._pool_frame_a_scores(s_a[idxs])) for v, idxs in vid_to_indices.items()),
                    key=lambda x: x[1],
                    reverse=True,
                )
            ]
        if gt_vid in ranked[:1]:
            r1 += 1
        if gt_vid in ranked[:5]:
            r5 += 1
        if gt_vid in ranked[:10]:
            r10 += 1
    n = len(df_std)
    return {"R-Std@1": _safe_pct(r1, n), "R-Std@5": _safe_pct(r5, n), "R-Std@10": _safe_pct(r10, n)}


def eval_retrieval_v16(
    pipe: MACEVRPipeline,
    df_ret: pd.DataFrame,
    all_frames: List[FrameItem],
    prepacked_cls: Tuple[torch.Tensor, torch.Tensor],
    video_dir: Path,
    cfg_id: str,
) -> Tuple[Dict[str, Any], Dict[str, List[int]]]:
    pipe._cls_pack_cache[(id(all_frames), len(all_frames))] = prepacked_cls
    path_col = "filepath" if "filepath" in df_ret.columns else "image_path"
    ks = [1, 5, 10, 50, 100, 200]
    s1_hits = {k: [] for k in ks}
    s2_hits = {k: [] for k in ks}
    s2_ranks: List[int] = []
    unsat_flags: List[int] = []
    improved = hurt = tied = 0
    missed_r1_total = missed_r1_headroom = 0

    t0 = time.time()
    for _, row in tqdm(df_ret.iterrows(), total=len(df_ret), desc=f"[{cfg_id}] R-Neg"):
        gt_vid = resolve_video_path(row[path_col], video_dir).stem
        query = parse_caption_field(row["captions"])
        res = pipe.retrieve_videos(query, all_frames, mode="forall", return_diagnostics=True)
        unsat_flags.append(1 if res.get("unsatisfiable") else 0)

        s1_list = [v for v, _ in res.get("stage1_ranked_videos", [])]
        s2_list = [v for v, _ in res.get("ranked_videos", [])]
        vid_diag = res.get("vid_diag", {})

        s1_rank = s1_list.index(gt_vid) + 1 if gt_vid in s1_list else len(s1_list) + 1
        s2_rank = s2_list.index(gt_vid) + 1 if gt_vid in s2_list else len(s1_list) + 1
        s2_ranks.append(s2_rank)
        for k in ks:
            s1_hits[k].append(1 if s1_rank <= k else 0)
            s2_hits[k].append(1 if s2_rank <= k else 0)
        if s2_rank < s1_rank:
            improved += 1
        elif s2_rank > s1_rank:
            hurt += 1
        else:
            tied += 1
        if s1_rank > 1:
            missed_r1_total += 1
            if s1_rank <= pipe.cfg.top_m_videos:
                above_vids = s1_list[: s1_rank - 1]
                if any(float(vid_diag.get(v, {}).get("v_max", 0.0)) >= 0.50 for v in above_vids):
                    missed_r1_headroom += 1

    n = len(df_ret)
    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n": n,
        "stage1": {f"R@{k}": _safe_pct(sum(s1_hits[k]), n) for k in ks},
        "stage2": {f"R@{k}": _safe_pct(sum(s2_hits[k]), n) for k in ks},
        "UNSAT%": _safe_pct(sum(unsat_flags), n),
        "headroom": {
            "improved": improved,
            "hurt": hurt,
            "tied": tied,
            "missed_r1_total": missed_r1_total,
            "missed_r1_with_distractor_vmax_ge_050": missed_r1_headroom,
        },
    }
    raw = {
        "s1_r1": s1_hits[1],
        "s2_r1": s2_hits[1],
        "s2_r5": s2_hits[5],
        "s2_r10": s2_hits[10],
        "s2_ranks": s2_ranks,
    }
    return summary, raw


def eval_counterfactual_v16(
    pipe: MACEVRPipeline,
    df_ret: pd.DataFrame,
    vid_frames_map: Dict[str, List[FrameItem]],
    video_dir: Path,
    cfg_id: str,
    n_limit: int = 200,
) -> Dict[str, Any]:
    from method.config import NegationConstraint

    if "positive_concept1" not in df_ret.columns or "negative_concept" not in df_ret.columns:
        return {"n": 0}
    path_col = "filepath" if "filepath" in df_ret.columns else "image_path"
    cf_clean_v, cf_bad_v = [], []
    cf_dropped = cf_n = 0
    for _, row in tqdm(df_ret.head(n_limit).iterrows(), total=min(n_limit, len(df_ret)), desc=f"[{cfg_id}] CF-200"):
        gt_vid = resolve_video_path(row[path_col], video_dir).stem
        pos1 = str(row.get("positive_concept1", "")).strip()
        neg_c = str(row.get("negative_concept", "")).strip()
        v_frames = vid_frames_map.get(gt_vid, [])
        if not pos1 or not neg_c or not v_frames:
            continue
        p_clean = ParsedQuery(raw_query=f"No {neg_c}", A="", constraints=[NegationConstraint(B_k=neg_c, E_lex=[neg_c], rel_k="global", scope_k="static_frame")])
        p_viol = ParsedQuery(raw_query=f"No {pos1}", A="", constraints=[NegationConstraint(B_k=pos1, E_lex=[pos1], rel_k="global", scope_k="static_frame")])
        idxs_v = list(range(len(v_frames)))
        ea_c, as_c, cv_c = pipe._prepare_query_vectors(p_clean)
        sc_c, vt_c, _, _, mp_c = pipe.score_frames_stage2_batch_detailed(idxs_v, v_frames, p_clean, ea_c, as_c, cv_c, batch_size=pipe.cfg.stage2_batch_size)
        ea_b, as_b, cv_b = pipe._prepare_query_vectors(p_viol)
        sc_b, vt_b, _, _, mp_b = pipe.score_frames_stage2_batch_detailed(idxs_v, v_frames, p_viol, ea_b, as_b, cv_b, batch_size=pipe.cfg.stage2_batch_size)
        if not vt_c or not vt_b:
            continue
        sp_c = [s + pipe.cfg.lambda_penalty * v for s, v in zip(sc_c, vt_c)]
        sp_b = [s + pipe.cfg.lambda_penalty * v for s, v in zip(sc_b, vt_b)]

        def _neg_ov(min_ps: List[float]) -> Optional[float]:
            if pipe.cfg.neg_only_mode not in ("probit_reflect", "probit_reflect_centered") or not min_ps:
                return None
            zevs = [probit_from_p(p) for p in min_ps]
            top2 = sorted(zevs, reverse=True)[:2]
            z_ev = 0.5 * (sum(top2) / len(top2)) + 0.5 * (sum(zevs) / len(zevs))
            if pipe.cfg.neg_only_mode == "probit_reflect_centered":
                z_ev -= expected_top2_mean_blend_null(len(zevs))
            return float(0.20 * max(-5.0, min(5.0, pipe.cfg.neg_only_z0 - z_ev)))

        agg_c = aggregate_video_score(sp_c, vt_c, False, "forall", pipe.cfg.lambda_penalty, forall_v_max_weight=pipe.cfg.forall_v_max_weight, s_neg_only_override=_neg_ov(mp_c))
        agg_b = aggregate_video_score(sp_b, vt_b, False, "forall", pipe.cfg.lambda_penalty, forall_v_max_weight=pipe.cfg.forall_v_max_weight, s_neg_only_override=_neg_ov(mp_b))
        cf_n += 1
        if agg_b < agg_c - 1e-4:
            cf_dropped += 1
        cf_clean_v.append(max(vt_c))
        cf_bad_v.append(max(vt_b))
    if cf_n == 0:
        return {"n": 0}
    return {
        "n": cf_n,
        "clean_max_v": round(sum(cf_clean_v) / cf_n, 4),
        "violated_max_v": round(sum(cf_bad_v) / cf_n, 4),
        "score_drop_rate_pct": _safe_pct(cf_dropped, cf_n),
    }


def eval_mcq_dual(
    pipe: MACEVRPipeline,
    df_mcq: pd.DataFrame,
    vid_frames_map: Dict[str, List[FrameItem]],
    video_dir: Path,
    cfg_id: str,
    run_conditioned: bool = True,
    cache_components: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, List[float]], Optional[List[Dict[str, Any]]]]:
    path_col = "image_path" if "image_path" in df_mcq.columns else "filepath"
    ind_orig: List[float] = []
    ind_p24: List[float] = []
    cond_all_orig: List[float] = []
    cond_all_p24: List[float] = []
    cond_neg_orig: List[float] = []
    cond_neg_p24: List[float] = []
    templates: List[str] = []
    fallbacks = 0
    cached_items: Optional[List[Dict[str, Any]]] = [] if cache_components else None

    t0 = time.time()
    for _, row in tqdm(df_mcq.iterrows(), total=len(df_mcq), desc=f"[{cfg_id}] MCQ"):
        vid = resolve_video_path(row[path_col], video_dir).stem
        gt_idx = int(row["correct_answer"])
        tmpl = str(row.get("correct_answer_template", "all"))
        opts = [str(row[f"caption_{i}"]) for i in range(4)]
        vid_frames = vid_frames_map[vid]
        templates.append(tmpl)

        if run_conditioned:
            out_all = pipe.score_mcq_options(opts, vid_frames, mcq_mode="conditioned", conditioned_scope="all_options")
            ind_sc = out_all["independent_scores"]
            c_all_sc = out_all["scores"]
            if out_all["used_fallback"]:
                fallbacks += 1
            # Derive neg_only replacement directly from all_options result for zero redundant work
            opt_diags = out_all["option_diags"]
            c_neg_sc = [
                c_all_sc[k] if (not opt_diags[k]["has_a"] and opt_diags[k]["has_c"]) else ind_sc[k]
                for k in range(4)
            ]
            cond_all_orig.append(1.0 if int(np.argmax(c_all_sc)) == gt_idx else 0.0)
            cond_all_p24.append(compute_perm24_mcq_hit(c_all_sc, gt_idx))
            cond_neg_orig.append(1.0 if int(np.argmax(c_neg_sc)) == gt_idx else 0.0)
            cond_neg_p24.append(compute_perm24_mcq_hit(c_neg_sc, gt_idx))
        else:
            out_all = pipe.score_mcq_options(opts, vid_frames, mcq_mode="independent")
            ind_sc = out_all["independent_scores"]
            opt_diags = out_all["option_diags"]

        ind_orig.append(1.0 if int(np.argmax(ind_sc)) == gt_idx else 0.0)
        ind_p24.append(compute_perm24_mcq_hit(ind_sc, gt_idx))

        if cached_items is not None:
            cached_items.append({
                "gt_idx": gt_idx,
                "tmpl": tmpl,
                "options": [
                    {
                        "has_a": bool(od["has_a"]),
                        "has_c": bool(od["has_c"]),
                        "conflict": bool(od["conflict"]),
                        "z_a_vid": od["z_a_vid"],
                        "z_ev_eff": od["z_ev_eff"],
                        "v_sorted": od["v_sorted"],
                        "score": float(od["score"]),
                    }
                    for od in opt_diags
                ],
            })

    n = len(df_mcq)

    def _pack(ov: List[float], pv: List[float]) -> Dict[str, Any]:
        bt_o, bt_p = {}, {}
        for tname in sorted(set(templates)):
            idxs = [i for i, t in enumerate(templates) if t == tname]
            bt_o[tname] = _safe_pct(sum(ov[i] for i in idxs), len(idxs))
            bt_p[tname] = _safe_pct(sum(pv[i] for i in idxs), len(idxs))
        return {
            "original_order": {"overall": _safe_pct(sum(ov), n), "by_template": bt_o},
            "perm24_mean": {"overall": _safe_pct(sum(pv), n), "by_template": bt_p},
        }

    summary: Dict[str, Any] = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n": n,
        "independent": _pack(ind_orig, ind_p24),
    }
    raw: Dict[str, List[float]] = {"ind_orig": ind_orig, "ind_perm24": ind_p24}
    if run_conditioned:
        summary["conditioned_all_options"] = _pack(cond_all_orig, cond_all_p24)
        summary["conditioned_neg_only"] = _pack(cond_neg_orig, cond_neg_p24)
        summary["conditioned_fallbacks"] = fallbacks
        raw["cond_all_perm24"] = cond_all_p24
        raw["cond_neg_perm24"] = cond_neg_p24
    return summary, raw, cached_items


def eval_visual_dependence_controls(
    pipe: MACEVRPipeline,
    df_mcq: pd.DataFrame,
    vid_frames_map: Dict[str, List[FrameItem]],
    video_dir: Path,
    n_sample: int = 200,
) -> Dict[str, Any]:
    """NAES-style Visual-Dependence Controls (Real, Donor 5-seed mean, Zero) on stratified subset."""
    path_col = "image_path" if "image_path" in df_mcq.columns else "filepath"
    rng_sub = np.random.default_rng(42)
    sub_idx = sorted(rng_sub.choice(len(df_mcq), size=min(n_sample, len(df_mcq)), replace=False).tolist())
    all_vids = list(vid_frames_map.keys())

    def _run_case(mode_name: str, seed: int = 0) -> Tuple[float, float]:
        rng = np.random.default_rng(seed)
        ind_hits, cond_hits = [], []
        for idx in sub_idx:
            row = df_mcq.iloc[idx]
            vid = resolve_video_path(row[path_col], video_dir).stem
            gt_idx = int(row["correct_answer"])
            opts = [str(row[f"caption_{i}"]) for i in range(4)]
            real_frames = vid_frames_map[vid]
            if mode_name == "real":
                use_frames = real_frames
            elif mode_name == "donor":
                d_vid = vid
                while d_vid == vid and len(all_vids) > 1:
                    d_vid = all_vids[int(rng.integers(0, len(all_vids)))]
                use_frames = vid_frames_map[d_vid]
            else:  # zero
                use_frames = [
                    FrameItem(
                        video_id=f.video_id,
                        frame_idx=f.frame_idx,
                        timestamp=f.timestamp,
                        cls_feats=torch.zeros_like(f.cls_feats),
                        patch_q=torch.zeros_like(f.patch_q) if f.patch_q is not None else None,
                        patch_scale=torch.ones_like(f.patch_scale) if f.patch_scale is not None else None,
                        vor_mask=f.vor_mask,
                    )
                    for f in real_frames
                ]
            out = pipe.score_mcq_options(opts, use_frames, mcq_mode="conditioned", conditioned_scope="all_options")
            ind_hits.append(compute_perm24_mcq_hit(out["independent_scores"], gt_idx))
            cond_hits.append(compute_perm24_mcq_hit(out["scores"], gt_idx))
        return _safe_pct(sum(ind_hits), len(ind_hits)), _safe_pct(sum(cond_hits), len(cond_hits))

    r_ind, r_cond = _run_case("real")
    z_ind, z_cond = _run_case("zero")
    d_inds, d_conds = [], []
    for sd in range(5):
        di, dc = _run_case("donor", seed=100 + sd)
        d_inds.append(di)
        d_conds.append(dc)
    return {
        "control_n": len(sub_idx),
        "real": {"independent_perm24": r_ind, "conditioned_perm24": r_cond},
        "donor_5seed_mean": {
            "independent_perm24": round(sum(d_inds) / len(d_inds), 2),
            "conditioned_perm24": round(sum(d_conds) / len(d_conds), 2),
            "seeds_ind": d_inds,
            "seeds_cond": d_conds,
        },
        "zero": {"independent_perm24": z_ind, "conditioned_perm24": z_cond},
    }


def run_v16_final_sensitivity(cached_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _eval(z0: float, h_bonus: float, lam: float, w_max: float) -> Dict[str, float]:
        p24_all: List[float] = []
        by_t: Dict[str, List[float]] = {}
        for item in cached_items:
            scores: List[float] = []
            for o in item["options"]:
                if o["conflict"]:
                    scores.append(-1e4)
                    continue
                vs = o["v_sorted"]
                v_agg = (w_max * vs[0] + (1.0 - w_max) * vs[1]) if len(vs) >= 2 else (vs[0] if vs else 0.0)
                if o["has_a"] and o["z_a_vid"] is not None:
                    z_a = float(o["z_a_vid"])
                    bonus = 0.0
                    if o["has_c"] and o["z_ev_eff"] is not None and h_bonus > 0.0:
                        g_a = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z_a - 1.0))))
                        margin = max(0.0, min(1.0, (z0 - float(o["z_ev_eff"])) / max(z0, 1e-4)))
                        bonus = h_bonus * g_a * margin
                    scores.append(0.20 * z_a + bonus - lam * v_agg)
                elif (not o["has_a"]) and o["has_c"] and o["z_ev_eff"] is not None:
                    z_refl = max(-5.0, min(5.0, z0 - float(o["z_ev_eff"])))
                    scores.append(0.20 * z_refl - lam * v_agg)
                else:
                    scores.append(float(o["score"]))
            hit = compute_perm24_mcq_hit(scores, item["gt_idx"])
            p24_all.append(hit)
            by_t.setdefault(item["tmpl"], []).append(hit)
        out = {"overall": _safe_pct(sum(p24_all), len(p24_all))}
        for k, vals in sorted(by_t.items()):
            out[k] = _safe_pct(sum(vals), len(vals))
        return out

    base = {"z0": 2.0, "h_bonus": 0.08, "lam": 0.45, "w_max": 0.35}
    return {
        "base_params": base,
        "sweeps": {
            "neg_only_z0": [{"value": v, **_eval(v, base["h_bonus"], base["lam"], base["w_max"])} for v in [1.6, 2.0, 2.4]],
            "hybrid_absence_bonus": [{"value": v, **_eval(base["z0"], v, base["lam"], base["w_max"])} for v in [0.0, 0.04, 0.08, 0.12]],
            "lambda_penalty": [{"value": v, **_eval(base["z0"], base["h_bonus"], v, base["w_max"])} for v in [0.35, 0.45, 0.55, 0.70]],
            "forall_v_max_weight": [{"value": v, **_eval(base["z0"], base["h_bonus"], base["lam"], v)} for v in [0.20, 0.35, 0.50, 0.80]],
        },
    }


def write_summary_md(out_path: Path, payload: Dict[str, Any]) -> None:
    lines = [
        "# MACE-VR v16_final Multi-Backbone MSR-VTT Evaluation Summary",
        "",
        f"- **Updated UTC:** `{payload.get('updated_utc', '')}`",
        f"- **Commit SHA:** `{payload.get('code_provenance', {}).get('git_commit_sha', 'unknown')}` (dirty=`{payload.get('code_provenance', {}).get('git_dirty')}`)",
        "",
        "## 1. Retrieval (`R-Neg` & `R-Std`) and MCQ (`Indep` & `Cond`)",
        "",
        "| Config | S1 R@1 | S2 R@1 | S2 R@5 | S2 R@10 | R@200 | R-Std@1/5/10 | MCQ Indep | MCQ Cond(All) | MCQ Cond(NegOnly) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cid, c in payload.get("configs", {}).items():
        r = c.get("retrieval_16f", {})
        rs = c.get("r_std_16f", {})
        rstd_str = f"{rs.get('R-Std@1','-')}/{rs.get('R-Std@5','-')}/{rs.get('R-Std@10','-')}" if rs else "-"
        m = c.get("mcq_16f", {})
        ind = m.get("independent", {}).get("perm24_mean", {}).get("overall", "-")
        ca = m.get("conditioned_all_options", {}).get("perm24_mean", {}).get("overall", "-")
        cn = m.get("conditioned_neg_only", {}).get("perm24_mean", {}).get("overall", "-")
        lines.append(
            f"| `{cid}` | {r.get('stage1',{}).get('R@1','-')} | {r.get('stage2',{}).get('R@1','-')} "
            f"| {r.get('stage2',{}).get('R@5','-')} | {r.get('stage2',{}).get('R@10','-')} "
            f"| {r.get('stage2',{}).get('R@200','-')} | {rstd_str} | {ind} | {ca} | {cn} |"
        )
        r4 = c.get("retrieval_4f")
        if r4:
            rs4 = c.get("r_std_4f", {})
            rstd4_str = f"{rs4.get('R-Std@1','-')}/{rs4.get('R-Std@5','-')}/{rs4.get('R-Std@10','-')}" if rs4 else "-"
            lines.append(
                f"| `{cid} [4f]` | {r4.get('stage1',{}).get('R@1','-')} | {r4.get('stage2',{}).get('R@1','-')} "
                f"| {r4.get('stage2',{}).get('R@5','-')} | {r4.get('stage2',{}).get('R@10','-')} "
                f"| {r4.get('stage2',{}).get('R@200','-')} | {rstd4_str} | - | - | - |"
            )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MACE-VR v16_final multi-backbone MSR-VTT evaluation.")
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--retrieval-csv", type=Path, required=True)
    parser.add_argument("--std-csv", type=Path, default=None)
    parser.add_argument("--mcq-csv", type=Path, required=True)
    parser.add_argument("--refbank-vitb16", type=Path, required=True)
    parser.add_argument("--parsed-cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--code-provenance", type=Path, default=None)
    parser.add_argument("--max-videos", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_ref_dir = Path("/tmp/mace_refbanks")
    tmp_ref_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    code_provenance: Dict[str, Any] = {}
    if args.code_provenance and args.code_provenance.exists():
        code_provenance = json.loads(args.code_provenance.read_text(encoding="utf-8"))

    df_ret = pd.read_csv(args.retrieval_csv).head(args.max_videos)
    df_mcq = pd.read_csv(args.mcq_csv).head(args.max_videos)
    df_std = pd.read_csv(args.std_csv).head(args.max_videos) if (args.std_csv and args.std_csv.exists()) else None
    print(f"Loaded ret={len(df_ret)}, mcq={len(df_mcq)}, std={len(df_std) if df_std is not None else 0}", flush=True)

    decomposer = QueryDecomposer()
    n_loaded = decomposer.load_cache_jsonl(str(args.parsed_cache))
    print(f"Loaded {n_loaded} pre-parsed queries from {args.parsed_cache}", flush=True)

    summary_payload: Dict[str, Any] = {
        "run_id": "v16_final_msrvtt",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "code_provenance": code_provenance,
        "configs": {},
    }
    per_query_hits: Dict[str, Any] = {}
    raw_store: Dict[str, Dict[str, Any]] = {}

    def _flush() -> None:
        summary_payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
        (args.out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        (args.out_dir / "per_query_hits.json").write_text(json.dumps(per_query_hits), encoding="utf-8")
        write_summary_md(args.out_dir / "summary_table.md", summary_payload)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    backbone_plan: List[Tuple[str, Optional[Path], List[Tuple[str, MACEConfig, bool, bool, bool, bool]]]] = [
        (
            "ViT-B-16",
            args.refbank_vitb16,
            [
                ("vitb16_v15_canonical_16f", MACEConfig(device=args.device), False, False, False, False),
                ("vitb16_v16_final_balanced", MACEConfig.v16_final(clip_model_name="ViT-B-16", device=args.device), True, True, True, True),
                ("vitb16_v16_final_s4_params", MACEConfig.v16_final(clip_model_name="ViT-B-16", tau_p=0.040, lambda_penalty=0.55, forall_v_max_weight=0.50, device=args.device), False, True, False, False),
            ],
        ),
        (
            "ViT-B-32",
            None,
            [
                ("vitb32_v16_final_balanced", MACEConfig.v16_final(clip_model_name="ViT-B-32", device=args.device), True, True, False, False),
            ],
        ),
        (
            "ViT-L-14",
            None,
            [
                ("vitl14_v16_final_balanced", MACEConfig.v16_final(clip_model_name="ViT-L-14", stage2_batch_size=64, device=args.device), True, True, False, False),
            ],
        ),
    ]

    for model_name, reused_refbank, cfg_list in backbone_plan:
        grid = infer_patch_grid_size(model_name)
        print(f"\n================ BACKBONE: {model_name} (grid={grid}) ================", flush=True)
        temp_ref_path: Optional[Path] = None
        if reused_refbank is not None and reused_refbank.exists():
            ref_path = reused_refbank
            print(f"Reusing frozen RefBank: {ref_path}", flush=True)
        else:
            temp_ref_path = tmp_ref_dir / f"msrvtt_refbank_{model_name.lower().replace('-', '')}.pt"
            print(f"Building zero-leakage 2,000-clip RefBank for {model_name} -> {temp_ref_path}...", flush=True)
            subprocess.run(
                [
                    sys.executable, "-m", "method.scripts.build_msrvtt_refbank",
                    "--video-dir", str(args.video_dir),
                    "--test-csv", str(args.retrieval_csv),
                    "--out", str(temp_ref_path),
                    "--clip-model", model_name,
                    "--num-clips", "2000",
                    "--device", args.device,
                ],
                check=True,
            )
            ref_path = temp_ref_path

        base_bb_cfg = MACEConfig.v16_final(clip_model_name=model_name, device=args.device)
        extractor = ClearCLIPExtractor(
            model_name=model_name,
            pretrained=base_bb_cfg.clip_pretrained,
            device=str(device),
            use_fp16=base_bb_cfg.use_fp16,
        )
        ref_bank = load_refbank(ref_path, str(device), base_bb_cfg)

        all_16f, vid_16f = extract_all_video_features(
            df_ret, df_mcq, args.video_dir, extractor, base_bb_cfg, stride_sec=1.0, max_frames=16
        )
        prepack_16 = build_prepacked_cls(all_16f, device)
        all_4f, _ = derive_4f_subset(all_16f, vid_16f)
        prepack_4 = build_prepacked_cls(all_4f, device)

        try:
            for cid, cfg, run_4f, run_cond, run_controls, run_sweep in cfg_list:
                print(f"\n--- Running {cid} ---", flush=True)
                pipe = MACEVRPipeline(cfg, extractor, ref_bank, decomposer=decomposer)
                entry: Dict[str, Any] = {
                    "config_id": cid,
                    "clip_model_name": model_name,
                    "patch_grid_size": cfg.patch_grid_size,
                    "full_config": asdict(cfg),
                }
                pq_entry: Dict[str, Any] = {}
                try:
                    r16, raw_r16 = eval_retrieval_v16(pipe, df_ret, all_16f, prepack_16, args.video_dir, f"{cid}_16f")
                    entry["retrieval_16f"] = r16
                    pq_entry["ret16_s2_r1"] = raw_r16["s2_r1"]
                    pq_entry["ret16_s2_r5"] = raw_r16["s2_r5"]
                    pq_entry["ret16_s2_r10"] = raw_r16["s2_r10"]

                    if df_std is not None:
                        entry["r_std_16f"] = eval_r_std(pipe, df_std, all_16f, prepack_16, args.video_dir, f"{cid}_16f")

                    if run_4f:
                        r4, raw_r4 = eval_retrieval_v16(pipe, df_ret, all_4f, prepack_4, args.video_dir, f"{cid}_4f")
                        entry["retrieval_4f"] = r4
                        pq_entry["ret4_s2_r1"] = raw_r4["s2_r1"]
                        pq_entry["ret4_s2_r5"] = raw_r4["s2_r5"]
                        if df_std is not None:
                            entry["r_std_4f"] = eval_r_std(pipe, df_std, all_4f, prepack_4, args.video_dir, f"{cid}_4f")

                    entry["counterfactual_200"] = eval_counterfactual_v16(pipe, df_ret, vid_16f, args.video_dir, cid, 200)

                    mcq_res, raw_mcq, mcq_cache = eval_mcq_dual(
                        pipe, df_mcq, vid_16f, args.video_dir, cid,
                        run_conditioned=run_cond, cache_components=run_sweep,
                    )
                    entry["mcq_16f"] = mcq_res
                    pq_entry["mcq_ind_p24"] = [round(x, 4) for x in raw_mcq["ind_perm24"]]
                    if "cond_all_perm24" in raw_mcq:
                        pq_entry["mcq_cond_all_p24"] = [round(x, 4) for x in raw_mcq["cond_all_perm24"]]
                        pq_entry["mcq_cond_neg_p24"] = [round(x, 4) for x in raw_mcq["cond_neg_perm24"]]

                    if run_controls:
                        entry["visual_dependence_controls"] = eval_visual_dependence_controls(
                            pipe, df_mcq, vid_16f, args.video_dir, n_sample=200
                        )
                    if run_sweep and mcq_cache is not None:
                        entry["mcq_sensitivity_sweep"] = run_v16_final_sensitivity(mcq_cache)

                    raw_store[cid] = {"ret16": raw_r16, "mcq": raw_mcq}
                    if cid != "vitb16_v15_canonical_16f" and "vitb16_v15_canonical_16f" in raw_store:
                        ref_v15 = raw_store["vitb16_v15_canonical_16f"]
                        cis: Dict[str, Any] = {
                            "vs_vitb16_v15_canonical": {
                                "ret16_s2_r1": paired_bootstrap_ci(ref_v15["ret16"]["s2_r1"], raw_r16["s2_r1"]),
                                "ret16_s2_r5": paired_bootstrap_ci(ref_v15["ret16"]["s2_r5"], raw_r16["s2_r5"]),
                                "mcq_ind_perm24": paired_bootstrap_ci(ref_v15["mcq"]["ind_perm24"], raw_mcq["ind_perm24"]),
                            }
                        }
                        if "cond_all_perm24" in raw_mcq:
                            cis["vs_vitb16_v15_canonical"]["mcq_cond_all_perm24"] = paired_bootstrap_ci(
                                ref_v15["mcq"]["ind_perm24"], raw_mcq["cond_all_perm24"]
                            )
                        entry["paired_deltas_95ci"] = cis

                    (args.out_dir / f"{cid}.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
                    summary_payload["configs"][cid] = entry
                    per_query_hits[cid] = pq_entry
                    _flush()
                    print(f"[FLUSHED] {cid}", flush=True)
                finally:
                    del pipe
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        finally:
            del all_16f, vid_16f, prepack_16, all_4f, prepack_4, ref_bank, extractor
            if temp_ref_path is not None and temp_ref_path.exists():
                temp_ref_path.unlink(missing_ok=True)
                print(f"Deleted temporary RefBank: {temp_ref_path}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary_payload["total_elapsed_sec"] = round(time.time() - t_all, 2)
    _flush()
    print(f"\nALL v16_final MSR-VTT EVALS COMPLETE in {summary_payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
