"""Controlled overnight evaluation matrix for MACE-VR v16 on NegBench MSR-VTT.

Design guarantees:
  - Reads frozen parsed_cache.jsonl, msrvtt_refbank.pt, and NegBench CSVs directly
    from mounted paths (zero redundant preprocessing, zero cache copies to output).
  - Extracts 1,000-video 16-frame uniform features (ClearCLIP int8 patches + [CLS])
    ONCE into CPU RAM and reuses them identically across all 7 matrix configs.
  - Uses a fresh MACEVRPipeline + gc.collect()/empty_cache() per config for zero
    cross-config cache contamination.
  - Flushes <config_id>.json, summary_table.md, and overnight_summary.json to disk
    immediately after every single config finishes.
  - Computes exact 24-permutation MCQ accuracy (tie-broken by position) and 95%
    paired bootstrap CIs (10,000 resamples, fixed seed=42).
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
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

from method.calibration_bank import CalibrationRefBank, quantize_int8_torch
from method.clearclip_extractor import ClearCLIPExtractor
from method.config import MACEConfig, ParsedQuery
from method.method1_decomposer import QueryDecomposer
from method.pipeline import FrameItem, MACEVRPipeline
from method.scoring_pipeline import aggregate_video_score, probit_from_p, stage1_rank_frames
from method.scripts.eval_negbench_msrvtt import (
    load_refbank,
    parse_caption_field,
    resolve_video_path,
    sample_video_frames,
)
from method.tiling_voronoi import compute_voronoi_mask, extract_tiles

ALL_PERMS_4 = list(itertools.permutations(range(4)))


def _safe_pct(num: float, den: int) -> float:
    return round(100.0 * num / max(1, den), 2)


def paired_bootstrap_ci(
    vec_a: List[float],
    vec_b: List[float],
    n_resamples: int = 10000,
    seed: int = 42,
    chunk_size: int = 2000,
) -> Dict[str, float]:
    """Compute paired mean delta (b - a) and 95% bootstrap CI (percentile method)."""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    if a.size == 0 or a.size != b.size:
        return {"mean_delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n": int(min(a.size, b.size))}
    delta = b - a
    n = delta.size
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk_size):
        k = min(chunk_size, n_resamples - start)
        idx = rng.integers(0, n, size=(k, n))
        means[start : start + k] = delta[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_delta": round(float(delta.mean()), 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
        "n": int(n),
    }


def compute_perm24_mcq_hit(scores: List[float], gt_idx: int) -> float:
    """Exact mean MCQ accuracy over all 24 option permutations (tie-broken by position)."""
    hits = 0
    for perm in ALL_PERMS_4:
        perm_scores = [scores[i] for i in perm]
        pred_pos = int(np.argmax(perm_scores))
        if perm[pred_pos] == gt_idx:
            hits += 1
    return hits / 24.0


def build_prepacked_cls(all_frames: List[FrameItem], dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    t_max = max(int(f.cls_feats.shape[0]) for f in all_frames)
    d_dim = int(all_frames[0].cls_feats.shape[-1])
    padded = torch.zeros((len(all_frames), t_max, d_dim), dtype=torch.float32, device=dev)
    mask = torch.zeros((len(all_frames), t_max), dtype=torch.bool, device=dev)
    for idx_t, f in enumerate(all_frames):
        nt = int(f.cls_feats.shape[0])
        padded[idx_t, :nt] = f.cls_feats.to(dev, dtype=torch.float32)
        mask[idx_t, :nt] = True
    return padded, mask


def extract_all_video_features(
    df_ret: pd.DataFrame,
    df_mcq: pd.DataFrame,
    video_dir: Path,
    extractor: ClearCLIPExtractor,
    cfg: MACEConfig,
    stride_sec: float = 1.0,
    max_frames: int = 16,
) -> Tuple[List[FrameItem], Dict[str, List[FrameItem]]]:
    """Extract 16-frame uniform ClearCLIP int8 features ONCE into CPU RAM."""
    path_col_ret = "filepath" if "filepath" in df_ret.columns else "image_path"
    path_col_mcq = "image_path" if "image_path" in df_mcq.columns else "filepath"

    needed_paths: Dict[str, Path] = {}
    for _, row in df_ret.iterrows():
        vp = resolve_video_path(row[path_col_ret], video_dir)
        needed_paths.setdefault(vp.stem, vp)
    for _, row in df_mcq.iterrows():
        vp = resolve_video_path(row[path_col_mcq], video_dir)
        needed_paths.setdefault(vp.stem, vp)

    all_frames: List[FrameItem] = []
    vid_frames_map: Dict[str, List[FrameItem]] = {}
    t0 = time.time()
    for vid, vp in tqdm(list(needed_paths.items()), desc="Extracting 1000-video features (ONCE)"):
        items = sample_video_frames(
            vp, vid, stride_sec=stride_sec, max_frames=max_frames, use_dhash=False
        )
        if items:
            video_tiles = []
            tile_slices = []
            vor_masks = []
            for item in items:
                w, h = item.image.size
                tiles, centers = extract_tiles(
                    item.image,
                    tile_size=cfg.tile_input_size,
                    single_thresh=cfg.aspect_single_threshold,
                    min_overlap=cfg.tile_overlap_min,
                )
                s_i = len(video_tiles)
                video_tiles.extend(tiles)
                tile_slices.append((s_i, len(video_tiles)))
                vor_masks.append(compute_voronoi_mask(w, h, centers, cfg.patch_grid_size))
                item.image = None

            cls_chunks, q_chunks, s_chunks = [], [], []
            for b_start in range(0, len(video_tiles), 64):
                c_b, p_b = extractor.extract_tiles(video_tiles[b_start : b_start + 64])
                pq_b, ps_b = quantize_int8_torch(p_b)
                cls_chunks.append(c_b.cpu())
                q_chunks.append(pq_b.cpu())
                s_chunks.append(ps_b.cpu())
            all_cls = torch.cat(cls_chunks, dim=0)
            all_pq = torch.cat(q_chunks, dim=0)
            all_ps = torch.cat(s_chunks, dim=0)
            for item, (s_i, e_i), vor_m in zip(items, tile_slices, vor_masks):
                item.cls_feats = all_cls[s_i:e_i]
                item.patch_q = all_pq[s_i:e_i]
                item.patch_scale = all_ps[s_i:e_i]
                item.vor_mask = vor_m
        vid_frames_map[vid] = items
        all_frames.extend(items)
    print(
        f"Indexed {len(vid_frames_map)} videos ({len(all_frames)} frames) in {time.time() - t0:.1f}s.",
        flush=True,
    )
    return all_frames, vid_frames_map


def make_pipeline(
    cfg: MACEConfig,
    extractor: ClearCLIPExtractor,
    ref_bank: CalibrationRefBank,
    decomposer: QueryDecomposer,
    all_frames: List[FrameItem],
    prepacked_cls: Tuple[torch.Tensor, torch.Tensor],
) -> MACEVRPipeline:
    pipe = MACEVRPipeline(cfg, extractor, ref_bank, decomposer=decomposer)
    pipe._cls_pack_cache[(id(all_frames), len(all_frames))] = prepacked_cls
    return pipe


def cleanup_pipeline(pipe: MACEVRPipeline) -> None:
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def eval_retrieval(
    pipe: MACEVRPipeline,
    df_ret: pd.DataFrame,
    all_frames: List[FrameItem],
    video_dir: Path,
    cfg_id: str,
) -> Tuple[Dict[str, Any], Dict[str, List[int]]]:
    """Run full Retrieval (Stage 1 + Stage 2) with splits and Stage-2 headroom diagnostics."""
    path_col = "filepath" if "filepath" in df_ret.columns else "image_path"
    ks = [1, 5, 10, 50, 100, 200]
    s1_hits = {k: [] for k in ks}
    s2_hits = {k: [] for k in ks}
    has_a_flags: List[bool] = []
    unsat_flags: List[int] = []

    improved = hurt = tied = 0
    missed_r1_total = missed_r1_headroom = 0
    missed_r5_total = missed_r5_headroom = 0
    s1_in_top200 = 0

    t0 = time.time()
    for _, row in tqdm(df_ret.iterrows(), total=len(df_ret), desc=f"[{cfg_id}] Retrieval"):
        gt_vid = resolve_video_path(row[path_col], video_dir).stem
        query = parse_caption_field(row["captions"])
        parsed = pipe.decomposer.parse(query)
        is_has_a = bool(str(parsed.A).strip())
        has_a_flags.append(is_has_a)

        res = pipe.retrieve_videos(query, all_frames, mode="forall", return_diagnostics=True)
        unsat_flags.append(1 if res.get("unsatisfiable") else 0)

        s1_list = [v for v, _ in res.get("stage1_ranked_videos", [])]
        s2_list = [v for v, _ in res.get("ranked_videos", [])]
        vid_diag = res.get("vid_diag", {})

        s1_rank = s1_list.index(gt_vid) + 1 if gt_vid in s1_list else len(s1_list) + 1
        s2_rank = s2_list.index(gt_vid) + 1 if gt_vid in s2_list else len(s1_list) + 1

        for k in ks:
            s1_hits[k].append(1 if s1_rank <= k else 0)
            s2_hits[k].append(1 if s2_rank <= k else 0)

        if s1_rank <= pipe.cfg.top_m_videos:
            s1_in_top200 += 1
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
        if s1_rank > 5:
            missed_r5_total += 1
            if s1_rank <= pipe.cfg.top_m_videos:
                above_vids = s1_list[: s1_rank - 1]
                if any(float(vid_diag.get(v, {}).get("v_max", 0.0)) >= 0.50 for v in above_vids):
                    missed_r5_headroom += 1

    n = len(df_ret)
    has_a_idx = [i for i, flag in enumerate(has_a_flags) if flag]
    pure_neg_idx = [i for i, flag in enumerate(has_a_flags) if not flag]

    def _summarize(idxs: List[int]) -> Dict[str, Any]:
        cnt = len(idxs)
        if cnt == 0:
            return {"n": 0}
        return {
            "n": cnt,
            "stage1": {f"R@{k}": _safe_pct(sum(s1_hits[k][i] for i in idxs), cnt) for k in ks},
            "stage2": {f"R@{k}": _safe_pct(sum(s2_hits[k][i] for i in idxs), cnt) for k in ks},
            "UNSAT%": _safe_pct(sum(unsat_flags[i] for i in idxs), cnt),
        }

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "overall": _summarize(list(range(n))),
        "has_A": _summarize(has_a_idx),
        "pure_neg": _summarize(pure_neg_idx),
        "stage2_headroom": {
            "gt_in_stage1_top200": s1_in_top200,
            "improved_count": improved,
            "hurt_count": hurt,
            "tied_count": tied,
            "missed_r1_total": missed_r1_total,
            "missed_r1_with_distractor_vmax_ge_050": missed_r1_headroom,
            "missed_r5_total": missed_r5_total,
            "missed_r5_with_distractor_vmax_ge_050": missed_r5_headroom,
        },
    }
    raw_vectors = {
        "s1_r1": s1_hits[1],
        "s1_r5": s1_hits[5],
        "s1_r10": s1_hits[10],
        "s2_r1": s2_hits[1],
        "s2_r5": s2_hits[5],
        "s2_r10": s2_hits[10],
    }
    return summary, raw_vectors


def eval_counterfactual_200(
    pipe: MACEVRPipeline,
    df_ret: pd.DataFrame,
    vid_frames_map: Dict[str, List[FrameItem]],
    video_dir: Path,
    cfg_id: str,
    n_limit: int = 200,
) -> Dict[str, Any]:
    """Counterfactual negation sanity check on real GT videos (clean negative vs violated positive1)."""
    if "positive_concept1" not in df_ret.columns or "negative_concept" not in df_ret.columns:
        return {"n": 0}
    from method.config import NegationConstraint

    path_col = "filepath" if "filepath" in df_ret.columns else "image_path"
    cf_clean_v, cf_bad_v = [], []
    cf_dropped = 0
    cf_n = 0
    for _, row in tqdm(df_ret.head(n_limit).iterrows(), total=min(n_limit, len(df_ret)), desc=f"[{cfg_id}] Counterfactual"):
        gt_vid = resolve_video_path(row[path_col], video_dir).stem
        pos1 = str(row.get("positive_concept1", "")).strip()
        neg_c = str(row.get("negative_concept", "")).strip()
        v_frames = vid_frames_map.get(gt_vid, [])
        if not pos1 or not neg_c or not v_frames:
            continue
        p_clean = ParsedQuery(
            raw_query=f"No {neg_c}",
            A="",
            constraints=[NegationConstraint(B_k=neg_c, E_lex=[neg_c], rel_k="global", scope_k="static_frame")],
        )
        p_viol = ParsedQuery(
            raw_query=f"No {pos1}",
            A="",
            constraints=[NegationConstraint(B_k=pos1, E_lex=[pos1], rel_k="global", scope_k="static_frame")],
        )
        idxs_v = list(range(len(v_frames)))
        ea_c, as_c, cv_c = pipe._prepare_query_vectors(p_clean)
        sc_c, vt_c, _, _, mp_c = pipe.score_frames_stage2_batch_detailed(idxs_v, v_frames, p_clean, ea_c, as_c, cv_c)
        ea_b, as_b, cv_b = pipe._prepare_query_vectors(p_viol)
        sc_b, vt_b, _, _, mp_b = pipe.score_frames_stage2_batch_detailed(idxs_v, v_frames, p_viol, ea_b, as_b, cv_b)
        if not vt_c or not vt_b:
            continue
        sp_c = [s + pipe.cfg.lambda_penalty * v for s, v in zip(sc_c, vt_c)]
        sp_b = [s + pipe.cfg.lambda_penalty * v for s, v in zip(sc_b, vt_b)]

        def _neg_override(min_ps: List[float]) -> Optional[float]:
            if pipe.cfg.neg_only_mode != "probit_reflect" or not min_ps:
                return None
            z_ev_list = [probit_from_p(p) for p in min_ps]
            top2 = sorted(z_ev_list, reverse=True)[:2]
            z_ev_vid = 0.5 * (sum(top2) / len(top2)) + 0.5 * (sum(z_ev_list) / len(z_ev_list))
            return float(0.20 * max(-5.0, min(5.0, pipe.cfg.neg_only_z0 - z_ev_vid)))

        agg_c = aggregate_video_score(
            sp_c, vt_c, has_positive_a=False, mode="forall",
            lambda_penalty=pipe.cfg.lambda_penalty,
            forall_v_max_weight=pipe.cfg.forall_v_max_weight,
            s_neg_only_override=_neg_override(mp_c),
        )
        agg_b = aggregate_video_score(
            sp_b, vt_b, has_positive_a=False, mode="forall",
            lambda_penalty=pipe.cfg.lambda_penalty,
            forall_v_max_weight=pipe.cfg.forall_v_max_weight,
            s_neg_only_override=_neg_override(mp_b),
        )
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


def eval_mcq(
    pipe: MACEVRPipeline,
    df_mcq: pd.DataFrame,
    vid_frames_map: Dict[str, List[FrameItem]],
    video_dir: Path,
    cfg_id: str,
    cache_components: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, List[float]], Optional[List[Dict[str, Any]]]]:
    """Run full NegBench MSR-VTT MCQ with original order and exact 24-permutation mean."""
    path_col = "image_path" if "image_path" in df_mcq.columns else "filepath"
    orig_hits: List[float] = []
    perm24_hits: List[float] = []
    templates: List[str] = []
    cached_items: Optional[List[Dict[str, Any]]] = [] if cache_components else None

    t0 = time.time()
    for _, row in tqdm(df_mcq.iterrows(), total=len(df_mcq), desc=f"[{cfg_id}] MCQ"):
        vid = resolve_video_path(row[path_col], video_dir).stem
        gt_idx = int(row["correct_answer"])
        tmpl = str(row.get("correct_answer_template", "all"))
        vid_frames = vid_frames_map[vid]
        scores: List[float] = []
        opt_meta: List[Dict[str, Any]] = []

        for c_i in range(4):
            q_str = str(row[f"caption_{c_i}"])
            res = pipe.retrieve_videos(q_str, vid_frames, mode="forall", return_diagnostics=cache_components)
            sc = float(res["ranked_videos"][0][1]) if res.get("ranked_videos") else -1e4
            scores.append(sc)
            if cache_components:
                parsed = res.get("parsed")
                vd = (res.get("vid_diag") or {}).get(vid, {})
                opt_meta.append({
                    "q": q_str,
                    "has_a": bool(parsed is not None and str(parsed.A).strip()),
                    "has_c": bool(parsed is not None and len(parsed.constraints) > 0),
                    "conflict": bool(res.get("unsatisfiable") and parsed is None),
                    "A": parsed.A if parsed is not None else "",
                    "B_list": [c.B_k for c in parsed.constraints] if parsed is not None else [],
                    "z_a_vid": vd.get("z_a_vid"),
                    "z_ev_vid": vd.get("z_ev_vid"),
                    "v_sorted": vd.get("v_sorted", []),
                    "score": sc,
                })

        orig_hits.append(1.0 if int(np.argmax(scores)) == gt_idx else 0.0)
        perm24_hits.append(compute_perm24_mcq_hit(scores, gt_idx))
        templates.append(tmpl)
        if cached_items is not None:
            cached_items.append({"vid": vid, "gt_idx": gt_idx, "tmpl": tmpl, "options": opt_meta})

    n = len(df_mcq)
    by_tmpl_orig: Dict[str, float] = {}
    by_tmpl_p24: Dict[str, float] = {}
    by_tmpl_n: Dict[str, int] = {}
    for tmpl_name in sorted(set(templates)):
        idxs = [i for i, t in enumerate(templates) if t == tmpl_name]
        by_tmpl_n[tmpl_name] = len(idxs)
        by_tmpl_orig[tmpl_name] = _safe_pct(sum(orig_hits[i] for i in idxs), len(idxs))
        by_tmpl_p24[tmpl_name] = _safe_pct(sum(perm24_hits[i] for i in idxs), len(idxs))

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n": n,
        "original_order": {
            "overall": _safe_pct(sum(orig_hits), n),
            "by_template": by_tmpl_orig,
        },
        "perm24_mean": {
            "overall": _safe_pct(sum(perm24_hits), n),
            "by_template": by_tmpl_p24,
        },
        "template_counts": by_tmpl_n,
    }
    return summary, {"orig": orig_hits, "perm24": perm24_hits, "templates": templates}, cached_items


def eval_stage1_diagnostics(
    pipe: MACEVRPipeline,
    df_ret: pd.DataFrame,
    all_frames: List[FrameItem],
    prepacked_cls: Tuple[torch.Tensor, torch.Tensor],
    video_dir: Path,
) -> Dict[str, Any]:
    """Fast Stage-1 diagnostic sub-table using cached cls_feats:
      - alpha_steer=0.0 vs alpha_steer=0.008
      - single_view_A vs two_view_embed_ensemble vs two_view_mean_rank_fusion
    """
    path_col = "filepath" if "filepath" in df_ret.columns else "image_path"
    cls_all = [f.cls_feats for f in all_frames]
    vid_to_indices: Dict[str, List[int]] = {}
    for idx_f, f in enumerate(all_frames):
        vid_to_indices.setdefault(f.video_id, []).append(idx_f)
    vid_order = list(vid_to_indices.keys())
    vid_to_pos = {v: i for i, v in enumerate(vid_order)}
    n_vids = len(vid_order)

    ks = [1, 5, 10, 200]
    buckets = {
        "alpha_0.000": {k: 0 for k in ks},
        "alpha_0.008": {k: 0 for k in ks},
        "single_view_A": {k: 0 for k in ks},
        "two_view_embed_ensemble": {k: 0 for k in ks},
        "two_view_mean_rank_fusion": {k: 0 for k in ks},
    }

    def _vid_pool(s_a: np.ndarray, p_s1: Optional[np.ndarray], alpha: float) -> np.ndarray:
        out = np.empty(n_vids, dtype=np.float32)
        for v_i, v_id in enumerate(vid_order):
            idxs = vid_to_indices[v_id]
            a_vals = s_a[idxs]
            k_top = min(len(a_vals), max(2, len(a_vals) // 3))
            top_k_mean = float(np.mean(np.sort(a_vals)[-k_top:]))
            s_vid_a = 0.5 * float(np.mean(a_vals)) + 0.5 * top_k_mean
            if p_s1 is not None and alpha > 0.0:
                s_vid_a -= alpha * float(np.mean(p_s1[idxs]))
            out[v_i] = s_vid_a
        return out

    def _score_rank(scores: np.ndarray, gt_pos: int, target_dict: Dict[int, int]) -> None:
        gt_val = scores[gt_pos]
        # Rank = 1 + count strictly greater (matches deterministic tie order approximately)
        rank = int((scores > gt_val).sum()) + 1
        for k in ks:
            if rank <= k:
                target_dict[k] += 1

    t0 = time.time()
    n_has_a = 0
    for _, row in tqdm(df_ret.iterrows(), total=len(df_ret), desc="[s2_prompt] Stage-1 Diagnostics"):
        gt_vid = resolve_video_path(row[path_col], video_dir).stem
        if gt_vid not in vid_to_pos:
            continue
        gt_pos = vid_to_pos[gt_vid]
        query = parse_caption_field(row["captions"])
        parsed = pipe.decomposer.parse(query)
        e_A, _, c_vecs = pipe._prepare_query_vectors(parsed)
        s_a_ens, z_k_mat, _ = stage1_rank_frames(
            cls_all, None, parsed, e_A, c_vecs, pipe.cfg, prepacked_cls=prepacked_cls
        )
        p_s1 = (
            np.maximum(0.0, z_k_mat.max(axis=1) - pipe.cfg.stage1_z_threshold)
            if z_k_mat.shape[1] > 0
            else np.zeros(len(cls_all), dtype=np.float32)
        )
        if parsed.A and e_A is not None:
            n_has_a += 1
            sc_a0 = _vid_pool(s_a_ens, p_s1, 0.0)
            sc_a008 = _vid_pool(s_a_ens, p_s1, 0.008)
            _score_rank(sc_a0, gt_pos, buckets["alpha_0.000"])
            _score_rank(sc_a008, gt_pos, buckets["alpha_0.008"])
            _score_rank(sc_a0, gt_pos, buckets["two_view_embed_ensemble"])

            if pipe._last_e_A_views is not None:
                e_v1, e_v2 = pipe._last_e_A_views
            else:
                e_v1 = pipe.extractor.encode_text([parsed.A])[0]
                e_v2 = pipe.extractor.encode_text([f"a photo of {parsed.A}"])[0]
            s_a_v1, _, _ = stage1_rank_frames(
                cls_all, None, parsed, e_v1, [], pipe.cfg, prepacked_cls=prepacked_cls
            )
            s_a_v2, _, _ = stage1_rank_frames(
                cls_all, None, parsed, e_v2, [], pipe.cfg, prepacked_cls=prepacked_cls
            )
            sc_v1 = _vid_pool(s_a_v1, None, 0.0)
            sc_v2 = _vid_pool(s_a_v2, None, 0.0)
            _score_rank(sc_v1, gt_pos, buckets["single_view_A"])

            r1 = np.argsort(np.argsort(-sc_v1))
            r2 = np.argsort(np.argsort(-sc_v2))
            mean_r = 0.5 * (r1 + r2)
            _score_rank(-mean_r, gt_pos, buckets["two_view_mean_rank_fusion"])

    return {
        "n_has_A": n_has_a,
        "elapsed_sec": round(time.time() - t0, 2),
        "metrics": {
            name: {f"R@{k}": _safe_pct(val_dict[k], n_has_a) for k in ks}
            for name, val_dict in buckets.items()
        },
    }


def eval_mcq_candidate_conditioned_diag(
    pipe: MACEVRPipeline,
    cached_s4: List[Dict[str, Any]],
    vid_frames_map: Dict[str, List[FrameItem]],
) -> Tuple[Dict[str, Any], Dict[str, List[float]], Dict[str, List[float]]]:
    """[CANDIDATE-CONDITIONED DIAGNOSTIC — NOT POOL-INDEPENDENT]

    Builds on s4_stage2_cal: computes per-option signed mean claim score C_k
    relative to the 4-option pool center h, standardizes C_k to the base score
    (mu, sigma) for neg_only options (and separately logs all-option replacement).
    """
    t0 = time.time()
    neg_only_perm24: List[float] = []
    neg_only_orig: List[float] = []
    all_opt_perm24: List[float] = []
    all_opt_orig: List[float] = []
    templates: List[str] = []
    fallback_count = 0

    for item in tqdm(cached_s4, desc="[s5_mcq_cond_diag] Candidate-Conditioned Diagnostic"):
        vid = item["vid"]
        gt_idx = item["gt_idx"]
        tmpl = item["tmpl"]
        opts = item["options"]
        templates.append(tmpl)
        base_scores = [float(o["score"]) for o in opts]
        vid_frames = vid_frames_map[vid]
        idxs_v = list(range(len(vid_frames)))

        # Gather per-concept open-vocab Z-scores across the 4 options on this video
        concept_z_lists: Dict[str, List[float]] = {}
        opt_pos_keys: List[List[str]] = []
        opt_neg_keys: List[List[str]] = []
        local_b_cache: Dict[str, float] = {}

        for o in opts:
            p_keys: List[str] = []
            n_keys: List[str] = []
            if o["has_a"] and o["z_a_vid"] is not None:
                ck = f"pos::{o['A'].strip().lower()}"
                p_keys.append(ck)
                concept_z_lists.setdefault(ck, []).append(float(o["z_a_vid"]))

            parsed_opt = pipe.decomposer.parse(o["q"])
            if not parsed_opt.is_taxonomic_conflict:
                for c_obj in parsed_opt.constraints:
                    bk_low = c_obj.B_k.strip().lower()
                    ck = f"neg::{bk_low}"
                    n_keys.append(ck)
                    if bk_low in local_b_cache:
                        z_ev_c = local_b_cache[bk_low]
                    else:
                        p_single = ParsedQuery(raw_query=f"No {c_obj.B_k}", A="", constraints=[c_obj])
                        _, _, c_vecs = pipe._prepare_query_vectors(p_single)
                        _, _, _, _, mp = pipe.score_frames_stage2_batch_detailed(
                            idxs_v, vid_frames, p_single, None, None, c_vecs
                        )
                        if mp:
                            zevs = [probit_from_p(p) for p in mp]
                            top2 = sorted(zevs, reverse=True)[:2]
                            z_ev_c = 0.5 * (sum(top2) / len(top2)) + 0.5 * (sum(zevs) / len(zevs))
                        else:
                            z_ev_c = 0.0
                        local_b_cache[bk_low] = z_ev_c
                    concept_z_lists.setdefault(ck, []).append(float(z_ev_c))

            opt_pos_keys.append(p_keys)
            opt_neg_keys.append(n_keys)

        concept_z = {k: sum(vs) / len(vs) for k, vs in concept_z_lists.items()}
        if len(concept_z) < 2:
            fallback_count += 1
            sc_neg_rep = list(base_scores)
            sc_all_rep = list(base_scores)
        else:
            h = sum(concept_z.values()) / len(concept_z)
            c_scores: List[float] = []
            for p_keys, n_keys in zip(opt_pos_keys, opt_neg_keys):
                denom = len(p_keys) + len(n_keys)
                if denom == 0:
                    c_scores.append(0.0)
                else:
                    num = sum(concept_z[k] - h for k in p_keys) + sum(h - concept_z[k] for k in n_keys)
                    c_scores.append(num / denom)
            c_arr = np.asarray(c_scores, dtype=np.float64)
            b_arr = np.asarray(base_scores, dtype=np.float64)
            sig_c = float(c_arr.std())
            sig_b = float(b_arr.std())
            if sig_c <= 1e-6 or sig_b <= 1e-6:
                fallback_count += 1
                sc_neg_rep = list(base_scores)
                sc_all_rep = list(base_scores)
            else:
                z_c = (c_arr - float(c_arr.mean())) / sig_c
                c_std = float(b_arr.mean()) + sig_b * z_c
                sc_all_rep = [float(x) for x in c_std]
                sc_neg_rep = [
                    float(c_std[k]) if (not opts[k]["has_a"] and opts[k]["has_c"]) else base_scores[k]
                    for k in range(4)
                ]

        neg_only_orig.append(1.0 if int(np.argmax(sc_neg_rep)) == gt_idx else 0.0)
        neg_only_perm24.append(compute_perm24_mcq_hit(sc_neg_rep, gt_idx))
        all_opt_orig.append(1.0 if int(np.argmax(sc_all_rep)) == gt_idx else 0.0)
        all_opt_perm24.append(compute_perm24_mcq_hit(sc_all_rep, gt_idx))

    n = len(cached_s4)

    def _pack(orig_v: List[float], p24_v: List[float]) -> Dict[str, Any]:
        by_orig, by_p24 = {}, {}
        for tmpl_name in sorted(set(templates)):
            idxs = [i for i, t in enumerate(templates) if t == tmpl_name]
            by_orig[tmpl_name] = _safe_pct(sum(orig_v[i] for i in idxs), len(idxs))
            by_p24[tmpl_name] = _safe_pct(sum(p24_v[i] for i in idxs), len(idxs))
        return {
            "original_order": {"overall": _safe_pct(sum(orig_v), n), "by_template": by_orig},
            "perm24_mean": {"overall": _safe_pct(sum(p24_v), n), "by_template": by_p24},
        }

    summary = {
        "track": "CANDIDATE-CONDITIONED DIAGNOSTIC — NOT POOL-INDEPENDENT",
        "elapsed_sec": round(time.time() - t0, 2),
        "n": n,
        "fallback_count": fallback_count,
        "neg_only_replaced": _pack(neg_only_orig, neg_only_perm24),
        "all_options_replaced": _pack(all_opt_orig, all_opt_perm24),
    }
    return (
        summary,
        {"orig": neg_only_orig, "perm24": neg_only_perm24},
        {"orig": all_opt_orig, "perm24": all_opt_perm24},
    )


def run_mcq_sensitivity_sweep(cached_s4: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fast sensitivity sweep over cached s4_stage2_cal MCQ components (< 2s)."""
    def _eval_params(z0: float, h_bonus: float, lam: float, w_max: float) -> Dict[str, float]:
        p24_all: List[float] = []
        by_t: Dict[str, List[float]] = {}
        for item in cached_s4:
            scores: List[float] = []
            for o in item["options"]:
                if o["conflict"]:
                    scores.append(-1e4)
                    continue
                v_s = o["v_sorted"]
                if len(v_s) >= 2:
                    v_agg = w_max * v_s[0] + (1.0 - w_max) * v_s[1]
                elif len(v_s) == 1:
                    v_agg = v_s[0]
                else:
                    v_agg = 0.0
                if o["has_a"] and o["z_a_vid"] is not None:
                    z_a = float(o["z_a_vid"])
                    pos = 0.20 * z_a
                    bonus = 0.0
                    if o["has_c"] and o["z_ev_vid"] is not None and h_bonus > 0.0:
                        g_a = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z_a - 1.0))))
                        margin = max(0.0, min(1.0, (z0 - float(o["z_ev_vid"])) / max(z0, 1e-4)))
                        bonus = h_bonus * g_a * margin
                    scores.append(pos + bonus - lam * v_agg)
                elif (not o["has_a"]) and o["has_c"] and o["z_ev_vid"] is not None:
                    z_refl = max(-5.0, min(5.0, z0 - float(o["z_ev_vid"])))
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

    base = {"z0": 2.0, "h_bonus": 0.08, "lam": 0.55, "w_max": 0.50}
    sweeps = {
        "neg_only_z0": [
            {"value": v, **_eval_params(v, base["h_bonus"], base["lam"], base["w_max"])}
            for v in [1.6, 2.0, 2.4]
        ],
        "hybrid_absence_bonus": [
            {"value": v, **_eval_params(base["z0"], v, base["lam"], base["w_max"])}
            for v in [0.0, 0.04, 0.08, 0.12]
        ],
        "lambda_penalty": [
            {"value": v, **_eval_params(base["z0"], base["h_bonus"], v, base["w_max"])}
            for v in [0.40, 0.55, 0.75]
        ],
        "forall_v_max_weight": [
            {"value": v, **_eval_params(base["z0"], base["h_bonus"], base["lam"], v)}
            for v in [0.20, 0.50, 0.80, 1.00]
        ],
    }
    return {"base_params": base, "sweeps": sweeps}


def write_summary_table_md(out_path: Path, payload: Dict[str, Any]) -> None:
    lines: List[str] = [
        "# MACE-VR v16 Overnight Evaluation Summary",
        "",
        f"- **Updated UTC:** `{payload.get('updated_utc', '')}`",
        f"- **Commit SHA:** `{payload.get('code_provenance', {}).get('git_commit_sha', 'unknown')}` (dirty=`{payload.get('code_provenance', {}).get('git_dirty')}`)",
        f"- **Videos Indexed:** `{payload.get('num_videos_indexed', 0)}` | **Frames:** `{payload.get('num_frames_indexed', 0)}`",
        "",
        "## 1. Pool-Independent Retrieval & MCQ Matrix (NegBench MSR-VTT, N=1,000)",
        "",
        "| Config | S1 R@1 | S1 R@5 | S1 R@10 | S2 R@1 | S2 R@5 | S2 R@10 | UNSAT% | MCQ Orig | MCQ Perm24 | Pos | Hybrid | Neg |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    configs = payload.get("configs", {})
    for cid, cdata in configs.items():
        if cid == "v16_s5_mcq_cond_diag":
            continue
        ret = cdata.get("retrieval", {}).get("overall", {})
        s1 = ret.get("stage1", {})
        s2 = ret.get("stage2", {})
        mcq = cdata.get("mcq", {})
        p24 = mcq.get("perm24_mean", {})
        bt = p24.get("by_template", {})
        lines.append(
            f"| `{cid}` | {s1.get('R@1', '-')} | {s1.get('R@5', '-')} | {s1.get('R@10', '-')} "
            f"| {s2.get('R@1', '-')} | {s2.get('R@5', '-')} | {s2.get('R@10', '-')} "
            f"| {ret.get('UNSAT%', '-')} | {mcq.get('original_order', {}).get('overall', '-')} "
            f"| {p24.get('overall', '-')} | {bt.get('positive', '-')} | {bt.get('hybrid', '-')} | {bt.get('negative', '-')} |"
        )

    s2p = configs.get("v16_s2_prompt", {}).get("stage1_diagnostics", {}).get("metrics", {})
    if s2p:
        lines.extend([
            "",
            "## 2. Stage-1 Diagnostic Sub-Table (`v16_s2_prompt`, `has_A` subset)",
            "",
            "| Variant | R@1 | R@5 | R@10 | R@200 |",
            "|---|---:|---:|---:|---:|",
        ])
        for variant, m in s2p.items():
            lines.append(
                f"| `{variant}` | {m.get('R@1', '-')} | {m.get('R@5', '-')} | {m.get('R@10', '-')} | {m.get('R@200', '-')} |"
            )

    s5 = configs.get("v16_s5_mcq_cond_diag", {}).get("mcq_cond_diag", {})
    if s5:
        lines.extend([
            "",
            "## 3. [CANDIDATE-CONDITIONED DIAGNOSTIC — NOT POOL-INDEPENDENT]",
            "",
            "| Mode | Orig Overall | Perm24 Overall | Pos | Hybrid | Neg | Fallbacks |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for label in ("neg_only_replaced", "all_options_replaced"):
            blk = s5.get(label, {})
            p24 = blk.get("perm24_mean", {})
            bt = p24.get("by_template", {})
            lines.append(
                f"| `{label}` | {blk.get('original_order', {}).get('overall', '-')} "
                f"| {p24.get('overall', '-')} | {bt.get('positive', '-')} | {bt.get('hybrid', '-')} "
                f"| {bt.get('negative', '-')} | {s5.get('fallback_count', 0)} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MACE-VR v16 controlled overnight evaluation.")
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--retrieval-csv", type=Path, required=True)
    parser.add_argument("--mcq-csv", type=Path, required=True)
    parser.add_argument("--refbank", type=Path, required=True)
    parser.add_argument("--parsed-cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--code-provenance", type=Path, default=None)
    parser.add_argument("--max-videos", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    code_provenance: Dict[str, Any] = {}
    if args.code_provenance and args.code_provenance.exists():
        code_provenance = json.loads(args.code_provenance.read_text(encoding="utf-8"))

    base_cfg = MACEConfig(device=args.device)
    device = torch.device(base_cfg.device if torch.cuda.is_available() else "cpu")

    extractor = ClearCLIPExtractor(
        model_name=base_cfg.clip_model_name,
        pretrained=base_cfg.clip_pretrained,
        device=str(device),
        use_fp16=base_cfg.use_fp16,
    )
    with torch.inference_mode():
        dummy = Image.new("RGB", (224, 224), color=(120, 160, 200))
        cls_test, _ = extractor.extract_tiles([dummy])
        inp = extractor.preprocess(dummy).unsqueeze(0).to(extractor.device, dtype=extractor.dtype)
        ref = F.normalize(extractor.model.encode_image(inp).float(), dim=-1)
        cos_chk = float(F.cosine_similarity(cls_test.float(), ref, dim=-1).item())
        print(f"ClearCLIP [CLS] vs open_clip.encode_image cosine: {cos_chk:.6f}", flush=True)
        assert cos_chk > 0.999, f"ClearCLIP [CLS] mismatch: cosine={cos_chk:.6f}"

    ref_bank = load_refbank(args.refbank, str(device), base_cfg)
    decomposer = QueryDecomposer()
    n_loaded = decomposer.load_cache_jsonl(str(args.parsed_cache))
    print(f"Loaded {n_loaded} pre-parsed queries from {args.parsed_cache}", flush=True)

    df_ret = pd.read_csv(args.retrieval_csv).head(args.max_videos)
    df_mcq = pd.read_csv(args.mcq_csv).head(args.max_videos)
    print(f"Loaded retrieval={len(df_ret)} rows, mcq={len(df_mcq)} rows.", flush=True)

    all_frames, vid_frames_map = extract_all_video_features(
        df_ret, df_mcq, args.video_dir, extractor, base_cfg, stride_sec=1.0, max_frames=16
    )
    prepacked_cls = build_prepacked_cls(all_frames, device)

    # Exact controlled 6 pool-independent configs (+ 7th separate candidate-conditioned diagnostic)
    config_specs: List[Tuple[str, Dict[str, Any], bool, bool]] = [
        ("v15_canonical", {}, True, False),
        (
            "v16_s1_bugfix",
            {"stage1_lb_static_fallback": True, "single_mad_eps": True},
            False,
            False,
        ),
        (
            "v16_s2_prompt",
            {
                "stage1_lb_static_fallback": True,
                "single_mad_eps": True,
                "stage1_prompt_fusion": True,
            },
            False,
            False,
        ),
        (
            "v16_s3_neg_reflect",
            {
                "stage1_lb_static_fallback": True,
                "single_mad_eps": True,
                "stage1_prompt_fusion": True,
                "neg_only_mode": "probit_reflect",
                "neg_only_z0": 2.0,
            },
            False,
            False,
        ),
        (
            "v16_s4_stage2_cal",
            {
                "stage1_lb_static_fallback": True,
                "single_mad_eps": True,
                "stage1_prompt_fusion": True,
                "neg_only_mode": "probit_reflect",
                "neg_only_z0": 2.0,
                "forall_v_max_weight": 0.50,
                "tau_p": 0.040,
                "lambda_penalty": 0.55,
                "hybrid_absence_bonus": 0.08,
            },
            True,
            True,
        ),
        (
            "v16_s4b_fisher",
            {
                "stage1_lb_static_fallback": True,
                "single_mad_eps": True,
                "stage1_prompt_fusion": True,
                "neg_only_mode": "probit_reflect",
                "neg_only_z0": 2.0,
                "forall_v_max_weight": 0.50,
                "tau_p": 0.040,
                "lambda_penalty": 0.55,
                "hybrid_absence_bonus": 0.08,
                "dual_scale_mode": "fisher",
            },
            True,
            False,
        ),
    ]

    summary_payload: Dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "code_provenance": code_provenance,
        "num_videos_indexed": len(vid_frames_map),
        "num_frames_indexed": len(all_frames),
        "configs": {},
        "sensitivity_sweep": {},
    }

    raw_ret_by_cfg: Dict[str, Dict[str, List[int]]] = {}
    raw_mcq_by_cfg: Dict[str, Dict[str, Any]] = {}
    cached_s4_mcq: Optional[List[Dict[str, Any]]] = None
    s4_overrides: Dict[str, Any] = {}

    def _flush() -> None:
        summary_payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
        (args.out_dir / "overnight_summary.json").write_text(
            json.dumps(summary_payload, indent=2), encoding="utf-8"
        )
        write_summary_table_md(args.out_dir / "summary_table.md", summary_payload)

    for cfg_id, overrides, run_cf, cache_mcq in config_specs:
        print(f"\n========== Running Config: {cfg_id} ==========", flush=True)
        cfg = MACEConfig(device=args.device, **overrides)
        pipe = make_pipeline(cfg, extractor, ref_bank, decomposer, all_frames, prepacked_cls)
        entry: Dict[str, Any] = {
            "config_id": cfg_id,
            "overrides": overrides,
            "full_config": asdict(cfg),
        }
        try:
            ret_res, ret_raw = eval_retrieval(pipe, df_ret, all_frames, args.video_dir, cfg_id)
            entry["retrieval"] = ret_res
            raw_ret_by_cfg[cfg_id] = ret_raw

            if cfg_id == "v16_s2_prompt":
                entry["stage1_diagnostics"] = eval_stage1_diagnostics(
                    pipe, df_ret, all_frames, prepacked_cls, args.video_dir
                )

            if run_cf:
                entry["counterfactual_200"] = eval_counterfactual_200(
                    pipe, df_ret, vid_frames_map, args.video_dir, cfg_id, n_limit=200
                )

            mcq_res, mcq_raw, mcq_cache = eval_mcq(
                pipe, df_mcq, vid_frames_map, args.video_dir, cfg_id, cache_components=cache_mcq
            )
            entry["mcq"] = mcq_res
            raw_mcq_by_cfg[cfg_id] = mcq_raw

            if cache_mcq and mcq_cache is not None:
                cached_s4_mcq = mcq_cache
                s4_overrides = dict(overrides)

            # Paired 95% bootstrap CIs vs v15_canonical (and vs prior step)
            deltas: Dict[str, Any] = {}
            if cfg_id != "v15_canonical" and "v15_canonical" in raw_mcq_by_cfg:
                deltas["vs_v15_canonical"] = {
                    "ret_s1_r1": paired_bootstrap_ci(raw_ret_by_cfg["v15_canonical"]["s1_r1"], ret_raw["s1_r1"]),
                    "ret_s2_r1": paired_bootstrap_ci(raw_ret_by_cfg["v15_canonical"]["s2_r1"], ret_raw["s2_r1"]),
                    "ret_s2_r5": paired_bootstrap_ci(raw_ret_by_cfg["v15_canonical"]["s2_r5"], ret_raw["s2_r5"]),
                    "mcq_perm24": paired_bootstrap_ci(raw_mcq_by_cfg["v15_canonical"]["perm24"], mcq_raw["perm24"]),
                    "mcq_orig": paired_bootstrap_ci(raw_mcq_by_cfg["v15_canonical"]["orig"], mcq_raw["orig"]),
                }
            if cfg_id == "v16_s3_neg_reflect" and "v16_s2_prompt" in raw_mcq_by_cfg:
                deltas["vs_v16_s2_prompt"] = {
                    "ret_s2_r1": paired_bootstrap_ci(raw_ret_by_cfg["v16_s2_prompt"]["s2_r1"], ret_raw["s2_r1"]),
                    "mcq_perm24": paired_bootstrap_ci(raw_mcq_by_cfg["v16_s2_prompt"]["perm24"], mcq_raw["perm24"]),
                }
            if cfg_id == "v16_s4b_fisher" and "v16_s4_stage2_cal" in raw_mcq_by_cfg:
                deltas["vs_v16_s4_stage2_cal"] = {
                    "ret_s2_r1": paired_bootstrap_ci(raw_ret_by_cfg["v16_s4_stage2_cal"]["s2_r1"], ret_raw["s2_r1"]),
                    "mcq_perm24": paired_bootstrap_ci(raw_mcq_by_cfg["v16_s4_stage2_cal"]["perm24"], mcq_raw["perm24"]),
                }
            if deltas:
                entry["paired_deltas_95ci"] = deltas

            (args.out_dir / f"{cfg_id}.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
            summary_payload["configs"][cfg_id] = entry
            _flush()
            print(f"[FLUSHED] {cfg_id} -> {args.out_dir / f'{cfg_id}.json'}", flush=True)
        finally:
            cleanup_pipeline(pipe)

    # Config 7: STRICTLY SEPARATE candidate-conditioned diagnostic track
    if cached_s4_mcq is not None:
        print("\n========== Running Config: v16_s5_mcq_cond_diag (DIAGNOSTIC ONLY) ==========", flush=True)
        cfg_s5 = MACEConfig(device=args.device, **s4_overrides)
        pipe_s5 = make_pipeline(cfg_s5, extractor, ref_bank, decomposer, all_frames, prepacked_cls)
        try:
            s5_res, s5_neg_raw, s5_all_raw = eval_mcq_candidate_conditioned_diag(
                pipe_s5, cached_s4_mcq, vid_frames_map
            )
            s5_entry: Dict[str, Any] = {
                "config_id": "v16_s5_mcq_cond_diag",
                "base_config": "v16_s4_stage2_cal",
                "mcq_cond_diag": s5_res,
                "paired_deltas_95ci": {
                    "neg_only_vs_s4": {
                        "mcq_perm24": paired_bootstrap_ci(raw_mcq_by_cfg["v16_s4_stage2_cal"]["perm24"], s5_neg_raw["perm24"]),
                    },
                    "all_opt_vs_s4": {
                        "mcq_perm24": paired_bootstrap_ci(raw_mcq_by_cfg["v16_s4_stage2_cal"]["perm24"], s5_all_raw["perm24"]),
                    },
                    "neg_only_vs_v15": {
                        "mcq_perm24": paired_bootstrap_ci(raw_mcq_by_cfg["v15_canonical"]["perm24"], s5_neg_raw["perm24"]),
                    },
                },
            }
            (args.out_dir / "v16_s5_mcq_cond_diag.json").write_text(json.dumps(s5_entry, indent=2), encoding="utf-8")
            summary_payload["configs"]["v16_s5_mcq_cond_diag"] = s5_entry
        finally:
            cleanup_pipeline(pipe_s5)

        print("Running fast MCQ sensitivity sweep over cached s4_stage2_cal components...", flush=True)
        summary_payload["sensitivity_sweep"] = run_mcq_sensitivity_sweep(cached_s4_mcq)
        _flush()

    summary_payload["total_elapsed_sec"] = round(time.time() - t_all, 2)
    _flush()
    print(f"\nALL v16 OVERNIGHT EVALS COMPLETE in {summary_payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
