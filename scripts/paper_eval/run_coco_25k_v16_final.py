"""Gap 2A (P0): Protocol-aligned COCO 2017 full retrieval (25,013 R-Neg & 25,014 R-Std)
for frozen MACE-VR v16_final on both ViT-B/32 and ViT-B/16.

Design guarantees:
  - ZERO edits to frozen method/*.py.
  - Exact v16_final vectorized single-image (T=1) fast path mirroring MACEVRPipeline.retrieve_videos
    bit-for-bit (2-view prompt fusion, RefBank Z-fusion, 2-view Stage-2 mean rank fusion,
    Blom-centered probit_reflect_centered with mu_null(1)=0.0, hybrid_absence_bonus,
    forall_v_max_weight, tau_p=0.035, lambda_penalty=0.45, alpha_steer=0.0).
  - Live equivalence assertion (< 1e-4 max score diff + identical IDs + identical UNSAT flag)
    against unmodified MACEVRPipeline.retrieve_videos on diverse queries (aff/hybrid, pure-neg,
    and taxonomic conflict) BEFORE evaluating the 25k stream.
  - Saves compact summary.json + per_query_hits.json (both full 25,013 and 1-cap 5,000 indices)
    + incremental checkpoint flushing every 5,000 queries.
  - Computes 10,000-resample paired bootstrap 95% CIs (ViT-B/16 vs ViT-B/32).
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from method.calibration_bank import CalibrationRefBank, quantize_int8_torch
from method.clearclip_extractor import ClearCLIPExtractor
from method.config import MACEConfig, NegationConstraint, ParsedQuery, infer_patch_grid_size
from method.method1_decomposer import QueryDecomposer
from method.pipeline import FrameItem, MACEVRPipeline
from method.scoring_pipeline import (
    aggregate_video_score,
    check_unsatisfiable,
    expected_top2_mean_blend_null,
    probit_from_p,
    stage1_rank_frames,
)
from method.tiling_voronoi import compute_voronoi_mask, extract_tiles


def _parse_captions_list(val: object) -> List[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [s]


def _safe_pct(num: int, den: int) -> float:
    return round(100.0 * num / max(1, den), 2)


def _paired_bootstrap_ci(
    hits_a: Sequence[int],
    hits_b: Sequence[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    a = np.asarray(hits_a, dtype=np.float32)
    b = np.asarray(hits_b, dtype=np.float32)
    assert len(a) == len(b) and len(a) > 0
    diff = a - b
    mean_diff = float(diff.mean() * 100.0)
    rng = np.random.default_rng(seed)
    n = len(diff)
    # Chunked bootstrap to bound memory
    boots = np.empty(n_boot, dtype=np.float32)
    chunk = 500
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        idx = rng.integers(0, n, size=(e - s, n))
        boots[s:e] = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "n_boot": int(n_boot),
        "mean_delta_pp": round(mean_diff, 3),
        "ci95_low_pp": round(float(lo), 3),
        "ci95_high_pp": round(float(hi), 3),
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


def load_coco_cache_readonly(jsonl_path: Path) -> QueryDecomposer:
    """Load immutable coco_parsed_cache.jsonl read-only with stripped alias map in RAM."""
    dec = QueryDecomposer()
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rq = rec["raw_query"]
            pq = ParsedQuery(
                raw_query=rq,
                A=rec.get("A", ""),
                constraints=[
                    NegationConstraint(
                        B_k=c["B_k"],
                        H_k=c.get("H_k", []),
                        C_keep=c.get("C_keep", []),
                        E_lex=c.get("E_lex", [c["B_k"]]),
                        rel_k=c.get("rel_k", "global"),
                        scope_k=c.get("scope_k", "static_frame"),
                    )
                    for c in rec.get("constraints", [])
                ],
                is_taxonomic_conflict=bool(rec.get("is_taxonomic_conflict", False)),
                conflict_reason=rec.get("conflict_reason"),
            )
            dec._cache[rq] = pq
            rs = rq.strip()
            if rs not in dec._cache:
                dec._cache[rs] = pq
    print(f"Loaded {len(dec._cache)} cache keys (incl. stripped aliases) from {jsonl_path.name}.", flush=True)
    return dec


def load_refbank(path: Path, device: str, cfg: MACEConfig) -> CalibrationRefBank:
    data = torch.load(path, map_location=device, weights_only=False)
    return CalibrationRefBank(
        captions=data["captions"],
        patch_q=data["patch_q"].to(device),
        patch_scale=data["patch_scale"].to(device),
        patch_valid_len=data["patch_valid_len"].to(device),
        cls_q=data["cls_q"].to(device),
        cls_scale=data["cls_scale"].to(device),
        cls_valid_len=data["cls_valid_len"].to(device),
        chunk_size=cfg.ref_chunk_size,
        top_trim_frac=cfg.top_cls_trim_frac,
        min_neg_samples=cfg.min_neg_samples,
        patch_grid_size=int(data.get("patch_grid_size", cfg.patch_grid_size)),
    )


def _average_ranks_desc_np(scores: np.ndarray) -> np.ndarray:
    """Exact tie-averaged descending 1-based ranks matching MACEVRPipeline._average_ranks_desc."""
    n = scores.shape[0]
    order = np.argsort(-scores, kind="mergesort")
    sorted_vals = scores[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        val = sorted_vals[i]
        while j < n and sorted_vals[j] == val:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _average_ranks_desc_batch_torch(scores: torch.Tensor) -> torch.Tensor:
    """Vectorized batch tie-averaged descending 1-based ranks on GPU (exact for continuous float sims)."""
    # For R-Std float32 similarities, ties are rare; handle ties cleanly if detected.
    order = torch.argsort(scores, dim=1, descending=True)
    ranks = torch.empty_like(scores, dtype=torch.float32)
    pos = torch.arange(1, scores.shape[1] + 1, device=scores.device, dtype=torch.float32).unsqueeze(0).expand_as(scores)
    ranks.scatter_(1, order, pos)
    # Check rare exact ties per row
    sorted_s = torch.gather(scores, 1, order)
    has_tie = (sorted_s[:, 1:] == sorted_s[:, :-1]).any(dim=1)
    if bool(has_tie.any().item()):
        for r_idx in torch.nonzero(has_tie, as_tuple=False).flatten().tolist():
            r_np = _average_ranks_desc_np(scores[r_idx].detach().cpu().numpy())
            ranks[r_idx] = torch.from_numpy(r_np).to(scores.device, dtype=torch.float32)
    return ranks


def _build_pooled_cls_matrices(
    prepacked_cls: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute mean_cls (N, D) and padded_cls (N, T, D) for exact fast Stage-1 A scoring."""
    padded_cls, tile_mask = prepacked_cls
    masked = padded_cls * tile_mask.unsqueeze(-1)
    mean_cls = masked.sum(dim=1) / tile_mask.sum(dim=1, keepdim=True).clamp(min=1)
    mean_cls = F.normalize(mean_cls, dim=-1)
    return padded_cls, tile_mask, mean_cls


@torch.inference_mode()
def _batch_score_a_cls(
    e_vecs: torch.Tensor,  # (B, D)
    padded_cls: torch.Tensor,  # (N, T, D)
    tile_mask: torch.Tensor,  # (N, T) bool
    mean_cls: torch.Tensor,  # (N, D)
) -> torch.Tensor:
    """Exact replica of stage1_rank_frames s_a_cls = 0.5 * s_mean + 0.5 * s_max for B text vectors."""
    e_f = e_vecs.to(mean_cls.device, dtype=torch.float32)
    s_mean = e_f @ mean_cls.T  # (B, N)
    n_imgs, t_max, d_dim = padded_cls.shape
    s_tiles = (e_f @ padded_cls.reshape(n_imgs * t_max, d_dim).T).reshape(e_f.shape[0], n_imgs, t_max)
    s_tiles = s_tiles.masked_fill(~tile_mask.unsqueeze(0), -1e4)
    s_max = s_tiles.max(dim=2).values
    return 0.5 * s_mean + 0.5 * s_max


def _prepare_qvecs_cached_v16(
    pipe: MACEVRPipeline,
    raw_query: str,
    qvec_cache: Dict[str, Tuple[Any, ...]],
) -> Tuple[ParsedQuery, Optional[torch.Tensor], Optional[Tuple[float, float, torch.Tensor]], List[Dict[str, object]], Optional[List[Any]]]:
    cached = qvec_cache.get(raw_query)
    if cached is not None:
        return cached
    parsed = pipe.decomposer.parse(raw_query)
    if parsed.is_taxonomic_conflict:
        entry: Tuple[Any, ...] = (parsed, None, None, [], None)
    else:
        e_a, a_stats, c_vecs = pipe._prepare_query_vectors(parsed)
        a_views = list(pipe._last_a_views) if pipe._last_a_views is not None else None
        entry = (parsed, e_a, a_stats, c_vecs, a_views)
    qvec_cache[raw_query] = entry
    return entry


def retrieve_images_fast_v16(
    pipe: MACEVRPipeline,
    raw_query: str,
    all_frames: List[FrameItem],
    img_stems: List[str],
    prepacked_cls: Tuple[torch.Tensor, torch.Tensor],
    cls_all: List[torch.Tensor],
    pooled_cls: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    qvec_cache: Dict[str, Tuple[Any, ...]],
) -> Dict[str, Any]:
    """Exact T=1 vectorized replica of MACEVRPipeline.retrieve_videos(..., mode='forall') for v16_final."""
    cfg = pipe.cfg
    parsed, e_a, a_stats, c_vecs, a_views_snap = _prepare_qvecs_cached_v16(pipe, raw_query, qvec_cache)
    if parsed.is_taxonomic_conflict:
        return {"unsatisfiable": True, "ranked_videos": [], "stage1_ranked_videos": [], "is_conflict": True}

    has_two_views = bool(
        parsed.A
        and cfg.stage1_prompt_fusion
        and a_views_snap is not None
        and len(a_views_snap) == 2
        and (cfg.prompt_z_fusion or cfg.retrieval_rank_fusion)
    )

    n_imgs = len(all_frames)
    s_a_cls, z_k_mat, _ = stage1_rank_frames(
        cls_all, None, parsed, e_a, c_vecs, cfg, prepacked_cls=prepacked_cls
    )
    padded_cls, tile_mask, mean_cls = pooled_cls

    s_a_v1: Optional[np.ndarray] = None
    s_a_v2: Optional[np.ndarray] = None
    if has_two_views and a_views_snap is not None:
        e_pair = torch.stack([a_views_snap[0][0], a_views_snap[1][0]], dim=0)
        s_pair = _batch_score_a_cls(e_pair, padded_cls, tile_mask, mean_cls).cpu().numpy().astype(np.float32)
        s_a_v1, s_a_v2 = s_pair[0], s_pair[1]

    p_stage1 = (
        np.maximum(0.0, z_k_mat.max(axis=1) - cfg.stage1_z_threshold)
        if z_k_mat.shape[1] > 0
        else np.zeros(n_imgs, dtype=np.float32)
    )

    vid_z_v1: Optional[np.ndarray] = None
    vid_z_v2: Optional[np.ndarray] = None
    if has_two_views and a_views_snap is not None and s_a_v1 is not None and s_a_v2 is not None:
        mu1, sig1, _ = a_views_snap[0][1]
        mu2, sig2, _ = a_views_snap[1][1]
        vid_z_v1 = (s_a_v1 - mu1) / sig1
        vid_z_v2 = (s_a_v2 - mu2) / sig2
        s1_v1 = s_a_v1 - cfg.alpha_steer * p_stage1
        s1_v2 = s_a_v2 - cfg.alpha_steer * p_stage1
        # Exact Python float rounding compatibility
        s1_v1_f64 = s1_v1.astype(np.float64)
        s1_v2_f64 = s1_v2.astype(np.float64)
    else:
        s1_v1_f64 = s1_v2_f64 = np.zeros(0, dtype=np.float64)

    if has_two_views and cfg.retrieval_rank_fusion and n_imgs > 1 and vid_z_v1 is not None and vid_z_v2 is not None:
        pi1_s1 = _average_ranks_desc_np(s1_v1_f64)
        pi2_s1 = _average_ranks_desc_np(s1_v2_f64)
        mean_pi_s1 = 0.5 * (pi1_s1 + pi2_s1)
        mean_z_s1 = 0.5 * (vid_z_v1.astype(np.float64) + vid_z_v2.astype(np.float64))
        # Sort by (mean_pi_s1 asc, mean_z_s1 desc) matching retrieve_videos
        order = np.lexsort((-mean_z_s1, mean_pi_s1))
        s1_scores = (-mean_pi_s1 + 1e-4 * mean_z_s1)[order]
    else:
        if parsed.A:
            v_s1 = s_a_cls.astype(np.float64) - cfg.alpha_steer * p_stage1.astype(np.float64)
        elif cfg.neg_only_mode in ("probit_reflect", "probit_reflect_centered") and z_k_mat.shape[1] > 0:
            # For T=1: 0.5*mean(top2) + 0.5*mean(all) == z_k
            v_s1 = -z_k_mat.max(axis=1).astype(np.float64)
        else:
            v_s1 = -z_k_mat.max(axis=1).astype(np.float64) if z_k_mat.shape[1] > 0 else np.zeros(n_imgs, dtype=np.float64)
        order = np.argsort(-v_s1, kind="stable")
        s1_scores = v_s1[order]

    n_top = min(cfg.top_m_videos, n_imgs)
    top_idxs = order[:n_top].tolist()
    motion_scales = [0.25] * n_top if cfg.temporal_motion_guard else None

    sc_all, vt_all, pa_all, za_all, min_p_all = pipe.score_frames_stage2_batch_detailed(
        top_idxs,
        all_frames,
        parsed,
        e_a,
        a_stats,
        c_vecs,
        batch_size=cfg.stage2_batch_size,
        motion_scale_per_frame=motion_scales,
    )

    has_a = bool(parsed.A)
    s2_ids: List[str] = []
    s2_scores: List[float] = []
    s2_v1_list: List[float] = []
    s2_v2_list: List[float] = []
    mu_null_1 = expected_top2_mean_blend_null(1)  # == 0.0

    for pos_i, frame_idx in enumerate(top_idxs):
        sc = sc_all[pos_i]
        vt = vt_all[pos_i]
        min_p = min_p_all[pos_i]
        s_pos = sc + cfg.lambda_penalty * vt
        z_a_vid: Optional[float] = None
        s_vid_pos_override: Optional[float] = None
        if has_a and a_stats is not None:
            if has_two_views and cfg.prompt_z_fusion and vid_z_v1 is not None and vid_z_v2 is not None:
                z_a_vid = max(-5.0, float(0.5 * (float(vid_z_v1[frame_idx]) + float(vid_z_v2[frame_idx]))))
            else:
                mu_a, sig_a, _ = a_stats
                z_a_vid = max(-5.0, float((float(s_a_cls[frame_idx]) - mu_a) / sig_a))
            s_vid_pos_override = float(0.20 * z_a_vid)

        z_ev_eff: Optional[float] = None
        s_neg_only_override: Optional[float] = None
        hybrid_bonus = 0.0
        if parsed.constraints:
            z_ev_vid = probit_from_p(min_p)
            z_ev_eff = (z_ev_vid - mu_null_1) if cfg.neg_only_mode == "probit_reflect_centered" else z_ev_vid
            if (not has_a) and cfg.neg_only_mode in ("probit_reflect", "probit_reflect_centered"):
                z_reflected = max(-5.0, min(5.0, cfg.neg_only_z0 - z_ev_eff))
                s_neg_only_override = float(0.20 * z_reflected)
            elif has_a and z_a_vid is not None:
                hybrid_bonus = pipe._compute_hybrid_bonus(z_a_vid, z_ev_eff)

        if has_two_views and cfg.retrieval_rank_fusion and vid_z_v1 is not None and vid_z_v2 is not None:
            z1_c = max(-5.0, float(vid_z_v1[frame_idx]))
            z2_c = max(-5.0, float(vid_z_v2[frame_idx]))
            b1 = pipe._compute_hybrid_bonus(z1_c, z_ev_eff) if (parsed.constraints and z_ev_eff is not None) else 0.0
            b2 = pipe._compute_hybrid_bonus(z2_c, z_ev_eff) if (parsed.constraints and z_ev_eff is not None) else 0.0
            sc1 = float(0.20 * z1_c + b1 - cfg.lambda_penalty * vt)
            sc2 = float(0.20 * z2_c + b2 - cfg.lambda_penalty * vt)
            s2_v1_list.append(sc1)
            s2_v2_list.append(sc2)
            vid_score = 0.5 * (sc1 + sc2)
        else:
            vid_score = aggregate_video_score(
                [s_pos],
                [vt],
                has_a,
                mode="forall",
                lambda_penalty=cfg.lambda_penalty,
                s_vid_pos_override=s_vid_pos_override,
                forall_v_max_weight=cfg.forall_v_max_weight,
                s_neg_only_override=s_neg_only_override,
                hybrid_bonus=hybrid_bonus,
            )
        s2_ids.append(img_stems[frame_idx])
        s2_scores.append(vid_score)

    if has_two_views and cfg.retrieval_rank_fusion and n_imgs > 1 and s2_v1_list:
        v1_arr = np.asarray(s2_v1_list, dtype=np.float64)
        v2_arr = np.asarray(s2_v2_list, dtype=np.float64)
        pi1_s2 = _average_ranks_desc_np(v1_arr)
        pi2_s2 = _average_ranks_desc_np(v2_arr)
        fused = -0.5 * (pi1_s2 + pi2_s2) + 1e-4 * (0.5 * (v1_arr + v2_arr))
        s2_ord = np.argsort(-fused, kind="stable")
        ranked_videos = [(s2_ids[i], float(fused[i])) for i in s2_ord]
    else:
        ranked_videos = sorted(zip(s2_ids, s2_scores), key=lambda x: x[1], reverse=True)

    unsat = check_unsatisfiable(has_a, pa_all, za_all, vt_all, cfg)
    s1_ranked = [(img_stems[int(order[i])], float(s1_scores[i])) for i in range(min(100, len(order)))]
    return {
        "unsatisfiable": unsat,
        "ranked_videos": ranked_videos,
        "stage1_ranked_videos": s1_ranked,
        "is_conflict": False,
    }


def extract_coco_val_features(
    val_dir: Path,
    unique_paths: Sequence[Path],
    extractor: ClearCLIPExtractor,
    cfg: MACEConfig,
    tile_batch_size: int = 64,
) -> Tuple[List[FrameItem], List[str], Dict[str, int]]:
    all_frames: List[FrameItem] = []
    img_stems: List[str] = []
    stem_to_idx: Dict[str, int] = {}
    pending_tiles: List[Image.Image] = []
    pending_meta: List[Tuple[FrameItem, int, int]] = []

    def _flush() -> None:
        if not pending_tiles:
            return
        cls_chunks, q_chunks, s_chunks = [], [], []
        for s in range(0, len(pending_tiles), tile_batch_size):
            c_b, p_b = extractor.extract_tiles(pending_tiles[s : s + tile_batch_size])
            pq_b, ps_b = quantize_int8_torch(p_b)
            cls_chunks.append(c_b.cpu())
            q_chunks.append(pq_b.cpu())
            s_chunks.append(ps_b.cpu())
        all_c = torch.cat(cls_chunks, dim=0)
        all_q = torch.cat(q_chunks, dim=0)
        all_s = torch.cat(s_chunks, dim=0)
        for item, s_i, e_i in pending_meta:
            item.cls_feats = all_c[s_i:e_i]
            item.patch_q = all_q[s_i:e_i]
            item.patch_scale = all_s[s_i:e_i]
        pending_tiles.clear()
        pending_meta.clear()

    t0 = time.time()
    for p in tqdm(unique_paths, desc=f"Indexing COCO val2017 ({cfg.clip_model_name})"):
        if p.stem in stem_to_idx or not p.exists():
            continue
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            tiles, centers = extract_tiles(
                rgb,
                tile_size=cfg.tile_input_size,
                single_thresh=cfg.aspect_single_threshold,
                min_overlap=cfg.tile_overlap_min,
            )
            tiles = tiles[:4]
            centers = centers[:4]
            vor_m = compute_voronoi_mask(w, h, centers, cfg.patch_grid_size)
        fr = FrameItem(video_id=p.stem, frame_idx=0, timestamp=0.0, vor_mask=vor_m)
        s_i = len(pending_tiles)
        pending_tiles.extend(tiles)
        e_i = len(pending_tiles)
        pending_meta.append((fr, s_i, e_i))
        stem_to_idx[p.stem] = len(all_frames)
        img_stems.append(p.stem)
        all_frames.append(fr)
        if len(pending_tiles) >= 128:
            _flush()
    _flush()
    print(f"Indexed {len(all_frames)} images ({cfg.clip_model_name}) in {time.time() - t0:.1f}s.", flush=True)
    return all_frames, img_stems, stem_to_idx


def eval_r_std_25k_v16(
    extractor: ClearCLIPExtractor,
    pooled_cls: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    std_pairs: Sequence[Tuple[str, int, str]],
    cfg: MACEConfig,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Exact vectorized 2-view Stage-1 rank fusion for all 25,014 COCO R-Std queries."""
    padded_cls, tile_mask, mean_cls = pooled_cls
    caps_v1 = [x[2] for x in std_pairs]
    caps_v2 = [f"a photo of {x[2]}" for x in std_pairs]
    uniq = list(dict.fromkeys(caps_v1 + caps_v2))
    idx_map = {t: i for i, t in enumerate(uniq)}
    embs = []
    with torch.inference_mode():
        for s in range(0, len(uniq), 512):
            embs.append(F.normalize(extractor.encode_text(uniq[s : s + 512]).float(), dim=-1).cpu())
    uniq_mat = torch.cat(embs, dim=0)

    g1 = torch.tensor([idx_map[t] for t in caps_v1], dtype=torch.long)
    g2 = torch.tensor([idx_map[t] for t in caps_v2], dtype=torch.long)
    gt_t = torch.tensor([x[1] for x in std_pairs], dtype=torch.long, device=extractor.device)

    ks = (1, 5, 10, 50, 100)
    hits = {k: 0 for k in ks}
    t0 = time.time()
    with torch.inference_mode():
        for s in tqdm(range(0, len(std_pairs), batch_size), desc=f"[{cfg.clip_model_name}] COCO R-Std 25k"):
            e = min(len(std_pairs), s + batch_size)
            e1 = uniq_mat[g1[s:e]].to(extractor.device)
            e2 = uniq_mat[g2[s:e]].to(extractor.device)
            s1 = _batch_score_a_cls(e1, padded_cls, tile_mask, mean_cls)
            s2 = _batch_score_a_cls(e2, padded_cls, tile_mask, mean_cls)
            if cfg.stage1_prompt_fusion and cfg.retrieval_rank_fusion:
                r1 = _average_ranks_desc_batch_torch(s1)
                r2 = _average_ranks_desc_batch_torch(s2)
                fused = -0.5 * (r1 + r2)
            else:
                fused = s1
            gb = gt_t[s:e].unsqueeze(1)
            topk = torch.topk(fused, k=max(ks), dim=1).indices
            for k in ks:
                hits[k] += int((topk[:, :k] == gb).any(dim=1).sum().item())
    n = len(std_pairs)
    return {
        "n_queries": n,
        "elapsed_sec": round(time.time() - t0, 2),
        **{f"R-Std@{k}": _safe_pct(hits[k], n) for k in ks},
    }


def evaluate_backbone_25k(
    clip_model: str,
    refbank_path: Path,
    val_dir: Path,
    neg_ret_csv: Path,
    std_ret_csv: Path,
    parsed_cache: Path,
    out_dir: Path,
    top_m: int = 100,
    device: str = "cuda",
    max_queries: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t_start = time.time()
    cfg = MACEConfig.v16_final(
        clip_model_name=clip_model,
        patch_grid_size=infer_patch_grid_size(clip_model, 224),
        top_m_videos=top_m,
        device=device,
    )
    eff_dev = str(torch.device(cfg.device if torch.cuda.is_available() else "cpu"))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    extractor = ClearCLIPExtractor(
        model_name=cfg.clip_model_name,
        pretrained=cfg.clip_pretrained,
        device=eff_dev,
        use_fp16=cfg.use_fp16,
    )
    ref_bank = load_refbank(refbank_path, eff_dev, cfg)
    decomposer = load_coco_cache_readonly(parsed_cache)
    pipe = MACEVRPipeline(cfg, extractor, ref_bank, decomposer=decomposer)

    df_neg = pd.read_csv(neg_ret_csv)
    df_std = pd.read_csv(std_ret_csv)

    unique_paths_map: Dict[str, Path] = {}
    for df_p in (df_neg, df_std):
        for raw_p in df_p["filepath"]:
            name = Path(str(raw_p)).name
            p = val_dir / name
            unique_paths_map.setdefault(p.stem, p)

    all_frames, img_stems, stem_to_idx = extract_coco_val_features(
        val_dir, list(unique_paths_map.values()), extractor, cfg
    )
    cls_all = [f.cls_feats for f in all_frames]
    t_max = max(int(t.shape[0]) for t in cls_all)
    d_dim = int(cls_all[0].shape[-1])
    padded_cls = torch.zeros((len(all_frames), t_max, d_dim), dtype=torch.float32, device=eff_dev)
    tile_mask = torch.zeros((len(all_frames), t_max), dtype=torch.bool, device=eff_dev)
    for i, feat in enumerate(cls_all):
        nt = int(feat.shape[0])
        padded_cls[i, :nt] = feat.to(eff_dev, dtype=torch.float32)
        tile_mask[i, :nt] = True
    prepacked_cls = (padded_cls, tile_mask)
    pooled_cls = _build_pooled_cls_matrices(prepacked_cls)
    pipe._cls_pack_cache[(id(all_frames), len(all_frames))] = prepacked_cls
    pipe._cls_pack_cache[("__sig__", (id(all_frames), len(all_frames)))] = (
        id(all_frames[0].cls_feats),
        id(all_frames[-1].cls_feats),
    )

    # Flatten all 25,013 R-Neg queries & track 1-cap subset indices
    neg_pairs: List[Tuple[str, int, str, bool]] = []
    for _, row in df_neg.iterrows():
        stem = Path(str(row["filepath"])).stem
        if stem not in stem_to_idx:
            continue
        caps = _parse_captions_list(row["captions"])
        for ci, q in enumerate(caps):
            neg_pairs.append((stem, stem_to_idx[stem], q.strip(), ci == 0))
    if max_queries > 0:
        neg_pairs = neg_pairs[:max_queries]

    std_pairs: List[Tuple[str, int, str]] = []
    for _, row in df_std.iterrows():
        stem = Path(str(row["filepath"])).stem
        if stem not in stem_to_idx:
            continue
        for q in _parse_captions_list(row["captions"]):
            std_pairs.append((stem, stem_to_idx[stem], q.strip()))

    # Mandatory live equivalence check against unmodified MACEVRPipeline.retrieve_videos
    qvec_cache: Dict[str, Tuple[Any, ...]] = {}
    probe_queries: List[str] = [neg_pairs[0][2], neg_pairs[1][2], neg_pairs[2][2]]
    for _, _, q_cand, _ in neg_pairs:
        pq = decomposer.parse(q_cand)
        if not pq.A and not pq.is_taxonomic_conflict:
            probe_queries.append(q_cand)
            break
    for _, _, q_cand, _ in neg_pairs:
        pq = decomposer.parse(q_cand)
        if pq.is_taxonomic_conflict:
            probe_queries.append(q_cand)
            break

    max_diff = 0.0
    for q_chk in probe_queries:
        ref_res = pipe.retrieve_videos(q_chk, all_frames, mode="forall", return_diagnostics=False)
        fast_res = retrieve_images_fast_v16(
            pipe, q_chk, all_frames, img_stems, prepacked_cls, cls_all, pooled_cls, qvec_cache
        )
        assert ref_res.get("unsatisfiable") == fast_res.get("unsatisfiable"), (
            f"UNSAT mismatch on {q_chk!r}: {ref_res.get('unsatisfiable')} vs {fast_res.get('unsatisfiable')}"
        )
        ref_top = ref_res["ranked_videos"][:10]
        fast_top = fast_res["ranked_videos"][:10]
        assert [v for v, _ in ref_top] == [v for v, _ in fast_top], (
            f"Top-10 ID mismatch on {q_chk!r}: {ref_top[:5]} vs {fast_top[:5]}"
        )
        for (_, rs), (_, fs) in zip(ref_top, fast_top):
            max_diff = max(max_diff, abs(float(rs) - float(fs)))
        assert max_diff < 1e-4, f"Score diff {max_diff:.2e} >= 1e-4 on {q_chk!r}"
    print(f"[{clip_model}] v16_final R-Neg equivalence PASSED on {len(probe_queries)} probes (max_diff={max_diff:.2e})", flush=True)

    # Full 25,013 R-Neg evaluation with incremental flushing
    ks = (1, 5, 10, 50, 100)
    s1_hits = {k: [] for k in ks}
    s2_hits = {k: [] for k in ks}
    s2_ranks: List[int] = []
    is_first_cap: List[int] = []
    unsat_cnt = conflict_cnt = 0
    ckpt_path = out_dir / f"partial_{clip_model.lower().replace('-', '')}.json"

    t_ret = time.time()
    for qi, (gt_stem, _, query, is_fc) in enumerate(tqdm(neg_pairs, desc=f"[{clip_model}] COCO R-Neg 25k (v16_final)")):
        res = retrieve_images_fast_v16(
            pipe, query, all_frames, img_stems, prepacked_cls, cls_all, pooled_cls, qvec_cache
        )
        if res.get("unsatisfiable"):
            unsat_cnt += 1
            if res.get("is_conflict"):
                conflict_cnt += 1
        s1_ids = [v for v, _ in res["stage1_ranked_videos"]]
        s2_ids = [v for v, _ in res["ranked_videos"]]
        s1_rank = s1_ids.index(gt_stem) + 1 if gt_stem in s1_ids else top_m + 1
        s2_rank = s2_ids.index(gt_stem) + 1 if gt_stem in s2_ids else top_m + 1
        s2_ranks.append(s2_rank)
        is_first_cap.append(1 if is_fc else 0)
        for k in ks:
            s1_hits[k].append(1 if s1_rank <= k else 0)
            s2_hits[k].append(1 if s2_rank <= k else 0)

        if (qi + 1) % 5000 == 0:
            n_cur = qi + 1
            snap = {
                "clip_model": clip_model,
                "progress": f"{n_cur}/{len(neg_pairs)}",
                "elapsed_sec": round(time.time() - t_ret, 1),
                "stage2_R1": _safe_pct(sum(s2_hits[1]), n_cur),
                "stage2_R5": _safe_pct(sum(s2_hits[5]), n_cur),
                "stage2_R10": _safe_pct(sum(s2_hits[10]), n_cur),
                "UNSAT%": _safe_pct(unsat_cnt, n_cur),
            }
            ckpt_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
            print(f"  [ckpt {n_cur}] {snap}", flush=True)

    ret_sec = round(time.time() - t_ret, 2)
    n_q = len(neg_pairs)
    fc_idxs = [i for i, f in enumerate(is_first_cap) if f == 1]

    r_std_full = eval_r_std_25k_v16(extractor, pooled_cls, std_pairs, cfg)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0

    summary_bb: Dict[str, Any] = {
        "clip_model_name": clip_model,
        "patch_grid_size": cfg.patch_grid_size,
        "top_m_videos": top_m,
        "equivalence_max_diff": float(max_diff),
        "equivalence_probes": len(probe_queries),
        "n_images": len(all_frames),
        "full_config": asdict(cfg),
        "r_neg_full_25k": {
            "n_queries": n_q,
            "elapsed_sec": ret_sec,
            "stage1": {f"R@{k}": _safe_pct(sum(s1_hits[k]), n_q) for k in ks},
            "stage2": {f"R@{k}": _safe_pct(sum(s2_hits[k]), n_q) for k in ks},
            "UNSAT%": _safe_pct(unsat_cnt, n_q),
            "taxonomic_conflict_count": conflict_cnt,
        },
        "r_neg_1cap_5k_crosscheck": {
            "n_queries": len(fc_idxs),
            "stage1": {f"R@{k}": _safe_pct(sum(s1_hits[k][i] for i in fc_idxs), len(fc_idxs)) for k in ks},
            "stage2": {f"R@{k}": _safe_pct(sum(s2_hits[k][i] for i in fc_idxs), len(fc_idxs)) for k in ks},
        },
        "r_std_full_25k": r_std_full,
        "peak_vram_gb": peak_vram,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }
    raw_hits = {
        "s2_r1": s2_hits[1],
        "s2_r5": s2_hits[5],
        "s2_r10": s2_hits[10],
        "s2_ranks": s2_ranks,
        "is_first_cap": is_first_cap,
    }

    del pipe, ref_bank, extractor, all_frames, prepacked_cls, pooled_cls, qvec_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary_bb, raw_hits


def main() -> int:
    parser = argparse.ArgumentParser(description="Gap 2A: COCO 2017 25k retrieval for MACE-VR v16_final.")
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--neg-ret-csv", type=Path, required=True)
    parser.add_argument("--std-ret-csv", type=Path, required=True)
    parser.add_argument("--parsed-cache", type=Path, required=True)
    parser.add_argument("--refbank-vitb32", type=Path, required=True)
    parser.add_argument("--refbank-vitb16", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top-m", type=int, default=100)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--code-provenance", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prov = json.loads(args.code_provenance.read_text(encoding="utf-8")) if (args.code_provenance and args.code_provenance.exists()) else {}

    t0 = time.time()
    summary: Dict[str, Any] = {
        "run_id": "v16_final_coco_25k",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code_provenance": prov,
        "top_m_videos": args.top_m,
        "backbones": {},
    }
    all_hits: Dict[str, Any] = {}

    for cm, rb in [("ViT-B-32", args.refbank_vitb32), ("ViT-B-16", args.refbank_vitb16)]:
        bb_sum, bb_hits = evaluate_backbone_25k(
            clip_model=cm,
            refbank_path=rb,
            val_dir=args.val_dir,
            neg_ret_csv=args.neg_ret_csv,
            std_ret_csv=args.std_ret_csv,
            parsed_cache=args.parsed_cache,
            out_dir=args.out_dir,
            top_m=args.top_m,
            device=args.device,
            max_queries=args.max_queries,
        )
        key = f"coco_{cm.lower().replace('-', '')}_v16_final_25k"
        summary["backbones"][key] = bb_sum
        all_hits[key] = bb_hits
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (args.out_dir / "per_query_hits.json").write_text(json.dumps(all_hits), encoding="utf-8")
        print(f"Flushed {cm} -> {args.out_dir / 'summary.json'}", flush=True)

    # Paired bootstrap CIs: ViT-B/16 vs ViT-B/32 on full 25k
    k32 = "coco_vitb32_v16_final_25k"
    k16 = "coco_vitb16_v16_final_25k"
    summary["paired_bootstrap_b16_vs_b32"] = {
        "R-Neg@1": _paired_bootstrap_ci(all_hits[k16]["s2_r1"], all_hits[k32]["s2_r1"]),
        "R-Neg@5": _paired_bootstrap_ci(all_hits[k16]["s2_r5"], all_hits[k32]["s2_r5"]),
        "R-Neg@10": _paired_bootstrap_ci(all_hits[k16]["s2_r10"], all_hits[k32]["s2_r10"]),
    }
    summary["total_elapsed_sec"] = round(time.time() - t0, 2)
    summary["updated_utc"] = datetime.now(timezone.utc).isoformat()
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE COCO 25k v16_final in {summary['total_elapsed_sec']:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
