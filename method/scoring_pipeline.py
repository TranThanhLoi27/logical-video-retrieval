"""Stage 1 Retrieval, Stage 2 Calibration, Noisy-OR Scoring, Video Aggregation & UNSATISFIABLE."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .calibration_bank import CalibrationRefBank
from .config import MACEConfig, NegationConstraint, ParsedQuery


def compute_protected_residual(
    e_b: torch.Tensor, c_keep_embs: List[torch.Tensor], norm_min: float = 0.15
) -> torch.Tensor:
    """
    Compute r_b = norm(e_b - proj_{span(C_keep)}(e_b)).
    Falls back to e_b if ||residual|| < norm_min to avoid amplifying numerical noise.
    """
    e_b = F.normalize(e_b.float().view(-1), dim=0)
    if not c_keep_embs:
        return e_b
    basis = torch.stack([F.normalize(c.float().view(-1), dim=0) for c in c_keep_embs], dim=0)  # (M, D)
    u, s, _ = torch.linalg.svd(basis.T, full_matrices=False)
    valid = s > 0.1
    if not valid.any():
        return e_b
    u_valid = u[:, valid]  # (D, r)
    proj = u_valid @ (u_valid.T @ e_b)
    res = e_b - proj
    if float(res.norm().item()) < norm_min:
        return e_b
    return F.normalize(res, dim=0)


def probit_from_p(p: float) -> float:
    """
    Convert calibrated upper-tail p-value to standard-normal presence evidence Z-score:
      z_ev = sqrt(2) * erfinv(2 * (1 - p_clamped) - 1)
    Examples: p=0.001 -> ~+3.09, p=0.50 -> 0.0, p=0.90 -> ~-1.28.
    Uses PyTorch only (zero SciPy dependency).
    """
    p_clamped = min(1.0 - 1e-5, max(1e-5, float(p)))
    x = 2.0 * (1.0 - p_clamped) - 1.0
    z_ev = math.sqrt(2.0) * float(
        torch.special.erfinv(torch.tensor(x, dtype=torch.float64)).item()
    )
    return z_ev


def expected_top2_mean_blend_null(n_frames: int) -> float:
    """
    Exact Blom normal order-statistic expectation of:
      0.5 * top2_mean(Z_1..Z_T) + 0.5 * mean(Z_1..Z_T)
    under i.i.d. Z_t ~ N(0, 1). Returns 0.0 for T <= 1 (exact for single-image COCO).
    Reference values: T=1 -> 0.0, T=4 -> ~0.332, T=12 -> ~0.686, T=16 -> ~0.763.
    """
    t = int(n_frames)
    if t <= 1:
        return 0.0
    u1 = (t - 0.375) / (t + 0.25)
    u2 = (t - 1.375) / (t + 0.25)
    e1 = math.sqrt(2.0) * float(
        torch.special.erfinv(torch.tensor(2.0 * u1 - 1.0, dtype=torch.float64)).item()
    )
    e2 = math.sqrt(2.0) * float(
        torch.special.erfinv(torch.tensor(2.0 * u2 - 1.0, dtype=torch.float64)).item()
    )
    return float(0.5 * 0.5 * (e1 + e2))


def combine_dual_scale_p(
    p_patch: float,
    p_cls: float,
    n_neg_patch: int,
    n_neg_cls: int,
    l_k: int = 1,
    mode: str = "geom_mean",
) -> Tuple[float, float]:
    """
    Combine spatial patch p-value and global [CLS] p-value with Bonferroni scaling by l_k:
      - 'geom_mean': sqrt(p_patch * p_cls) (canonical v15)
      - 'fisher': exact chi-square (df=4) tail probability u * (1 - log(u))
      - 'patch_only': p_patch only
    Returns (p_stat, p_min_stat), both clamped to [0, 1].
    """
    pp = min(1.0, max(1e-12, float(p_patch)))
    pc = min(1.0, max(1e-12, float(p_cls)))
    lk = float(l_k)
    n1 = float(n_neg_patch)
    n2 = float(n_neg_cls)

    if mode == "fisher":
        u = min(1.0, max(1e-12, pp * pc))
        p_raw = min(1.0, u * (1.0 - math.log(u)))
        u_min = min(1.0, max(1e-12, 1.0 / ((1.0 + n1) * (1.0 + n2))))
        p_min_raw = min(1.0, u_min * (1.0 - math.log(u_min)))
    elif mode == "patch_only":
        p_raw = pp
        p_min_raw = 1.0 / (1.0 + n1)
    else:  # geom_mean (canonical v15)
        p_raw = math.sqrt(max(1e-12, pp * pc))
        p_min_raw = 1.0 / math.sqrt((1.0 + n1) * (1.0 + n2))

    return min(1.0, lk * p_raw), min(1.0, lk * p_min_raw)


def combine_dual_scale_p_batch(
    p_patch: torch.Tensor,
    p_cls: torch.Tensor,
    n_neg_patch: int,
    n_neg_cls: int,
    l_k: int = 1,
    mode: str = "geom_mean",
) -> Tuple[torch.Tensor, float]:
    """Vectorized counterpart of combine_dual_scale_p matching scalar outputs exactly."""
    lk = float(l_k)
    n1 = float(n_neg_patch)
    n2 = float(n_neg_cls)

    if mode == "fisher":
        u = (p_patch * p_cls).clamp(min=1e-12, max=1.0)
        p_raw = (u * (1.0 - torch.log(u))).clamp(max=1.0)
        u_min = min(1.0, max(1e-12, 1.0 / ((1.0 + n1) * (1.0 + n2))))
        p_min_raw = min(1.0, u_min * (1.0 - math.log(u_min)))
    elif mode == "patch_only":
        p_raw = p_patch.clamp(min=1e-12, max=1.0)
        p_min_raw = 1.0 / (1.0 + n1)
    else:  # geom_mean (canonical v15)
        p_raw = torch.sqrt((p_patch * p_cls).clamp(min=1e-12))
        p_min_raw = 1.0 / math.sqrt((1.0 + n1) * (1.0 + n2))

    return (lk * p_raw).clamp(max=1.0), min(1.0, lk * p_min_raw)


def stage1_rank_frames(
    cls_feats_all: List[torch.Tensor],   # List of N_frames tensors (N_tile, D)
    lb_feats_all: Optional[List[Optional[torch.Tensor]]],  # List of N_frames (D_lb,)
    parsed: ParsedQuery,
    e_A: Optional[torch.Tensor],
    constraint_vecs: List[Dict[str, object]],
    cfg: MACEConfig,
    prepacked_cls: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized Stage 1 scoring for all frames:
      - s_A_cls: (N_frames,)
      - z_k_matrix: (N_frames, K)
      - scores_exists: (N_frames,) S_{stage1, exists}
    """
    n_frames = len(cls_feats_all)
    k_cnt = len(parsed.constraints)
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32), np.zeros((0, k_cnt), dtype=np.float32), np.zeros(0, dtype=np.float32)

    target_dev = e_A.device if e_A is not None else (
        constraint_vecs[0]["r_vecs"][0].device
        if constraint_vecs and constraint_vecs[0]["r_vecs"]
        else cls_feats_all[0].device
    )

    with torch.inference_mode():
        if prepacked_cls is not None:
            padded_cls, tile_mask = prepacked_cls
        else:
            t_max = max(int(t.shape[0]) for t in cls_feats_all)
            d_dim = int(cls_feats_all[0].shape[-1])
            padded_cls = torch.zeros((n_frames, t_max, d_dim), dtype=torch.float32, device=target_dev)
            tile_mask = torch.zeros((n_frames, t_max), dtype=torch.bool, device=target_dev)
            for t, feat in enumerate(cls_feats_all):
                nt = int(feat.shape[0])
                padded_cls[t, :nt] = feat.to(target_dev, dtype=torch.float32)
                tile_mask[t, :nt] = True

        s_a_cls = np.zeros(n_frames, dtype=np.float32)
        if parsed.A and e_A is not None:
            e_a_vec = e_A.to(target_dev, dtype=torch.float32).view(-1)
            sims_a = torch.matmul(padded_cls, e_a_vec).masked_fill(~tile_mask, -1e4)
            s_max = sims_a.max(dim=1).values
            masked_cls = padded_cls * tile_mask.unsqueeze(-1)
            mean_cls = masked_cls.sum(dim=1) / tile_mask.sum(dim=1, keepdim=True).clamp(min=1)
            mean_cls = F.normalize(mean_cls, dim=-1)
            s_mean = torch.matmul(mean_cls, e_a_vec)
            s_a_cls = (0.5 * s_mean + 0.5 * s_max).cpu().numpy().astype(np.float32)

        z_k_matrix = np.zeros((n_frames, k_cnt), dtype=np.float32)
        for k_idx, (c, c_info) in enumerate(zip(parsed.constraints, constraint_vecs)):
            r_vecs: List[torch.Tensor] = c_info["r_vecs"]
            cls_stats: List[Tuple[float, float]] = c_info["cls_stats"]
            lb_vecs: List[torch.Tensor] = c_info.get("lb_vecs", [])
            lb_stats: List[Tuple[float, float]] = c_info.get("lb_stats", [])

            has_lb_global = (
                lb_feats_all is not None
                and bool(lb_vecs)
                and any(f is not None for f in lb_feats_all)
            )
            use_static_fb = cfg.stage1_lb_static_fallback and (not has_lb_global)

            z_stat_t = torch.full((n_frames,), -1e4, dtype=torch.float32, device=target_dev)
            if (c.scope_k in ("static_frame", "hybrid_AND", "hybrid_OR") or use_static_fb) and r_vecs:
                r_mat = torch.stack([r.to(target_dev, dtype=torch.float32).view(-1) for r in r_vecs], dim=0)  # (L, D)
                # (N_frames, T_max, L) -> max over T_max -> (N_frames, L)
                sims_stat = torch.einsum("ntd,ld->ntl", padded_cls, r_mat).masked_fill(~tile_mask.unsqueeze(-1), -1e4)
                max_stat = sims_stat.max(dim=1).values  # (N_frames, L)
                mus = torch.tensor([m for m, _ in cls_stats], dtype=torch.float32, device=target_dev)
                sigs = torch.tensor([s for _, s in cls_stats], dtype=torch.float32, device=target_dev)
                z_stat_t = ((max_stat - mus) / sigs).max(dim=1).values

            z_dyn_t = torch.full((n_frames,), -1e4, dtype=torch.float32, device=target_dev)
            if (
                c.scope_k in ("micro_temporal", "hybrid_AND", "hybrid_OR")
                and has_lb_global
            ):
                for t in range(n_frames):
                    if lb_feats_all[t] is None:
                        continue
                    lb_f = lb_feats_all[t].float().view(-1)
                    best_d = -1e4
                    for lb_e, (mu_lb, sig_lb) in zip(lb_vecs, lb_stats):
                        sim_lb = float(torch.dot(lb_f.to(lb_e.device), lb_e.float().view(-1)).item())
                        best_d = max(best_d, (sim_lb - mu_lb) / sig_lb)
                    z_dyn_t[t] = best_d

            if use_static_fb:
                z_val_t = z_stat_t
            elif c.scope_k == "static_frame":
                z_val_t = z_stat_t
            elif c.scope_k == "micro_temporal":
                z_val_t = z_dyn_t
            elif c.scope_k == "hybrid_AND":
                z_val_t = torch.minimum(z_stat_t, z_dyn_t)
            else:  # hybrid_OR
                z_val_t = torch.maximum(z_stat_t, z_dyn_t)

            if c.rel_k in ("co_object", "garment_attr") and c_info.get("h_cls_stats") is not None:
                h_vec = c_info["h_emb"].to(target_dev, dtype=torch.float32).view(-1)
                h_mu, h_sig = c_info["h_cls_stats"]
                h_sims = torch.matmul(padded_cls, h_vec).masked_fill(~tile_mask, -1e4).max(dim=1).values
                z_h_cls = (h_sims - h_mu) / h_sig
                z_val_t = torch.minimum(z_val_t, z_h_cls)

            z_k_matrix[:, k_idx] = z_val_t.cpu().numpy().astype(np.float32)

    if k_cnt > 0:
        p_stage1 = np.maximum(0.0, z_k_matrix.max(axis=1) - cfg.stage1_z_threshold)
    else:
        p_stage1 = np.zeros(n_frames, dtype=np.float32)

    if parsed.A:
        scores_exists = s_a_cls - cfg.alpha_steer * p_stage1
    else:
        scores_exists = -z_k_matrix.max(axis=1) if k_cnt > 0 else np.zeros(n_frames, dtype=np.float32)

    return s_a_cls, z_k_matrix, scores_exists


def select_v_eval_for_video(
    frame_indices: List[int],
    s_a_cls: np.ndarray,
    z_k_matrix: np.ndarray,
    scores_exists: np.ndarray,
    has_positive_a: bool,
    mode: str = "forall",
    max_frames: int = 10,
) -> List[int]:
    """
    Select up to `max_frames` (10) frames per video for Stage 2:
      - mode='exists': Top-10 by S_{stage1, exists}
      - mode='forall': Deduplicated round-robin (Top-2 A + round-robin per k=1..K)
    """
    if len(frame_indices) <= max_frames:
        return list(frame_indices)

    if mode == "exists":
        ranked = sorted(frame_indices, key=lambda idx: float(scores_exists[idx]), reverse=True)
        return ranked[:max_frames]

    selected: List[int] = []
    seen = set()

    if has_positive_a:
        by_a = sorted(frame_indices, key=lambda idx: float(s_a_cls[idx]), reverse=True)
        for idx in by_a[:2]:
            selected.append(idx)
            seen.add(idx)

    k_cnt = z_k_matrix.shape[1]
    if k_cnt > 0:
        per_k_sorted = [
            sorted(frame_indices, key=lambda idx, k=k: float(z_k_matrix[idx, k]), reverse=True)
            for k in range(k_cnt)
        ]
        ptrs = [0] * k_cnt
        while len(selected) < max_frames:
            progressed = False
            for k in range(k_cnt):
                if len(selected) >= max_frames:
                    break
                while ptrs[k] < len(per_k_sorted[k]):
                    cand = per_k_sorted[k][ptrs[k]]
                    ptrs[k] += 1
                    if cand not in seen:
                        selected.append(cand)
                        seen.add(cand)
                        progressed = True
                        break
            if not progressed:
                break

    # Backfill if needed
    if len(selected) < max_frames:
        for idx in frame_indices:
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)
                if len(selected) >= max_frames:
                    break

    return selected


def compute_constraint_violation(
    p_eff_list: List[float],
    p_min_list: List[float],
    tau_p: float = 0.030,
) -> float:
    """
    Per-Synonym Floor-Adjusted Squared Hinge guaranteed in [0, 1]:
      v_k = max_b clip_{[0,1]}((tau_eff - p_eff) / (tau_eff - p_min))^2
    """
    v_k = 0.0
    for p_eff, p_min in zip(p_eff_list, p_min_list):
        tau_eff = max(tau_p, 1.5 * p_min)
        denom = max(tau_eff - p_min, 1e-8)
        ratio = min(1.0, max(0.0, (tau_eff - p_eff) / denom))
        v_k = max(v_k, ratio * ratio)
    return float(v_k)


def combine_noisy_or(v_list: List[float]) -> float:
    """Noisy-OR aggregation bounded strictly in [0, 1]."""
    prod_clean = 1.0
    for v_k in v_list:
        prod_clean *= (1.0 - min(1.0, max(0.0, v_k)))
    return float(min(1.0, max(0.0, 1.0 - prod_clean)))


def score_frame_stage2(
    s_pos: float,
    v_list: List[float],
    cfg: MACEConfig,
) -> Tuple[float, float]:
    """Return (S(I_t), V_total(I_t))."""
    v_total = combine_noisy_or(v_list)
    score = s_pos - cfg.lambda_penalty * v_total
    return float(score), v_total


def aggregate_video_score(
    s_pos_list: List[float],
    v_total_list: List[float],
    has_positive_a: bool,
    mode: str = "forall",
    lambda_penalty: float = 0.40,
    s_vid_pos_override: Optional[float] = None,
    forall_v_max_weight: float = 0.20,
    s_neg_only_override: Optional[float] = None,
    hybrid_bonus: float = 0.0,
) -> float:
    """
    Aggregate Stage 2 frame scores into Video-Level score:
      - mode='exists': max_t (s_pos(t) - lambda * V_total(t))
      - mode='forall':
          * if A != empty: pos_agg (or video-level affirmative override) + hybrid_bonus
                           - lambda * (w * v_max + (1 - w) * v_second)
          * if A == empty:
              - if s_neg_only_override is given (v16 probit_reflect):
                  s_neg_only_override - lambda * (w * v_max + (1 - w) * v_second)
              - else (canonical v15):
                  min_t(s_pos) - lambda * max_t(V_total)
    """
    if not s_pos_list:
        return -1e4
    if mode == "exists":
        return max(s - lambda_penalty * v for s, v in zip(s_pos_list, v_total_list))

    w = min(1.0, max(0.0, float(forall_v_max_weight)))
    v_max = max(v_total_list)
    v_top2_agg = v_max
    if len(v_total_list) >= 2:
        v_sorted = sorted(v_total_list, reverse=True)
        v_top2_agg = w * v_sorted[0] + (1.0 - w) * v_sorted[1]

    if has_positive_a:
        if s_vid_pos_override is not None:
            pos_agg = float(s_vid_pos_override)
        else:
            top2 = sorted(s_pos_list, reverse=True)[:2]
            pos_agg = sum(top2) / len(top2)
        v_agg = v_top2_agg
    else:
        if s_neg_only_override is not None:
            pos_agg = float(s_neg_only_override)
            v_agg = v_top2_agg
        else:
            pos_agg = min(s_pos_list)
            v_agg = v_max
    return float(pos_agg + float(hybrid_bonus) - lambda_penalty * v_agg)


def temporal_nms(
    frame_scores: List[Tuple[int, float, float]],  # (frame_idx, timestamp, score)
    min_gap_sec: float = 1.5,
    top_k: int = 10,
) -> List[Tuple[int, float, float]]:
    """Suppress near-duplicate adjacent frames within `min_gap_sec`."""
    ordered = sorted(frame_scores, key=lambda x: x[2], reverse=True)
    kept: List[Tuple[int, float, float]] = []
    for item in ordered:
        _, ts, _ = item
        if all(abs(ts - k_ts) >= min_gap_sec for _, k_ts, _ in kept):
            kept.append(item)
            if len(kept) >= top_k:
                break
    return kept


def check_unsatisfiable(
    has_positive_a: bool,
    candidates_p_a: List[float],
    candidates_z_a: List[float],
    candidates_v_total: List[float],
    cfg: MACEConfig,
) -> bool:
    """
    Check UNSATISFIABLE across the Test candidate pool (TestTop-M or TestTop-M_vid).
    For video-level forall, `candidates_v_total` holds max_t V_total(I_t) per video,
    and `candidates_p_a`/`candidates_z_a` hold best A-match per video.
    """
    for idx, v_tot in enumerate(candidates_v_total):
        if v_tot > cfg.unsat_v_thresh:
            continue
        if not has_positive_a:
            return False  # Satisfiable
        if (
            candidates_p_a[idx] < cfg.unsat_p_a_thresh
            and candidates_z_a[idx] > cfg.unsat_z_a_thresh
        ):
            return False  # Satisfiable
    return True
