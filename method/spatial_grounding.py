"""Spatial Grounding 1x1 on Voronoi Tiles with 4-Neighbor Soft Max-Dilation & Clean Fallback."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import MACEConfig, RelationType


def dilate_4_neighbor_soft(
    mask_2d: torch.Tensor, weight: float = 0.75, steps: int = 2
) -> torch.Tensor:
    """
    Apply `steps` iterations of 4-neighbor soft max-dilation:
      M^(m+1)(r, c) = max(M^(m)(r, c), weight * max_{(r',c') in N4(r,c)} M^(m)(r', c')).
    Input/Output shape: (N_tile, H, W).
    """
    out = mask_2d
    for _ in range(steps):
        padded = F.pad(out, (1, 1, 1, 1), mode="constant", value=0.0)
        up = padded[:, :-2, 1:-1]
        down = padded[:, 2:, 1:-1]
        left = padded[:, 1:-1, :-2]
        right = padded[:, 1:-1, 2:]
        n4_max = torch.maximum(torch.maximum(up, down), torch.maximum(left, right))
        out = torch.maximum(out, weight * n4_max)
    return out


def compute_anchor_voronoi_mask(
    patch_feats: torch.Tensor,        # (N_tile, H, W, D) L2-normalized ClearCLIP patches
    anchor_emb: torch.Tensor,         # (D,) L2-normalized text embedding of h_subj
    med_h: float,
    mad_h: float,
    voronoi_mask: np.ndarray,         # (N_tile, H, W) bool
    rel_k: RelationType,
    cfg: MACEConfig,
    vor_t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute boolean active patch mask Omega_{H_k}^{vor} of shape (N_tile, H, W).
    """
    m_h = torch.matmul(patch_feats.float(), anchor_emb.float().view(-1))  # (N_tile, H, W)
    z_h = (m_h - med_h) / (1.4826 * mad_h + cfg.mad_eps)
    m_norm = torch.sigmoid(cfg.mask_sigmoid_temp * (z_h - cfg.mask_z_shift))

    if rel_k in ("co_object", "garment_attr"):
        m_dilated = dilate_4_neighbor_soft(
            m_norm, weight=cfg.dilation_weight, steps=cfg.dilation_steps
        )
    else:
        # intrinsic_attr: no dilation to avoid background spillover
        m_dilated = m_norm

    vor_tensor = vor_t if vor_t is not None else torch.from_numpy(voronoi_mask).to(patch_feats.device)
    return (m_dilated >= cfg.mask_threshold) & vor_tensor


def evaluate_raw_1x1_max(
    patch_feats: torch.Tensor,        # (N_tile, H, W, D)
    target_emb: torch.Tensor,         # (D,)
    active_mask: Optional[torch.Tensor],  # (N_tile, H, W) bool, or None for full Voronoi
    voronoi_mask: np.ndarray,         # (N_tile, H, W) bool
    vor_t: Optional[torch.Tensor] = None,
) -> Tuple[Optional[float], int]:
    """
    Evaluate spatial-support 1x1 cosine score (0.5*top1 + 0.5*top2, fallback top1 if m_act == 1)
    inside Omega_{H_k}^{vor}. Returns (score, m_act). If Omega is empty, returns (None, 0).
    """
    vor_tensor = vor_t if vor_t is not None else torch.from_numpy(voronoi_mask).to(patch_feats.device)
    omega = vor_tensor if active_mask is None else (active_mask & vor_tensor)
    m_act = int(omega.sum().item())
    if m_act == 0:
        return None, 0

    sims = torch.matmul(patch_feats.float(), target_emb.float().view(-1))  # (N_tile, H, W)
    vals = sims[omega]
    if m_act >= 2:
        top2 = torch.topk(vals, k=2).values
        score_val = float((0.5 * top2[0] + 0.5 * top2[1]).item())
    else:
        score_val = float(vals.max().item())
    return score_val, m_act
