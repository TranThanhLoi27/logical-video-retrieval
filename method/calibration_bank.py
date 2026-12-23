"""Calibration Reference Bank (int8 + per-vector fp16 scale, chunked 500 frames, Score-Independent)."""

from __future__ import annotations

import re
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .spatial_grounding import smooth_naclip_grid


def _emb_fingerprint(emb: Optional[torch.Tensor]) -> str:
    """Fast deterministic CRC32 fingerprint over all coordinates of r_b / anchor vectors."""
    if emb is None:
        return "none"
    arr = np.round(emb.detach().float().reshape(-1).cpu().numpy(), 5)
    return f"{arr.size}:{zlib.crc32(arr.tobytes()):08x}"


def quantize_int8(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize float array (..., D) to int8 with per-vector fp16 scale."""
    max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
    scale = np.maximum(max_abs / 127.0, 1e-8).astype(np.float16)
    q = np.clip(np.round(arr / scale.astype(np.float32)), -127, 127).astype(np.int8)
    return q, scale.squeeze(-1)


def quantize_int8_torch(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize torch float/fp16 tensor (..., D) to int8 + fp16 scale on tensor device."""
    t_f = t.float()
    max_abs = t_f.abs().amax(dim=-1, keepdim=True)
    scale = (max_abs / 127.0).clamp(min=1e-8).half()
    q = (t_f / scale.float()).round().clamp(-127, 127).to(torch.int8)
    return q, scale.squeeze(-1)


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize int8 tensor (..., D) using per-vector fp16 scale (...,)."""
    return q.float() * scale.float().unsqueeze(-1)


class CalibrationRefBank:
    """
    Stores 2,000 train video clips processed with the same Multi-Tile rule:
      - ClearCLIP 1x1 patch vectors (int8 + fp16 scale)
      - Original CLIP [CLS] vectors (int8 + fp16 scale)
      - LanguageBind-Video 1.0s clip vectors (int8 + fp16 scale)
      - Associated captions for negative filtering B_ref^(-b)
    """

    def __init__(
        self,
        captions: List[str],
        patch_q: torch.Tensor,        # (N_ref, P_max, D_clip) int8, padded if variable tiles
        patch_scale: torch.Tensor,    # (N_ref, P_max) fp16
        patch_valid_len: torch.Tensor,  # (N_ref,) int32
        cls_q: torch.Tensor,          # (N_ref, T_max, D_clip) int8
        cls_scale: torch.Tensor,      # (N_ref, T_max) fp16
        cls_valid_len: torch.Tensor,  # (N_ref,) int32
        lb_q: Optional[torch.Tensor] = None,      # (N_ref, D_lb) int8
        lb_scale: Optional[torch.Tensor] = None,  # (N_ref,) fp16
        chunk_size: int = 500,
        top_trim_frac: float = 0.05,
        min_neg_samples: int = 100,
        patch_grid_size: int = 14,
    ) -> None:
        self.captions = [c.lower() for c in captions]
        self.patch_q = patch_q
        self.patch_scale = patch_scale
        self.patch_valid_len = patch_valid_len
        self.cls_q = cls_q
        self.cls_scale = cls_scale
        self.cls_valid_len = cls_valid_len
        self.lb_q = lb_q
        self.lb_scale = lb_scale
        self.chunk_size = chunk_size
        self.top_trim_frac = top_trim_frac
        self.min_neg_samples = min_neg_samples
        self.patch_grid_size = int(patch_grid_size)
        self._neg_idx_cache: Dict[str, torch.Tensor] = {}
        self._cls_stats_cache: Dict[str, Tuple[float, float, torch.Tensor]] = {}
        self._anchor_stats_cache: Dict[str, Tuple[float, float]] = {}
        self._frame_max_null_cache: Dict[str, torch.Tensor] = {}

    def _expand_synonyms(self, concept: str) -> List[str]:
        words = [concept.lower().strip()]
        try:
            from nltk.corpus import wordnet as wn
            for syn in wn.synsets(words[0].replace(" ", "_"))[:2]:
                for lemma in syn.lemmas()[:3]:
                    words.append(lemma.name().replace("_", " ").lower())
        except Exception:
            pass
        return list(dict.fromkeys(words))

    @torch.inference_mode()
    def get_negative_indices(
        self, concept: str, text_emb_cls: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Return indices of B_ref^(-concept) by filtering captions + WordNet synonyms
        and trimming the top 5% highest-[CLS] outliers to remove uncaptioned positives.
        """
        key = concept.lower().strip()
        emb_sig = _emb_fingerprint(text_emb_cls)
        cache_key = f"{key}::{emb_sig}"
        if cache_key in self._neg_idx_cache:
            return self._neg_idx_cache[cache_key]

        syns = self._expand_synonyms(key)
        pattern = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in syns) + r")\b", re.I)
        neg_indices = [i for i, cap in enumerate(self.captions) if not pattern.search(cap)]

        device = self.cls_q.device
        idx_tensor = torch.tensor(neg_indices, dtype=torch.long, device=device)

        # Trim positive outliers among negative pool; without captions use a 2.8-sigma
        # left-half MAD threshold capped at 8% so the clean null tail is not over-truncated.
        has_captions = any(bool(c) for c in self.captions)
        if text_emb_cls is not None and len(idx_tensor) > self.min_neg_samples:
            cls_scores = self._compute_cls_max_for_indices(idx_tensor, text_emb_cls)
            n_cur = len(idx_tensor)
            if has_captions:
                trim_frac = self.top_trim_frac
            else:
                med = float(cls_scores.median().item())
                left = med - cls_scores[cls_scores <= med]
                sig_left = 1.4826 * float(left.median().item()) if left.numel() > 0 else 0.02
                sig_left = max(sig_left, 1e-4)
                outlier_frac = float((cls_scores > (med + 2.8 * sig_left)).float().mean().item())
                trim_frac = min(0.08, max(0.02, outlier_frac))
            if trim_frac > 0:
                keep_k = max(self.min_neg_samples, int(n_cur * (1.0 - trim_frac)))
                _, sorted_pos = torch.sort(cls_scores, descending=False)
                idx_tensor = idx_tensor[sorted_pos[:keep_k]]

        self._neg_idx_cache[cache_key] = idx_tensor
        return idx_tensor

    @torch.inference_mode()
    def _compute_cls_max_for_indices(
        self, indices: torch.Tensor, text_emb: torch.Tensor, blend_mean_max: bool = False
    ) -> torch.Tensor:
        """Compute tile-pooled <v^(u), text_emb> over tiles for given RefBank indices."""
        n = len(indices)
        out = torch.empty(n, dtype=torch.float32, device=indices.device)
        t_vec = text_emb.float().view(-1)
        for start in range(0, n, self.chunk_size):
            batch_idx = indices[start : start + self.chunk_size]
            c_deq = dequantize_int8(self.cls_q[batch_idx], self.cls_scale[batch_idx])  # (B, T, D)
            t_lens = self.cls_valid_len[batch_idx].unsqueeze(1)
            t_range = torch.arange(c_deq.shape[1], device=c_deq.device).unsqueeze(0)
            valid = t_range < t_lens
            sims = torch.matmul(c_deq, t_vec).masked_fill(~valid, -1e4)  # (B, T)
            sim_max = sims.max(dim=1).values
            if blend_mean_max:
                masked_vecs = c_deq * valid.unsqueeze(-1)
                mean_vecs = masked_vecs.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp(min=1)
                mean_vecs = torch.nn.functional.normalize(mean_vecs, dim=-1)
                sim_mean = torch.matmul(mean_vecs, t_vec)
                out[start : start + self.chunk_size] = 0.5 * sim_mean + 0.5 * sim_max
            else:
                out[start : start + self.chunk_size] = sim_max
        return out

    @torch.inference_mode()
    def compute_cls_stats(
        self, concept: str, text_emb: torch.Tensor, blend_mean_max: bool = False
    ) -> Tuple[float, float, torch.Tensor]:
        """Return (mu, sigma, null_scores) on B_ref^(-concept) for [CLS]."""
        key = f"{concept.lower().strip()}::{'blend' if blend_mean_max else 'max'}::{_emb_fingerprint(text_emb)}"
        if key in self._cls_stats_cache:
            return self._cls_stats_cache[key]
        neg_idx = self.get_negative_indices(concept, text_emb)
        scores = self._compute_cls_max_for_indices(neg_idx, text_emb, blend_mean_max=blend_mean_max)
        mu = float(scores.mean().item())
        sigma = max(float(scores.std(unbiased=False).item()), 1e-4)
        res = (mu, sigma, scores)
        self._cls_stats_cache[key] = res
        return res

    @torch.inference_mode()
    def compute_patch_anchor_stats(
        self,
        anchor_concept: str,
        text_emb: torch.Tensor,
        mad_eps: float = 1e-4,
        add_eps: bool = True,
    ) -> Tuple[float, float]:
        """Compute per-patch (median, MAD) on B_ref^(-anchor) in chunks of 500 frames.

        When add_eps=False (v16 single_mad_eps=True), returns the raw MAD so callers
        (spatial_grounding.py / pipeline.py) apply mad_eps exactly once.
        """
        key = f"{anchor_concept.lower().strip()}::eps={int(bool(add_eps))}::{_emb_fingerprint(text_emb)}"
        if key in self._anchor_stats_cache:
            return self._anchor_stats_cache[key]
        neg_idx = self.get_negative_indices(anchor_concept, text_emb)
        n = len(neg_idx)
        t_vec = text_emb.float().view(-1)
        all_vals: List[torch.Tensor] = []

        for start in range(0, n, self.chunk_size):
            batch_idx = neg_idx[start : start + self.chunk_size]
            p_deq = dequantize_int8(self.patch_q[batch_idx], self.patch_scale[batch_idx])  # (B, P, D)
            sims = torch.matmul(p_deq, t_vec)  # (B, P)
            p_lens = self.patch_valid_len[batch_idx].unsqueeze(1)
            p_range = torch.arange(sims.shape[1], device=sims.device).unsqueeze(0)
            valid_mask = p_range < p_lens
            all_vals.append(sims[valid_mask])

        flat = torch.cat(all_vals, dim=0)
        med = float(flat.median().item())
        raw_mad = float((flat - med).abs().median().item())
        mad = (raw_mad + mad_eps) if add_eps else raw_mad
        res = (med, mad)
        self._anchor_stats_cache[key] = res
        return res

    @torch.inference_mode()
    def compute_patch_frame_max_null(
        self, concept: str, text_emb: torch.Tensor, use_naclip: bool = True
    ) -> torch.Tensor:
        """
        Compute frame-level spatial-support (0.5*top1 + 0.5*top2) cosine scores on B_ref^(-concept),
        matching Stage 2 NACLIP 3x3 smoothing when patch_valid_len aligns with 14x14 tiles.
        """
        key = f"{concept.lower().strip()}::naclip={int(bool(use_naclip))}::{_emb_fingerprint(text_emb)}"
        if key in self._frame_max_null_cache:
            return self._frame_max_null_cache[key]
        neg_idx = self.get_negative_indices(concept, text_emb)
        n = len(neg_idx)
        out = torch.empty(n, dtype=torch.float32, device=neg_idx.device)
        t_vec = text_emb.float().view(-1)

        for start in range(0, n, self.chunk_size):
            batch_idx = neg_idx[start : start + self.chunk_size]
            p_deq = dequantize_int8(self.patch_q[batch_idx], self.patch_scale[batch_idx])
            sims = torch.matmul(p_deq, t_vec)  # (B, P)
            p_lens = self.patch_valid_len[batch_idx].unsqueeze(1)
            p_range = torch.arange(sims.shape[1], device=sims.device).unsqueeze(0)
            valid_1d = p_range < p_lens
            p_tile = self.patch_grid_size * self.patch_grid_size
            if use_naclip and sims.shape[1] >= p_tile and (sims.shape[1] % p_tile == 0):
                n_tiles = sims.shape[1] // p_tile
                gs = self.patch_grid_size
                sims = smooth_naclip_grid(
                    sims.reshape(sims.shape[0], n_tiles, gs, gs),
                    valid_1d.reshape(sims.shape[0], n_tiles, gs, gs),
                ).reshape(sims.shape[0], sims.shape[1])
            else:
                sims = sims.masked_fill(~valid_1d, -1e4)
            if sims.shape[1] >= 2:
                top2 = torch.topk(sims, k=2, dim=1).values
                has_two = p_lens.squeeze(1) >= 2
                frame_sc = torch.where(has_two, 0.5 * top2[:, 0] + 0.5 * top2[:, 1], top2[:, 0])
            else:
                frame_sc = sims[:, 0]
            out[start : start + self.chunk_size] = frame_sc
        self._frame_max_null_cache[key] = out
        return out

    @torch.inference_mode()
    def compute_lb_stats(
        self, concept: str, lb_text_emb: torch.Tensor
    ) -> Tuple[float, float, torch.Tensor]:
        """Compute (mu, sigma, null_scores) on B_ref^(-concept) for LanguageBind-Video."""
        if self.lb_q is None or self.lb_scale is None:
            raise RuntimeError("LanguageBind embeddings are not loaded in CalibrationRefBank.")
        neg_idx = self.get_negative_indices(concept)
        lb_deq = dequantize_int8(self.lb_q[neg_idx], self.lb_scale[neg_idx])
        scores = torch.matmul(lb_deq, lb_text_emb.float().view(-1))
        mu = float(scores.mean().item())
        sigma = max(float(scores.std(unbiased=False).item()), 1e-4)
        return mu, sigma, scores

    @staticmethod
    def empirical_p_value(score: float, null_scores: torch.Tensor) -> float:
        """Laplace-smoothed empirical p-value: (1 + count(null >= score)) / (1 + N_neg)."""
        n_neg = int(null_scores.numel())
        count = int((null_scores >= score).sum().item())
        return (1.0 + count) / (1.0 + n_neg)

    @staticmethod
    def empirical_p_values_batch(scores: torch.Tensor, null_sorted: torch.Tensor) -> torch.Tensor:
        """Vectorized Laplace-smoothed empirical p-value via searchsorted on ascending null_sorted."""
        n_neg = int(null_sorted.numel())
        idx = torch.searchsorted(null_sorted.float().contiguous(), scores.float().contiguous(), side="left")
        counts = (n_neg - idx).float()
        return (1.0 + counts) / (1.0 + n_neg)
