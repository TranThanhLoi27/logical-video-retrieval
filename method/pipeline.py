"""End-to-End MACE-VR 2.0-Frame Pipeline for Image and Video Logical Retrieval."""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .calibration_bank import CalibrationRefBank, dequantize_int8, quantize_int8_torch
from .clearclip_extractor import ClearCLIPExtractor
from .config import MACEConfig, ParsedQuery
from .method1_decomposer import MORPHOLOGICAL_LEX_EXPANSION, QueryDecomposer
from .scoring_pipeline import (
    aggregate_video_score,
    check_unsatisfiable,
    compute_constraint_violation,
    compute_protected_residual,
    score_frame_stage2,
    select_v_eval_for_video,
    stage1_rank_frames,
    temporal_nms,
)
from .spatial_grounding import (
    compute_anchor_voronoi_mask,
    dilate_4_neighbor_soft,
    evaluate_smoothed_1x1_max,
    smooth_naclip_grid,
)
from .tiling_voronoi import compute_voronoi_mask, extract_tiles


@dataclass
class FrameItem:
    video_id: str
    frame_idx: int
    timestamp: float
    image: Optional[Image.Image] = None
    cls_feats: Optional[torch.Tensor] = None    # (N_tile, D)
    patch_feats: Optional[torch.Tensor] = None  # (N_tile, 14, 14, D) optional fp16/fp32 patches
    patch_q: Optional[torch.Tensor] = None      # (N_tile, 14, 14, D) int8 quantized patches
    patch_scale: Optional[torch.Tensor] = None  # (N_tile, 14, 14) fp16 quantization scales
    vor_mask: Optional[np.ndarray] = None       # (N_tile, 14, 14) bool
    lb_feat: Optional[torch.Tensor] = None      # (D_lb,)
    voronoi_centers: Optional[List[Tuple[float, float]]] = None
    size: Optional[Tuple[int, int]] = None
    _vor_t: Optional[torch.Tensor] = None


class MACEVRPipeline:
    """Complete MACE-VR 2.0-Frame pipeline (Method 1 + Stage 1 + Method 2 + Calibration)."""

    def __init__(
        self,
        cfg: MACEConfig,
        extractor: ClearCLIPExtractor,
        ref_bank: CalibrationRefBank,
        decomposer: Optional[QueryDecomposer] = None,
        lb_text_encoder=None,
    ) -> None:
        self.cfg = cfg
        self.extractor = extractor
        self.ref_bank = ref_bank
        self.decomposer = decomposer or QueryDecomposer(gguf_path=cfg.qwen_gguf_path)
        self.lb_text_encoder = lb_text_encoder
        self._cls_pack_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._patch_gpu_cache: "OrderedDict[Tuple[int, str, int], torch.Tensor]" = OrderedDict()
        self._int8_gpu_cache: "OrderedDict[Tuple[int, str, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]" = OrderedDict()
        self._null_sorted_cache: Dict[int, torch.Tensor] = {}
        self._patch_gpu_limit = 1500
        self._int8_gpu_limit = 4500
        if torch.cuda.is_available():
            try:
                vram_gb = torch.cuda.get_device_properties(self.extractor.device).total_memory / (1024 ** 3)
                self._patch_gpu_limit = 4500 if vram_gb >= 12.0 else 1500
                self._int8_gpu_limit = 15000 if vram_gb >= 12.0 else 6000
            except Exception:
                pass

    def _get_sorted_null(self, null_tensor: torch.Tensor) -> torch.Tensor:
        key = id(null_tensor)
        cached = self._null_sorted_cache.get(key)
        if cached is None:
            cached = torch.sort(null_tensor.float()).values.contiguous()
            self._null_sorted_cache[key] = cached
        return cached

    def _prepare_query_vectors(self, parsed: ParsedQuery) -> Tuple[
        Optional[torch.Tensor], Optional[Tuple[float, float, torch.Tensor]], List[Dict[str, object]]
    ]:
        e_A = self.extractor.encode_text([parsed.A])[0] if parsed.A else None
        a_stats = (
            self.ref_bank.compute_cls_stats(parsed.A, e_A, blend_mean_max=True)
            if (parsed.A and e_A is not None)
            else None
        )

        constraint_vecs: List[Dict[str, object]] = []
        for c in parsed.constraints:
            b_low = c.B_k.lower().strip()
            if (not self.cfg.strict_primary_concept) or (b_low in MORPHOLOGICAL_LEX_EXPANSION) or b_low.startswith("un"):
                eval_lex = list(c.E_lex)
            else:
                eval_lex = [c.B_k]

            e_lex_embs = self.extractor.encode_text(eval_lex)
            base_c_keep = list(self.extractor.encode_text(c.C_keep)) if c.C_keep else []
            r_vecs = []
            for e_b in e_lex_embs:
                c_keep_for_b = list(base_c_keep)
                if self.cfg.auto_context_orthogonal and e_A is not None:
                    cos_ba = float(
                        torch.dot(
                            F.normalize(e_b.float().view(-1), dim=0),
                            F.normalize(e_A.float().view(-1), dim=0),
                        ).item()
                    )
                    if cos_ba < 0.90:
                        c_keep_for_b.append(e_A)
                r_vecs.append(compute_protected_residual(e_b, c_keep_for_b, self.cfg.residual_norm_min))

            cls_stats_list = []
            cls_null_list = []
            frame_max_nulls = []
            for r_b, b_str in zip(r_vecs, eval_lex):
                mu_c, sig_c, null_c = self.ref_bank.compute_cls_stats(b_str, r_b)
                cls_stats_list.append((mu_c, sig_c))
                cls_null_list.append(null_c)
                frame_max_nulls.append(
                    self.ref_bank.compute_patch_frame_max_null(
                        b_str, r_b, use_naclip=self.cfg.naclip_spatial_smooth
                    )
                )

            h_entries: List[Dict[str, object]] = []
            for h_str in c.H_k[:2]:
                h_e = self.extractor.encode_text([h_str])[0]
                h_mu, h_sig, h_null = self.ref_bank.compute_cls_stats(h_str, h_e)
                h_p_stats = self.ref_bank.compute_patch_anchor_stats(h_str, h_e, self.cfg.mad_eps)
                h_entries.append({
                    "emb": h_e,
                    "cls_stats": (h_mu, h_sig),
                    "cls_null": h_null,
                    "cls_null_sorted": self._get_sorted_null(h_null),
                    "patch_stats": h_p_stats,
                })
            h_emb = h_entries[0]["emb"] if h_entries else None
            h_cls_stats = h_entries[0]["cls_stats"] if h_entries else None
            h_cls_null = h_entries[0]["cls_null"] if h_entries else None
            h_patch_stats = h_entries[0]["patch_stats"] if h_entries else None

            lb_vecs = []
            lb_stats = []
            lb_nulls = []
            if self.lb_text_encoder is not None and c.scope_k != "static_frame":
                lb_embs = self.lb_text_encoder.encode_text(eval_lex)
                for b_str, lb_e in zip(eval_lex, lb_embs):
                    mu_lb, sig_lb, null_lb = self.ref_bank.compute_lb_stats(b_str, lb_e)
                    lb_vecs.append(lb_e)
                    lb_stats.append((mu_lb, sig_lb))
                    lb_nulls.append(null_lb)

            constraint_vecs.append({
                "eval_lex": eval_lex,
                "e_lex_embs": e_lex_embs,
                "r_vecs": r_vecs,
                "cls_stats": cls_stats_list,
                "cls_nulls": cls_null_list,
                "cls_nulls_sorted": [self._get_sorted_null(n) for n in cls_null_list],
                "frame_max_nulls": frame_max_nulls,
                "frame_max_nulls_sorted": [self._get_sorted_null(n) for n in frame_max_nulls],
                "h_entries": h_entries,
                "h_emb": h_emb,
                "h_cls_stats": h_cls_stats,
                "h_cls_null": h_cls_null,
                "h_cls_null_sorted": h_entries[0]["cls_null_sorted"] if h_entries else None,
                "h_patch_stats": h_patch_stats,
                "lb_vecs": lb_vecs,
                "lb_stats": lb_stats,
                "lb_nulls": lb_nulls,
                "lb_nulls_sorted": [self._get_sorted_null(n) for n in lb_nulls],
            })
        return e_A, a_stats, constraint_vecs

    def _ensure_frame_features(self, frame: FrameItem) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """Return (cls_feats_dev, patch_feats_dev, vor_mask) for a single frame."""
        dev = self.extractor.device
        fkey = (id(frame), frame.video_id, frame.frame_idx)
        if frame.patch_feats is not None and frame.cls_feats is not None and frame.vor_mask is not None:
            cls_feats = frame.cls_feats.to(dev)
            if fkey in self._patch_gpu_cache:
                patch_feats = self._patch_gpu_cache[fkey]
                self._patch_gpu_cache.move_to_end(fkey)
            else:
                patch_feats = frame.patch_feats.to(dev)
                if patch_feats.device.type == "cuda":
                    self._patch_gpu_cache[fkey] = patch_feats
                    while len(self._patch_gpu_cache) > self._patch_gpu_limit:
                        self._patch_gpu_cache.popitem(last=False)
            return cls_feats, patch_feats, frame.vor_mask

        if frame.patch_q is not None and frame.patch_scale is not None and frame.cls_feats is not None and frame.vor_mask is not None:
            cls_feats = frame.cls_feats.to(dev)
            if fkey in self._int8_gpu_cache:
                pq_g, ps_g, _ = self._int8_gpu_cache[fkey]
                self._int8_gpu_cache.move_to_end(fkey)
            else:
                pq_g = frame.patch_q.to(dev)
                ps_g = frame.patch_scale.to(dev)
                vt_g = torch.from_numpy(frame.vor_mask).to(dev)
                if pq_g.device.type == "cuda":
                    self._int8_gpu_cache[fkey] = (pq_g, ps_g, vt_g)
                    while len(self._int8_gpu_cache) > self._int8_gpu_limit:
                        self._int8_gpu_cache.popitem(last=False)
            patch_feats = dequantize_int8(pq_g, ps_g)
            return cls_feats, patch_feats, frame.vor_mask

        assert frame.image is not None
        w, h = frame.image.size
        tiles, centers = extract_tiles(
            frame.image,
            tile_size=self.cfg.tile_input_size,
            single_thresh=self.cfg.aspect_single_threshold,
            min_overlap=self.cfg.tile_overlap_min,
        )
        cls_feats, patch_feats = self.extractor.extract_tiles(tiles)
        vor_mask = compute_voronoi_mask(w, h, centers, self.cfg.patch_grid_size)
        frame.cls_feats = cls_feats.cpu()
        frame.patch_feats = patch_feats.cpu()
        frame.vor_mask = vor_mask
        if patch_feats.device.type == "cuda":
            self._patch_gpu_cache[fkey] = patch_feats
            while len(self._patch_gpu_cache) > self._patch_gpu_limit:
                self._patch_gpu_cache.popitem(last=False)
        return cls_feats, patch_feats, vor_mask

    def score_single_frame_stage2(
        self,
        frame: FrameItem,
        parsed: ParsedQuery,
        e_A: Optional[torch.Tensor],
        a_stats: Optional[Tuple[float, float, torch.Tensor]],
        constraint_vecs: List[Dict[str, object]],
        motion_scale: float = 0.5,
    ) -> Tuple[float, float, float, float]:
        """
        Run Stage 2 ClearCLIP + Calibration + Noisy-OR on a single frame.
        Returns: (S(I_t), V_total(I_t), p_A_cls, z_A_cls).
        """
        cls_feats, patch_feats, vor_mask = self._ensure_frame_features(frame)
        if frame._vor_t is None or frame._vor_t.device != patch_feats.device:
            frame._vor_t = torch.from_numpy(vor_mask).to(patch_feats.device)
        vor_t = frame._vor_t

        p_a_cls = 1.0
        z_a_cls = 0.0
        if parsed.A and e_A is not None and a_stats is not None:
            mu_a, sig_a, null_a = a_stats
            cls_f32 = cls_feats.float()
            e_a_f32 = e_A.float().view(-1)
            s_max_a = float(torch.matmul(cls_f32, e_a_f32).max().item())
            s_mean_a = float(torch.dot(F.normalize(cls_f32.mean(dim=0), dim=-1), e_a_f32).item())
            sim_a = 0.5 * s_mean_a + 0.5 * s_max_a
            p_a_cls = CalibrationRefBank.empirical_p_value(sim_a, null_a)
            z_a_cls = (sim_a - mu_a) / sig_a

        v_list: List[float] = []
        min_p_eff_all = 1.0

        for c, c_info in zip(parsed.constraints, constraint_vecs):
            l_k = len(c_info.get("eval_lex", c.E_lex))
            active_mask = None
            subject_absent = False
            use_cls_fallback = False

            h_entries = c_info.get("h_entries") or []
            if h_entries:
                for h_ent in h_entries:
                    med_h, mad_h = h_ent["patch_stats"]
                    m_cur = compute_anchor_voronoi_mask(
                        patch_feats,
                        h_ent["emb"],
                        med_h,
                        mad_h,
                        vor_mask,
                        c.rel_k,
                        self.cfg,
                        vor_t=vor_t,
                    )
                    active_mask = m_cur if active_mask is None else (active_mask | m_cur)
                if int(active_mask.sum().item()) == 0:
                    p_h_cls = 1.0
                    for h_ent in h_entries:
                        h_sim_cls = float(
                            torch.matmul(cls_feats.float(), h_ent["emb"].float().view(-1)).max().item()
                        )
                        p_h_cur = CalibrationRefBank.empirical_p_value(h_sim_cls, h_ent["cls_null"])
                        p_h_cls = min(p_h_cls, p_h_cur)
                    if p_h_cls < self.cfg.fallback_cls_p_thresh:
                        use_cls_fallback = True
                    else:
                        subject_absent = True

            if subject_absent:
                v_list.append(0.0)
                continue

            p_eff_list: List[float] = []
            p_min_list: List[float] = []

            for b_idx in range(l_k):
                # Static branch (always computed; also serves as fallback if LanguageBind is not attached)
                has_lb = (
                    frame.lb_feat is not None
                    and bool(c_info["lb_vecs"])
                    and bool(c_info["lb_nulls"])
                )
                p_stat = 1.0
                n_neg_stat = int(c_info["frame_max_nulls"][b_idx].numel())
                p_min_stat = l_k / (1.0 + n_neg_stat)
                if c.scope_k in ("static_frame", "hybrid_AND", "hybrid_OR") or not has_lb:
                    if use_cls_fallback:
                        r_b = c_info["r_vecs"][b_idx]
                        s_cls = float(torch.matmul(cls_feats.float(), r_b).max().item())
                        p_raw = CalibrationRefBank.empirical_p_value(s_cls, c_info["cls_nulls"][b_idx])
                        n_neg_stat = int(c_info["cls_nulls"][b_idx].numel())
                        p_stat = min(1.0, l_k * p_raw)
                        p_min_stat = l_k / (1.0 + n_neg_stat)
                    elif self.cfg.dual_scale_global_cls and not h_entries:
                        # Fisher Dual-Scale Agreement (NACLIP-smoothed Spatial Patch * [CLS]) for unanchored global scenes
                        r_b = c_info["r_vecs"][b_idx]
                        s_star, _ = evaluate_smoothed_1x1_max(
                            patch_feats,
                            r_b,
                            active_mask,
                            vor_mask,
                            vor_t=vor_t,
                            use_naclip=self.cfg.naclip_spatial_smooth,
                        )
                        p_patch = (
                            1.0
                            if s_star is None
                            else CalibrationRefBank.empirical_p_value(s_star, c_info["frame_max_nulls"][b_idx])
                        )
                        s_cls = float(torch.matmul(cls_feats.float(), r_b).max().item())
                        p_cls = CalibrationRefBank.empirical_p_value(s_cls, c_info["cls_nulls"][b_idx])
                        n_neg_cls = int(c_info["cls_nulls"][b_idx].numel())
                        p_stat = min(1.0, l_k * math.sqrt(max(1e-12, p_patch * p_cls)))
                        p_min_stat = min(1.0, l_k / math.sqrt((1.0 + n_neg_stat) * (1.0 + n_neg_cls)))
                    else:
                        r_b = c_info["r_vecs"][b_idx]
                        s_star, _ = evaluate_smoothed_1x1_max(
                            patch_feats,
                            r_b,
                            active_mask,
                            vor_mask,
                            vor_t=vor_t,
                            use_naclip=self.cfg.naclip_spatial_smooth,
                        )
                        if s_star is None:
                            p_raw = 1.0
                        else:
                            p_raw = CalibrationRefBank.empirical_p_value(
                                s_star, c_info["frame_max_nulls"][b_idx]
                            )
                        p_stat = min(1.0, l_k * p_raw)
                        p_min_stat = l_k / (1.0 + n_neg_stat)

                # Dynamic branch
                p_dyn = 1.0
                n_neg_dyn = n_neg_stat
                if c.scope_k in ("micro_temporal", "hybrid_AND", "hybrid_OR") and has_lb:
                    lb_e = c_info["lb_vecs"][b_idx]
                    s_lb = float(torch.dot(frame.lb_feat.float().view(-1), lb_e.float().view(-1)).item())
                    p_raw_dyn = CalibrationRefBank.empirical_p_value(s_lb, c_info["lb_nulls"][b_idx])
                    n_neg_dyn = int(c_info["lb_nulls"][b_idx].numel())
                    p_dyn = min(1.0, l_k * p_raw_dyn)

                if c.scope_k == "static_frame" or not has_lb:
                    p_eff = p_stat
                    p_min = p_min_stat
                elif c.scope_k == "micro_temporal":
                    p_eff = p_dyn
                    p_min = l_k / (1.0 + n_neg_dyn)
                elif c.scope_k == "hybrid_AND":
                    p_eff = max(p_stat, p_dyn)
                    p_min = max(p_min_stat, l_k / (1.0 + n_neg_dyn))
                else:  # hybrid_OR
                    p_eff = min(1.0, 2.0 * min(p_stat, p_dyn))
                    p_min = min(1.0, 2.0 * min(p_min_stat, l_k / (1.0 + n_neg_dyn)))

                p_eff_list.append(p_eff)
                p_min_list.append(p_min)
                min_p_eff_all = min(min_p_eff_all, p_eff)

            v_k = compute_constraint_violation(p_eff_list, p_min_list, self.cfg.tau_p)
            if c.scope_k == "micro_temporal" and not has_lb:
                v_k *= motion_scale
            v_list.append(v_k)

        if parsed.A:
            z_clamped = max(-5.0, float(z_a_cls))
            s_pos = float(0.20 * z_clamped)
        else:
            if min_p_eff_all > self.cfg.tau_p:
                s_pos = float(min(0.80, 0.35 + 0.5 * min_p_eff_all))
            else:
                s_pos = float(min_p_eff_all)
        score, v_total = score_frame_stage2(s_pos, v_list, self.cfg)
        return score, v_total, p_a_cls, z_a_cls

    @torch.inference_mode()
    def score_frames_stage2_batch(
        self,
        frame_indices: List[int],
        frames: List[FrameItem],
        parsed: ParsedQuery,
        e_A: Optional[torch.Tensor],
        a_stats: Optional[Tuple[float, float, torch.Tensor]],
        constraint_vecs: List[Dict[str, object]],
        batch_size: int = 128,
        motion_scale_per_frame: Optional[List[float]] = None,
    ) -> Tuple[List[float], List[float], List[float], List[float]]:
        """
        Vectorized batched Stage 2 ClearCLIP + Calibration + Noisy-OR across selected frames.
        Eliminates per-frame Python loops & CUDA .item() sync stalls while staying exact.
        """
        n_total = len(frame_indices)
        if n_total == 0:
            return [], [], [], []

        dev = self.extractor.device
        # Materialize any lazy image-only frames once before batching
        for idx in frame_indices:
            f = frames[idx]
            if f.cls_feats is None or f.vor_mask is None or (f.patch_q is None and f.patch_feats is None):
                self._ensure_frame_features(f)

        out_scores: List[float] = [0.0] * n_total
        out_vtots: List[float] = [0.0] * n_total
        out_pas: List[float] = [1.0] * n_total
        out_zas: List[float] = [0.0] * n_total

        null_a_sorted = self._get_sorted_null(a_stats[2]) if (a_stats is not None) else None

        for start in range(0, n_total, batch_size):
            sub_idxs = frame_indices[start : start + batch_size]
            bsz = len(sub_idxs)
            sub_frames = [frames[i] for i in sub_idxs]
            t_max = max(int(f.cls_feats.shape[0]) for f in sub_frames)
            gh, gw, d_dim = (
                int(sub_frames[0].vor_mask.shape[1]),
                int(sub_frames[0].vor_mask.shape[2]),
                int(sub_frames[0].cls_feats.shape[-1]),
            )

            cls_pad = torch.zeros((bsz, t_max, d_dim), dtype=torch.float32, device=dev)
            cls_valid = torch.zeros((bsz, t_max), dtype=torch.bool, device=dev)
            patch_pad = torch.zeros((bsz, t_max, gh, gw, d_dim), dtype=torch.float32, device=dev)
            vor_pad = torch.zeros((bsz, t_max, gh, gw), dtype=torch.bool, device=dev)

            for bi, f in enumerate(sub_frames):
                nt = int(f.cls_feats.shape[0])
                cls_pad[bi, :nt] = f.cls_feats.to(dev, dtype=torch.float32)
                cls_valid[bi, :nt] = True
                fkey = (id(f), f.video_id, f.frame_idx)
                if f.patch_q is not None and f.patch_scale is not None:
                    if fkey in self._int8_gpu_cache:
                        pq_g, ps_g, vt_g = self._int8_gpu_cache[fkey]
                        self._int8_gpu_cache.move_to_end(fkey)
                    else:
                        pq_g = f.patch_q.to(dev)
                        ps_g = f.patch_scale.to(dev)
                        vt_g = torch.from_numpy(f.vor_mask).to(dev)
                        if pq_g.device.type == "cuda":
                            self._int8_gpu_cache[fkey] = (pq_g, ps_g, vt_g)
                            while len(self._int8_gpu_cache) > self._int8_gpu_limit:
                                self._int8_gpu_cache.popitem(last=False)
                    patch_pad[bi, :nt] = dequantize_int8(pq_g, ps_g)
                    vor_pad[bi, :nt] = vt_g
                else:
                    if fkey in self._patch_gpu_cache:
                        pf_g = self._patch_gpu_cache[fkey]
                        self._patch_gpu_cache.move_to_end(fkey)
                    else:
                        pf_g = f.patch_feats.to(dev)
                        if pf_g.device.type == "cuda":
                            self._patch_gpu_cache[fkey] = pf_g
                            while len(self._patch_gpu_cache) > self._patch_gpu_limit:
                                self._patch_gpu_cache.popitem(last=False)
                    patch_pad[bi, :nt] = pf_g.float()
                    if f._vor_t is None or f._vor_t.device != dev:
                        f._vor_t = torch.from_numpy(f.vor_mask).to(dev)
                    vor_pad[bi, :nt] = f._vor_t

            p_a_t = torch.ones((bsz,), dtype=torch.float32, device=dev)
            z_a_t = torch.zeros((bsz,), dtype=torch.float32, device=dev)
            if parsed.A and e_A is not None and a_stats is not None:
                mu_a, sig_a, _ = a_stats
                e_a_f32 = e_A.to(dev, dtype=torch.float32).view(-1)
                sims_a = torch.matmul(cls_pad, e_a_f32).masked_fill(~cls_valid, -1e4)
                s_max_a = sims_a.max(dim=1).values
                mean_cls = (cls_pad * cls_valid.unsqueeze(-1)).sum(dim=1) / cls_valid.sum(dim=1, keepdim=True).clamp(min=1)
                s_mean_a = torch.matmul(F.normalize(mean_cls, dim=-1), e_a_f32)
                sim_a = 0.5 * s_mean_a + 0.5 * s_max_a
                p_a_t = CalibrationRefBank.empirical_p_values_batch(sim_a, null_a_sorted)
                z_a_t = (sim_a - mu_a) / sig_a

            prod_clean = torch.ones((bsz,), dtype=torch.float32, device=dev)
            min_p_eff_all = torch.ones((bsz,), dtype=torch.float32, device=dev)
            p_all = t_max * gh * gw
            vor_flat = vor_pad.reshape(bsz, p_all)
            has_lb_vec = torch.tensor(
                [f.lb_feat is not None for f in sub_frames], dtype=torch.bool, device=dev
            )
            lb_batch = (
                torch.stack(
                    [f.lb_feat.float().view(-1) if f.lb_feat is not None else torch.zeros(1) for f in sub_frames],
                    dim=0,
                ).to(dev)
                if has_lb_vec.all()
                else None
            )

            for c, c_info in zip(parsed.constraints, constraint_vecs):
                l_k = len(c_info.get("eval_lex", c.E_lex))
                active_mask: Optional[torch.Tensor] = None
                subject_absent = torch.zeros((bsz,), dtype=torch.bool, device=dev)
                use_cls_fb = torch.zeros((bsz,), dtype=torch.bool, device=dev)

                h_entries = c_info.get("h_entries") or []
                if h_entries:
                    for h_ent in h_entries:
                        med_h, mad_h = h_ent["patch_stats"]
                        h_vec = h_ent["emb"].to(dev, dtype=torch.float32).view(-1)
                        m_h = torch.matmul(patch_pad, h_vec)
                        z_h = (m_h - med_h) / (1.4826 * mad_h + self.cfg.mad_eps)
                        m_norm = torch.sigmoid(self.cfg.mask_sigmoid_temp * (z_h - self.cfg.mask_z_shift))
                        if c.rel_k in ("co_object", "garment_attr"):
                            m_dil = dilate_4_neighbor_soft(
                                m_norm.reshape(bsz * t_max, gh, gw),
                                weight=self.cfg.dilation_weight,
                                steps=self.cfg.dilation_steps,
                            ).reshape(bsz, t_max, gh, gw)
                        else:
                            m_dil = m_norm
                        m_cur = (m_dil >= self.cfg.mask_threshold) & vor_pad
                        active_mask = m_cur if active_mask is None else (active_mask | m_cur)
                    m_act_h = active_mask.sum(dim=(1, 2, 3))
                    zero_h = m_act_h == 0
                    if zero_h.any():
                        p_h_cls = torch.ones((bsz,), dtype=torch.float32, device=dev)
                        for h_ent in h_entries:
                            h_vec = h_ent["emb"].to(dev, dtype=torch.float32).view(-1)
                            h_cls = torch.matmul(cls_pad, h_vec).masked_fill(~cls_valid, -1e4).max(dim=1).values
                            p_h_cur = CalibrationRefBank.empirical_p_values_batch(
                                h_cls, h_ent["cls_null_sorted"]
                            )
                            p_h_cls = torch.minimum(p_h_cls, p_h_cur)
                        use_cls_fb = zero_h & (p_h_cls < self.cfg.fallback_cls_p_thresh)
                        subject_absent = zero_h & ~use_cls_fb

                omega_flat = vor_flat if active_mask is None else (active_mask.reshape(bsz, p_all) & vor_flat)
                m_act = omega_flat.sum(dim=1)
                has_lb = bool(has_lb_vec.all().item()) and bool(c_info["lb_vecs"]) and bool(c_info["lb_nulls"])

                v_k = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                for b_idx in range(l_k):
                    r_b = c_info["r_vecs"][b_idx].to(dev, dtype=torch.float32).view(-1)
                    n_neg_patch = int(c_info["frame_max_nulls"][b_idx].numel())
                    n_neg_cls = int(c_info["cls_nulls"][b_idx].numel())
                    p_min_patch = l_k / (1.0 + n_neg_patch)
                    p_min_cls = l_k / (1.0 + n_neg_cls)

                    p_stat = torch.ones((bsz,), dtype=torch.float32, device=dev)
                    p_min_stat = torch.full((bsz,), p_min_patch, dtype=torch.float32, device=dev)

                    if c.scope_k in ("static_frame", "hybrid_AND", "hybrid_OR") or not has_lb:
                        sims_raw = torch.matmul(patch_pad, r_b).reshape(bsz, t_max, gh, gw)
                        if self.cfg.naclip_spatial_smooth:
                            sims_sm = smooth_naclip_grid(sims_raw, vor_pad)
                        else:
                            sims_sm = sims_raw
                        sims_b = sims_sm.reshape(bsz, p_all).masked_fill(~omega_flat, -1e4)
                        if p_all >= 2:
                            top2 = torch.topk(sims_b, k=2, dim=1).values
                            s_star = torch.where(m_act >= 2, 0.5 * top2[:, 0] + 0.5 * top2[:, 1], top2[:, 0])
                        else:
                            s_star = sims_b[:, 0]
                        p_patch_raw = CalibrationRefBank.empirical_p_values_batch(
                            s_star, c_info["frame_max_nulls_sorted"][b_idx]
                        )
                        p_patch_raw = torch.where(m_act > 0, p_patch_raw, torch.ones_like(p_patch_raw))
                        p_patch_scaled = (l_k * p_patch_raw).clamp(max=1.0)

                        if use_cls_fb.any() or (self.cfg.dual_scale_global_cls and not h_entries):
                            s_cls_b = torch.matmul(cls_pad, r_b).masked_fill(~cls_valid, -1e4).max(dim=1).values
                            p_cls_raw = CalibrationRefBank.empirical_p_values_batch(
                                s_cls_b, c_info["cls_nulls_sorted"][b_idx]
                            )
                            p_cls_scaled = (l_k * p_cls_raw).clamp(max=1.0)
                        else:
                            p_cls_scaled = torch.ones((bsz,), dtype=torch.float32, device=dev)

                        if self.cfg.dual_scale_global_cls and not h_entries:
                            p_dual = (l_k * torch.sqrt((p_patch_raw * p_cls_raw).clamp(min=1e-12))).clamp(max=1.0)
                            p_stat = torch.where(use_cls_fb, p_cls_scaled, p_dual)
                            p_min_dual = min(1.0, l_k / math.sqrt((1.0 + n_neg_patch) * (1.0 + n_neg_cls)))
                            p_min_stat = torch.where(use_cls_fb, torch.full_like(p_min_stat, p_min_cls), torch.full_like(p_min_stat, p_min_dual))
                        else:
                            p_stat = torch.where(use_cls_fb, p_cls_scaled, p_patch_scaled)
                            p_min_stat = torch.where(use_cls_fb, torch.full_like(p_min_stat, p_min_cls), p_min_stat)

                    p_dyn = torch.ones((bsz,), dtype=torch.float32, device=dev)
                    p_min_dyn = p_min_patch
                    if c.scope_k in ("micro_temporal", "hybrid_AND", "hybrid_OR") and has_lb and lb_batch is not None:
                        lb_e = c_info["lb_vecs"][b_idx].to(dev, dtype=torch.float32).view(-1)
                        s_lb = torch.matmul(lb_batch, lb_e)
                        p_raw_dyn = CalibrationRefBank.empirical_p_values_batch(
                            s_lb, c_info["lb_nulls_sorted"][b_idx]
                        )
                        n_neg_dyn = int(c_info["lb_nulls"][b_idx].numel())
                        p_dyn = (l_k * p_raw_dyn).clamp(max=1.0)
                        p_min_dyn = l_k / (1.0 + n_neg_dyn)

                    if c.scope_k == "static_frame" or not has_lb:
                        p_eff = p_stat
                        p_min = p_min_stat
                    elif c.scope_k == "micro_temporal":
                        p_eff = p_dyn
                        p_min = torch.full((bsz,), p_min_dyn, dtype=torch.float32, device=dev)
                    elif c.scope_k == "hybrid_AND":
                        p_eff = torch.maximum(p_stat, p_dyn)
                        p_min = torch.maximum(p_min_stat, torch.full((bsz,), p_min_dyn, dtype=torch.float32, device=dev))
                    else:
                        p_eff = (2.0 * torch.minimum(p_stat, p_dyn)).clamp(max=1.0)
                        p_min = (2.0 * torch.minimum(p_min_stat, torch.full((bsz,), p_min_dyn, dtype=torch.float32, device=dev))).clamp(max=1.0)

                    min_p_eff_all = torch.where(~subject_absent, torch.minimum(min_p_eff_all, p_eff), min_p_eff_all)
                    tau_eff = torch.clamp(1.5 * p_min, min=self.cfg.tau_p)
                    denom = (tau_eff - p_min).clamp(min=1e-8)
                    ratio = ((tau_eff - p_eff) / denom).clamp(min=0.0, max=1.0)
                    v_k = torch.maximum(v_k, ratio * ratio)

                if c.scope_k == "micro_temporal" and not has_lb:
                    if motion_scale_per_frame is not None:
                        m_scale_t = torch.tensor(
                            motion_scale_per_frame[start : start + bsz], dtype=torch.float32, device=dev
                        )
                        v_k = v_k * m_scale_t
                    else:
                        v_k = 0.5 * v_k
                v_k = torch.where(subject_absent, torch.zeros_like(v_k), v_k)
                prod_clean = prod_clean * (1.0 - v_k.clamp(min=0.0, max=1.0))

            v_tot_t = (1.0 - prod_clean).clamp(min=0.0, max=1.0)
            if parsed.A:
                s_pos_t = 0.20 * z_a_t.clamp(min=-5.0)
            else:
                s_pos_t = torch.where(
                    min_p_eff_all > self.cfg.tau_p,
                    (0.35 + 0.5 * min_p_eff_all).clamp(max=0.80),
                    min_p_eff_all,
                )
            sc_t = s_pos_t - self.cfg.lambda_penalty * v_tot_t

            sc_cpu = sc_t.cpu().tolist()
            v_cpu = v_tot_t.cpu().tolist()
            pa_cpu = p_a_t.cpu().tolist()
            za_cpu = z_a_t.cpu().tolist()
            out_scores[start : start + bsz] = sc_cpu
            out_vtots[start : start + bsz] = v_cpu
            out_pas[start : start + bsz] = pa_cpu
            out_zas[start : start + bsz] = za_cpu

        return out_scores, out_vtots, out_pas, out_zas

    def retrieve_videos(
        self,
        raw_query: str,
        frames: List[FrameItem],
        mode: str = "forall",
    ) -> Dict[str, object]:
        """Full Stage 1 -> V_eval -> Stage 2 Video Retrieval + UNSATISFIABLE flag."""
        parsed = self.decomposer.parse(raw_query)
        if parsed.is_taxonomic_conflict:
            return {"unsatisfiable": True, "reason": parsed.conflict_reason, "ranked_videos": []}

        e_A, a_stats, constraint_vecs = self._prepare_query_vectors(parsed)
        cls_all = [f.cls_feats for f in frames]
        lb_all = [f.lb_feat for f in frames]
        cache_key = (id(frames), len(frames))
        prepacked = self._cls_pack_cache.get(cache_key)
        if prepacked is None and len(frames) > 0:
            t_max = max(int(t.shape[0]) for t in cls_all)
            d_dim = int(cls_all[0].shape[-1])
            dev = self.extractor.device
            padded = torch.zeros((len(frames), t_max, d_dim), dtype=torch.float32, device=dev)
            mask = torch.zeros((len(frames), t_max), dtype=torch.bool, device=dev)
            for idx_t, feat in enumerate(cls_all):
                nt = int(feat.shape[0])
                padded[idx_t, :nt] = feat.to(dev, dtype=torch.float32)
                mask[idx_t, :nt] = True
            prepacked = (padded, mask)
            self._cls_pack_cache[cache_key] = prepacked

        s_a_cls, z_k_mat, s1_exists = stage1_rank_frames(
            cls_all, lb_all, parsed, e_A, constraint_vecs, self.cfg, prepacked_cls=prepacked
        )

        # Group frame indices by video_id
        vid_to_indices: Dict[str, List[int]] = {}
        for idx, f in enumerate(frames):
            vid_to_indices.setdefault(f.video_id, []).append(idx)

        # Stage 1 video-level ranking (temporal mean + top-1/3 pooling for Retrieval stability)
        vid_s1_scores: List[Tuple[str, float]] = []
        vid_s1_pos_map: Dict[str, float] = {}
        p_stage1 = np.maximum(0.0, z_k_mat.max(axis=1) - self.cfg.stage1_z_threshold) if z_k_mat.shape[1] > 0 else np.zeros(len(frames))
        for vid, idxs in vid_to_indices.items():
            a_vals = s_a_cls[idxs]
            k_top = min(len(a_vals), max(2, len(a_vals) // 3))
            top_k_mean = float(np.mean(np.sort(a_vals)[-k_top:]))
            s_vid_a = 0.5 * float(np.mean(a_vals)) + 0.5 * top_k_mean
            vid_s1_pos_map[vid] = s_vid_a
            if mode == "exists":
                v_s1 = float(np.max(s1_exists[idxs]))
            else:
                if parsed.A:
                    v_s1 = float(s_vid_a - self.cfg.alpha_steer * float(np.mean(p_stage1[idxs])))
                else:
                    v_s1 = float(-np.max(z_k_mat[idxs])) if z_k_mat.shape[1] > 0 else 0.0
            vid_s1_scores.append((vid, v_s1))

        vid_s1_scores.sort(key=lambda x: x[1], reverse=True)
        top_vids = [v for v, _ in vid_s1_scores[: self.cfg.top_m_videos]]

        # Collect all selected frames across top_vids and run Stage 2 in one vectorized pass
        vid_v_eval: List[Tuple[str, List[int]]] = []
        flat_frame_idxs: List[int] = []
        motion_scales: Optional[List[float]] = [] if self.cfg.temporal_motion_guard else None
        for vid in top_vids:
            v_eval_idxs = select_v_eval_for_video(
                vid_to_indices[vid],
                s_a_cls,
                z_k_mat,
                s1_exists,
                bool(parsed.A),
                mode=mode,
                max_frames=self.cfg.v_eval_per_video,
            )
            vid_v_eval.append((vid, v_eval_idxs))
            flat_frame_idxs.extend(v_eval_idxs)
            if motion_scales is not None:
                # Temporal Motion Proxy: static images/slideshows have ~0 frame-to-frame change
                vid_f_idxs = sorted(vid_to_indices[vid], key=lambda idx_f: frames[idx_f].timestamp)
                m_scale = 0.25
                if len(vid_f_idxs) >= 2:
                    f_embs = [
                        F.normalize(frames[idx_f].cls_feats.float().mean(dim=0), dim=-1)
                        for idx_f in vid_f_idxs
                        if frames[idx_f].cls_feats is not None
                    ]
                    if len(f_embs) >= 2:
                        deltas = [
                            1.0 - float(torch.dot(f_embs[j], f_embs[j - 1]).item())
                            for j in range(1, len(f_embs))
                        ]
                        mean_delta = sum(deltas) / len(deltas)
                        m_scale = 0.25 if mean_delta < self.cfg.temporal_static_delta_thresh else 0.50
                motion_scales.extend([m_scale] * len(v_eval_idxs))

        sc_all, vt_all, pa_all, za_all = self.score_frames_stage2_batch(
            flat_frame_idxs,
            frames,
            parsed,
            e_A,
            a_stats,
            constraint_vecs,
            motion_scale_per_frame=motion_scales,
        )

        ranked_videos = []
        pool_p_a, pool_z_a, pool_v_max = [], [], []
        offset = 0
        for vid, v_eval_idxs in vid_v_eval:
            cnt = len(v_eval_idxs)
            sc_slice = sc_all[offset : offset + cnt]
            v_tot_list = vt_all[offset : offset + cnt]
            p_a_list = pa_all[offset : offset + cnt]
            z_a_list = za_all[offset : offset + cnt]
            offset += cnt

            s_pos_list = [sc + self.cfg.lambda_penalty * vt for sc, vt in zip(sc_slice, v_tot_list)]

            s_vid_pos_override = None
            if parsed.A and a_stats is not None and mode == "forall":
                mu_a, sig_a, _ = a_stats
                z_a_vid = max(-5.0, float((vid_s1_pos_map[vid] - mu_a) / sig_a))
                s_vid_pos_override = float(0.20 * z_a_vid)

            vid_score = aggregate_video_score(
                s_pos_list,
                v_tot_list,
                bool(parsed.A),
                mode=mode,
                lambda_penalty=self.cfg.lambda_penalty,
                s_vid_pos_override=s_vid_pos_override,
            )
            ranked_videos.append((vid, vid_score))
            pool_p_a.append(min(p_a_list))
            pool_z_a.append(max(z_a_list))
            pool_v_max.append(max(v_tot_list))

        ranked_videos.sort(key=lambda x: x[1], reverse=True)
        unsat = check_unsatisfiable(bool(parsed.A), pool_p_a, pool_z_a, pool_v_max, self.cfg)
        return {
            "unsatisfiable": unsat,
            "parsed": parsed,
            "ranked_videos": ranked_videos,
            "stage1_ranked_videos": vid_s1_scores,
        }
