"""End-to-End MACE-VR 2.0-Frame Pipeline for Image and Video Logical Retrieval."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .calibration_bank import CalibrationRefBank
from .clearclip_extractor import ClearCLIPExtractor
from .config import MACEConfig, ParsedQuery
from .method1_decomposer import QueryDecomposer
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
from .spatial_grounding import compute_anchor_voronoi_mask, evaluate_raw_1x1_max
from .tiling_voronoi import compute_voronoi_mask, extract_tiles


@dataclass
class FrameItem:
    video_id: str
    frame_idx: int
    timestamp: float
    image: Optional[Image.Image] = None
    cls_feats: Optional[torch.Tensor] = None    # (N_tile, D)
    patch_feats: Optional[torch.Tensor] = None  # (N_tile, 14, 14, D) cached on CPU fp16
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
        self._patch_gpu_cache: "OrderedDict[int, torch.Tensor]" = OrderedDict()
        self._patch_gpu_limit = 1500
        if torch.cuda.is_available():
            try:
                vram_gb = torch.cuda.get_device_properties(self.extractor.device).total_memory / (1024 ** 3)
                self._patch_gpu_limit = 4500 if vram_gb >= 12.0 else 1500
            except Exception:
                pass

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
            e_lex_embs = self.extractor.encode_text(c.E_lex)
            c_keep_embs = list(self.extractor.encode_text(c.C_keep)) if c.C_keep else []
            r_vecs = [compute_protected_residual(e_b, c_keep_embs, self.cfg.residual_norm_min) for e_b in e_lex_embs]

            cls_stats_list = []
            cls_null_list = []
            frame_max_nulls = []
            for r_b, b_str in zip(r_vecs, c.E_lex):
                mu_c, sig_c, null_c = self.ref_bank.compute_cls_stats(b_str, r_b)
                cls_stats_list.append((mu_c, sig_c))
                cls_null_list.append(null_c)
                frame_max_nulls.append(self.ref_bank.compute_patch_frame_max_null(b_str, r_b))

            h_emb = None
            h_cls_stats = None
            h_cls_null = None
            h_patch_stats = None
            if c.H_k:
                h_str = c.H_k[0]
                h_emb = self.extractor.encode_text([h_str])[0]
                h_mu, h_sig, h_null = self.ref_bank.compute_cls_stats(h_str, h_emb)
                h_cls_stats = (h_mu, h_sig)
                h_cls_null = h_null
                h_patch_stats = self.ref_bank.compute_patch_anchor_stats(h_str, h_emb, self.cfg.mad_eps)

            lb_vecs = []
            lb_stats = []
            lb_nulls = []
            if self.lb_text_encoder is not None and c.scope_k != "static_frame":
                lb_embs = self.lb_text_encoder.encode_text(c.E_lex)
                for b_str, lb_e in zip(c.E_lex, lb_embs):
                    mu_lb, sig_lb, null_lb = self.ref_bank.compute_lb_stats(b_str, lb_e)
                    lb_vecs.append(lb_e)
                    lb_stats.append((mu_lb, sig_lb))
                    lb_nulls.append(null_lb)

            constraint_vecs.append({
                "e_lex_embs": e_lex_embs,
                "r_vecs": r_vecs,
                "cls_stats": cls_stats_list,
                "cls_nulls": cls_null_list,
                "frame_max_nulls": frame_max_nulls,
                "h_emb": h_emb,
                "h_cls_stats": h_cls_stats,
                "h_cls_null": h_cls_null,
                "h_patch_stats": h_patch_stats,
                "lb_vecs": lb_vecs,
                "lb_stats": lb_stats,
                "lb_nulls": lb_nulls,
            })
        return e_A, a_stats, constraint_vecs

    def score_single_frame_stage2(
        self,
        frame: FrameItem,
        parsed: ParsedQuery,
        e_A: Optional[torch.Tensor],
        a_stats: Optional[Tuple[float, float, torch.Tensor]],
        constraint_vecs: List[Dict[str, object]],
    ) -> Tuple[float, float, float, float]:
        """
        Run Stage 2 ClearCLIP + Calibration + Noisy-OR on a single frame.
        Returns: (S(I_t), V_total(I_t), p_A_cls, z_A_cls).
        """
        dev = self.extractor.device
        fid = id(frame)
        if frame.patch_feats is not None and frame.cls_feats is not None and frame.vor_mask is not None:
            cls_feats = frame.cls_feats.to(dev)
            if fid in self._patch_gpu_cache:
                patch_feats = self._patch_gpu_cache[fid]
                self._patch_gpu_cache.move_to_end(fid)
            else:
                patch_feats = frame.patch_feats.to(dev)
                if patch_feats.device.type == "cuda":
                    self._patch_gpu_cache[fid] = patch_feats
                    while len(self._patch_gpu_cache) > self._patch_gpu_limit:
                        self._patch_gpu_cache.popitem(last=False)
            vor_mask = frame.vor_mask
        else:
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
                self._patch_gpu_cache[fid] = patch_feats
                while len(self._patch_gpu_cache) > self._patch_gpu_limit:
                    self._patch_gpu_cache.popitem(last=False)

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
            l_k = len(c.E_lex)
            active_mask = None
            subject_absent = False
            use_cls_fallback = False

            if c.H_k and c_info["h_emb"] is not None:
                med_h, mad_h = c_info["h_patch_stats"]
                active_mask = compute_anchor_voronoi_mask(
                    patch_feats,
                    c_info["h_emb"],
                    med_h,
                    mad_h,
                    vor_mask,
                    c.rel_k,
                    self.cfg,
                    vor_t=vor_t,
                )
                if int(active_mask.sum().item()) == 0:
                    h_sim_cls = float(
                        torch.matmul(cls_feats.float(), c_info["h_emb"].float().view(-1)).max().item()
                    )
                    p_h_cls = CalibrationRefBank.empirical_p_value(h_sim_cls, c_info["h_cls_null"])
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
                    elif self.cfg.dual_scale_global_cls and not c.H_k:
                        # Dual-Scale Spatial (1x1 ClearCLIP) + Holistic ([CLS]) for unanchored global scenes/actions
                        r_b = c_info["r_vecs"][b_idx]
                        s_star, _ = evaluate_raw_1x1_max(patch_feats, r_b, active_mask, vor_mask, vor_t=vor_t)
                        p_patch = (
                            1.0
                            if s_star is None
                            else CalibrationRefBank.empirical_p_value(s_star, c_info["frame_max_nulls"][b_idx])
                        )
                        s_cls = float(torch.matmul(cls_feats.float(), r_b).max().item())
                        p_cls = CalibrationRefBank.empirical_p_value(s_cls, c_info["cls_nulls"][b_idx])
                        n_neg_cls = int(c_info["cls_nulls"][b_idx].numel())
                        n_neg_min = min(n_neg_stat, n_neg_cls)
                        p_stat = min(1.0, 2.0 * l_k * min(p_patch, p_cls))
                        p_min_stat = min(1.0, (2.0 * l_k) / (1.0 + n_neg_min))
                    else:
                        r_b = c_info["r_vecs"][b_idx]
                        s_star, _ = evaluate_raw_1x1_max(patch_feats, r_b, active_mask, vor_mask, vor_t=vor_t)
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
            v_list.append(v_k)

        if parsed.A:
            z_clamped = max(-3.0, min(8.0, float(z_a_cls)))
            s_pos = float(
                0.5 * torch.sigmoid(torch.tensor(0.5 * z_clamped)).item()
                + 0.22 * z_clamped
            )
        else:
            if min_p_eff_all > self.cfg.tau_p:
                s_pos = float(min(0.80, 0.35 + 0.5 * min_p_eff_all))
            else:
                s_pos = float(min_p_eff_all)
        score, v_total = score_frame_stage2(s_pos, v_list, self.cfg)
        return score, v_total, p_a_cls, z_a_cls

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

        ranked_videos = []
        pool_p_a, pool_z_a, pool_v_max = [], [], []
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
            s_pos_list, v_tot_list, p_a_list, z_a_list = [], [], [], []
            for idx in v_eval_idxs:
                sc, v_tot, p_a, z_a = self.score_single_frame_stage2(
                    frames[idx], parsed, e_A, a_stats, constraint_vecs
                )
                s_pos = sc + self.cfg.lambda_penalty * v_tot
                s_pos_list.append(s_pos)
                v_tot_list.append(v_tot)
                p_a_list.append(p_a)
                z_a_list.append(z_a)

            s_vid_pos_override = None
            if parsed.A and a_stats is not None and mode == "forall":
                mu_a, sig_a, _ = a_stats
                z_a_vid = max(-3.0, min(8.0, float((vid_s1_pos_map[vid] - mu_a) / sig_a)))
                s_vid_pos_override = float(
                    0.5 * torch.sigmoid(torch.tensor(0.5 * z_a_vid)).item() + 0.22 * z_a_vid
                )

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
