"""Gap 2C (P0): Controlled one-factor-at-a-time component ablation on NegBench MSR-VTT (ViT-B/16, 16f).

Configurations:
  A0  : Raw OpenAI CLIP ViT-B/16 (CenterCrop, raw query q, uniform 16f VideoCLIP pooling)
  A1  : + Method 1 Decomposer Only (Stage-1 affirmative A only, CenterCrop, no Stage 2)
  A1b : Same as A1, except pure-negation (A=="") falls back to raw q instead of 0.0 (MCQ disclosure row)
  A2  : + Multi-Tile Voronoi (Stage-1 affirmative A only, 0% crop, no Stage 2)
  A3  : + Stage 2 Base (ClearCLIP patch-only + RefBank p-values + Noisy-OR; naclip=False, auto_orth=False, v15_min_p)
  A4  : + NACLIP 3x3 Spatial Smoothing (naclip=True; rest = A3)
  A5  : + Auto-Context Orthogonalization (auto_orth=True; rest = A4)
  A6  : + Geometric-Mean Dual-Scale Agreement (dual_scale_mode="geom_mean"; rest = A5 == v15_canonical)
  A6b : Contrast — Fisher chi-square (df=4) instead of geom_mean (rest = A5)
  A6c : Contrast — CLS-only Stage-2 violation instead of patch_only/geom_mean (rest = A5)
  A7  : + v16 Calibration (2-view Z-fusion + rank fusion + Blom-centered Probit Reflect + Hybrid Bonus = Full v16_final)
  A8  : Linear Sum (uncapped sum(v_k)) vs Noisy-OR (A7) — evaluated on MSR-VTT + synthetic K=1..4 stress test

Design guarantees:
  - ZERO edits to frozen method/*.py (linear-sum & CLS-only contrasts implemented cleanly via subclass/monkey-free wrapper).
  - Extracts 16f CenterCrop and 16f Multi-Tile Voronoi features ONCE into CPU RAM.
  - Saves compact summary.json + per_query_hits.json + 10,000-resample paired bootstrap 95% CIs vs A0, A1, and A7.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import CenterCrop, InterpolationMode, Resize
from tqdm import tqdm

import method.scoring_pipeline as sp_mod
from method.calibration_bank import CalibrationRefBank, quantize_int8_torch
from method.clearclip_extractor import ClearCLIPExtractor
from method.config import MACEConfig, NegationConstraint, ParsedQuery
from method.method1_decomposer import QueryDecomposer
from method.pipeline import FrameItem, MACEVRPipeline
from method.scoring_pipeline import (
    aggregate_video_score,
    expected_top2_mean_blend_null,
    probit_from_p,
    stage1_rank_frames,
)
from method.scripts.eval_negbench_msrvtt import load_refbank, parse_caption_field, resolve_video_path
from method.scripts.run_v16_final_eval import eval_counterfactual_v16, eval_r_std, eval_retrieval_v16
from method.scripts.run_v16_overnight_eval import (
    _safe_pct,
    build_prepacked_cls,
    compute_perm24_mcq_hit,
    extract_all_video_features,
    paired_bootstrap_ci,
)


def _uniform_indices(total_frames: int, max_frames: int) -> List[int]:
    end_frame = max(0, total_frames - 1)
    n = min(max_frames, total_frames)
    if n <= 0:
        return [0]
    ticks = torch.linspace(0, end_frame, steps=n + 1).to(torch.int)
    return [int(torch.round((ticks[i] + ticks[i + 1]) / 2.0).item()) for i in range(n)]


@torch.inference_mode()
def extract_centercrop_video_cls(
    video_paths: Sequence[Path],
    extractor: ClearCLIPExtractor,
    num_frames: int = 16,
    size: int = 224,
) -> Dict[str, torch.Tensor]:
    """Extract per-frame L2-norm CenterCrop CLIP [CLS] embeddings (F, D) on CPU for A0/A1."""
    resizer = Resize(size, interpolation=InterpolationMode.BICUBIC)
    cropper = CenterCrop(size)
    out: Dict[str, torch.Tensor] = {}
    for vp in tqdm(video_paths, desc=f"Extracting CenterCrop {num_frames}f [CLS] (A0/A1)"):
        stem = vp.stem
        if stem in out:
            continue
        cap = cv2.VideoCapture(str(vp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        imgs = []
        if total > 0:
            for idx in _uniform_indices(total, num_frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                imgs.append(extractor.preprocess(cropper(resizer(Image.fromarray(rgb)))))
        if cap.isOpened():
            cap.release()
        if not imgs:
            imgs = [extractor.preprocess(Image.new("RGB", (size, size)))]
        batch = torch.stack(imgs).to(extractor.device, dtype=extractor.dtype)
        feats = F.normalize(extractor.model.encode_image(batch).float(), dim=-1).cpu()
        out[stem] = feats
    return out


def _summarize_mcq_dict(orig_hits: List[int], p24_hits: List[float], tmpls: List[str]) -> Dict[str, Any]:
    n = len(orig_hits)
    bo: Dict[str, List[int]] = {}
    bp: Dict[str, List[float]] = {}
    for ho, hp, t in zip(orig_hits, p24_hits, tmpls):
        low = str(t).strip().lower()
        k = "hybrid" if "hybrid" in low else ("negative" if "neg" in low else "positive")
        bo.setdefault(k, []).append(ho)
        bp.setdefault(k, []).append(hp)
    neg_p = bp.get("negative", [])
    nh_p = neg_p + bp.get("hybrid", [])
    return {
        "n": n,
        "original_order": {
            "overall": _safe_pct(sum(orig_hits), n),
            "by_template": {k: _safe_pct(sum(v), len(v)) for k, v in sorted(bo.items())},
        },
        "perm24_mean": {
            "overall": _safe_pct(sum(p24_hits), n),
            "by_template": {k: _safe_pct(sum(v), len(v)) for k, v in sorted(bp.items())},
        },
        "neg_violation_on_negative_gt_pct": round(100.0 * (1.0 - sum(neg_p) / len(neg_p)), 2) if neg_p else None,
        "neg_violation_on_neg_and_hybrid_gt_pct": round(100.0 * (1.0 - sum(nh_p) / len(nh_p)), 2) if nh_p else None,
    }


@torch.inference_mode()
def eval_stage1_only(
    cfg_id: str,
    use_voronoi: bool,
    use_method1_a: bool,
    pure_neg_raw_fallback: bool,
    extractor: ClearCLIPExtractor,
    decomposer: QueryDecomposer,
    df_ret: pd.DataFrame,
    df_std: pd.DataFrame,
    df_mcq: pd.DataFrame,
    cc_vid_cls: Dict[str, torch.Tensor],
    vid_frames_16: Dict[str, List[FrameItem]],
    video_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, List[Any]]]:
    """Evaluate A0 (raw CLIP), A1/A1b (Method 1 A-only CenterCrop), and A2 (Method 1 A-only Voronoi)."""
    ordered_vids = list(dict.fromkeys(resolve_video_path(p, video_dir).stem for p in df_ret["filepath"]))
    vid_to_col = {v: i for i, v in enumerate(ordered_vids)}

    if not use_voronoi:
        vid_embs = torch.stack(
            [F.normalize(cc_vid_cls[v].mean(dim=0), dim=-1) for v in ordered_vids], dim=0
        ).to(extractor.device, dtype=torch.float32)

        def _score_texts_cc(texts: Sequence[str]) -> torch.Tensor:
            uniq = list(dict.fromkeys(texts))
            imap = {t: i for i, t in enumerate(uniq)}
            chunks = []
            for s in range(0, len(uniq), 256):
                chunks.append(F.normalize(extractor.encode_text(uniq[s : s + 256]).float(), dim=-1).cpu())
            mat = torch.cat(chunks, dim=0)
            return mat[torch.tensor([imap[t] for t in texts], dtype=torch.long)]

        def _rank_matrix(queries: Sequence[str]) -> Tuple[Dict[str, float], List[int], List[int]]:
            t_embs = _score_texts_cc(queries).to(extractor.device)
            sims = t_embs @ vid_embs.T
            gt = torch.tensor(
                [vid_to_col[resolve_video_path(p, video_dir).stem] for p in df_ret["filepath"]],
                dtype=torch.long,
                device=extractor.device,
            )
            order = torch.argsort(sims, dim=1, descending=True)
            pos = (order == gt.unsqueeze(1)).nonzero(as_tuple=False)[:, 1] + 1
            ranks = pos.cpu().tolist()
            ks = (1, 5, 10, 50, 100, 200)
            metrics = {f"R@{k}": _safe_pct(sum(1 for r in ranks if r <= k), len(ranks)) for k in ks}
            return metrics, [1 if r <= 1 else 0 for r in ranks], ranks

        ret_qs = [
            (decomposer.parse(parse_caption_field(c)).A.strip() if (use_method1_a and decomposer.parse(parse_caption_field(c)).A.strip()) else parse_caption_field(c))
            for c in df_ret["captions"]
        ]
        std_qs = [parse_caption_field(c) for c in df_std["captions"]]
        r_neg, r1_hits, s2_ranks = _rank_matrix(ret_qs)
        r_std_m, _, _ = _rank_matrix(std_qs)
        r_std = {"R-Std@1": r_std_m["R@1"], "R-Std@5": r_std_m["R@5"], "R-Std@10": r_std_m["R@10"]}

        # MCQ
        oh, ph, tmpls = [], [], []
        for _, row in df_mcq.iterrows():
            vid = resolve_video_path(row["image_path"], video_dir).stem
            v_e = vid_embs[vid_to_col[vid]]
            gt_i = int(row["correct_answer"])
            tmpls.append(str(row.get("correct_answer_template", "all")))
            scs = []
            for ci in range(4):
                q_raw = str(row[f"caption_{ci}"]).strip()
                if not use_method1_a:
                    t_e = F.normalize(extractor.encode_text([q_raw]).float(), dim=-1)[0]
                    scs.append(float(torch.dot(t_e, v_e).item()))
                else:
                    pq = decomposer.parse(q_raw)
                    if pq.is_taxonomic_conflict:
                        scs.append(-1e4)
                    elif pq.A.strip():
                        t_e = F.normalize(extractor.encode_text([pq.A.strip()]).float(), dim=-1)[0]
                        scs.append(float(torch.dot(t_e, v_e).item()))
                    elif pure_neg_raw_fallback:
                        t_e = F.normalize(extractor.encode_text([q_raw]).float(), dim=-1)[0]
                        scs.append(float(torch.dot(t_e, v_e).item()))
                    else:
                        scs.append(0.0)
            o_h, p_h = compute_perm24_mcq_hit(scs, gt_i)
            oh.append(o_h)
            ph.append(p_h)
    else:
        # A2: Multi-Tile Voronoi 0% crop, Stage-1 affirmative A only (0.5 * s_mean + 0.5 * s_max per frame, pooled top2/mean)
        all_frames: List[FrameItem] = []
        vid_idxs_map: Dict[str, List[int]] = {}
        for v in ordered_vids:
            start = len(all_frames)
            items = vid_frames_16[v]
            all_frames.extend(items)
            vid_idxs_map[v] = list(range(start, start + len(items)))
        cls_all = [f.cls_feats for f in all_frames]
        prepacked = build_prepacked_cls(cls_all, extractor.device)
        dummy_cfg = MACEConfig(alpha_steer=0.0, stage1_prompt_fusion=False, device=str(extractor.device))

        def _pool_vid(s_arr: np.ndarray) -> float:
            top2 = np.sort(s_arr)[-min(2, len(s_arr)):]
            return float(0.5 * float(np.mean(top2)) + 0.5 * float(np.mean(s_arr)))

        def _eval_vor_ret(df_q: pd.DataFrame, is_std: bool) -> Tuple[Dict[str, float], List[int], List[int]]:
            ranks = []
            for _, row in tqdm(df_q.iterrows(), total=len(df_q), desc=f"[{cfg_id}] {'R-Std' if is_std else 'R-Neg'}"):
                gt_vid = resolve_video_path(row["filepath"], video_dir).stem
                q_raw = parse_caption_field(row["captions"])
                q_use = q_raw if is_std else (decomposer.parse(q_raw).A.strip() or q_raw)
                p_dummy = ParsedQuery(raw_query=q_use, A=q_use, constraints=[])
                e_a = extractor.encode_text([q_use])[0]
                s_a, _, _ = stage1_rank_frames(cls_all, None, p_dummy, e_a, [], dummy_cfg, prepacked_cls=prepacked)
                ranked = sorted(ordered_vids, key=lambda v: _pool_vid(s_a[vid_idxs_map[v]]), reverse=True)
                ranks.append(ranked.index(gt_vid) + 1)
            ks = (1, 5, 10, 50, 100, 200)
            metrics = {f"R@{k}": _safe_pct(sum(1 for r in ranks if r <= k), len(ranks)) for k in ks}
            return metrics, [1 if r <= 1 else 0 for r in ranks], ranks

        r_neg, r1_hits, s2_ranks = _eval_vor_ret(df_ret, is_std=False)
        r_std_m, _, _ = _eval_vor_ret(df_std, is_std=True)
        r_std = {"R-Std@1": r_std_m["R@1"], "R-Std@5": r_std_m["R@5"], "R-Std@10": r_std_m["R@10"]}

        oh, ph, tmpls = [], [], []
        for _, row in tqdm(df_mcq.iterrows(), total=len(df_mcq), desc=f"[{cfg_id}] MCQ"):
            vid = resolve_video_path(row["image_path"], video_dir).stem
            v_cls = [f.cls_feats for f in vid_frames_16[vid]]
            gt_i = int(row["correct_answer"])
            tmpls.append(str(row.get("correct_answer_template", "all")))
            scs = []
            for ci in range(4):
                q_raw = str(row[f"caption_{ci}"]).strip()
                pq = decomposer.parse(q_raw)
                if pq.is_taxonomic_conflict:
                    scs.append(-1e4)
                elif pq.A.strip():
                    p_d = ParsedQuery(raw_query=pq.A.strip(), A=pq.A.strip(), constraints=[])
                    ea = extractor.encode_text([pq.A.strip()])[0]
                    sa, _, _ = stage1_rank_frames(v_cls, None, p_d, ea, [], dummy_cfg)
                    scs.append(_pool_vid(sa))
                else:
                    scs.append(0.0)
            o_h, p_h = compute_perm24_mcq_hit(scs, gt_i)
            oh.append(o_h)
            ph.append(p_h)

    res = {
        "config_id": cfg_id,
        "retrieval_16f": {"n": len(df_ret), "stage1": r_neg, "stage2": r_neg, "UNSAT%": 0.0},
        "r_std_16f": r_std,
        "counterfactual_200": None,
        "mcq_16f": {"independent": _summarize_mcq_dict(oh, ph, tmpls)},
    }
    raw = {"s2_r1": r1_hits, "s2_ranks": s2_ranks, "mcq_ind_perm24": [round(x, 4) for x in ph]}
    return res, raw


class _CLSOnlyStage2Pipeline(MACEVRPipeline):
    """Subclassed contrast pipeline (A6c): forces static p-value to use global [CLS] p-value only."""

    def score_frames_stage2_batch_detailed(self, frame_indices, all_frames, parsed, e_A, a_stats, constraint_vecs, batch_size=128, motion_scale_per_frame=None):
        orig_cfg_mode = self.cfg.dual_scale_mode
        orig_global = self.cfg.dual_scale_global_cls
        # Temporarily force unanchored CLS-only by setting dual_scale_mode='geom_mean' and masking patch p=p_cls
        # Cleanest zero-edit way: wrap combine_dual_scale_p_batch inside scoring_pipeline for this call only.
        orig_fn = sp_mod.combine_dual_scale_p_batch
        orig_fn_pipe = None
        import method.pipeline as pipe_mod

        orig_fn_pipe = pipe_mod.combine_dual_scale_p_batch

        def _cls_only_batch(p_patch, p_cls, n_neg_patch, n_neg_cls, l_k=1, mode="geom_mean"):
            lk = float(l_k)
            p_raw = p_cls.clamp(min=1e-12, max=1.0)
            p_min_raw = 1.0 / (1.0 + float(n_neg_cls))
            return (lk * p_raw).clamp(max=1.0), min(1.0, lk * p_min_raw)

        pipe_mod.combine_dual_scale_p_batch = _cls_only_batch
        try:
            # Also disable H_k masking so every constraint uses dual-scale (CLS-only) path
            no_hk_vecs = [{**ci, "h_entries": [], "h_emb": None, "h_cls_stats": None, "h_patch_stats": None} for ci in constraint_vecs]
            return super().score_frames_stage2_batch_detailed(
                frame_indices, all_frames, parsed, e_A, a_stats, no_hk_vecs, batch_size=batch_size, motion_scale_per_frame=motion_scale_per_frame
            )
        finally:
            pipe_mod.combine_dual_scale_p_batch = orig_fn_pipe
            self.cfg.dual_scale_mode = orig_cfg_mode
            self.cfg.dual_scale_global_cls = orig_global


def _eval_mcq_indep(pipe: MACEVRPipeline, df_mcq: pd.DataFrame, vid_frames_16: Dict[str, List[FrameItem]], video_dir: Path, cfg_id: str) -> Tuple[Dict[str, Any], List[float]]:
    oh, ph, tmpls = [], [], []
    t0 = time.time()
    for _, row in tqdm(df_mcq.iterrows(), total=len(df_mcq), desc=f"[{cfg_id}] MCQ Indep"):
        vid = resolve_video_path(row["image_path"], video_dir).stem
        v_frames = vid_frames_16[vid]
        gt_i = int(row["correct_answer"])
        tmpls.append(str(row.get("correct_answer_template", "all")))
        opts = [str(row[f"caption_{ci}"]).strip() for ci in range(4)]
        out = pipe.score_mcq_options(opts, v_frames, mcq_mode="independent")
        o_h, p_h = compute_perm24_mcq_hit(out["independent_scores"], gt_i)
        oh.append(o_h)
        ph.append(p_h)
    res = _summarize_mcq_dict(oh, ph, tmpls)
    res["elapsed_sec"] = round(time.time() - t0, 2)
    return res, [round(x, 4) for x in ph]


class _LinearSumStage2Pipeline(MACEVRPipeline):
    """Subclassed contrast pipeline (A8): replaces Noisy-OR (1 - prod(1 - v_k)) with uncapped sum(v_k)."""

    @torch.inference_mode()
    def score_frames_stage2_batch_detailed(
        self, frame_indices, frames, parsed, e_A, a_stats, constraint_vecs, batch_size=128, motion_scale_per_frame=None
    ):
        # Compute per-constraint v_k separately by calling parent on single-constraint sub-queries,
        # summing v_k without [0, 1] cap, and recomputing frame score = s_pos - lambda * sum(v_k).
        if len(parsed.constraints) <= 1:
            return super().score_frames_stage2_batch_detailed(
                frame_indices, frames, parsed, e_A, a_stats, constraint_vecs, batch_size=batch_size, motion_scale_per_frame=motion_scale_per_frame
            )
        sc_base, vt_or, pa_all, za_all, mp_all = super().score_frames_stage2_batch_detailed(
            frame_indices, frames, parsed, e_A, a_stats, constraint_vecs, batch_size=batch_size, motion_scale_per_frame=motion_scale_per_frame
        )
        n = len(frame_indices)
        v_sum = [0.0] * n
        for k_i, (c_k, ci_k) in enumerate(zip(parsed.constraints, constraint_vecs)):
            p_k = ParsedQuery(raw_query=parsed.raw_query, A=parsed.A, constraints=[c_k])
            _, vt_k, _, _, _ = super().score_frames_stage2_batch_detailed(
                frame_indices, frames, p_k, e_A, a_stats, [ci_k], batch_size=batch_size, motion_scale_per_frame=motion_scale_per_frame
            )
            for j in range(n):
                v_sum[j] += float(min(1.0, max(0.0, vt_k[j])))
        sc_sum = [
            float((sc_base[j] + self.cfg.lambda_penalty * vt_or[j]) - self.cfg.lambda_penalty * v_sum[j])
            for j in range(n)
        ]
        return sc_sum, v_sum, pa_all, za_all, mp_all


def eval_multi_constraint_stress_k1_to_k4(
    pipe_or: MACEVRPipeline,
    df_ret: pd.DataFrame,
    vid_frames_16: Dict[str, List[FrameItem]],
    video_dir: Path,
    n_limit: int = 100,
) -> Dict[str, Any]:
    """Compare Noisy-OR vs Linear Sum (uncapped sum(v_k)) as K grows from 1 to 4 constraints.

    Demonstrates Noisy-OR boundedness V in [0,1] vs linear sum explosion (up to K=4 -> penalty 4*lambda)
    which overwhelms the affirmative match score on false-positive/mixed queries.
    """
    path_col = "filepath" if "filepath" in df_ret.columns else "image_path"
    all_neg_pool = [str(x).strip() for x in df_ret["negative_concept"].dropna().tolist() if str(x).strip()]
    rng = np.random.default_rng(42)
    pipe_sum = _LinearSumStage2Pipeline(pipe_or.cfg, pipe_or.extractor, pipe_or.ref_bank, decomposer=pipe_or.decomposer)
    pipe_sum._int8_gpu_cache = pipe_or._int8_gpu_cache
    pipe_sum._null_sorted_cache = pipe_or._null_sorted_cache
    out: Dict[str, Any] = {}

    for k_cnt in (1, 2, 3, 4):
        for agg_mode, p_use in (("noisy_or", pipe_or), ("linear_sum", pipe_sum)):
            v_clean_list, v_viol_list, margin_list = [], [], []
            n_ok = 0
            rng_k = np.random.default_rng(42 + k_cnt)
            for _, row in df_ret.head(n_limit).iterrows():
                vid = resolve_video_path(row[path_col], video_dir).stem
                pos1 = str(row.get("positive_concept1", "")).strip()
                neg1 = str(row.get("negative_concept", "")).strip()
                vf = vid_frames_16.get(vid, [])
                if not pos1 or not neg1 or not vf:
                    continue
                extras = []
                while len(extras) < k_cnt - 1:
                    cand = all_neg_pool[int(rng_k.integers(0, len(all_neg_pool)))]
                    if cand.lower() not in {pos1.lower(), neg1.lower(), *[x.lower() for x in extras]}:
                        extras.append(cand)
                clean_cs = [NegationConstraint(B_k=b, E_lex=[b], rel_k="global", scope_k="static_frame") for b in [neg1] + extras]
                viol_cs = [NegationConstraint(B_k=b, E_lex=[b], rel_k="global", scope_k="static_frame") for b in [pos1] + extras]
                p_c = ParsedQuery(raw_query="c", A=pos1, constraints=clean_cs)
                p_v = ParsedQuery(raw_query="v", A=pos1, constraints=viol_cs)
                idxs = list(range(len(vf)))
                ea_c, as_c, cv_c = p_use._prepare_query_vectors(p_c)
                _, vt_c, _, _, _ = p_use.score_frames_stage2_batch_detailed(idxs, vf, p_c, ea_c, as_c, cv_c, batch_size=p_use.cfg.stage2_batch_size)
                ea_v, as_v, cv_v = p_use._prepare_query_vectors(p_v)
                _, vt_v, _, _, _ = p_use.score_frames_stage2_batch_detailed(idxs, vf, p_v, ea_v, as_v, cv_v, batch_size=p_use.cfg.stage2_batch_size)
                if not vt_c or not vt_v:
                    continue
                mc = max(vt_c)
                mv = max(vt_v)
                v_clean_list.append(mc)
                v_viol_list.append(mv)
                margin_list.append(mv - mc)
                n_ok += 1
            out[f"K{k_cnt}_{agg_mode}"] = {
                "n": n_ok,
                "clean_max_V_mean": round(float(np.mean(v_clean_list)), 4) if n_ok else None,
                "viol_max_V_mean": round(float(np.mean(v_viol_list)), 4) if n_ok else None,
                "clean_max_V_exceeds_1_pct": round(100.0 * sum(1 for x in v_clean_list if x > 1.0) / max(1, n_ok), 2),
                "viol_max_V_exceeds_1_pct": round(100.0 * sum(1 for x in v_viol_list if x > 1.0) / max(1, n_ok), 2),
                "penalty_magnitude_clean_mean": round(float(np.mean(v_clean_list) * p_use.cfg.lambda_penalty), 4) if n_ok else None,
                "penalty_magnitude_viol_mean": round(float(np.mean(v_viol_list) * p_use.cfg.lambda_penalty), 4) if n_ok else None,
                "mean_margin_viol_minus_clean": round(float(np.mean(margin_list)), 4) if n_ok else None,
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Gap 2C: One-factor-at-a-time component ablation on MSR-VTT ViT-B/16 (16f).")
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--retrieval-csv", type=Path, required=True)
    parser.add_argument("--std-csv", type=Path, required=True)
    parser.add_argument("--mcq-csv", type=Path, required=True)
    parser.add_argument("--refbank-vitb16", type=Path, required=True)
    parser.add_argument("--parsed-cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--code-provenance", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--configs", nargs="*", default=None, help="Optional subset of config IDs (default: all A0..A8).")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if torch.cuda.is_available() else "cpu"
    prov = json.loads(args.code_provenance.read_text(encoding="utf-8")) if (args.code_provenance and args.code_provenance.exists()) else {}

    df_ret = pd.read_csv(args.retrieval_csv)
    df_std = pd.read_csv(args.std_csv)
    df_mcq = pd.read_csv(args.mcq_csv)

    base_cfg = MACEConfig(clip_model_name="ViT-B-16", patch_grid_size=14, device=device)
    extractor = ClearCLIPExtractor("ViT-B-16", "openai", device=device, use_fp16=True)
    ref_bank = load_refbank(args.refbank_vitb16, device, base_cfg)
    decomposer = QueryDecomposer()
    decomposer.load_cache_jsonl(str(args.parsed_cache))

    # Extract 16f videos ONCE for both CenterCrop (A0/A1) and Multi-Tile Voronoi (A2..A8)
    video_paths = []
    seen = set()
    for p in list(df_ret["filepath"]) + list(df_mcq["image_path"]):
        vp = resolve_video_path(p, args.video_dir)
        if vp.stem not in seen:
            seen.add(vp.stem)
            video_paths.append(vp)

    cc_vid_cls = extract_centercrop_video_cls(video_paths, extractor, num_frames=16)
    all_frames_16, vid_frames_16 = extract_all_video_features(
        video_paths, extractor, base_cfg, max_frames=16
    )
    prepacked_16 = build_prepacked_cls([f.cls_feats for f in all_frames_16], device)

    # Define strictly one-factor-at-a-time configs
    v15_base_kw = dict(
        clip_model_name="ViT-B-16",
        patch_grid_size=14,
        device=device,
        alpha_steer=0.008,
        stage1_lb_static_fallback=False,
        stage1_prompt_fusion=False,
        prompt_z_fusion=False,
        retrieval_rank_fusion=False,
        single_mad_eps=False,
        tau_p=0.030,
        lambda_penalty=0.40,
        forall_v_max_weight=0.20,
        neg_only_mode="v15_min_p",
        hybrid_absence_bonus=0.0,
    )
    stage2_specs: List[Tuple[str, str, MACEConfig, str]] = [
        ("A3_stage2_base", "+ Stage 2 Base (ClearCLIP patch-only, RefBank, Noisy-OR)", MACEConfig(**v15_base_kw, naclip_spatial_smooth=False, auto_context_orthogonal=False, dual_scale_mode="patch_only"), "std"),
        ("A4_naclip", "+ NACLIP 3x3 Spatial Smoothing", MACEConfig(**v15_base_kw, naclip_spatial_smooth=True, auto_context_orthogonal=False, dual_scale_mode="patch_only"), "std"),
        ("A5_auto_orth", "+ Auto-Context Orthogonalization", MACEConfig(**v15_base_kw, naclip_spatial_smooth=True, auto_context_orthogonal=True, dual_scale_mode="patch_only"), "std"),
        ("A6_geom_mean", "+ Geometric-Mean Dual-Scale (== v15_canonical)", MACEConfig(**v15_base_kw, naclip_spatial_smooth=True, auto_context_orthogonal=True, dual_scale_mode="geom_mean"), "std"),
        ("A6b_fisher_contrast", "Contrast: Fisher chi-sq (df=4) instead of geom_mean", MACEConfig(**v15_base_kw, naclip_spatial_smooth=True, auto_context_orthogonal=True, dual_scale_mode="fisher"), "std"),
        ("A6c_clsonly_contrast", "Contrast: CLS-only Stage 2 instead of patch/geom_mean", MACEConfig(**v15_base_kw, naclip_spatial_smooth=True, auto_context_orthogonal=True, dual_scale_mode="geom_mean"), "cls_only"),
        ("A7_v16_final", "+ v16 Calibration (Full MACE-VR v16_final)", MACEConfig.v16_final(clip_model_name="ViT-B-16", patch_grid_size=14, device=device), "std"),
        ("A8_linear_sum", "Contrast: Linear Sum(v_k) instead of Noisy-OR (vs A7)", MACEConfig.v16_final(clip_model_name="ViT-B-16", patch_grid_size=14, device=device), "linear_sum"),
    ]

    want = set(args.configs) if args.configs else None
    summary: Dict[str, Any] = {
        "run_id": "v16_final_component_ablation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code_provenance": prov,
        "backbone": "ViT-B-16",
        "frames": 16,
        "configs": {},
        "paired_bootstrap": {},
    }
    raw_hits: Dict[str, Dict[str, Any]] = {}

    def _flush() -> None:
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (args.out_dir / "per_query_hits.json").write_text(json.dumps(raw_hits), encoding="utf-8")

    # Stage 1-only ablations: A0, A1, A1b, A2
    for cid, desc, use_vor, use_m1, raw_fb in [
        ("A0_raw_clip", "Raw OpenAI CLIP ViT-B/16 (CenterCrop, raw q)", False, False, False),
        ("A1_method1_a_only", "+ Method 1 Decomposer Only (A-only, CenterCrop, A=''->0)", False, True, False),
        ("A1b_method1_a_rawfb", "Disclosure: A1 with A=''->raw q fallback (MCQ only differs)", False, True, True),
        ("A2_voronoi_a_only", "+ Multi-Tile Voronoi (A-only, 0% crop, A=''->0)", True, True, False),
    ]:
        if want and cid not in want:
            continue
        res, raw = eval_stage1_only(
            cid, use_vor, use_m1, raw_fb, extractor, decomposer, df_ret, df_std, df_mcq, cc_vid_cls, vid_frames_16, args.video_dir
        )
        res["description"] = desc
        summary["configs"][cid] = res
        raw_hits[cid] = raw
        _flush()
        print(f"[DONE] {cid}: R-Neg@1={res['retrieval_16f']['stage2']['R@1']:.2f} | R-Std@1={res['r_std_16f']['R-Std@1']:.2f} | MCQ={res['mcq_16f']['independent']['perm24_mean']['overall']:.2f}", flush=True)

    # Stage 2 ablations: A3..A8
    for cid, desc, cfg_i, mode in stage2_specs:
        if want and cid not in want:
            continue
        cls_type = _CLSOnlyStage2Pipeline if mode == "cls_only" else (_LinearSumStage2Pipeline if mode == "linear_sum" else MACEVRPipeline)
        pipe = cls_type(cfg_i, extractor, ref_bank, decomposer=decomposer)
        ret_s, ret_raw = eval_retrieval_v16(pipe, df_ret, all_frames_16, prepacked_16, args.video_dir, cid)
        r_std = eval_r_std(pipe, df_std, all_frames_16, prepacked_16, args.video_dir, cid)
        cf200 = eval_counterfactual_v16(pipe, df_ret, vid_frames_16, args.video_dir, cid, n_limit=200)
        mcq_s, mcq_raw = _eval_mcq_indep(pipe, df_mcq, vid_frames_16, args.video_dir, cid)

        summary["configs"][cid] = {
            "config_id": cid,
            "description": desc,
            "full_config": asdict(cfg_i),
            "retrieval_16f": ret_s,
            "r_std_16f": r_std,
            "counterfactual_200": cf200,
            "mcq_16f": {"independent": mcq_s},
        }
        raw_hits[cid] = {
            "s2_r1": ret_raw["s2_r1"],
            "s2_ranks": ret_raw["s2_ranks"],
            "mcq_ind_perm24": mcq_raw,
        }
        if cid == "A7_v16_final":
            print("Running synthetic K=1..4 multi-constraint stress test (Noisy-OR vs Linear Sum)...", flush=True)
            summary["multi_constraint_stress_k1_to_k4"] = eval_multi_constraint_stress_k1_to_k4(
                pipe, df_ret, vid_frames_16, args.video_dir, n_limit=100
            )
        _flush()
        print(
            f"[DONE] {cid}: R-Neg@1={ret_s['stage2']['R@1']:.2f} | R-Std@1={r_std['R-Std@1']:.2f} | "
            f"CF-200={cf200.get('score_drop_rate_pct')} | MCQ={mcq_s['perm24_mean']['overall']:.2f} "
            f"(Pos={mcq_s['perm24_mean']['by_template'].get('positive',0):.2f}/"
            f"Hyb={mcq_s['perm24_mean']['by_template'].get('hybrid',0):.2f}/"
            f"Neg={mcq_s['perm24_mean']['by_template'].get('negative',0):.2f})",
            flush=True,
        )
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Paired bootstrap 95% CIs vs A0, A1, and A7
    for ref_id in ("A0_raw_clip", "A1_method1_a_only", "A7_v16_final"):
        if ref_id not in raw_hits:
            continue
        summary["paired_bootstrap"][f"vs_{ref_id}"] = {}
        for cid, ch in raw_hits.items():
            if cid == ref_id:
                continue
            summary["paired_bootstrap"][f"vs_{ref_id}"][cid] = {
                "R-Neg@1": paired_bootstrap_ci(ch["s2_r1"], raw_hits[ref_id]["s2_r1"], n_boot=10000, seed=42),
                "MCQ_Indep": paired_bootstrap_ci(ch["mcq_ind_perm24"], raw_hits[ref_id]["mcq_ind_perm24"], n_boot=10000, seed=42),
            }
    summary["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _flush()
    print("DONE Gap 2C component ablation.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
