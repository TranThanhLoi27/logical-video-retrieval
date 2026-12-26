"""Workstream 3: Automated Qualitative Case Mining & Spatial Heatmap Extraction (for Fig. 4).

Supports two GPU modes:
  --mode msrvtt :
      - Mines Success Case 1 (Video, MSR-VTT R-Neg): Raw OpenAI CLIP ViT-B/16 fails (ranks violating
        distractor #1) while MACE-VR v16_final ViT-B/16 retrieves GT at Rank 1 via Stage-2 penalty.
      - Mines Failure Case 3A (Video, MSR-VTT R-Neg): Honest Stage-2 error (hurt / co-occurrence false penalty).
  --mode coco :
      - Mines Success Case 2 (Image, COCO MCQ Hard Neg/Hyb): MACE-VR v16_final ViT-B/16 is CORRECT while
        BOTH OpenAI CLIP ViT-B/16 AND NegCLIP+CC12M-NegFull ViT-B/32 (verified live!) pick a violating distractor.
      - Mines Failure Case 3B (Image, COCO Retrieval): Representative honest failure (figurative WordNet
        false-UNSAT or co-occurrence false penalty).

For each selected case, saves:
  - Raw full image / video keyframe RGB (.png)
  - Voronoi bisector / tile boundaries (pixel coords)
  - ClearCLIP/NACLIP spatial similarity heatmaps for A and B_k (both .npz arrays and RGBA overlay .png)
  - Exact numerical breakdown (CLIP score, S1 rank/score, p_local, p_global, v_k, S2 rank/score, parsed JSON)
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import CenterCrop, InterpolationMode, Resize
from tqdm import tqdm

from method.calibration_bank import CalibrationRefBank, quantize_int8_torch
from method.clearclip_extractor import ClearCLIPExtractor
from method.config import MACEConfig, ParsedQuery
from method.method1_decomposer import QueryDecomposer
from method.pipeline import FrameItem, MACEVRPipeline
from method.scoring_pipeline import combine_dual_scale_p, compute_constraint_violation, compute_protected_residual
from method.scripts.eval_negbench_msrvtt import load_refbank, parse_caption_field, resolve_video_path
from method.scripts.run_v16_overnight_eval import build_prepacked_cls, extract_all_video_features
from method.spatial_grounding import smooth_naclip_grid
from method.tiling_voronoi import compute_voronoi_mask, extract_tiles


def _extract_spatial_heatmap(
    rgb: Image.Image,
    extractor: ClearCLIPExtractor,
    cfg: MACEConfig,
    text_emb: torch.Tensor,
    use_naclip: bool = True,
) -> Tuple[np.ndarray, List[Tuple[float, float]], np.ndarray]:
    """Return (stitched_heatmap_HxW, normalized_centers, vor_mask) mapped back onto original RGB coords."""
    w, h = rgb.size
    tiles, centers = extract_tiles(rgb, cfg.tile_input_size, cfg.aspect_single_threshold, cfg.tile_overlap_min)
    tiles, centers = tiles[:4], centers[:4]
    _, patch_f = extractor.extract_tiles(tiles)  # (T, G, G, D)
    vor_m = compute_voronoi_mask(w, h, centers, cfg.patch_grid_size)  # (T, G, G) bool
    e_vec = F.normalize(text_emb.float().view(-1), dim=0).to(patch_f.device)
    sims_t = torch.einsum("tijd,d->tij", patch_f.float(), e_vec)  # (T, G, G)
    if use_naclip:
        vor_t = torch.from_numpy(vor_m).to(patch_f.device)
        sims_t = smooth_naclip_grid(sims_t.unsqueeze(0), vor_t.unsqueeze(0))[0]
    sims = sims_t.cpu().numpy()  # (T, G, G)

    # Project each tile's Voronoi-owned patches back to original WxH canvas
    canvas = np.zeros((h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)
    side = min(w, h)
    g = cfg.patch_grid_size
    for ti, (cx, cy) in enumerate(centers):
        x0 = max(0, min(w - side, int(round(cx * w - side / 2.0))))
        y0 = max(0, min(h - side, int(round(cy * h - side / 2.0))))
        tile_map = sims[ti]
        mask_map = vor_m[ti].astype(np.float32)
        sim_up = cv2.resize(tile_map, (side, side), interpolation=cv2.INTER_NEAREST)
        msk_up = cv2.resize(mask_map, (side, side), interpolation=cv2.INTER_NEAREST)
        canvas[y0 : y0 + side, x0 : x0 + side] += sim_up * msk_up
        weight[y0 : y0 + side, x0 : x0 + side] += msk_up
    out = np.where(weight > 0, canvas / np.maximum(weight, 1e-6), sims.mean())
    return out, [(float(cx), float(cy)) for cx, cy in centers], vor_m


def _tile_boxes(w: int, h: int, centers: Sequence[Tuple[float, float]]) -> Dict[str, Any]:
    side = min(w, h)
    boxes = []
    for cx, cy in centers:
        x0 = max(0, min(w - side, int(round(cx * w - side / 2.0))))
        y0 = max(0, min(h - side, int(round(cy * h - side / 2.0))))
        boxes.append([x0, y0, x0 + side, y0 + side])
    bisector_x = None
    bisector_y = None
    if len(centers) == 2:
        if w >= h:
            bisector_x = int(round(0.5 * (centers[0][0] + centers[1][0]) * w))
        else:
            bisector_y = int(round(0.5 * (centers[0][1] + centers[1][1]) * h))
    return {"width": w, "height": h, "tile_boxes_xyxy": boxes, "bisector_x": bisector_x, "bisector_y": bisector_y}


def _compute_p_breakdown(
    pipe: MACEVRPipeline,
    frame: FrameItem,
    parsed: ParsedQuery,
) -> List[Dict[str, Any]]:
    e_a, _, c_vecs = pipe._prepare_query_vectors(parsed)
    cls_f, patch_f, vor_m = pipe._ensure_frame_features(frame)
    vor_t = torch.from_numpy(vor_m).to(patch_f.device)
    out = []
    for c, ci in zip(parsed.constraints, c_vecs):
        b_list = []
        for b_str, r_vec, fm_null_s, cls_null_s in zip(ci["eval_lex"], ci["r_vecs"], ci["frame_max_nulls_sorted"], ci["cls_nulls_sorted"]):
            r_v = r_vec.to(patch_f.device, dtype=torch.float32)
            p_sims_raw = torch.einsum("tijd,d->tij", patch_f.float(), r_v)
            p_sims = (
                smooth_naclip_grid(p_sims_raw.unsqueeze(0), vor_t.unsqueeze(0))[0]
                if pipe.cfg.naclip_spatial_smooth
                else p_sims_raw
            )
            p_sims_m = p_sims.masked_fill(~vor_t, -1e4)
            s_local = float(p_sims_m.max().item())
            s_cls = float(torch.matmul(cls_f.float(), r_v).max().item())
            p_local = CalibrationRefBank.empirical_p_value(s_local, fm_null_s)
            p_global = CalibrationRefBank.empirical_p_value(s_cls, cls_null_s)
            p_comb, p_min = combine_dual_scale_p(
                p_local, p_global, len(fm_null_s), len(cls_null_s), l_k=len(ci["eval_lex"]), mode=pipe.cfg.dual_scale_mode
            )
            vk = compute_constraint_violation([p_comb], [p_min], tau_p=pipe.cfg.tau_p)
            b_list.append({
                "term": b_str,
                "s_local_max": round(s_local, 4),
                "s_cls_max": round(s_cls, 4),
                "p_local": round(p_local, 5),
                "p_global": round(p_global, 5),
                "p_combined": round(p_comb, 5),
                "p_min": round(p_min, 5),
                "v_k": round(vk, 4),
            })
        out.append({"B_k": c.B_k, "H_k": c.H_k, "rel_k": c.rel_k, "scope_k": c.scope_k, "terms": b_list})
    return out


def _read_video_mid_frame(video_path: Path, frame_idx: int) -> Image.Image:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, frame_idx), max(0, total - 1)))
    ok, bgr = cap.read()
    cap.release()
    if not ok or bgr is None:
        return Image.new("RGB", (320, 180), color=(0, 0, 0))
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _parsed_to_dict(p: ParsedQuery) -> Dict[str, Any]:
    return {
        "raw_query": p.raw_query,
        "A": p.A,
        "is_taxonomic_conflict": p.is_taxonomic_conflict,
        "conflict_reason": p.conflict_reason,
        "constraints": [
            {"B_k": c.B_k, "H_k": c.H_k, "C_keep": c.C_keep, "E_lex": c.E_lex, "rel_k": c.rel_k, "scope_k": c.scope_k}
            for c in p.constraints
        ],
    }


def run_msrvtt_mining(args: argparse.Namespace) -> Dict[str, Any]:
    raw_dir = args.out_dir / "qualitative_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MACEConfig.v16_final(clip_model_name="ViT-B-16", patch_grid_size=14, device=device)
    extractor = ClearCLIPExtractor("ViT-B-16", "openai", device=device, use_fp16=True)
    rb = load_refbank(args.refbank_vitb16, device, cfg)
    dec = QueryDecomposer()
    dec.load_cache_jsonl(str(args.parsed_cache))
    pipe = MACEVRPipeline(cfg, extractor, rb, decomposer=dec)

    df_ret = pd.read_csv(args.retrieval_csv)
    video_paths = [resolve_video_path(p, args.video_dir) for p in df_ret["filepath"]]
    stems = [vp.stem for vp in video_paths]
    stem_to_path = dict(zip(stems, video_paths))

    # Extract CenterCrop CLIP video embeddings once to identify exact Raw CLIP #1 distractor
    resizer, cropper = Resize(224, interpolation=InterpolationMode.BICUBIC), CenterCrop(224)
    clip_vid_embs = []
    for vp in tqdm(video_paths, desc="[Mine MSR-VTT] CenterCrop CLIP embs"):
        cap = cv2.VideoCapture(str(vp))
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 1
        ticks = torch.linspace(0, max(0, tot - 1), steps=min(16, max(1, tot)) + 1).to(torch.int)
        idxs = [int(torch.round((ticks[i] + ticks[i + 1]) / 2.0).item()) for i in range(len(ticks) - 1)]
        imgs = []
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                imgs.append(extractor.preprocess(cropper(resizer(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))))
        cap.release()
        if not imgs:
            imgs = [extractor.preprocess(Image.new("RGB", (224, 224)))]
        feats = F.normalize(extractor.model.encode_image(torch.stack(imgs).to(device, dtype=extractor.dtype)).float(), dim=-1)
        clip_vid_embs.append(F.normalize(feats.mean(dim=0), dim=-1).cpu())
    clip_mat = torch.stack(clip_vid_embs, dim=0).to(device)

    all_frames, vid_frames = extract_all_video_features(video_paths, extractor, cfg, max_frames=16)
    prepacked = build_prepacked_cls([f.cls_feats for f in all_frames], device)
    pipe._cls_pack_cache[(id(all_frames), len(all_frames))] = prepacked
    pipe._cls_pack_cache[("__sig__", (id(all_frames), len(all_frames)))] = (id(all_frames[0].cls_feats), id(all_frames[-1].cls_feats))

    # Candidate scan
    mace_pqh = json.loads(args.mace_hits_json.read_text(encoding="utf-8")) if (args.mace_hits_json and args.mace_hits_json.exists()) else {}
    m_r1 = mace_pqh.get("vitb16_v16_final_balanced", {}).get("ret16_s2_r1")

    success_cands, failure_cands = [], []
    for i, row in df_ret.iterrows():
        gt_vid = stems[i]
        q = parse_caption_field(row["captions"])
        pq = dec.parse(q)
        if not pq.constraints or not pq.A or pq.is_taxonomic_conflict:
            continue
        t_e = F.normalize(extractor.encode_text([q]).float(), dim=-1)[0]
        sims = (t_e @ clip_mat.T).cpu().numpy()
        clip_order = np.argsort(-sims)
        clip_rank = int(np.where(clip_order == i)[0][0]) + 1
        top1_vid = stems[int(clip_order[0])]
        # Prefer strong visual negation success cases where Raw CLIP fails badly (ranks >= 3)
        if clip_rank >= 3 and (m_r1 is None or int(m_r1[i]) == 1) and len(success_cands) < 12:
            res = pipe.retrieve_videos(q, all_frames, mode="forall", return_diagnostics=True)
            s1_ids = [v for v, _ in res["stage1_ranked_videos"]]
            s2_ids = [v for v, _ in res["ranked_videos"]]
            s1_r = s1_ids.index(gt_vid) + 1
            s2_r = s2_ids.index(gt_vid) + 1
            vd = res["vid_diag"]
            v_dist = float(vd.get(top1_vid, {}).get("v_max", 0.0))
            v_gt = float(vd.get(gt_vid, {}).get("v_max", 0.0))
            if s2_r == 1 and v_dist >= 0.50 and v_gt <= 0.15:
                success_cands.append((v_dist - v_gt + 0.01 * min(clip_rank, 20), i, gt_vid, top1_vid, q, res, sims, clip_rank, s1_r, s2_r))
        # Failure candidate: GT dropped significantly by Stage 2 (hurt / false penalty)
        if len(failure_cands) < 8 and (m_r1 is None or int(m_r1[i]) == 0):
            res = pipe.retrieve_videos(q, all_frames, mode="forall", return_diagnostics=True)
            s1_ids = [v for v, _ in res["stage1_ranked_videos"]]
            s2_ids = [v for v, _ in res["ranked_videos"]]
            s1_r = s1_ids.index(gt_vid) + 1 if gt_vid in s1_ids else 999
            s2_r = s2_ids.index(gt_vid) + 1 if gt_vid in s2_ids else 999
            vd = res["vid_diag"]
            v_gt = float(vd.get(gt_vid, {}).get("v_max", 0.0))
            if s1_r <= 3 and s2_r >= 10 and v_gt >= 0.60:
                failure_cands.append((s2_r - s1_r, i, gt_vid, s2_ids[0], q, res, sims, clip_rank, s1_r, s2_r))
        if len(success_cands) >= 6 and len(failure_cands) >= 4:
            break

    cases_out: Dict[str, Any] = {}
    for role, cand_list in [("msrvtt_success_1", success_cands), ("msrvtt_failure_3a", failure_cands)]:
        if not cand_list:
            cases_out[role] = None
            continue
        cand_list.sort(key=lambda x: x[0], reverse=True)
        _, row_i, gt_vid, dist_vid, q, res, sims, clip_rank, s1_r, s2_r = cand_list[0]
        pq = res["parsed"]
        vd = res["vid_diag"]
        e_a, a_stats, c_vecs = pipe._prepare_query_vectors(pq)
        e_b = c_vecs[0]["r_vecs"][0]

        case_info: Dict[str, Any] = {
            "role": role,
            "dataset": "NegBench MSR-VTT R-Neg (ViT-B/16, 16f)",
            "row_index": int(row_i),
            "query": q,
            "parsed": _parsed_to_dict(pq),
            "gt_video_id": gt_vid,
            "distractor_video_id": dist_vid,
            "ranks": {
                "raw_clip_rank": int(clip_rank),
                "mace_stage1_rank": int(s1_r),
                "mace_stage2_rank": int(s2_r),
            },
            "clip_scores": {
                "gt": round(float(sims[stems.index(gt_vid)]), 4),
                "distractor": round(float(sims[stems.index(dist_vid)]), 4),
            },
            "videos": {},
        }
        for vtag, vid in [("gt", gt_vid), ("distractor", dist_vid)]:
            v_frames = vid_frames[vid]
            # Pick most informative frame (highest violation for distractor, highest A match for GT)
            best_fi = v_frames[len(v_frames) // 2]
            if vtag == "distractor":
                idxs = list(range(len(v_frames)))
                _, vt_l, _, _, _ = pipe.score_frames_stage2_batch_detailed(idxs, v_frames, pq, e_a, a_stats, c_vecs, batch_size=32)
                best_fi = v_frames[int(np.argmax(vt_l))]
            rgb = _read_video_mid_frame(stem_to_path[vid], best_fi.frame_idx)
            img_png = raw_dir / f"{role}_{vtag}_{vid}.png"
            rgb.save(img_png)
            hm_a, centers, vor_m = _extract_spatial_heatmap(rgb, extractor, cfg, e_a, use_naclip=True)
            hm_b, _, _ = _extract_spatial_heatmap(rgb, extractor, cfg, e_b, use_naclip=True)
            npz_path = raw_dir / f"{role}_{vtag}_{vid}_heatmaps.npz"
            np.savez_compressed(npz_path, heatmap_A=hm_a.astype(np.float16), heatmap_B=hm_b.astype(np.float16), vor_mask=vor_m)
            case_info["videos"][vtag] = {
                "video_id": vid,
                "selected_frame_idx": int(best_fi.frame_idx),
                "timestamp_sec": round(float(best_fi.timestamp), 2),
                "image_file": img_png.name,
                "heatmap_npz": npz_path.name,
                "geometry": _tile_boxes(*rgb.size, centers),
                "mace_diag": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v) for k, v in vd.get(vid, {}).items() if k != "v_sorted"},
                "constraint_breakdown": _compute_p_breakdown(pipe, best_fi, pq),
            }
        cases_out[role] = case_info
        print(f"[MINED {role}] q={q!r} | GT={gt_vid} (CLIP #{clip_rank} -> S1 #{s1_r} -> S2 #{s2_r}) vs dist={dist_vid}", flush=True)

    return {"mode": "msrvtt", "generated_utc": datetime.now(timezone.utc).isoformat(), "cases": cases_out}


def _score_coco_mcq_with_baseline(arch: str, ckpt_path: Optional[Path], img_p: Path, opts: List[str], device: str) -> List[float]:
    model, _, pre = open_clip.create_model_and_transforms(arch, pretrained="openai", device="cpu")
    if ckpt_path is not None:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["state_dict"] if (isinstance(raw, dict) and "state_dict" in raw) else (raw["model"] if (isinstance(raw, dict) and "model" in raw) else raw)
        model.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}, strict=False)
    model = model.half().to(device).eval()
    tok = open_clip.get_tokenizer(arch)
    with torch.inference_mode():
        im_t = pre(Image.open(img_p).convert("RGB")).unsqueeze(0).to(device, dtype=torch.float16)
        ie = F.normalize(model.encode_image(im_t).float(), dim=-1)[0]
        te = F.normalize(model.encode_text(tok(opts).to(device)).float(), dim=-1)
        sc = (te @ ie).cpu().tolist()
    del model
    torch.cuda.empty_cache()
    return [round(float(x), 4) for x in sc]


def run_coco_mining(args: argparse.Namespace) -> Dict[str, Any]:
    raw_dir = args.out_dir / "qualitative_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = MACEConfig.v16_final(clip_model_name="ViT-B-16", patch_grid_size=14, device=device, top_m_videos=100)
    extractor = ClearCLIPExtractor("ViT-B-16", "openai", device=device, use_fp16=True)
    rb = load_refbank(args.refbank_vitb16, device, cfg)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_coco_25k_v16_final import load_coco_cache_readonly

    dec = load_coco_cache_readonly(args.parsed_cache)
    pipe = MACEVRPipeline(cfg, extractor, rb, decomposer=dec)

    df_mcq = pd.read_csv(args.mcq_csv)
    coco_pqh = json.loads(args.mace_hits_json.read_text(encoding="utf-8")) if (args.mace_hits_json and args.mace_hits_json.exists()) else {}
    m_ind = coco_pqh.get("coco_vitb16_v16_final", {}).get("ind_perm24")

    # Optionally fetch NegCLIP+CC12M-NegFull checkpoint once to verify Case 2 live!
    negfull_ckpt: Optional[Path] = None
    drive_dir = Path("/tmp/negbench_drive_coco_mine")
    drive_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [sys.executable, "-m", "gdown", "--folder", "https://drive.google.com/drive/folders/1kSEq0mkV1t1T8GuOAM65iz_iAA7e5gxB", "-O", str(drive_dir), "--remaining-ok"],
            timeout=240,
            check=False,
        )
        for fp in sorted(drive_dir.rglob("*.p*")):
            low = f"{fp.parent.name}/{fp.name}".lower()
            if "negclip" in low and ("negfull" in low or "cc12m" in low) and fp.stat().st_size > 100_000_000:
                negfull_ckpt = fp
                break
    except Exception as exc:
        print(f"Note: NegCLIP+CC12M-NegFull optional verification skipped: {exc}", flush=True)

    # Mine COCO Success Case 2 (Hard Negative or Hybrid MCQ where MACE-VR is right and CLIP/NegCLIP+NegFull fail)
    candidates = []
    for i, row in df_mcq.iterrows():
        tmpl = str(row.get("correct_answer_template", "")).lower()
        if tmpl not in ("negative", "hybrid"):
            continue
        if m_ind is not None and m_ind[i] < 0.99:
            continue
        opts = [str(row[f"caption_{ci}"]).strip() for ci in range(4)]
        gt_i = int(row["correct_answer"])
        pq_gt = dec.parse(opts[gt_i])
        if not pq_gt.constraints or pq_gt.is_taxonomic_conflict:
            continue
        img_p = args.val_dir / Path(str(row["image_path"])).name
        if not img_p.exists():
            continue
        # Quick aspect ratio preference (16:9 / wide image nicely shows Voronoi bisector!)
        with Image.open(img_p) as im:
            w, h = im.size
        aspect = max(w / h, h / w)
        if aspect < 1.25:
            continue
        candidates.append((i, img_p, opts, gt_i, tmpl))
        if len(candidates) >= 80:
            break

    chosen_success = None
    for i, img_p, opts, gt_i, tmpl in candidates:
        # Check live OpenAI CLIP ViT-B/16 fails
        rgb = Image.open(img_p).convert("RGB")
        with torch.inference_mode():
            ie = F.normalize(extractor.model.encode_image(extractor.preprocess(rgb).unsqueeze(0).to(device, dtype=extractor.dtype)).float(), dim=-1)[0]
            te = F.normalize(extractor.encode_text(opts).float(), dim=-1)
            clip_sc = (te @ ie).cpu().tolist()
        if int(np.argmax(clip_sc)) == gt_i:
            continue
        # Check MACE-VR live scores
        w, h = rgb.size
        tiles, centers = extract_tiles(rgb, cfg.tile_input_size, cfg.aspect_single_threshold, cfg.tile_overlap_min)
        tiles, centers = tiles[:4], centers[:4]
        cf, pf = extractor.extract_tiles(tiles)
        pq, ps = quantize_int8_torch(pf)
        fr = FrameItem(video_id=img_p.stem, frame_idx=0, timestamp=0.0, cls_feats=cf.cpu(), patch_q=pq.cpu(), patch_scale=ps.cpu(), vor_mask=compute_voronoi_mask(w, h, centers, 14))
        out_m = pipe.score_mcq_options(opts, [fr], mcq_mode="independent")
        m_sc = out_m["independent_scores"]
        if int(np.argmax(m_sc)) != gt_i:
            continue
        # Verify NegCLIP+CC12M-NegFull also fails if checkpoint available
        nf_sc = None
        if negfull_ckpt is not None:
            nf_sc = _score_coco_mcq_with_baseline("ViT-B-32-quickgelu", negfull_ckpt, img_p, opts, device)
            if int(np.argmax(nf_sc)) == gt_i:
                continue
        chosen_success = (i, img_p, rgb, fr, opts, gt_i, tmpl, clip_sc, nf_sc, m_sc, out_m)
        break

    cases_out: Dict[str, Any] = {}
    if chosen_success is not None:
        i, img_p, rgb, fr, opts, gt_i, tmpl, clip_sc, nf_sc, m_sc, out_m = chosen_success
        img_png = raw_dir / f"coco_success_2_{img_p.stem}.png"
        rgb.save(img_png)
        pq_gt = dec.parse(opts[gt_i])
        e_a, _, c_vecs = pipe._prepare_query_vectors(pq_gt)
        e_b = c_vecs[0]["r_vecs"][0]
        hm_a, centers, vor_m = _extract_spatial_heatmap(rgb, extractor, cfg, e_a, use_naclip=True) if e_a is not None else (np.zeros((rgb.size[1], rgb.size[0]), dtype=np.float32), [(0.5, 0.5)], fr.vor_mask)
        hm_b, _, _ = _extract_spatial_heatmap(rgb, extractor, cfg, e_b, use_naclip=True)
        npz_path = raw_dir / f"coco_success_2_{img_p.stem}_heatmaps.npz"
        np.savez_compressed(npz_path, heatmap_A=hm_a.astype(np.float16), heatmap_B=hm_b.astype(np.float16), vor_mask=vor_m)
        cases_out["coco_success_2"] = {
            "role": "coco_success_2",
            "dataset": "NegBench COCO 2017 MCQ (ViT-B/16)",
            "row_index": int(i),
            "image_id": img_p.stem,
            "template": tmpl,
            "options": opts,
            "gt_idx": int(gt_i),
            "gt_parsed": _parsed_to_dict(pq_gt),
            "scores_per_option": {
                "openai_clip_vitb16": [round(float(x), 4) for x in clip_sc],
                "negclip_cc12m_negfull_vitb32": nf_sc,
                "mace_vr_v16_final_vitb16": [round(float(x), 4) for x in m_sc],
            },
            "predictions": {
                "openai_clip_vitb16": int(np.argmax(clip_sc)),
                "negclip_cc12m_negfull_vitb32": int(np.argmax(nf_sc)) if nf_sc is not None else None,
                "mace_vr_v16_final_vitb16": int(np.argmax(m_sc)),
            },
            "image_file": img_png.name,
            "heatmap_npz": npz_path.name,
            "geometry": _tile_boxes(*rgb.size, centers),
            "gt_constraint_breakdown": _compute_p_breakdown(pipe, fr, pq_gt),
        }
        print(f"[MINED coco_success_2] img={img_p.stem} tmpl={tmpl} gt={gt_i} clip_pred={np.argmax(clip_sc)} nf_pred={np.argmax(nf_sc) if nf_sc else None} mace_pred={np.argmax(m_sc)}", flush=True)
    else:
        cases_out["coco_success_2"] = None

    # Failure Case 3B: Figurative WordNet false-UNSAT from COCO R-Neg (26/5,000 cases)
    df_ret = pd.read_csv(args.neg_ret_csv)
    unsat_case = None
    for i, row in df_ret.iterrows():
        q = parse_caption_field(row["captions"]).strip()
        pq = dec.parse(q)
        if pq.is_taxonomic_conflict:
            img_p = args.val_dir / Path(str(row["filepath"])).name
            if not img_p.exists():
                continue
            rgb = Image.open(img_p).convert("RGB")
            img_png = raw_dir / f"coco_failure_3b_unsat_{img_p.stem}.png"
            rgb.save(img_png)
            unsat_case = {
                "role": "coco_failure_3b_unsat",
                "dataset": "NegBench COCO 2017 R-Neg (Parser / WordNet False UNSAT)",
                "row_index": int(i),
                "image_id": img_p.stem,
                "query": q,
                "parsed": _parsed_to_dict(pq),
                "image_file": img_png.name,
                "failure_category": "figurative_wordnet_false_unsat_or_parser_edge_case",
            }
            print(f"[MINED coco_failure_3b_unsat] img={img_p.stem} q={q!r} reason={pq.conflict_reason!r}", flush=True)
            break
    cases_out["coco_failure_3b_unsat"] = unsat_case

    return {"mode": "coco", "generated_utc": datetime.now(timezone.utc).isoformat(), "cases": cases_out}


def main() -> int:
    parser = argparse.ArgumentParser(description="Workstream 3: Mine qualitative cases & heatmaps for Fig. 4.")
    parser.add_argument("--mode", choices=["msrvtt", "coco"], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--parsed-cache", type=Path, required=True)
    parser.add_argument("--refbank-vitb16", type=Path, required=True)
    parser.add_argument("--mace-hits-json", type=Path, default=None)
    # MSR-VTT
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--retrieval-csv", type=Path, default=None)
    # COCO
    parser.add_argument("--val-dir", type=Path, default=None)
    parser.add_argument("--neg-ret-csv", type=Path, default=None)
    parser.add_argument("--mcq-csv", type=Path, default=None)
    args = parser.parse_args()

    res = run_msrvtt_mining(args) if args.mode == "msrvtt" else run_coco_mining(args)
    out_json = args.out_dir / f"qualitative_cases_{args.mode}.json"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved qualitative cases -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
