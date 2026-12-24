"""Evaluate frozen MACE-VR v15 (and exact OpenAI CLIP Zero-Shot baseline) on NegBench COCO.

Strictly reuses the unmodified v15 APIs from TranThanhLoi27/logical-video-retrieval:
  - method.calibration_bank (CalibrationRefBank, quantize_int8, quantize_int8_torch)
  - method.clearclip_extractor (ClearCLIPExtractor)
  - method.config (MACEConfig, ParsedQuery)
  - method.method1_decomposer (QueryDecomposer)
  - method.pipeline (FrameItem, MACEVRPipeline)
  - method.tiling_voronoi (compute_voronoi_mask, extract_tiles)
  - method.scripts.preparse_queries (run_preparse)

Zero test leakage:
  - RefBank is built strictly from COCO train2017 (0% overlap with val2017).
  - Real captions from captions_train2017.json are attached to RefBank entries when provided.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from method.calibration_bank import CalibrationRefBank, quantize_int8, quantize_int8_torch
from method.clearclip_extractor import ClearCLIPExtractor
from method.config import MACEConfig
from method.method1_decomposer import QueryDecomposer
from method.pipeline import FrameItem, MACEVRPipeline
from method.scoring_pipeline import (
    aggregate_video_score,
    check_unsatisfiable,
    stage1_rank_frames,
)
from method.scripts.preparse_queries import run_preparse
from method.tiling_voronoi import compute_voronoi_mask, extract_tiles


def _model_slug(clip_model: str) -> str:
    return clip_model.lower().replace("/", "-").replace(" ", "_")


def _patch_grid_for(clip_model: str) -> int:
    return 7 if "32" in clip_model else 14


def _find_path_col(df: pd.DataFrame) -> str:
    for col in ("filepath", "image_path", "file_name"):
        if col in df.columns:
            return col
    raise KeyError(f"Could not find image path column in CSV columns: {list(df.columns)}")


def _find_caption_col(df: pd.DataFrame) -> str:
    for col in ("captions", "caption"):
        if col in df.columns:
            return col
    raise KeyError(f"Could not find caption column in CSV columns: {list(df.columns)}")


def resolve_image_path(raw_path: str, img_dir: Path) -> Path:
    """Resolve NegBench CSV image path against local/Kaggle COCO image directory."""
    name = Path(str(raw_path)).name
    direct = img_dir / name
    if direct.exists():
        return direct
    # Handle zero-padded COCO numeric IDs if a CSV omits leading zeros
    stem = Path(name).stem
    if stem.isdigit():
        padded = img_dir / f"{int(stem):012d}.jpg"
        if padded.exists():
            return padded
    return direct


def parse_captions_list(val: object) -> List[str]:
    """Parse either a Python-list string of captions or a plain single caption string."""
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


def collect_coco_unique_queries(
    neg_ret_csv: Optional[Path],
    mcq_csv: Optional[Path],
    max_neg_caps_per_img: int = 0,
) -> List[str]:
    """Collect deduplicated queries across multi-caption Retrieval CSV and 4-choice MCQ CSV."""
    queries: List[str] = []
    if neg_ret_csv is not None and neg_ret_csv.exists():
        df = pd.read_csv(neg_ret_csv)
        cap_col = _find_caption_col(df)
        for val in df[cap_col]:
            caps = parse_captions_list(val)
            if max_neg_caps_per_img > 0:
                caps = caps[:max_neg_caps_per_img]
            queries.extend(caps)

    if mcq_csv is not None and mcq_csv.exists():
        df = pd.read_csv(mcq_csv)
        for ci in range(4):
            col = f"caption_{ci}"
            if col in df.columns:
                queries.extend(str(x).strip() for x in df[col] if str(x).strip() and str(x).strip().lower() != "nan")

    return list(dict.fromkeys(queries))


def load_train_captions_map(captions_json: Optional[Path]) -> Dict[str, str]:
    """Load COCO captions_train2017.json -> {filename_stem: joined_captions}."""
    if captions_json is None or not captions_json.exists():
        return {}
    print(f"Loading COCO train captions from {captions_json}...", flush=True)
    with open(captions_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    id_to_stem: Dict[int, str] = {}
    for img in data.get("images", []):
        id_to_stem[int(img["id"])] = Path(str(img["file_name"])).stem
    grouped: Dict[str, List[str]] = {}
    for ann in data.get("annotations", []):
        stem = id_to_stem.get(int(ann["image_id"]))
        if stem is not None:
            cap = str(ann.get("caption", "")).strip()
            if cap:
                grouped.setdefault(stem, []).append(cap)
    return {k: " ".join(v) for k, v in grouped.items()}


def build_coco_refbank(
    train_img_dir: Path,
    out_path: Path,
    clip_model: str,
    captions_json: Optional[Path] = None,
    num_clips: int = 2000,
    seed: int = 42,
    device: str = "cuda",
) -> Path:
    """Build zero-leakage CalibrationRefBank strictly from COCO train2017."""
    if not train_img_dir.exists():
        raise FileNotFoundError(f"COCO train2017 image directory not found: {train_img_dir}")

    all_imgs = sorted(train_img_dir.glob("*.jpg"))
    if not all_imgs:
        all_imgs = sorted([p for p in train_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not all_imgs:
        raise RuntimeError(f"No images found inside {train_img_dir}")

    rng = random.Random(seed)
    chosen = list(all_imgs)
    rng.shuffle(chosen)
    # Over-sample slightly in case any image fails to decode
    chosen_pool = chosen[: min(len(chosen), num_clips + 100)]
    cap_map = load_train_captions_map(captions_json)
    print(
        f"[{clip_model}] Building COCO train2017 RefBank (target={num_clips}, "
        f"available={len(all_imgs)}, captions_loaded={len(cap_map)})...",
        flush=True,
    )

    patch_grid = _patch_grid_for(clip_model)
    cfg = MACEConfig(clip_model_name=clip_model, patch_grid_size=patch_grid, device=device)
    eff_dev = str(torch.device(cfg.device if torch.cuda.is_available() else "cpu"))
    extractor = ClearCLIPExtractor(
        model_name=cfg.clip_model_name,
        pretrained=cfg.clip_pretrained,
        device=eff_dev,
        use_fp16=cfg.use_fp16,
    )

    max_tiles = 4
    patches_per_tile = cfg.patch_grid_size * cfg.patch_grid_size
    max_patches = max_tiles * patches_per_tile
    d_clip = 512

    cls_list, cls_scale_list, cls_len_list = [], [], []
    patch_list, patch_scale_list, patch_len_list = [], [], []
    captions: List[str] = []

    pbar = tqdm(chosen_pool, total=num_clips, desc=f"RefBank {clip_model}")
    for img_path in pbar:
        if len(captions) >= num_clips:
            break
        try:
            with Image.open(img_path) as im:
                img = im.convert("RGB")
        except Exception:
            continue

        tiles, _ = extract_tiles(
            img,
            tile_size=cfg.tile_input_size,
            single_thresh=cfg.aspect_single_threshold,
            min_overlap=cfg.tile_overlap_min,
        )
        tiles = tiles[:max_tiles]
        cls_feats, patch_feats = extractor.extract_tiles(tiles)  # (T, D), (T, G, G, D)
        n_t = int(cls_feats.shape[0])
        p_flat = patch_feats.reshape(n_t * patches_per_tile, d_clip).cpu().numpy()
        c_arr = cls_feats.cpu().numpy()

        c_q, c_s = quantize_int8(c_arr)
        p_q, p_s = quantize_int8(p_flat)

        c_pad_q = np.zeros((max_tiles, d_clip), dtype=np.int8)
        c_pad_s = np.zeros((max_tiles,), dtype=np.float16)
        c_pad_q[:n_t] = c_q
        c_pad_s[:n_t] = c_s

        p_pad_q = np.zeros((max_patches, d_clip), dtype=np.int8)
        p_pad_s = np.zeros((max_patches,), dtype=np.float16)
        p_pad_q[: n_t * patches_per_tile] = p_q
        p_pad_s[: n_t * patches_per_tile] = p_s

        cls_list.append(c_pad_q)
        cls_scale_list.append(c_pad_s)
        cls_len_list.append(n_t)
        patch_list.append(p_pad_q)
        patch_scale_list.append(p_pad_s)
        patch_len_list.append(n_t * patches_per_tile)
        captions.append(cap_map.get(img_path.stem, ""))

    pbar.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "captions": captions,
            "patch_q": torch.from_numpy(np.stack(patch_list)),
            "patch_scale": torch.from_numpy(np.stack(patch_scale_list)),
            "patch_valid_len": torch.tensor(patch_len_list, dtype=torch.int32),
            "cls_q": torch.from_numpy(np.stack(cls_list)),
            "cls_scale": torch.from_numpy(np.stack(cls_scale_list)),
            "cls_valid_len": torch.tensor(cls_len_list, dtype=torch.int32),
            "patch_grid_size": cfg.patch_grid_size,
        },
        out_path,
    )
    n_with_cap = sum(1 for c in captions if c)
    print(
        f"Saved COCO RefBank ({len(captions)} images, {n_with_cap} with captions, "
        f"grid={cfg.patch_grid_size}x{cfg.patch_grid_size}) -> {out_path}",
        flush=True,
    )

    del extractor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def load_refbank(path: Path, device: str, cfg: MACEConfig) -> CalibrationRefBank:
    data = torch.load(path, map_location=device)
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


def _encode_texts_batched(extractor: ClearCLIPExtractor, texts: Sequence[str], batch_size: int = 256) -> torch.Tensor:
    unique_texts = list(dict.fromkeys(texts))
    idx_map = {t: i for i, t in enumerate(unique_texts)}
    embs = []
    with torch.inference_mode():
        for i in range(0, len(unique_texts), batch_size):
            batch = unique_texts[i : i + batch_size]
            embs.append(F.normalize(extractor.encode_text(batch).float(), dim=-1).cpu())
    uniq_mat = torch.cat(embs, dim=0)
    gather_idx = torch.tensor([idx_map[t] for t in texts], dtype=torch.long)
    return uniq_mat[gather_idx]


def _recall_at_k_matrix(
    text_embs: torch.Tensor,
    img_embs: torch.Tensor,
    gt_img_indices: Sequence[int],
    device: str,
    ks: Tuple[int, ...] = (1, 5, 10),
    batch_size: int = 512,
) -> Dict[str, float]:
    img_gpu = F.normalize(img_embs.float(), dim=-1).to(device)
    gt_t = torch.tensor(gt_img_indices, dtype=torch.long, device=device)
    hits = {k: 0 for k in ks}
    max_k = max(ks)
    total = len(gt_img_indices)
    with torch.inference_mode():
        for start in range(0, total, batch_size):
            t_b = F.normalize(text_embs[start : start + batch_size].float(), dim=-1).to(device)
            g_b = gt_t[start : start + batch_size].unsqueeze(1)
            scores = t_b @ img_gpu.T
            topk = torch.topk(scores, k=min(max_k, scores.shape[1]), dim=1).indices
            for k in ks:
                hits[k] += int((topk[:, :k] == g_b).any(dim=1).sum().item())
    return {f"R@{k}": round(100.0 * hits[k] / max(1, total), 2) for k in ks}


def _stage1_recall_vectorized(
    all_frames: Sequence[FrameItem],
    text_embs: torch.Tensor,
    gt_img_indices: Sequence[int],
    device: str,
    ks: Tuple[int, ...] = (1, 5, 10),
    batch_size: int = 512,
) -> Dict[str, float]:
    """Exact replica of stage1_rank_frames (K=0 affirmative) vectorized over thousands of captions."""
    n_imgs = len(all_frames)
    t_max = max(int(f.cls_feats.shape[0]) for f in all_frames)
    d_dim = int(all_frames[0].cls_feats.shape[-1])
    padded = torch.zeros((n_imgs, t_max, d_dim), dtype=torch.float32, device=device)
    mask = torch.zeros((n_imgs, t_max), dtype=torch.bool, device=device)
    for i, f in enumerate(all_frames):
        nt = int(f.cls_feats.shape[0])
        padded[i, :nt] = f.cls_feats.to(device, dtype=torch.float32)
        mask[i, :nt] = True
    mean_cls = (padded * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
    mean_cls = F.normalize(mean_cls, dim=-1)  # (N, D)
    padded_flat = padded.reshape(n_imgs * t_max, d_dim)  # (N*T, D)
    inv_mask = ~mask

    gt_t = torch.tensor(gt_img_indices, dtype=torch.long, device=device)
    hits = {k: 0 for k in ks}
    max_k = max(ks)
    total = len(gt_img_indices)
    with torch.inference_mode():
        for start in range(0, total, batch_size):
            t_b = F.normalize(text_embs[start : start + batch_size].float(), dim=-1).to(device)  # (B, D)
            g_b = gt_t[start : start + batch_size].unsqueeze(1)
            s_mean = t_b @ mean_cls.T  # (B, N)
            s_tiles = (t_b @ padded_flat.T).reshape(t_b.shape[0], n_imgs, t_max)
            s_tiles = s_tiles.masked_fill(inv_mask.unsqueeze(0), -1e4)
            s_max = s_tiles.max(dim=2).values
            scores = 0.5 * s_mean + 0.5 * s_max
            topk = torch.topk(scores, k=min(max_k, scores.shape[1]), dim=1).indices
            for k in ks:
                hits[k] += int((topk[:, :k] == g_b).any(dim=1).sum().item())
    return {f"R@{k}": round(100.0 * hits[k] / max(1, total), 2) for k in ks}


def _mcq_template_bucket(tmpl: str) -> str:
    low = str(tmpl).strip().lower()
    if "hybrid" in low:
        return "hybrid"
    if "neg" in low:
        return "negative"
    if "pos" in low or "aff" in low:
        return "positive"
    return low or "other"


def _summarize_mcq(hits: Sequence[int], templates: Sequence[str]) -> Dict[str, object]:
    n = len(hits)
    by_type: Dict[str, List[int]] = {}
    for h, t in zip(hits, templates):
        by_type.setdefault(_mcq_template_bucket(t), []).append(int(h))
    neg_hyb = by_type.get("negative", []) + by_type.get("hybrid", [])
    neg_viol = round(100.0 * (1.0 - (sum(neg_hyb) / len(neg_hyb))), 2) if neg_hyb else None
    return {
        "N": n,
        "overall": round(100.0 * sum(hits) / max(1, n), 2),
        "by_type": {k: {"N": len(v), "acc": round(100.0 * sum(v) / len(v), 2)} for k, v in sorted(by_type.items())},
        "neg_violation": neg_viol,
    }


def _index_coco_images(
    unique_paths: Sequence[Path],
    extractor: ClearCLIPExtractor,
    cfg: MACEConfig,
    compute_baseline_cls: bool,
    max_tiles_cap: int = 4,
    tile_batch_size: int = 64,
) -> Tuple[List[FrameItem], Dict[str, FrameItem], Optional[torch.Tensor], Dict[str, int]]:
    """Extract center-crop baseline [CLS] and Voronoi ClearCLIP int8 patches for unique COCO val2017 images."""
    all_frames: List[FrameItem] = []
    img_frame_map: Dict[str, FrameItem] = {}
    img_idx_map: Dict[str, int] = {}

    pending_tiles: List[Image.Image] = []
    pending_base_imgs: List[torch.Tensor] = []
    pending_meta: List[Tuple[FrameItem, int, int]] = []  # (item, start_tile, end_tile)
    base_cls_list: List[torch.Tensor] = []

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
        all_cls = torch.cat(cls_chunks, dim=0)
        all_pq = torch.cat(q_chunks, dim=0)
        all_ps = torch.cat(s_chunks, dim=0)
        for item, s_i, e_i in pending_meta:
            item.cls_feats = all_cls[s_i:e_i]
            item.patch_q = all_pq[s_i:e_i]
            item.patch_scale = all_ps[s_i:e_i]

        if compute_baseline_cls and pending_base_imgs:
            with torch.inference_mode():
                for s in range(0, len(pending_base_imgs), tile_batch_size):
                    batch_t = torch.stack(pending_base_imgs[s : s + tile_batch_size]).to(
                        extractor.device, dtype=extractor.dtype
                    )
                    emb = F.normalize(extractor.model.encode_image(batch_t).float(), dim=-1)
                    base_cls_list.append(emb.cpu())

        pending_tiles.clear()
        pending_base_imgs.clear()
        pending_meta.clear()

    missing = 0
    for img_path in tqdm(unique_paths, desc=f"Indexing COCO val2017 ({cfg.clip_model_name})"):
        stem = img_path.stem
        if stem in img_frame_map:
            continue
        if not img_path.exists():
            missing += 1
            continue
        try:
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                tiles, centers = extract_tiles(
                    rgb,
                    tile_size=cfg.tile_input_size,
                    single_thresh=cfg.aspect_single_threshold,
                    min_overlap=cfg.tile_overlap_min,
                )
                tiles = tiles[:max_tiles_cap]
                centers = centers[:max_tiles_cap]
                vor_m = compute_voronoi_mask(w, h, centers, cfg.patch_grid_size)
                base_tensor = extractor.preprocess(rgb) if compute_baseline_cls else None
        except Exception:
            missing += 1
            continue

        item = FrameItem(video_id=stem, frame_idx=0, timestamp=0.0, image=None)
        item.vor_mask = vor_m
        s_i = len(pending_tiles)
        pending_tiles.extend(tiles)
        e_i = len(pending_tiles)
        pending_meta.append((item, s_i, e_i))
        if base_tensor is not None:
            pending_base_imgs.append(base_tensor)

        img_idx_map[stem] = len(all_frames)
        img_frame_map[stem] = item
        all_frames.append(item)

        if len(pending_tiles) >= 128:
            _flush()

    _flush()
    if missing:
        print(f"WARNING: Skipped {missing} missing/unreadable images.", flush=True)
    base_mat = torch.cat(base_cls_list, dim=0) if (compute_baseline_cls and base_cls_list) else None
    return all_frames, img_frame_map, base_mat, img_idx_map


def _prepare_qvecs_cached(
    pipeline: MACEVRPipeline,
    raw_query: str,
    qvec_cache: Dict[str, Tuple],
):
    """Parse query and cache (parsed, e_A, a_stats, constraint_vecs) for zero redundant RefBank/CLIP text work."""
    cached = qvec_cache.get(raw_query)
    if cached is not None:
        return cached
    parsed = pipeline.decomposer.parse(raw_query)
    if parsed.is_taxonomic_conflict:
        entry = (parsed, None, None, [])
    else:
        e_a, a_stats, c_vecs = pipeline._prepare_query_vectors(parsed)
        entry = (parsed, e_a, a_stats, c_vecs)
    qvec_cache[raw_query] = entry
    return entry


def retrieve_images_fast(
    pipeline: MACEVRPipeline,
    raw_query: str,
    all_frames: List[FrameItem],
    img_stems: List[str],
    prepacked_cls: Tuple[torch.Tensor, torch.Tensor],
    cls_all: List[torch.Tensor],
    qvec_cache: Dict[str, Tuple],
) -> Dict[str, object]:
    """Vectorized 1-frame-per-image replica of MACEVRPipeline.retrieve_videos(..., mode='forall')."""
    cfg = pipeline.cfg
    parsed, e_a, a_stats, constraint_vecs = _prepare_qvecs_cached(pipeline, raw_query, qvec_cache)
    if parsed.is_taxonomic_conflict:
        return {"unsatisfiable": True, "ranked_videos": [], "stage1_ranked_videos": []}

    s_a_cls, z_k_mat, _ = stage1_rank_frames(
        cls_all, None, parsed, e_a, constraint_vecs, cfg, prepacked_cls=prepacked_cls
    )
    if z_k_mat.shape[1] > 0:
        z_max = z_k_mat.max(axis=1)
        if parsed.A:
            p_stage1 = np.maximum(0.0, z_max - cfg.stage1_z_threshold)
            v_s1 = s_a_cls - cfg.alpha_steer * p_stage1
        else:
            v_s1 = -z_max
    else:
        v_s1 = s_a_cls if parsed.A else np.zeros(len(all_frames), dtype=np.float32)

    order = np.argsort(-v_s1, kind="stable")
    n_top = min(cfg.top_m_videos, len(all_frames))
    top_idxs = order[:n_top].tolist()
    motion_scales = [0.25] * n_top if cfg.temporal_motion_guard else None

    sc_all, vt_all, pa_all, za_all = pipeline.score_frames_stage2_batch(
        top_idxs,
        all_frames,
        parsed,
        e_a,
        a_stats,
        constraint_vecs,
        motion_scale_per_frame=motion_scales,
    )

    has_a = bool(parsed.A)
    ranked_videos: List[Tuple[str, float]] = []
    pool_p_a: List[float] = []
    pool_z_a: List[float] = []
    pool_v_max: List[float] = []
    for pos_i, frame_idx in enumerate(top_idxs):
        sc = sc_all[pos_i]
        vt = vt_all[pos_i]
        s_pos = sc + cfg.lambda_penalty * vt
        s_vid_pos_override = None
        if has_a and a_stats is not None:
            mu_a, sig_a, _ = a_stats
            z_a_vid = max(-5.0, float((s_a_cls[frame_idx] - mu_a) / sig_a))
            s_vid_pos_override = float(0.20 * z_a_vid)
        vid_score = aggregate_video_score(
            [s_pos],
            [vt],
            has_a,
            mode="forall",
            lambda_penalty=cfg.lambda_penalty,
            s_vid_pos_override=s_vid_pos_override,
        )
        ranked_videos.append((img_stems[frame_idx], vid_score))
        pool_p_a.append(pa_all[pos_i])
        pool_z_a.append(za_all[pos_i])
        pool_v_max.append(vt)

    ranked_videos.sort(key=lambda x: x[1], reverse=True)
    unsat = check_unsatisfiable(has_a, pool_p_a, pool_z_a, pool_v_max, cfg)
    s1_top = [(img_stems[i], float(v_s1[i])) for i in order[: min(100, len(order))]]
    return {
        "unsatisfiable": unsat,
        "ranked_videos": ranked_videos,
        "stage1_ranked_videos": s1_top,
    }


def score_single_image_mcq_fast(
    pipeline: MACEVRPipeline,
    raw_query: str,
    img_idx: int,
    all_frames: List[FrameItem],
    qvec_cache: Dict[str, Tuple],
) -> float:
    """Bit-exact fast equivalent of pipeline.retrieve_videos(q, [all_frames[img_idx]], mode='forall')."""
    cfg = pipeline.cfg
    parsed, e_a, a_stats, constraint_vecs = _prepare_qvecs_cached(pipeline, raw_query, qvec_cache)
    if parsed.is_taxonomic_conflict:
        return -1e4

    has_a = bool(parsed.A)
    s_vid_pos_override = None
    if has_a and a_stats is not None and e_a is not None:
        cls_f = all_frames[img_idx].cls_feats.to(e_a.device, dtype=torch.float32)
        e_a_vec = e_a.float().view(-1)
        sims_a = torch.matmul(cls_f, e_a_vec)
        s_max = float(sims_a.max().item())
        mean_cls = F.normalize(cls_f.mean(dim=0, keepdim=True), dim=-1)
        s_mean = float(torch.matmul(mean_cls, e_a_vec).item())
        s_a_val = 0.5 * s_mean + 0.5 * s_max
        mu_a, sig_a, _ = a_stats
        z_a_vid = max(-5.0, float((s_a_val - mu_a) / sig_a))
        s_vid_pos_override = float(0.20 * z_a_vid)

    motion_scales = [0.25] if cfg.temporal_motion_guard else None
    sc_all, vt_all, _, _ = pipeline.score_frames_stage2_batch(
        [img_idx],
        all_frames,
        parsed,
        e_a,
        a_stats,
        constraint_vecs,
        motion_scale_per_frame=motion_scales,
    )
    sc = sc_all[0]
    vt = vt_all[0]
    s_pos = sc + cfg.lambda_penalty * vt
    return aggregate_video_score(
        [s_pos],
        [vt],
        has_a,
        mode="forall",
        lambda_penalty=cfg.lambda_penalty,
        s_vid_pos_override=s_vid_pos_override,
    )


def evaluate_coco_backbone(
    clip_model: str,
    val_img_dir: Path,
    refbank_path: Path,
    parsed_cache_path: Path,
    neg_ret_csv: Optional[Path],
    std_ret_csv: Optional[Path],
    mcq_csv: Optional[Path],
    task: str,
    max_images: int,
    max_neg_caps_per_img: int,
    device: str,
    skip_baseline: bool,
    partial_out_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Run exact frozen MACE-VR v15 (+ optional OpenAI CLIP baseline) on NegBench COCO."""
    t0 = time.time()
    patch_grid = _patch_grid_for(clip_model)
    # Keep all frozen MACE-VR v15 defaults strictly unmodified
    cfg = MACEConfig(
        clip_model_name=clip_model,
        patch_grid_size=patch_grid,
        device=device,
        dual_scale_global_cls=True,
        naclip_spatial_smooth=True,
        auto_context_orthogonal=True,
        strict_primary_concept=True,
    )
    eff_dev = str(torch.device(cfg.device if torch.cuda.is_available() else "cpu"))

    extractor = ClearCLIPExtractor(
        model_name=cfg.clip_model_name,
        pretrained=cfg.clip_pretrained,
        device=eff_dev,
        use_fp16=cfg.use_fp16,
    )
    # Verify ClearCLIP [CLS] matches open_clip.encode_image
    with torch.inference_mode():
        _dummy = Image.new("RGB", (224, 224), color=(120, 160, 200))
        _cls_test, _ = extractor.extract_tiles([_dummy])
        _inp = extractor.preprocess(_dummy).unsqueeze(0).to(extractor.device, dtype=extractor.dtype)
        _ref = F.normalize(extractor.model.encode_image(_inp).float(), dim=-1)
        _cos = float(F.cosine_similarity(_cls_test.float(), _ref, dim=-1).item())
        print(f"[{clip_model}] ClearCLIP [CLS] vs open_clip cosine = {_cos:.6f}", flush=True)
        assert _cos > 0.999, f"ClearCLIP [CLS] mismatch: cosine={_cos:.6f}"

    ref_bank = load_refbank(refbank_path, eff_dev, cfg)
    decomposer = QueryDecomposer()
    n_loaded = decomposer.load_cache_jsonl(str(parsed_cache_path))
    print(f"[{clip_model}] Loaded {n_loaded} parsed queries from {parsed_cache_path}", flush=True)
    pipeline = MACEVRPipeline(cfg, extractor, ref_bank, decomposer=decomposer)

    run_ret = task in ("both", "retrieval")
    run_mcq = task in ("both", "mcq")

    df_neg = pd.read_csv(neg_ret_csv) if (run_ret and neg_ret_csv and neg_ret_csv.exists()) else None
    df_std = pd.read_csv(std_ret_csv) if (run_ret and std_ret_csv and std_ret_csv.exists()) else None
    df_mcq = pd.read_csv(mcq_csv) if (run_mcq and mcq_csv and mcq_csv.exists()) else None

    if max_images > 0:
        if df_neg is not None:
            df_neg = df_neg.head(max_images)
        if df_std is not None:
            df_std = df_std.head(max_images)
        if df_mcq is not None:
            df_mcq = df_mcq.head(max_images)

    # Collect union of unique validation image paths so every image is encoded exactly once
    unique_path_map: Dict[str, Path] = {}
    for df_part in (df_neg, df_std, df_mcq):
        if df_part is None:
            continue
        pcol = _find_path_col(df_part)
        for raw_p in df_part[pcol]:
            p = resolve_image_path(str(raw_p), val_img_dir)
            unique_path_map.setdefault(p.stem, p)

    all_frames, img_frame_map, base_img_embs, img_idx_map = _index_coco_images(
        list(unique_path_map.values()),
        extractor=extractor,
        cfg=cfg,
        compute_baseline_cls=not skip_baseline,
    )
    print(f"[{clip_model}] Indexed {len(all_frames)} unique COCO val2017 images.", flush=True)

    result: Dict[str, object] = {
        "clip_model": clip_model,
        "patch_grid_size": patch_grid,
        "n_indexed_images": len(all_frames),
        "mace_config": {
            "dual_scale_global_cls": cfg.dual_scale_global_cls,
            "naclip_spatial_smooth": cfg.naclip_spatial_smooth,
            "auto_context_orthogonal": cfg.auto_context_orthogonal,
            "strict_primary_concept": cfg.strict_primary_concept,
        },
        "baseline_clip": {},
        "mace_vr_v15": {},
    }

    # Pre-pack Stage 1 [CLS] tensor once for all COCO images (zero per-query reallocation)
    cls_all = [f.cls_feats for f in all_frames]
    img_stems = [f.video_id for f in all_frames]
    if all_frames:
        t_max = max(int(t.shape[0]) for t in cls_all)
        d_dim = int(cls_all[0].shape[-1])
        padded_cls = torch.zeros((len(all_frames), t_max, d_dim), dtype=torch.float32, device=extractor.device)
        tile_mask = torch.zeros((len(all_frames), t_max), dtype=torch.bool, device=extractor.device)
        for idx_t, feat in enumerate(cls_all):
            nt = int(feat.shape[0])
            padded_cls[idx_t, :nt] = feat.to(extractor.device, dtype=torch.float32)
            tile_mask[idx_t, :nt] = True
        prepacked_cls: Tuple[torch.Tensor, torch.Tensor] = (padded_cls, tile_mask)
    else:
        prepacked_cls = (torch.empty(0), torch.empty(0, dtype=torch.bool))
    qvec_cache: Dict[str, Tuple] = {}

    def _save_partial() -> None:
        if partial_out_path is not None:
            result["elapsed_sec"] = round(time.time() - t0, 1)
            if torch.cuda.is_available():
                result["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
            partial_out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[Saved checkpoint] -> {partial_out_path}", flush=True)

    # --- 1. NegBench COCO Negated Retrieval (R-Neg@1/5/10) ---
    if df_neg is not None:
        pcol = _find_path_col(df_neg)
        ccol = _find_caption_col(df_neg)
        neg_pairs: List[Tuple[str, int, str]] = []
        for _, row in df_neg.iterrows():
            stem = resolve_image_path(str(row[pcol]), val_img_dir).stem
            if stem not in img_idx_map:
                continue
            caps = parse_captions_list(row[ccol])
            if max_neg_caps_per_img > 0:
                caps = caps[:max_neg_caps_per_img]
            for q in caps:
                neg_pairs.append((stem, img_idx_map[stem], q))

        # Baseline CLIP Zero-Shot R-Neg
        if not skip_baseline and base_img_embs is not None and neg_pairs:
            t_embs = _encode_texts_batched(extractor, [x[2] for x in neg_pairs])
            b_rneg = _recall_at_k_matrix(t_embs, base_img_embs, [x[1] for x in neg_pairs], eff_dev)
            b_rneg["N_queries"] = len(neg_pairs)
            b_rneg["N_images"] = len(all_frames)
            result["baseline_clip"]["R_Neg"] = b_rneg
            print(f"[Baseline CLIP {clip_model} | COCO R-Neg | Q={len(neg_pairs)}] {b_rneg}", flush=True)
            _save_partial()

        # MACE-VR v15 R-Neg (Stage 1 + Stage 2 + UNSAT) — fast vectorized path with live equivalence check
        if neg_pairs:
            max_diff_rneg = 0.0
            for _, _, q_chk in neg_pairs[: min(3, len(neg_pairs))]:
                ref_res = pipeline.retrieve_videos(q_chk, all_frames, mode="forall")
                fast_res = retrieve_images_fast(pipeline, q_chk, all_frames, img_stems, prepacked_cls, cls_all, qvec_cache)
                assert ref_res.get("unsatisfiable") == fast_res.get("unsatisfiable"), (
                    f"UNSAT mismatch on {q_chk!r}: {ref_res.get('unsatisfiable')} vs {fast_res.get('unsatisfiable')}"
                )
                ref_top = ref_res["ranked_videos"][:10]
                fast_top = fast_res["ranked_videos"][:10]
                ref_ids = [v for v, _ in ref_top]
                fast_ids = [v for v, _ in fast_top]
                for (rv, rs), (fv, fs) in zip(ref_top, fast_top):
                    max_diff_rneg = max(max_diff_rneg, abs(float(rs) - float(fs)))
                assert ref_ids == fast_ids and max_diff_rneg < 1e-4, (
                    f"R-Neg equivalence check FAILED on {q_chk!r}: ids={ref_ids} vs {fast_ids}, max_diff={max_diff_rneg}"
                )
            pipeline._cls_pack_cache.clear()
            print(f"[{clip_model}] R-Neg equivalence check PASSED (max diff = {max_diff_rneg:.2e})", flush=True)

            r1 = r5 = r10 = unsat = 0
            s1_r1 = s1_r5 = s1_r10 = s1_r100 = 0
            for gt_stem, _, query in tqdm(neg_pairs, desc=f"MACE v15 COCO R-Neg ({clip_model})"):
                res = retrieve_images_fast(pipeline, query, all_frames, img_stems, prepacked_cls, cls_all, qvec_cache)
                if res.get("unsatisfiable"):
                    unsat += 1
                s1_ids = [v for v, _ in res.get("stage1_ranked_videos", [])]
                if gt_stem in s1_ids[:1]:
                    s1_r1 += 1
                if gt_stem in s1_ids[:5]:
                    s1_r5 += 1
                if gt_stem in s1_ids[:10]:
                    s1_r10 += 1
                if gt_stem in s1_ids[:100]:
                    s1_r100 += 1

                s2_ids = [v for v, _ in res["ranked_videos"]]
                if gt_stem in s2_ids[:1]:
                    r1 += 1
                if gt_stem in s2_ids[:5]:
                    r5 += 1
                if gt_stem in s2_ids[:10]:
                    r10 += 1

            n_q = len(neg_pairs)
            m_s1 = {
                "N_queries": n_q,
                "N_images": len(all_frames),
                "R@1": round(100.0 * s1_r1 / n_q, 2),
                "R@5": round(100.0 * s1_r5 / n_q, 2),
                "R@10": round(100.0 * s1_r10 / n_q, 2),
                "R@100": round(100.0 * s1_r100 / n_q, 2),
            }
            m_s2 = {
                "N_queries": n_q,
                "N_images": len(all_frames),
                "R@1": round(100.0 * r1 / n_q, 2),
                "R@5": round(100.0 * r5 / n_q, 2),
                "R@10": round(100.0 * r10 / n_q, 2),
                "UNSAT": round(100.0 * unsat / n_q, 2),
            }
            result["mace_vr_v15"]["R_Neg_Stage1"] = m_s1
            result["mace_vr_v15"]["R_Neg_Stage2"] = m_s2
            print(f"[MACE-VR v15 {clip_model} | COCO R-Neg Stage 1] {m_s1}", flush=True)
            print(f"[MACE-VR v15 {clip_model} | COCO R-Neg Stage 2] {m_s2}", flush=True)
            _save_partial()

    # --- 2. NegBench COCO Standard Affirmative Retrieval (R-Std@1/5/10) ---
    if df_std is not None:
        pcol = _find_path_col(df_std)
        ccol = _find_caption_col(df_std)
        std_pairs: List[Tuple[str, int, str]] = []
        for _, row in df_std.iterrows():
            stem = resolve_image_path(str(row[pcol]), val_img_dir).stem
            if stem not in img_idx_map:
                continue
            for q in parse_captions_list(row[ccol]):
                std_pairs.append((stem, img_idx_map[stem], q))

        if std_pairs:
            t_embs_std = _encode_texts_batched(extractor, [x[2] for x in std_pairs])
            gt_std = [x[1] for x in std_pairs]
            if not skip_baseline and base_img_embs is not None:
                b_rstd = _recall_at_k_matrix(t_embs_std, base_img_embs, gt_std, eff_dev)
                b_rstd["N_queries"] = len(std_pairs)
                b_rstd["N_images"] = len(all_frames)
                result["baseline_clip"]["R_Std"] = b_rstd
                print(f"[Baseline CLIP {clip_model} | COCO R-Std | Q={len(std_pairs)}] {b_rstd}", flush=True)

            m_rstd = _stage1_recall_vectorized(all_frames, t_embs_std, gt_std, eff_dev)
            m_rstd["N_queries"] = len(std_pairs)
            m_rstd["N_images"] = len(all_frames)
            result["mace_vr_v15"]["R_Std"] = m_rstd
            print(f"[MACE-VR v15 {clip_model} | COCO R-Std | Q={len(std_pairs)}] {m_rstd}", flush=True)
            _save_partial()

    # --- 3. NegBench COCO MCQ (4-choice) ---
    if df_mcq is not None:
        pcol = _find_path_col(df_mcq)
        valid_rows = []
        for _, row in df_mcq.iterrows():
            stem = resolve_image_path(str(row[pcol]), val_img_dir).stem
            if stem in img_frame_map:
                valid_rows.append((stem, row))

        if not skip_baseline and base_img_embs is not None and valid_rows:
            all_caps = [str(row[f"caption_{ci}"]) for _, row in valid_rows for ci in range(4)]
            cap_embs = _encode_texts_batched(extractor, all_caps).reshape(len(valid_rows), 4, -1)
            b_hits, b_tmpls = [], []
            for idx_r, (stem, row) in enumerate(valid_rows):
                img_e = base_img_embs[img_idx_map[stem]].float()
                scores = (cap_embs[idx_r] @ img_e).tolist()
                pred = int(np.argmax(scores))
                b_hits.append(int(pred == int(row["correct_answer"])))
                b_tmpls.append(str(row.get("correct_answer_template", "all")))
            b_mcq = _summarize_mcq(b_hits, b_tmpls)
            result["baseline_clip"]["MCQ"] = b_mcq
            print(f"[Baseline CLIP {clip_model} | COCO MCQ] {b_mcq}", flush=True)
            _save_partial()

        if valid_rows:
            max_diff_mcq = 0.0
            for stem_chk, row_chk in valid_rows[: min(3, len(valid_rows))]:
                idx_chk = img_idx_map[stem_chk]
                for ci in range(4):
                    q_chk = str(row_chk[f"caption_{ci}"])
                    pipeline._cls_pack_cache.clear()
                    ref_res = pipeline.retrieve_videos(q_chk, [all_frames[idx_chk]], mode="forall")
                    ref_sc = float(ref_res["ranked_videos"][0][1]) if ref_res["ranked_videos"] else -1e4
                    fast_sc = float(score_single_image_mcq_fast(pipeline, q_chk, idx_chk, all_frames, qvec_cache))
                    diff = abs(ref_sc - fast_sc)
                    max_diff_mcq = max(max_diff_mcq, diff)
                    assert diff < 1e-4, f"MCQ equivalence check FAILED on {q_chk!r}: {ref_sc} vs {fast_sc} (diff={diff})"
            pipeline._cls_pack_cache.clear()
            print(f"[{clip_model}] MCQ equivalence check PASSED (max diff = {max_diff_mcq:.2e})", flush=True)

            m_hits, m_tmpls = [], []
            for stem, row in tqdm(valid_rows, desc=f"MACE v15 COCO MCQ ({clip_model})"):
                img_idx = img_idx_map[stem]
                scores = [
                    score_single_image_mcq_fast(pipeline, str(row[f"caption_{ci}"]), img_idx, all_frames, qvec_cache)
                    for ci in range(4)
                ]
                pred = int(np.argmax(scores))
                m_hits.append(int(pred == int(row["correct_answer"])))
                m_tmpls.append(str(row.get("correct_answer_template", "all")))
            m_mcq = _summarize_mcq(m_hits, m_tmpls)
            result["mace_vr_v15"]["MCQ"] = m_mcq
            print(f"[MACE-VR v15 {clip_model} | COCO MCQ] {m_mcq}", flush=True)
            _save_partial()

    result["elapsed_sec"] = round(time.time() - t0, 1)
    if torch.cuda.is_available():
        result["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    del pipeline, ref_bank, extractor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def format_markdown_summary(all_results: Sequence[Dict[str, object]]) -> str:
    """Format Retrieval and MCQ tables matching Lợi's report style."""
    lines = ["# NegBench COCO 2017 — MACE-VR v15 vs OpenAI CLIP Zero-Shot", ""]
    lines.append("## 1. Retrieval (R-Neg & R-Std)")
    lines.append("| Method | Backbone | R-Neg@1 | R-Neg@5 | R-Neg@10 | R-Std@1 | R-Std@5 | R-Std@10 | UNSAT |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    def _fmt(d: Optional[dict], k: str) -> str:
        return f"{d[k]:.2f}%" if isinstance(d, dict) and k in d else "—"

    for r in all_results:
        bb = str(r["clip_model"])
        b_ret_n = r["baseline_clip"].get("R_Neg")
        b_ret_s = r["baseline_clip"].get("R_Std")
        if b_ret_n or b_ret_s:
            lines.append(
                f"| OpenAI CLIP (Zero-Shot) | `{bb}` | {_fmt(b_ret_n,'R@1')} | {_fmt(b_ret_n,'R@5')} | {_fmt(b_ret_n,'R@10')} | "
                f"{_fmt(b_ret_s,'R@1')} | {_fmt(b_ret_s,'R@5')} | {_fmt(b_ret_s,'R@10')} | — |"
            )
        m_s1 = r["mace_vr_v15"].get("R_Neg_Stage1")
        m_s2 = r["mace_vr_v15"].get("R_Neg_Stage2")
        m_rs = r["mace_vr_v15"].get("R_Std")
        if m_s1:
            lines.append(
                f"| MACE-VR v15 (Stage 1) | `{bb}` | {_fmt(m_s1,'R@1')} | {_fmt(m_s1,'R@5')} | {_fmt(m_s1,'R@10')} | "
                f"{_fmt(m_rs,'R@1')} | {_fmt(m_rs,'R@5')} | {_fmt(m_rs,'R@10')} | — |"
            )
        if m_s2:
            lines.append(
                f"| **MACE-VR v15 (Stage 2)** | `{bb}` | **{_fmt(m_s2,'R@1')}** | **{_fmt(m_s2,'R@5')}** | **{_fmt(m_s2,'R@10')}** | "
                f"**{_fmt(m_rs,'R@1')}** | **{_fmt(m_rs,'R@5')}** | **{_fmt(m_rs,'R@10')}** | {_fmt(m_s2,'UNSAT')} |"
            )

    lines.extend(["", "## 2. MCQ (4-choice)"])
    lines.append("| Method | Backbone | Overall | Positive | Negative | Hybrid | Neg Violation ↓ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    def _fmt_mcq(m: Optional[dict], label: str, bb: str) -> Optional[str]:
        if not isinstance(m, dict):
            return None
        bt = m.get("by_type", {})
        pos = f"{bt['positive']['acc']:.2f}%" if "positive" in bt else "—"
        neg = f"{bt['negative']['acc']:.2f}%" if "negative" in bt else "—"
        hyb = f"{bt['hybrid']['acc']:.2f}%" if "hybrid" in bt else "—"
        nv = f"{m['neg_violation']:.2f}%" if m.get("neg_violation") is not None else "—"
        return f"| {label} | `{bb}` | {m['overall']:.2f}% | {pos} | {neg} | {hyb} | {nv} |"

    for r in all_results:
        bb = str(r["clip_model"])
        row_b = _fmt_mcq(r["baseline_clip"].get("MCQ"), "OpenAI CLIP (Zero-Shot)", bb)
        row_m = _fmt_mcq(r["mace_vr_v15"].get("MCQ"), "**MACE-VR v15 (Ours)**", bb)
        if row_b:
            lines.append(row_b)
        if row_m:
            lines.append(row_m)

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen MACE-VR v15 on NegBench COCO 2017.")
    parser.add_argument("--stage", choices=["all", "preparse", "refbank", "eval"], default="all")
    parser.add_argument("--task", choices=["both", "retrieval", "mcq"], default="both")
    parser.add_argument("--clip-models", nargs="+", default=["ViT-B-32", "ViT-B-16"])
    parser.add_argument("--train-img-dir", type=Path, default=None)
    parser.add_argument("--val-img-dir", type=Path, default=None)
    parser.add_argument("--train-captions-json", type=Path, default=None)
    parser.add_argument("--neg-ret-csv", type=Path, default=None)
    parser.add_argument("--std-ret-csv", type=Path, default=None)
    parser.add_argument("--mcq-csv", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("datasets/cache/coco"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_coco_v15"))
    parser.add_argument("--parsed-cache", type=Path, default=None)
    parser.add_argument("--qwen-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--preparse-batch-size", type=int, default=32)
    parser.add_argument("--num-refbank", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, default=0, help="0 = evaluate full split.")
    parser.add_argument("--max-neg-caps-per-img", type=int, default=0, help="0 = all official negated captions per image.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--overwrite-results", action="store_true")
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    parsed_cache = args.parsed_cache or (args.cache_dir / "coco_parsed_cache.jsonl")

    # Stage 1: Offline LLM Query Pre-Parsing (shared across ViT-B/32 & ViT-B/16)
    if args.stage in ("all", "preparse"):
        if parsed_cache.exists() and not args.overwrite_cache:
            print(f"Reusing existing parsed cache: {parsed_cache}", flush=True)
        else:
            unique_q = collect_coco_unique_queries(
                args.neg_ret_csv,
                args.mcq_csv,
                max_neg_caps_per_img=args.max_neg_caps_per_img,
            )
            if not unique_q:
                raise RuntimeError("No queries found in --neg-ret-csv / --mcq-csv for preparse.")
            print(f"Collected {len(unique_q)} unique COCO queries for Method 1 pre-parse.", flush=True)
            run_preparse(
                unique_q,
                parsed_cache,
                model_id=args.qwen_model,
                batch_size=args.preparse_batch_size,
            )

    # Stage 2: Build zero-leakage COCO train2017 RefBank per backbone
    refbanks: Dict[str, Path] = {}
    for cm in args.clip_models:
        rb_path = args.cache_dir / f"coco_refbank_{_model_slug(cm)}.pt"
        refbanks[cm] = rb_path
        if args.stage in ("all", "refbank"):
            if rb_path.exists() and not args.overwrite_cache:
                print(f"Reusing existing RefBank: {rb_path}", flush=True)
            else:
                if args.train_img_dir is None:
                    raise ValueError("--train-img-dir is required to build COCO train2017 RefBank.")
                build_coco_refbank(
                    train_img_dir=args.train_img_dir,
                    out_path=rb_path,
                    clip_model=cm,
                    captions_json=args.train_captions_json,
                    num_clips=args.num_refbank,
                    seed=args.seed,
                    device=args.device,
                )

    # Stage 3: Evaluate each backbone sequentially & save JSON after each
    if args.stage in ("all", "eval"):
        if args.val_img_dir is None:
            raise ValueError("--val-img-dir is required for evaluation.")
        all_results: List[Dict[str, object]] = []
        for cm in args.clip_models:
            per_model_json = args.out_dir / f"coco_v15_{_model_slug(cm)}.json"
            if per_model_json.exists() and not args.overwrite_results:
                existing = json.loads(per_model_json.read_text(encoding="utf-8"))
                done_ret = (not (args.task in ("both", "retrieval"))) or ("R_Neg_Stage2" in existing.get("mace_vr_v15", {}))
                done_mcq = (not (args.task in ("both", "mcq"))) or ("MCQ" in existing.get("mace_vr_v15", {}))
                if done_ret and done_mcq:
                    print(f"Reusing completed result: {per_model_json}", flush=True)
                    all_results.append(existing)
                    continue
            res = evaluate_coco_backbone(
                clip_model=cm,
                val_img_dir=args.val_img_dir,
                refbank_path=refbanks[cm],
                parsed_cache_path=parsed_cache,
                neg_ret_csv=args.neg_ret_csv,
                std_ret_csv=args.std_ret_csv,
                mcq_csv=args.mcq_csv,
                task=args.task,
                max_images=args.max_images,
                max_neg_caps_per_img=args.max_neg_caps_per_img,
                device=args.device,
                skip_baseline=args.skip_baseline,
                partial_out_path=per_model_json,
            )
            all_results.append(res)
            per_model_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Saved {per_model_json}", flush=True)

        summary_json = args.out_dir / "coco_v15_summary.json"
        summary_md = args.out_dir / "coco_v15_summary.md"
        summary_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
        md_text = format_markdown_summary(all_results)
        summary_md.write_text(md_text, encoding="utf-8")
        print("\n" + md_text, flush=True)
        print(f"Saved summary -> {summary_json} and {summary_md}", flush=True)


if __name__ == "__main__":
    main()
