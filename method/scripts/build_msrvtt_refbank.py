"""Build CalibrationRefBank from non-test MSR-VTT videos (0% test leakage)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Set

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from method.calibration_bank import quantize_int8
from method.clearclip_extractor import ClearCLIPExtractor
from method.config import MACEConfig, infer_patch_grid_size
from method.tiling_voronoi import extract_tiles


def extract_middle_frame(video_path: Path) -> Image.Image | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mid = max(0, total // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MSR-VTT RefBank (non-test videos).")
    parser.add_argument("--video-dir", type=Path, default=Path("datasets/msrvtt/video"))
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=Path("datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv"),
    )
    parser.add_argument("--out", type=Path, default=Path("datasets/cache/msrvtt_refbank.pt"))
    parser.add_argument("--clip-model", type=str, default="ViT-B-16")
    parser.add_argument("--num-clips", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    test_df = pd.read_csv(args.test_csv)
    test_ids: Set[str] = set(test_df["image_id"].astype(str).tolist())
    print(f"Loaded {len(test_ids)} test video IDs to exclude from RefBank.")

    all_videos = sorted(args.video_dir.glob("video*.mp4"))
    train_videos = [p for p in all_videos if p.stem not in test_ids][: args.num_clips]
    print(f"Selected {len(train_videos)} non-test videos for RefBank.")

    patch_grid = infer_patch_grid_size(args.clip_model)
    cfg = MACEConfig(clip_model_name=args.clip_model, patch_grid_size=patch_grid, device=args.device)
    extractor = ClearCLIPExtractor(
        model_name=cfg.clip_model_name,
        pretrained=cfg.clip_pretrained,
        device=cfg.device,
        use_fp16=cfg.use_fp16,
    )

    cls_list, cls_scale_list, cls_len_list = [], [], []
    patch_list, patch_scale_list, patch_len_list = [], [], []
    captions: List[str] = []
    saved_ids: List[str] = []

    max_tiles = 3
    patches_per_tile = cfg.patch_grid_size * cfg.patch_grid_size
    max_patches = max_tiles * patches_per_tile
    d_clip = int(getattr(extractor, "embed_dim", 512))

    for vp in tqdm(train_videos, desc="Indexing RefBank"):
        img = extract_middle_frame(vp)
        if img is None:
            continue
        tiles, _ = extract_tiles(
            img,
            tile_size=cfg.tile_input_size,
            single_thresh=cfg.aspect_single_threshold,
            min_overlap=cfg.tile_overlap_min,
        )
        cls_feats, patch_feats = extractor.extract_tiles(tiles)  # (T, D), (T, G, G, D)
        n_t = cls_feats.shape[0]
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
        captions.append("")
        saved_ids.append(vp.stem)

    assert len(set(saved_ids) & test_ids) == 0, "LEAKAGE DETECTED in MSR-VTT RefBank!"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "captions": captions,
            "train_video_ids": saved_ids,
            "patch_q": torch.from_numpy(np.stack(patch_list)),
            "patch_scale": torch.from_numpy(np.stack(patch_scale_list)),
            "patch_valid_len": torch.tensor(patch_len_list, dtype=torch.int32),
            "cls_q": torch.from_numpy(np.stack(cls_list)),
            "cls_scale": torch.from_numpy(np.stack(cls_scale_list)),
            "cls_valid_len": torch.tensor(cls_len_list, dtype=torch.int32),
            "patch_grid_size": cfg.patch_grid_size,
            "embed_dim": d_clip,
            "clip_model_name": cfg.clip_model_name,
        },
        args.out,
    )
    print(f"Saved RefBank ({len(captions)} clips) to {args.out}")


if __name__ == "__main__":
    main()
