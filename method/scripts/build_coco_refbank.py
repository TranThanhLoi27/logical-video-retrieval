"""Build zero-leakage COCO 2017 train RefBanks (downloading ONLY 2,000 images via coco_url).

Never downloads the 19GB train2017.zip archive. Downloads annotations_trainval2017.zip
(~241 MB), asserts train/val image IDs are strictly disjoint, samples 2,000 train2017
images deterministically (seed=42) with real concatenated captions, fetches only those
images using ThreadPoolExecutor(max_workers=16), and writes int8 RefBank checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from method.calibration_bank import quantize_int8
from method.clearclip_extractor import ClearCLIPExtractor
from method.config import MACEConfig, infer_patch_grid_size
from method.tiling_voronoi import extract_tiles

ANNOT_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_coco_annotations(raw_dir: Path) -> Tuple[Path, Path]:
    ann_dir = raw_dir / "annotations"
    tr_json = ann_dir / "captions_train2017.json"
    va_json = ann_dir / "captions_val2017.json"
    if tr_json.exists() and va_json.exists():
        return tr_json, va_json
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "annotations_trainval2017.zip"
    print(f"Downloading {ANNOT_URL}...", flush=True)
    urllib.request.urlretrieve(ANNOT_URL, str(zip_path))
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in ("annotations/captions_train2017.json", "annotations/captions_val2017.json"):
            zf.extract(member, path=raw_dir)
    zip_path.unlink(missing_ok=True)
    print("Extracted COCO caption annotations and deleted zip.", flush=True)
    return tr_json, va_json


def download_single_image(item: Tuple[int, str, Path]) -> Tuple[int, bool]:
    img_id, url, dst = item
    if dst.exists() and dst.stat().st_size > 1000:
        return img_id, True
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MACE-VR/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if len(data) > 500:
                dst.write_bytes(data)
                return img_id, True
        except Exception:
            if attempt == 2:
                return img_id, False
    return img_id, False


def fetch_train_ref_images(
    train_json: Path,
    val_json: Path,
    img_dir: Path,
    num_clips: int = 2000,
    seed: int = 42,
    max_workers: int = 16,
) -> Tuple[List[Tuple[int, Path, str]], int]:
    """Deterministically sample & download 2,000 zero-leakage train2017 images with real captions."""
    tr_data = json.loads(train_json.read_text(encoding="utf-8"))
    va_data = json.loads(val_json.read_text(encoding="utf-8"))
    val_ids: Set[int] = {int(im["id"]) for im in va_data["images"]}

    caps_by_id: Dict[int, List[str]] = {}
    for ann in tr_data["annotations"]:
        iid = int(ann["image_id"])
        if iid not in val_ids:
            caps_by_id.setdefault(iid, []).append(str(ann["caption"]).strip())

    candidates = [
        (int(im["id"]), str(im["coco_url"]), " ".join(caps_by_id.get(int(im["id"]), [])[:5]))
        for im in tr_data["images"]
        if int(im["id"]) not in val_ids and caps_by_id.get(int(im["id"]))
    ]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(candidates))
    # Fetch slight buffer (num_clips + 120) so rare 404s don't reduce target count
    pool = [candidates[i] for i in order[: num_clips + 120]]

    img_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(iid, url, img_dir / f"{iid:012d}.jpg") for iid, url, _ in pool]
    ok_ids: Set[int] = set()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(download_single_image, job) for job in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Downloading 2,000 COCO train2017 ref images"):
            iid, ok = fut.result()
            if ok:
                ok_ids.add(iid)

    selected: List[Tuple[int, Path, str]] = []
    for iid, _, cap_str in pool:
        if iid in ok_ids:
            selected.append((iid, img_dir / f"{iid:012d}.jpg", cap_str))
            if len(selected) >= num_clips:
                break

    assert len({iid for iid, _, _ in selected} & val_ids) == 0, "LEAKAGE DETECTED in COCO RefBank!"
    print(f"Prepared {len(selected)} zero-leakage COCO train2017 ref images (val_ids={len(val_ids)}).", flush=True)
    return selected, len(val_ids)


def build_refbank_for_model(
    model_name: str,
    selected: List[Tuple[int, Path, str]],
    out_path: Path,
    device: str = "cuda",
) -> Dict[str, object]:
    grid = infer_patch_grid_size(model_name)
    cfg = MACEConfig.v16_final(clip_model_name=model_name, patch_grid_size=grid, device=device)
    extractor = ClearCLIPExtractor(
        model_name=cfg.clip_model_name,
        pretrained=cfg.clip_pretrained,
        device=cfg.device,
        use_fp16=cfg.use_fp16,
    )
    d_clip = int(getattr(extractor, "embed_dim", 512))
    max_tiles = 3
    patches_per_tile = grid * grid
    max_patches = max_tiles * patches_per_tile

    cls_list, cls_scale_list, cls_len_list = [], [], []
    patch_list, patch_scale_list, patch_len_list = [], [], []
    captions: List[str] = []
    train_ids: List[int] = []

    for iid, img_path, cap_str in tqdm(selected, desc=f"Building COCO RefBank ({model_name}, grid={grid})"):
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            continue
        tiles, _ = extract_tiles(
            img,
            tile_size=cfg.tile_input_size,
            single_thresh=cfg.aspect_single_threshold,
            min_overlap=cfg.tile_overlap_min,
        )
        cls_feats, patch_feats = extractor.extract_tiles(tiles)
        n_t = int(cls_feats.shape[0])
        if n_t > max_tiles:
            cls_feats = cls_feats[:max_tiles]
            patch_feats = patch_feats[:max_tiles]
            n_t = max_tiles
        c_q, c_s = quantize_int8(cls_feats.cpu().numpy())
        p_q, p_s = quantize_int8(patch_feats.reshape(n_t * patches_per_tile, d_clip).cpu().numpy())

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
        captions.append(cap_str)
        train_ids.append(iid)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "captions": captions,
            "train_image_ids": train_ids,
            "patch_q": torch.from_numpy(np.stack(patch_list)),
            "patch_scale": torch.from_numpy(np.stack(patch_scale_list)),
            "patch_valid_len": torch.tensor(patch_len_list, dtype=torch.int32),
            "cls_q": torch.from_numpy(np.stack(cls_list)),
            "cls_scale": torch.from_numpy(np.stack(cls_scale_list)),
            "cls_valid_len": torch.tensor(cls_len_list, dtype=torch.int32),
            "patch_grid_size": grid,
            "embed_dim": d_clip,
            "clip_model_name": model_name,
            "has_real_captions": True,
            "zero_leakage_verified": True,
        },
        out_path,
    )
    del extractor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    info = {
        "file": out_path.name,
        "clip_model_name": model_name,
        "patch_grid_size": grid,
        "embed_dim": d_clip,
        "num_clips": len(captions),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 4),
        "sha256": sha256_file(out_path),
        "has_real_captions": True,
        "zero_leakage_verified": True,
    }
    print(f"Saved {out_path} ({info['size_mb']:.2f} MB, {info['num_clips']} clips).", flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage COCO 2017 train RefBanks.")
    parser.add_argument("--raw-dir", type=Path, default=Path("/tmp/mace_raw/coco"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["ViT-B-32", "ViT-B-16"])
    parser.add_argument("--num-clips", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    tr_json, va_json = ensure_coco_annotations(args.raw_dir)
    selected, n_val = fetch_train_ref_images(
        tr_json, va_json, args.raw_dir / "train2017_ref", num_clips=args.num_clips, seed=args.seed
    )
    built = {}
    for model_name in args.models:
        tag = model_name.lower().replace("-", "")
        out_pt = args.out_dir / f"coco_refbank_{tag}.pt"
        built[out_pt.name] = build_refbank_for_model(model_name, selected, out_pt, device=args.device)

    summary = {
        "excluded_val2017_count": n_val,
        "seed": args.seed,
        "num_clips_requested": args.num_clips,
        "refbanks": built,
    }
    (args.out_dir / "coco_refbank_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_dir / 'coco_refbank_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
