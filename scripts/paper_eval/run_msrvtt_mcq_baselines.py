"""Gap 2B (P0): Self-reproduced 8 canonical baselines on NegBench MSR-VTT MCQ (N=1,000)
at BOTH 4 frames and 16 frames, with paired bootstrap 95% CIs vs MACE-VR v16_final.

Exact 8-baseline roster matching scripts/run_coco_baselines.py and VOC2007:
  1. OpenAI CLIP ViT-B/32
  2. OpenAI CLIP ViT-B/16
  3. OpenAI CLIP ViT-L/14
  4. NegCLIP ViT-B/32 (HF Nano1337/negclip)
  5. ConCLIP ViT-B/32 (HF jaisidhsingh/conclip)
  6. ConCLIP ViT-B/16 (HF jaisidhsingh/conclip)
  7. CLIP + CC12M-NegFull ViT-B/32 (official NegBench Drive)
  8. NegCLIP + CC12M-NegFull ViT-B/32 (official NegBench Drive)

Saves:
  - <out_dir>/summary.json
  - <out_dir>/per_query_hits.json
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision.transforms import CenterCrop, InterpolationMode, Resize
from tqdm import tqdm


def _safe_pct(num: float, den: float) -> float:
    return round(100.0 * num / max(1.0, den), 2)


def _uniform_frame_indices(total_frames: int, max_frames: int) -> List[int]:
    """Exact replica of NegBench UniformFrameSampler midpoint indices."""
    end_frame = max(0, total_frames - 1)
    num_frames = min(max_frames, total_frames)
    if num_frames <= 0:
        return [0]
    ticks = torch.linspace(0, end_frame, steps=num_frames + 1).to(torch.int)
    return [int(torch.round((ticks[i] + ticks[i + 1]) / 2.0).item()) for i in range(num_frames)]


def decode_uniform_videos_uint8(video_paths: Sequence[Path], num_frames: int, size: int = 224) -> Dict[str, torch.Tensor]:
    """Decode each unique video once into {stem: (F, 3, 224, 224) uint8}."""
    resizer = Resize(size, interpolation=InterpolationMode.BICUBIC)
    cropper = CenterCrop(size)
    out: Dict[str, torch.Tensor] = {}
    for vp in tqdm(video_paths, desc=f"Decoding {num_frames}f CenterCrop videos"):
        stem = vp.stem
        if stem in out:
            continue
        cap = cv2.VideoCapture(str(vp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        if total <= 0:
            if cap.isOpened():
                cap.release()
            out[stem] = torch.zeros((1, 3, size, size), dtype=torch.uint8)
            continue
        idxs = _uniform_frame_indices(total, num_frames)
        frames_t = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil = cropper(resizer(Image.fromarray(rgb)))
            frames_t.append(torch.from_numpy(np.asarray(pil, dtype=np.uint8)).permute(2, 0, 1))
        cap.release()
        if not frames_t:
            frames_t = [torch.zeros((3, size, size), dtype=torch.uint8)]
        out[stem] = torch.stack(frames_t, dim=0)
    return out


def _perm24_hit(scores: Sequence[float], gt_idx: int) -> Tuple[int, float]:
    orig = 1 if int(np.argmax(scores)) == gt_idx else 0
    hits = 0
    for perm in itertools.permutations(range(4)):
        ps = [scores[i] for i in perm]
        pgt = perm.index(gt_idx)
        if int(np.argmax(ps)) == pgt:
            hits += 1
    return orig, hits / 24.0


def _paired_bootstrap_ci(
    hits_a: Sequence[float],
    hits_b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    a = np.asarray(hits_a, dtype=np.float32)
    b = np.asarray(hits_b, dtype=np.float32)
    assert len(a) == len(b) and len(a) > 0
    diff = a - b
    mean_diff = float(diff.mean() * 100.0)
    rng = np.random.default_rng(seed)
    n = len(diff)
    boots = np.empty(n_boot, dtype=np.float32)
    for s in range(0, n_boot, 500):
        e = min(n_boot, s + 500)
        idx = rng.integers(0, n, size=(e - s, n))
        boots[s:e] = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_delta_pp": round(mean_diff, 3),
        "ci95_low_pp": round(float(lo), 3),
        "ci95_high_pp": round(float(hi), 3),
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


def _summarize_mcq(orig_hits: List[int], p24_hits: List[float], templates: List[str]) -> Dict[str, Any]:
    n = len(orig_hits)
    buckets_o: Dict[str, List[int]] = {}
    buckets_p: Dict[str, List[float]] = {}
    for ho, hp, t in zip(orig_hits, p24_hits, templates):
        low = str(t).strip().lower()
        k = "hybrid" if "hybrid" in low else ("negative" if "neg" in low else "positive")
        buckets_o.setdefault(k, []).append(ho)
        buckets_p.setdefault(k, []).append(hp)
    neg_p = buckets_p.get("negative", [])
    nh_p = neg_p + buckets_p.get("hybrid", [])
    return {
        "n": n,
        "original_order": {
            "overall": _safe_pct(sum(orig_hits), n),
            "by_template": {k: _safe_pct(sum(v), len(v)) for k, v in sorted(buckets_o.items())},
        },
        "perm24_mean": {
            "overall": _safe_pct(sum(p24_hits), n),
            "by_template": {k: _safe_pct(sum(v), len(v)) for k, v in sorted(buckets_p.items())},
        },
        "neg_violation_on_negative_gt_pct": round(100.0 * (1.0 - sum(neg_p) / len(neg_p)), 2) if neg_p else None,
        "neg_violation_on_neg_and_hybrid_gt_pct": round(100.0 * (1.0 - sum(nh_p) / len(nh_p)), 2) if nh_p else None,
    }


def _load_ckpt_into_openclip(arch: str, ckpt_path: Path, device: str):
    model, _, _ = open_clip.create_model_and_transforms(arch, pretrained="openai", device="cpu")
    if ckpt_path.suffix == ".safetensors":
        from safetensors.torch import load_file
        sd = load_file(str(ckpt_path), device="cpu")
    else:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["state_dict"] if (isinstance(raw, dict) and "state_dict" in raw) else (raw["model"] if (isinstance(raw, dict) and "model" in raw) else raw)
    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"Loaded {ckpt_path.name} -> {arch} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    if missing:
        raise RuntimeError(f"Missing keys in {ckpt_path.name}: {missing[:8]}")
    return model.half().to(device).eval(), open_clip.get_tokenizer(arch)


@torch.inference_mode()
def _encode_vid_embs(model: torch.nn.Module, vid_frames: Dict[str, torch.Tensor], ordered_stems: Sequence[str], device: str, batch_frames: int = 256) -> torch.Tensor:
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
    counts = [int(vid_frames[s].shape[0]) for s in ordered_stems]
    all_imgs = torch.cat([vid_frames[s] for s in ordered_stems], dim=0)
    feats = []
    for s in range(0, len(all_imgs), batch_frames):
        b = all_imgs[s : s + batch_frames].to(device, dtype=torch.float32) / 255.0
        b = ((b - mean) / std).half()
        feats.append(F.normalize(model.encode_image(b).float(), dim=-1).cpu())
    flat = torch.cat(feats, dim=0)
    vid_embs = []
    off = 0
    for c in counts:
        vid_embs.append(F.normalize(flat[off : off + c].mean(dim=0), dim=-1))
        off += c
    return torch.stack(vid_embs, dim=0)  # (N_vid, D) cpu


@torch.inference_mode()
def _encode_texts_dedup(model: torch.nn.Module, tokenizer, texts: Sequence[str], device: str, batch_size: int = 512) -> torch.Tensor:
    uniq = list(dict.fromkeys(texts))
    idx_map = {t: i for i, t in enumerate(uniq)}
    chunks = []
    for s in range(0, len(uniq), batch_size):
        toks = tokenizer(uniq[s : s + batch_size]).to(device)
        chunks.append(F.normalize(model.encode_text(toks).float(), dim=-1).cpu())
    mat = torch.cat(chunks, dim=0)
    return mat[torch.tensor([idx_map[t] for t in texts], dtype=torch.long)]


def _fetch_negfull_ckpts(drive_dir: Path) -> Dict[str, Path]:
    drive_dir.mkdir(parents=True, exist_ok=True)
    if not any(drive_dir.rglob("*.p*")):
        print("Downloading CC12M-NegFull checkpoints from official NegBench Drive...", flush=True)
        try:
            subprocess.run(
                [
                    sys.executable, "-m", "gdown", "--folder",
                    "https://drive.google.com/drive/folders/1kSEq0mkV1t1T8GuOAM65iz_iAA7e5gxB",
                    "-O", str(drive_dir), "--remaining-ok",
                ],
                timeout=300,
                check=False,
            )
        except Exception as exc:
            print(f"Drive download warning: {exc}", flush=True)

    found: Dict[str, Path] = {}
    for ext in ("*.pt", "*.pth", "*.safetensors"):
        for fp in sorted(drive_dir.rglob(ext)):
            if fp.stat().st_size < 100_000_000:
                continue
            low = f"{fp.parent.name}/{fp.name}".lower()
            if "negclip" in low and ("negfull" in low or "cc12m" in low):
                found.setdefault("negclip_cc12m_negfull_vitb32", fp)
            elif "clip" in low and ("negfull" in low or "cc12m" in low) and "conclip" not in low:
                found.setdefault("clip_cc12m_negfull_vitb32", fp)
            elif "negclip" in low:
                found.setdefault("negclip_drive_duplicate", fp)
            elif "conclip" in low:
                found.setdefault("conclip_drive_duplicate", fp)
    print(f"Discovered Drive checkpoints: { {k: str(v.name) for k, v in found.items()} }", flush=True)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Gap 2B: 8 baselines on MSR-VTT MCQ (4f & 16f).")
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--mcq-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--drive-cache-dir", type=Path, default=Path("/tmp/negbench_drive_ckpts"))
    parser.add_argument("--mace-hits-json", type=Path, default=None, help="v16_final_msrvtt/per_query_hits.json for paired bootstrap CIs")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device if torch.cuda.is_available() else "cpu"
    df_mcq = pd.read_csv(args.mcq_csv)

    ordered_stems: List[str] = []
    stem_to_idx: Dict[str, int] = {}
    video_paths: List[Path] = []
    for raw_p in df_mcq["image_path"]:
        vp = args.video_dir / Path(str(raw_p)).name
        if vp.stem not in stem_to_idx:
            stem_to_idx[vp.stem] = len(ordered_stems)
            ordered_stems.append(vp.stem)
            video_paths.append(vp)

    frames_4 = decode_uniform_videos_uint8(video_paths, num_frames=4, size=224)
    frames_16 = decode_uniform_videos_uint8(video_paths, num_frames=16, size=224)

    all_caps = [str(row[f"caption_{ci}"]).strip() for _, row in df_mcq.iterrows() for ci in range(4)]
    gt_ans = [int(row["correct_answer"]) for _, row in df_mcq.iterrows()]
    tmpls = [str(row.get("correct_answer_template", "all")) for _, row in df_mcq.iterrows()]
    vid_idxs = [stem_to_idx[Path(str(p)).stem] for p in df_mcq["image_path"]]

    drive_ckpts = _fetch_negfull_ckpts(args.drive_cache_dir)

    roster: List[Tuple[str, str, str, str, str, Any]] = [
        ("openai_clip_vitb32", "OpenAI CLIP", "ViT-B-32", "No (Frozen)", "openclip", ("ViT-B-32-quickgelu", "openai")),
        ("openai_clip_vitb16", "OpenAI CLIP", "ViT-B-16", "No (Frozen)", "openclip", ("ViT-B-16-quickgelu", "openai")),
        ("openai_clip_vitl14", "OpenAI CLIP", "ViT-L-14", "No (Frozen)", "openclip", ("ViT-L-14-quickgelu", "openai")),
        ("negclip_vitb32", "NegCLIP (ICLR 2023)", "ViT-B-32", "Yes", "hf", ("ViT-B-32-quickgelu", "Nano1337/negclip", "open_clip_model.safetensors")),
        ("conclip_vitb32", "ConCLIP (WACV 2025)", "ViT-B-32", "Yes", "hf", ("ViT-B-32-quickgelu", "jaisidhsingh/conclip", "conclip_vit_b32.pt")),
        ("conclip_vitb16", "ConCLIP (WACV 2025)", "ViT-B-16", "Yes", "hf", ("ViT-B-16-quickgelu", "jaisidhsingh/conclip", "conclip_vit_b16.pt")),
    ]
    if "clip_cc12m_negfull_vitb32" in drive_ckpts:
        roster.append(("clip_cc12m_negfull_vitb32", "CLIP + CC12M-NegFull (CVPR 2025)", "ViT-B-32", "Yes (~70M)", "local", ("ViT-B-32-quickgelu", drive_ckpts["clip_cc12m_negfull_vitb32"])))
    if "negclip_cc12m_negfull_vitb32" in drive_ckpts:
        roster.append(("negclip_cc12m_negfull_vitb32", "NegCLIP + CC12M-NegFull (CVPR 2025)", "ViT-B-32", "Yes (~70M)", "local", ("ViT-B-32-quickgelu", drive_ckpts["negclip_cc12m_negfull_vitb32"])))

    summary: Dict[str, Any] = {
        "run_id": "v16_final_msrvtt_mcq_baselines",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "NegBench MSR-VTT MCQ",
        "split_size_N": len(df_mcq),
        "models": {},
        "paired_bootstrap_vs_mace_v16_final": {},
    }
    hits_out: Dict[str, Any] = {}

    for cid, label, bb, tuned, kind, spec in roster:
        t0 = time.time()
        try:
            if kind == "openclip":
                arch, tag = spec
                model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=tag, device=device)
                model = model.half().eval()
                tok = open_clip.get_tokenizer(arch)
            elif kind == "hf":
                arch, repo_id, fname = spec
                ckpt = Path(hf_hub_download(repo_id=repo_id, filename=fname))
                model, tok = _load_ckpt_into_openclip(arch, ckpt, device)
            else:
                arch, ckpt_path = spec
                model, tok = _load_ckpt_into_openclip(arch, ckpt_path, device)

            txt_embs = _encode_texts_dedup(model, tok, all_caps, device).reshape(len(df_mcq), 4, -1)
            entry: Dict[str, Any] = {"config_id": cid, "name": label, "backbone": bb, "tuned": tuned, "status": "ok"}
            hits_out[cid] = {}

            for tag_f, vf in [("4f", frames_4), ("16f", frames_16)]:
                v_embs = _encode_vid_embs(model, vf, ordered_stems, device)
                oh_list, ph_list = [], []
                for i in range(len(df_mcq)):
                    sc = (txt_embs[i] @ v_embs[vid_idxs[i]]).tolist()
                    oh, ph = _perm24_hit(sc, gt_ans[i])
                    oh_list.append(oh)
                    ph_list.append(ph)
                entry[f"mcq_{tag_f}"] = _summarize_mcq(oh_list, ph_list, tmpls)
                hits_out[cid][f"perm24_{tag_f}"] = [round(x, 4) for x in ph_list]

            entry["elapsed_sec"] = round(time.time() - t0, 2)
            summary["models"][cid] = entry
            print(
                f"[OK {entry['elapsed_sec']}s] {cid} | "
                f"4f={entry['mcq_4f']['perm24_mean']['overall']:.2f}% "
                f"(Neg={entry['mcq_4f']['perm24_mean']['by_template'].get('negative',0):.2f}%) | "
                f"16f={entry['mcq_16f']['perm24_mean']['overall']:.2f}% "
                f"(Neg={entry['mcq_16f']['perm24_mean']['by_template'].get('negative',0):.2f}%)",
                flush=True,
            )
            del model, txt_embs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[SKIPPED] {cid}: {exc}", flush=True)
            summary["models"][cid] = {"config_id": cid, "name": label, "backbone": bb, "tuned": tuned, "status": "error", "error": str(exc)}

        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (args.out_dir / "per_query_hits.json").write_text(json.dumps(hits_out), encoding="utf-8")

    # Paired bootstrap 95% CIs vs MACE-VR v16_final (16f Indep & Cond)
    if args.mace_hits_json and args.mace_hits_json.exists():
        mace_pqh = json.loads(args.mace_hits_json.read_text(encoding="utf-8"))
        for mace_key in ("vitb16_v16_final_balanced", "vitb32_v16_final_balanced"):
            m_entry = mace_pqh.get(mace_key, {})
            m_ind = m_entry.get("mcq_ind_p24") or m_entry.get("mcq_16f_ind_perm24") or m_entry.get("mcq_ind_perm24")
            m_cond = m_entry.get("mcq_cond_all_p24")
            if not m_ind or len(m_ind) != len(df_mcq):
                continue
            summary["paired_bootstrap_vs_mace_v16_final"][mace_key] = {}
            for cid, ch in hits_out.items():
                if "perm24_16f" in ch:
                    summary["paired_bootstrap_vs_mace_v16_final"][mace_key][f"{cid}_16f_vs_ind"] = _paired_bootstrap_ci(
                        m_ind, ch["perm24_16f"], n_boot=10000, seed=42
                    )
                    if m_cond and len(m_cond) == len(df_mcq):
                        summary["paired_bootstrap_vs_mace_v16_final"][mace_key][f"{cid}_16f_vs_cond"] = _paired_bootstrap_ci(
                            m_cond, ch["perm24_16f"], n_boot=10000, seed=42
                        )
                if "perm24_4f" in ch:
                    summary["paired_bootstrap_vs_mace_v16_final"][mace_key][f"{cid}_4f_vs_ind"] = _paired_bootstrap_ci(
                        m_ind, ch["perm24_4f"], n_boot=10000, seed=42
                    )
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Computed 10,000-resample paired bootstrap CIs vs MACE-VR v16_final.", flush=True)

    print("DONE MSR-VTT MCQ 8-baseline evaluation.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
