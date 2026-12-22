"""Evaluate NegBench CLIP-family baselines at both 4 frames and 16 frames on MSR-VTT."""

import ast
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp")
TEMP.mkdir(parents=True, exist_ok=True)

csv_matches = list(Path("/kaggle/input").rglob("msr_vtt_retrieval_rephrased_llama.csv"))
if not csv_matches:
    raise FileNotFoundError("Could not find msr_vtt_retrieval_rephrased_llama.csv in /kaggle/input")
DATA_IN = csv_matches[0].parent
print(f"Found DATA_IN at: {DATA_IN}", flush=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "opencv-python-headless", "huggingface_hub", "gdown", "safetensors"],
    check=True,
)

import cv2
import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision.transforms import CenterCrop, Resize, InterpolationMode
from tqdm import tqdm


def parse_caption(val: str) -> str:
    s = str(val).strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list) and parsed:
                return str(parsed[0])
        except Exception:
            pass
    return s


def uniform_frame_indices(total_frames: int, max_frames: int) -> List[int]:
    """Exact replica of NegBench UniformFrameSampler midpoint indices."""
    end_frame = max(0, total_frames - 1)
    num_frames = min(max_frames, total_frames)
    if num_frames <= 0:
        return [0]
    ticks = torch.linspace(0, end_frame, steps=num_frames + 1).to(torch.int)
    return [int(torch.round((ticks[i] + ticks[i + 1]) / 2.0).item()) for i in range(num_frames)]


def extract_uniform_uint8(video_paths: List[Path], num_frames: int, size: int = 224) -> List[torch.Tensor]:
    """Decode & crop each video once into (F, 3, 224, 224) uint8 matching OpenCLIP RGB bicubic center-crop."""
    resizer = Resize(size, interpolation=InterpolationMode.BICUBIC)
    cropper = CenterCrop(size)
    out: List[torch.Tensor] = []
    for vp in tqdm(video_paths, desc=f"Decoding {num_frames}-frame videos"):
        cap = cv2.VideoCapture(str(vp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        if total <= 0:
            if cap.isOpened():
                cap.release()
            out.append(torch.zeros((1, 3, size, size), dtype=torch.uint8))
            continue
        idxs = uniform_frame_indices(total, num_frames)
        frames_t = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil = cropper(resizer(Image.fromarray(rgb)))
            arr = np.asarray(pil, dtype=np.uint8)
            frames_t.append(torch.from_numpy(arr).permute(2, 0, 1))
        cap.release()
        if not frames_t:
            frames_t = [torch.zeros((3, size, size), dtype=torch.uint8)]
        out.append(torch.stack(frames_t, dim=0))
    return out


@torch.inference_mode()
def evaluate_clip_baseline(
    model: torch.nn.Module,
    tokenizer,
    video_frames_uint8: List[torch.Tensor],
    captions_neg: List[str],
    captions_std: List[str] | None,
    device: str,
    batch_frames: int = 256,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute exact NegBench VideoCLIP retrieval R@1, R@5, R@10 using per-frame L2-norm + mean + L2-norm."""
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    flat_chunks = []
    counts = []
    for vf in video_frames_uint8:
        counts.append(int(vf.shape[0]))
        flat_chunks.append(vf)
    all_imgs = torch.cat(flat_chunks, dim=0)

    img_embs = []
    for start in range(0, len(all_imgs), batch_frames):
        batch = all_imgs[start : start + batch_frames].to(device, dtype=torch.float32) / 255.0
        batch = ((batch - mean) / std).half()
        feat = F.normalize(model.encode_image(batch).float(), dim=-1)
        img_embs.append(feat.cpu())
    all_feats = torch.cat(img_embs, dim=0)

    vid_embs = []
    offset = 0
    for cnt in counts:
        v_feat = all_feats[offset : offset + cnt].mean(dim=0)
        vid_embs.append(F.normalize(v_feat, dim=-1))
        offset += cnt
    images_emb = torch.stack(vid_embs, dim=0).to(device)  # (N, D)

    def _score_captions(caps: List[str]) -> Tuple[float, float, float]:
        txt_chunks = []
        for s in range(0, len(caps), 256):
            toks = tokenizer(caps[s : s + 256]).to(device)
            t_feat = F.normalize(model.encode_text(toks).float(), dim=-1)
            txt_chunks.append(t_feat)
        texts_emb = torch.cat(txt_chunks, dim=0)
        sims = texts_emb @ images_emb.T  # (N, N)
        n = sims.shape[0]
        gt = torch.arange(n, device=device).unsqueeze(1)
        top10 = torch.topk(sims, k=10, dim=1).indices
        r1 = float((top10[:, :1] == gt).any(dim=1).float().mean().item()) * 100.0
        r5 = float((top10[:, :5] == gt).any(dim=1).float().mean().item()) * 100.0
        r10 = float((top10[:, :10] == gt).any(dim=1).float().mean().item()) * 100.0
        return r1, r5, r10

    res = {"neg": _score_captions(captions_neg)}
    if captions_std is not None:
        res["std"] = _score_captions(captions_std)
    return res


def load_ckpt_into_openclip(arch: str, ckpt_path: Path, device: str):
    model, _, _ = open_clip.create_model_and_transforms(arch, pretrained="openai", device="cpu")
    if ckpt_path.suffix == ".safetensors":
        from safetensors.torch import load_file
        sd = load_file(str(ckpt_path), device="cpu")
    else:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and "state_dict" in raw:
            sd = raw["state_dict"]
        elif isinstance(raw, dict) and "model" in raw:
            sd = raw["model"]
        else:
            sd = raw
    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"Loaded {ckpt_path.name} into {arch}: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    if missing:
        raise RuntimeError(f"Missing keys when loading {ckpt_path.name}: {missing[:8]}")
    return model.half().to(device).eval(), open_clip.get_tokenizer(arch)


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    msrvtt_dir = TEMP / "msrvtt"
    msrvtt_dir.mkdir(parents=True, exist_ok=True)
    zip_path = TEMP / "MSRVTT_Videos.zip"
    if not (msrvtt_dir / "video").exists():
        print("Downloading MSRVTT_Videos.zip from HuggingFace...", flush=True)
        urllib.request.urlretrieve(
            "https://huggingface.co/datasets/friedrichor/MSR-VTT/resolve/main/MSRVTT_Videos.zip",
            str(zip_path),
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(msrvtt_dir)
        zip_path.unlink(missing_ok=True)

    neg_csv = DATA_IN / "msr_vtt_retrieval_rephrased_llama.csv"
    std_csv = DATA_IN / "msr_vtt_retrieval.csv"
    df_neg = pd.read_csv(neg_csv)
    caps_neg = [parse_caption(c) for c in df_neg["captions"].tolist()]
    caps_std = None
    if std_csv.exists():
        df_std = pd.read_csv(std_csv)
        caps_std = [parse_caption(c) for c in df_std["captions"].tolist()]
    video_dir = msrvtt_dir / "video"
    video_paths = [video_dir / Path(fp).name for fp in df_neg["filepath"].tolist()]

    # Decode exact 4-frame & 16-frame datasets once
    frames_4 = extract_uniform_uint8(video_paths, num_frames=4, size=224)
    frames_16 = extract_uniform_uint8(video_paths, num_frames=16, size=224)

    # Attempt downloading official NegBench Drive checkpoints (if Drive allows cloud download)
    drive_dir = TEMP / "negbench_drive"
    drive_dir.mkdir(exist_ok=True)
    try:
        print("Checking NegBench official Google Drive models...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "gdown", "--folder",
                "https://drive.google.com/drive/folders/1kSEq0mkV1t1T8GuOAM65iz_iAA7e5gxB",
                "-O", str(drive_dir), "--remaining-ok",
            ],
            timeout=180,
            check=False,
        )
    except Exception as exc:
        print(f"Optional Drive download skipped/timed out: {exc}", flush=True)

    candidates = [
        ("OpenAI CLIP ViT-B/32", "openclip", ("ViT-B-32-quickgelu", "openai")),
        ("OpenAI CLIP ViT-B/16", "openclip", ("ViT-B-16-quickgelu", "openai")),
        ("OpenAI CLIP ViT-L/14", "openclip", ("ViT-L-14-quickgelu", "openai")),
        ("NegCLIP ViT-B/32 (HF)", "hf", ("ViT-B-32-quickgelu", "Nano1337/negclip", "open_clip_model.safetensors")),
        ("ConCLIP ViT-B/32 (HF)", "hf", ("ViT-B-32-quickgelu", "jaisidhsingh/conclip", "conclip_vit_b32.pt")),
        ("ConCLIP ViT-B/16 (HF)", "hf", ("ViT-B-16-quickgelu", "jaisidhsingh/conclip", "conclip_vit_b16.pt")),
    ]

    # Add any NegBench Drive checkpoints found
    for pt_file in sorted(drive_dir.rglob("*.p*")):
        if pt_file.stat().st_size > 100_000_000:
            label = f"NegBench Drive ({pt_file.parent.name}/{pt_file.name})"
            candidates.append((label, "local", ("ViT-B-32-quickgelu", pt_file)))

    lines = ["=== NegBench MSR-VTT Retrieval Baselines: 4-Frame vs 16-Frame (N=1000) ==="]
    for name, kind, spec in candidates:
        try:
            if kind == "openclip":
                arch, tag = spec
                model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=tag, device=device)
                model = model.half().eval()
                tokenizer = open_clip.get_tokenizer(arch)
            elif kind == "hf":
                arch, repo_id, fname = spec
                ckpt = Path(hf_hub_download(repo_id=repo_id, filename=fname))
                model, tokenizer = load_ckpt_into_openclip(arch, ckpt, device)
            else:
                arch, ckpt_path = spec
                model, tokenizer = load_ckpt_into_openclip(arch, ckpt_path, device)

            r4 = evaluate_clip_baseline(model, tokenizer, frames_4, caps_neg, caps_std, device)
            r16 = evaluate_clip_baseline(model, tokenizer, frames_16, caps_neg, caps_std, device)

            row_str = (
                f"{name:38s} | "
                f"4f-Neg: R@1={r4['neg'][0]:.2f}% R@5={r4['neg'][1]:.2f}% R@10={r4['neg'][2]:.2f}% | "
                f"16f-Neg: R@1={r16['neg'][0]:.2f}% R@5={r16['neg'][1]:.2f}% R@10={r16['neg'][2]:.2f}%"
            )
            if "std" in r4:
                row_str += (
                    f" || 4f-Std: R@1={r4['std'][0]:.2f}% R@5={r4['std'][1]:.2f}% | "
                    f"16f-Std: R@1={r16['std'][0]:.2f}% R@5={r16['std'][1]:.2f}%"
                )
            print(row_str, flush=True)
            lines.append(row_str)

            del model
            torch.cuda.empty_cache()
        except Exception as exc:
            msg = f"{name:38s} | SKIPPED ({exc})"
            print(msg, flush=True)
            lines.append(msg)

    lines.append(f"Elapsed: {time.time() - t0:.1f}s")
    out_file = WORK / "baseline_results.txt"
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
