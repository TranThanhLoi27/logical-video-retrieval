"""Fast NegBench COCO 2017 Baseline Benchmark (matching canonical kaggle_bundle/baselines_kernel/run_baselines.py roster)
+ automatic merge with saved MACE-VR v15 results into coco_full_comparison.md.

Runs standalone in Google Colab (T4/L4/A100) in ~4-6 minutes:
  - OpenAI CLIP ViT-B/32, ViT-B/16, ViT-L/14
  - NegCLIP ViT-B/32 (ICLR 2023, HF Nano1337/negclip)
  - ConCLIP ViT-B/32 & ViT-B/16 (WACV 2025, HF jaisidhsingh/conclip)
  - Any extra >100 MB checkpoints in Drive baseline_ckpts/ or optionally fetched
    from shared team Drive / official NegBench Drive (e.g., CLIP+CC12M-NegFull, NegCLIP+CC12M-NegFull).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Ensure required packages are installed when pasted into a fresh Colab cell
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "huggingface_hub", "safetensors", "gdown"],
    check=True,
)

import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision.transforms import CenterCrop, InterpolationMode, Resize
from tqdm import tqdm

# Paths (Google Drive persistence)
DRIVE_ROOT = Path("/content/drive/MyDrive/MACE_VR_COCO_v15")
CSV_DIR = DRIVE_ROOT / "negbench_coco_csvs"
OUT_DIR = DRIVE_ROOT / "results_coco_v15"
CKPT_DIR = DRIVE_ROOT / "baseline_ckpts"
COCO_ROOT = Path("/content/coco2017")
VAL_DIR = COCO_ROOT / "val2017"


def _ensure_drive_mounted() -> None:
    if not Path("/content/drive/MyDrive").exists():
        from google.colab import drive
        drive.mount("/content/drive")
    for d in (OUT_DIR, CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _ensure_coco_val2017() -> Path:
    if not VAL_DIR.exists() or len(list(VAL_DIR.glob("*.jpg"))) < 4900:
        COCO_ROOT.mkdir(parents=True, exist_ok=True)
        print("Downloading COCO val2017.zip (815 MB)...", flush=True)
        zip_path = Path("/content/val2017.zip")
        subprocess.run(
            ["wget", "-q", "--show-progress", "http://images.cocodataset.org/zips/val2017.zip", "-O", str(zip_path)],
            check=True,
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(COCO_ROOT)
        zip_path.unlink(missing_ok=True)
    print(f"COCO val2017 ready: {len(list(VAL_DIR.glob('*.jpg')))} images", flush=True)
    return VAL_DIR


def _find_path_col(df: pd.DataFrame) -> str:
    for col in ("filepath", "image_path", "file_name"):
        if col in df.columns:
            return col
    raise KeyError(f"Missing image path column in {list(df.columns)}")


def _find_caption_col(df: pd.DataFrame) -> str:
    for col in ("captions", "caption"):
        if col in df.columns:
            return col
    raise KeyError(f"Missing caption column in {list(df.columns)}")


def _resolve_image_path(raw_path: str, img_dir: Path) -> Path:
    name = Path(str(raw_path)).name
    direct = img_dir / name
    if direct.exists():
        return direct
    stem = Path(name).stem
    if stem.isdigit():
        padded = img_dir / f"{int(stem):012d}.jpg"
        if padded.exists():
            return padded
    return direct


def _parse_captions_list(val: object) -> List[str]:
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


def _mcq_bucket(tmpl: str) -> str:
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
        by_type.setdefault(_mcq_bucket(t), []).append(int(h))
    neg_hyb = by_type.get("negative", []) + by_type.get("hybrid", [])
    neg_viol = round(100.0 * (1.0 - (sum(neg_hyb) / len(neg_hyb))), 2) if neg_hyb else None
    return {
        "N": n,
        "overall": round(100.0 * sum(hits) / max(1, n), 2),
        "by_type": {k: {"N": len(v), "acc": round(100.0 * sum(v) / len(v), 2)} for k, v in sorted(by_type.items())},
        "neg_violation": neg_viol,
    }


def _decode_images_uint8(unique_paths: Sequence[Path], size: int = 224) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Pre-decode and bicubic resize+center-crop all COCO val2017 images once into uint8 tensor (~750 MB RAM)."""
    resizer = Resize(size, interpolation=InterpolationMode.BICUBIC)
    cropper = CenterCrop(size)
    tensors: List[torch.Tensor] = []
    stem_to_idx: Dict[str, int] = {}
    skipped = 0
    for p in tqdm(unique_paths, desc="Decoding COCO val2017 (1x reuse)"):
        if p.stem in stem_to_idx or not p.exists():
            if not p.exists():
                skipped += 1
            continue
        try:
            with Image.open(p) as im:
                pil = cropper(resizer(im.convert("RGB")))
                arr = np.asarray(pil, dtype=np.uint8)
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
                stem_to_idx[p.stem] = len(tensors) - 1
        except Exception:
            skipped += 1
    if skipped:
        print(f"WARNING: Skipped {skipped} missing/unreadable images.", flush=True)
    return torch.stack(tensors, dim=0), stem_to_idx


def _load_ckpt_into_openclip(arch: str, ckpt_path: Path, device: str):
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
    if not isinstance(sd, dict):
        raise RuntimeError(f"Unsupported checkpoint format in {ckpt_path.name}")
    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"Loaded {ckpt_path.name} into {arch}: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    if missing:
        raise RuntimeError(f"Missing keys when loading {ckpt_path.name}: {missing[:8]}")
    return model.half().to(device).eval(), open_clip.get_tokenizer(arch)


@torch.inference_mode()
def _encode_images_uint8(model, all_imgs_uint8: torch.Tensor, device: str, batch_size: int = 256) -> torch.Tensor:
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
    chunks = []
    for s in range(0, len(all_imgs_uint8), batch_size):
        batch = all_imgs_uint8[s : s + batch_size].to(device, dtype=torch.float32) / 255.0
        batch = ((batch - mean) / std).half()
        feat = F.normalize(model.encode_image(batch).float(), dim=-1)
        chunks.append(feat)
    return torch.cat(chunks, dim=0)  # (N_imgs, D) on GPU


@torch.inference_mode()
def _encode_texts_dedup(model, tokenizer, texts: Sequence[str], device: str, batch_size: int = 512) -> torch.Tensor:
    uniq = list(dict.fromkeys(texts))
    idx_map = {t: i for i, t in enumerate(uniq)}
    chunks = []
    for s in range(0, len(uniq), batch_size):
        toks = tokenizer(uniq[s : s + batch_size]).to(device)
        feat = F.normalize(model.encode_text(toks).float(), dim=-1)
        chunks.append(feat.cpu())
    uniq_mat = torch.cat(chunks, dim=0)
    gather = torch.tensor([idx_map[t] for t in texts], dtype=torch.long)
    return uniq_mat[gather]


@torch.inference_mode()
def _recall_at_k(
    text_embs_cpu: torch.Tensor,
    img_embs_gpu: torch.Tensor,
    gt_indices: Sequence[int],
    device: str,
    ks: Tuple[int, ...] = (1, 5, 10),
    batch_size: int = 512,
) -> Dict[str, float]:
    gt_t = torch.tensor(gt_indices, dtype=torch.long, device=device)
    hits = {k: 0 for k in ks}
    max_k = max(ks)
    total = len(gt_indices)
    for s in range(0, total, batch_size):
        tb = text_embs_cpu[s : s + batch_size].to(device, dtype=torch.float32)
        gb = gt_t[s : s + batch_size].unsqueeze(1)
        sims = tb @ img_embs_gpu.T
        topk = torch.topk(sims, k=min(max_k, sims.shape[1]), dim=1).indices
        for k in ks:
            hits[k] += int((topk[:, :k] == gb).any(dim=1).sum().item())
    return {f"R@{k}": round(100.0 * hits[k] / max(1, total), 2) for k in ks}


def _optional_drive_fetch(dest_root: Path) -> List[Path]:
    """Best-effort fetch of NegBench CC12M-NegFull checkpoints from Drive folders."""
    folders = [
        ("loi_drive", "https://drive.google.com/drive/folders/1C2pZU9DuJhZNgXOV2I_CQbA4rsfrDukV"),
        ("negbench_drive", "https://drive.google.com/drive/folders/1kSEq0mkV1t1T8GuOAM65iz_iAA7e5gxB"),
    ]
    tmp_root = Path("/content/tmp_baseline_drive")
    tmp_root.mkdir(parents=True, exist_ok=True)
    for tag, url in folders:
        out_dir = tmp_root / tag
        if out_dir.exists() and any(out_dir.rglob("*.p*")):
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            print(f"Checking Drive folder ({tag}) for extra baseline checkpoints...", flush=True)
            subprocess.run(
                [sys.executable, "-m", "gdown", "--folder", url, "-O", str(out_dir)],
                timeout=180,
                check=False,
            )
        except Exception as exc:
            print(f"Skipped optional Drive download ({tag}): {exc}", flush=True)

    found: Dict[str, Path] = {}
    for root in (dest_root, tmp_root):
        if not root.exists():
            continue
        for ext in ("*.pt", "*.pth", "*.safetensors"):
            for fp in sorted(root.rglob(ext)):
                key = f"{fp.parent.name}/{fp.name}"
                if fp.stat().st_size > 100_000_000 and key not in found:
                    found[key] = fp
    return list(found.values())


def _build_full_markdown(baseline_rows: Sequence[Dict[str, object]], v15_path: Path) -> str:
    v15_results = json.loads(v15_path.read_text(encoding="utf-8")) if v15_path.exists() else []

    def _fmt(d: Optional[dict], k: str) -> str:
        return f"{d[k]:.2f}%" if isinstance(d, dict) and k in d else "—"

    lines = ["# NegBench COCO 2017 — Full Comparison (Baselines vs MACE-VR v15)", ""]
    lines.append("## 1. Retrieval (5,000 val2017 images | 25,013 R-Neg & 25,014 R-Std queries)")
    lines.append("| Method | Backbone | Fine-tuned? | R-Neg@1 | R-Neg@5 | R-Neg@10 | R-Std@1 | R-Std@5 | R-Std@10 | UNSAT |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for row in baseline_rows:
        if row.get("status") != "ok":
            continue
        rn = row.get("R_Neg")
        rs = row.get("R_Std")
        lines.append(
            f"| {row['name']} | `{row['backbone']}` | {row['tuned']} | "
            f"{_fmt(rn,'R@1')} | {_fmt(rn,'R@5')} | {_fmt(rn,'R@10')} | "
            f"{_fmt(rs,'R@1')} | {_fmt(rs,'R@5')} | {_fmt(rs,'R@10')} | — |"
        )

    for r in v15_results:
        bb = str(r["clip_model"])
        m1 = r.get("mace_vr_v15", {}).get("R_Neg_Stage1")
        m2 = r.get("mace_vr_v15", {}).get("R_Neg_Stage2")
        ms = r.get("mace_vr_v15", {}).get("R_Std")
        if m1:
            lines.append(
                f"| MACE-VR v15 (Stage 1) | `{bb}` | No (Frozen) | "
                f"{_fmt(m1,'R@1')} | {_fmt(m1,'R@5')} | {_fmt(m1,'R@10')} | "
                f"{_fmt(ms,'R@1')} | {_fmt(ms,'R@5')} | {_fmt(ms,'R@10')} | — |"
            )
        if m2:
            lines.append(
                f"| **MACE-VR v15 (Stage 2)** | `{bb}` | **No (Frozen)** | "
                f"**{_fmt(m2,'R@1')}** | **{_fmt(m2,'R@5')}** | **{_fmt(m2,'R@10')}** | "
                f"**{_fmt(ms,'R@1')}** | **{_fmt(ms,'R@5')}** | **{_fmt(ms,'R@10')}** | {_fmt(m2,'UNSAT')} |"
            )

    lines.extend(["", "## 2. MCQ (4-choice, N = 5,914)"])
    lines.append("| Method | Backbone | Fine-tuned? | Overall | Positive | Negative | Hybrid | Neg Violation ↓ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    def _mcq_row(name: str, bb: str, tuned: str, m: Optional[dict], bold: bool = False) -> Optional[str]:
        if not isinstance(m, dict):
            return None
        bt = m.get("by_type", {})
        pos = f"{bt['positive']['acc']:.2f}%" if "positive" in bt else "—"
        neg = f"{bt['negative']['acc']:.2f}%" if "negative" in bt else "—"
        hyb = f"{bt['hybrid']['acc']:.2f}%" if "hybrid" in bt else "—"
        nv = f"{m['neg_violation']:.2f}%" if m.get("neg_violation") is not None else "—"
        ov = f"{m['overall']:.2f}%"
        if bold:
            return f"| **{name}** | `{bb}` | **{tuned}** | **{ov}** | {pos} | **{neg}** | **{hyb}** | **{nv}** |"
        return f"| {name} | `{bb}` | {tuned} | {ov} | {pos} | {neg} | {hyb} | {nv} |"

    for row in baseline_rows:
        if row.get("status") != "ok":
            continue
        mr = _mcq_row(row["name"], row["backbone"], row["tuned"], row.get("MCQ"))
        if mr:
            lines.append(mr)

    for r in v15_results:
        mr = _mcq_row("MACE-VR v15 (Ours)", str(r["clip_model"]), "No (Frozen)", r.get("mace_vr_v15", {}).get("MCQ"), bold=True)
        if mr:
            lines.append(mr)

    skipped = [row for row in baseline_rows if row.get("status") != "ok"]
    if skipped:
        lines.extend(["", "### Skipped / Unavailable Checkpoints"])
        for row in skipped:
            lines.append(f"- `{row['name']}`: {row.get('error', 'skipped')}")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    _ensure_drive_mounted()
    val_dir = _ensure_coco_val2017()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "GPU not detected! Switch Colab runtime to T4/L4 GPU."

    neg_csv = CSV_DIR / "COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv"
    std_csv = CSV_DIR / "COCO_val_retrieval.csv"
    mcq_csv = CSV_DIR / "COCO_val_mcq_llama3.1_rephrased.csv"
    for p in (neg_csv, std_csv, mcq_csv):
        assert p.exists(), f"Missing CSV on Drive: {p}"

    df_neg = pd.read_csv(neg_csv)
    df_std = pd.read_csv(std_csv)
    df_mcq = pd.read_csv(mcq_csv)

    # Collect union of unique image paths & decode once
    uniq_paths: Dict[str, Path] = {}
    for df_p in (df_neg, df_std, df_mcq):
        pcol = _find_path_col(df_p)
        for raw_p in df_p[pcol]:
            rp = _resolve_image_path(str(raw_p), val_dir)
            uniq_paths.setdefault(rp.stem, rp)

    all_imgs_uint8, stem_to_idx = _decode_images_uint8(list(uniq_paths.values()), size=224)
    print(f"Decoded {len(stem_to_idx)} unique val2017 images ({all_imgs_uint8.nbytes / 1e6:.1f} MB RAM)", flush=True)

    # Build flat query lists
    neg_pcol, neg_ccol = _find_path_col(df_neg), _find_caption_col(df_neg)
    neg_caps, neg_gt = [], []
    for _, row in df_neg.iterrows():
        stem = _resolve_image_path(str(row[neg_pcol]), val_dir).stem
        if stem not in stem_to_idx:
            continue
        for q in _parse_captions_list(row[neg_ccol]):
            neg_caps.append(q)
            neg_gt.append(stem_to_idx[stem])

    std_pcol, std_ccol = _find_path_col(df_std), _find_caption_col(df_std)
    std_caps, std_gt = [], []
    for _, row in df_std.iterrows():
        stem = _resolve_image_path(str(row[std_pcol]), val_dir).stem
        if stem not in stem_to_idx:
            continue
        for q in _parse_captions_list(row[std_ccol]):
            std_caps.append(q)
            std_gt.append(stem_to_idx[stem])

    mcq_pcol = _find_path_col(df_mcq)
    mcq_rows = []
    for _, row in df_mcq.iterrows():
        stem = _resolve_image_path(str(row[mcq_pcol]), val_dir).stem
        if stem in stem_to_idx:
            mcq_rows.append((stem_to_idx[stem], int(row["correct_answer"]), str(row.get("correct_answer_template", "all")), [str(row[f"caption_{ci}"]) for ci in range(4)]))
    mcq_all_caps = [c for r in mcq_rows for c in r[3]]
    mcq_img_idxs = torch.tensor([r[0] for r in mcq_rows], dtype=torch.long)
    mcq_gt_ans = [r[1] for r in mcq_rows]
    mcq_tmpls = [r[2] for r in mcq_rows]

    print(f"Prepared | R-Neg Q={len(neg_caps)} | R-Std Q={len(std_caps)} | MCQ rows={len(mcq_rows)}", flush=True)

    # Same exact roster as canonical kaggle_bundle/baselines_kernel/run_baselines.py
    candidates = [
        ("OpenAI CLIP", "ViT-B-32", "No", "openclip", ("ViT-B-32-quickgelu", "openai")),
        ("OpenAI CLIP", "ViT-B-16", "No", "openclip", ("ViT-B-16-quickgelu", "openai")),
        ("OpenAI CLIP", "ViT-L-14", "No", "openclip", ("ViT-L-14-quickgelu", "openai")),
        ("NegCLIP (ICLR 2023)", "ViT-B-32", "Yes", "hf", ("ViT-B-32-quickgelu", "Nano1337/negclip", "open_clip_model.safetensors")),
        ("ConCLIP (WACV 2025)", "ViT-B-32", "Yes", "hf", ("ViT-B-32-quickgelu", "jaisidhsingh/conclip", "conclip_vit_b32.pt")),
        ("ConCLIP (WACV 2025)", "ViT-B-16", "Yes", "hf", ("ViT-B-16-quickgelu", "jaisidhsingh/conclip", "conclip_vit_b16.pt")),
    ]

    # Pick up any Drive checkpoints (e.g., CLIP+CC12M-NegFull, NegCLIP+CC12M-NegFull)
    extra_ckpts = _optional_drive_fetch(CKPT_DIR)
    for ckpt_p in extra_ckpts:
        low_name = f"{ckpt_p.parent.name}/{ckpt_p.name}".lower()
        if "conclip" in low_name and "b16" in low_name:
            arch = "ViT-B-16-quickgelu"
            bb = "ViT-B-16"
        else:
            arch = "ViT-B-32-quickgelu"
            bb = "ViT-B-32"
        candidates.append((f"Drive ({ckpt_p.parent.name}/{ckpt_p.name})", bb, "Yes", "local", (arch, ckpt_p)))

    results: List[Dict[str, object]] = []
    for name, bb, tuned, kind, spec in candidates:
        t_m = time.time()
        try:
            if kind == "openclip":
                arch, tag = spec
                model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=tag, device=device)
                model = model.half().eval()
                tokenizer = open_clip.get_tokenizer(arch)
            elif kind == "hf":
                arch, repo_id, fname = spec
                ckpt = Path(hf_hub_download(repo_id=repo_id, filename=fname))
                model, tokenizer = _load_ckpt_into_openclip(arch, ckpt, device)
            else:
                arch, ckpt_path = spec
                model, tokenizer = _load_ckpt_into_openclip(arch, ckpt_path, device)

            img_embs_gpu = _encode_images_uint8(model, all_imgs_uint8, device, batch_size=256)

            neg_t_embs = _encode_texts_dedup(model, tokenizer, neg_caps, device)
            r_neg = _recall_at_k(neg_t_embs, img_embs_gpu, neg_gt, device)
            r_neg["N_queries"] = len(neg_caps)

            std_t_embs = _encode_texts_dedup(model, tokenizer, std_caps, device)
            r_std = _recall_at_k(std_t_embs, img_embs_gpu, std_gt, device)
            r_std["N_queries"] = len(std_caps)

            mcq_t_embs = _encode_texts_dedup(model, tokenizer, mcq_all_caps, device).reshape(len(mcq_rows), 4, -1)
            img_cpu = img_embs_gpu.float().cpu()
            mcq_hits = []
            for i_r in range(len(mcq_rows)):
                scores = (mcq_t_embs[i_r] @ img_cpu[mcq_img_idxs[i_r]]).tolist()
                mcq_hits.append(int(int(np.argmax(scores)) == mcq_gt_ans[i_r]))
            mcq_res = _summarize_mcq(mcq_hits, mcq_tmpls)

            row_out = {
                "name": name,
                "backbone": bb,
                "tuned": tuned,
                "status": "ok",
                "R_Neg": r_neg,
                "R_Std": r_std,
                "MCQ": mcq_res,
                "elapsed_sec": round(time.time() - t_m, 1),
            }
            results.append(row_out)
            print(
                f"[OK {row_out['elapsed_sec']}s] {name} ({bb}) | "
                f"R-Neg={r_neg['R@1']:.2f}/{r_neg['R@5']:.2f}/{r_neg['R@10']:.2f} | "
                f"R-Std={r_std['R@1']:.2f}/{r_std['R@5']:.2f}/{r_std['R@10']:.2f} | "
                f"MCQ={mcq_res['overall']:.2f}% (Neg={mcq_res['by_type'].get('negative',{}).get('acc',0):.2f}%)",
                flush=True,
            )
            del model, img_embs_gpu, neg_t_embs, std_t_embs, mcq_t_embs
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[SKIPPED] {name} ({bb}): {exc}", flush=True)
            results.append({"name": name, "backbone": bb, "tuned": tuned, "status": "skipped", "error": str(exc)})

    out_json = OUT_DIR / "coco_baselines_results.json"
    out_md = OUT_DIR / "coco_full_comparison.md"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = _build_full_markdown(results, OUT_DIR / "coco_v15_summary.json")
    out_md.write_text(md_text, encoding="utf-8")
    print(f"\nDONE in {time.time() - t0:.1f}s!\nSaved:\n  - {out_json}\n  - {out_md}\n", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
