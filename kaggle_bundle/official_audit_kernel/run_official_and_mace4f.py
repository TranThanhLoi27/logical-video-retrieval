"""Run unmodified official NegBench eval_negation.py (4f & 16f) AND MACE-VR v15 at max_frames=4."""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp")
TEMP.mkdir(parents=True, exist_ok=True)
t0 = time.time()

csv_matches = list(Path("/kaggle/input").rglob("msr_vtt_retrieval_rephrased_llama.csv"))
if not csv_matches:
    raise FileNotFoundError("Could not find msr_vtt_retrieval_rephrased_llama.csv in /kaggle/input")
DATA_IN = csv_matches[0].parent
print(f"Found DATA_IN at: {DATA_IN}", flush=True)

# 1. Install dependencies for official NegBench benchmarks/ (WITHOUT PyPI open_clip_torch yet so NegBench fork is untouched)
subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "decord", "overrides", "wandb", "ftfy", "regex", "timm", "safetensors", "gdown", "huggingface_hub", "nltk",
    ],
    check=True,
)

# 2. Copy official NegBench benchmarks/ repo (Kaggle auto-unzips dataset zips into /kaggle/input)
nb_dir = TEMP / "negbench_benchmarks"
if nb_dir.exists():
    shutil.rmtree(nb_dir)
eval_neg_matches = list(Path("/kaggle/input").rglob("eval_negation.py"))
if eval_neg_matches:
    nb_src = eval_neg_matches[0].parents[2]  # .../src/evaluation/eval_negation.py -> benchmarks root
    print(f"Found auto-unzipped NegBench benchmarks at: {nb_src}", flush=True)
    shutil.copytree(nb_src, nb_dir, dirs_exist_ok=True)
else:
    nb_zips = list(Path("/kaggle/input").rglob("negbench_benchmarks.zip"))
    if not nb_zips:
        raise FileNotFoundError(
            f"Could not find eval_negation.py or negbench_benchmarks.zip in /kaggle/input; DATA_IN={list(DATA_IN.iterdir())}"
        )
    with zipfile.ZipFile(nb_zips[0], "r") as zf:
        zf.extractall(nb_dir)
assert (nb_dir / "src" / "evaluation" / "eval_negation.py").exists(), f"Missing eval_negation.py in {nb_dir}"

# 3. Download MSR-VTT videos & symlink NegBench's official expected path: data/video/MSRVTT/videos/all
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

nb_vid_parent = nb_dir / "data" / "video" / "MSRVTT" / "videos"
nb_vid_parent.mkdir(parents=True, exist_ok=True)
nb_vid_link = nb_vid_parent / "all"
if nb_vid_link.exists() or nb_vid_link.is_symlink():
    nb_vid_link.unlink()
os.symlink(str(msrvtt_dir / "video"), str(nb_vid_link))

# 4. Download NegBench official Google Drive models & official CSVs
drive_dir = TEMP / "negbench_drive"
drive_dir.mkdir(exist_ok=True)
subprocess.run(
    [
        sys.executable, "-m", "gdown", "--folder",
        "https://drive.google.com/drive/folders/1kSEq0mkV1t1T8GuOAM65iz_iAA7e5gxB",
        "-O", str(drive_dir), "--remaining-ok",
    ],
    check=True,
)

# Locate official CSVs (from Drive if downloaded, else mounted DATA_IN — SHA256-identical)
neg_csv = next(drive_dir.rglob("msr_vtt_retrieval_rephrased_llama.csv"), DATA_IN / "msr_vtt_retrieval_rephrased_llama.csv")
std_csv = next(drive_dir.rglob("msr_vtt_retrieval.csv"), DATA_IN / "msr_vtt_retrieval.csv")
print(f"Using official NegBench CSVs: neg={neg_csv}, std={std_csv}", flush=True)

# Wrapper script inside nb_dir that ONLY swaps max_frames (4 vs 16) + allows PyTorch 2.6 checkpoint loads,
# leaving NegBench's eval_negation, retrieval, VideoCLIP, decord, and open_clip fork 100% untouched.
launcher = nb_dir / "_official_launcher.py"
launcher.write_text(
    '''import os, sys, torch
orig_load = torch.load
def _safe_compat_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return orig_load(*args, **kwargs)
torch.load = _safe_compat_load

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.getcwd())

max_f = int(os.environ.get("NEGBENCH_MAX_FRAMES", "4"))
if max_f != 4:
    import training.video_utils.video_dataset as vd
    orig_base = vd.BaseCsvVideoDataset.__init__
    def _patched_base(self, csv_file, transforms, max_frames=4, video_key='video_path'):
        return orig_base(self, csv_file, transforms, max_frames=max_f, video_key=video_key)
    vd.BaseCsvVideoDataset.__init__ = _patched_base

    orig_cap = vd.CsvVideoCaptionDataset.__init__
    def _patched_cap(self, csv_file, transforms, max_frames=4, video_key='filepath', caption_key='captions'):
        return orig_cap(self, csv_file, transforms, max_frames=max_f, video_key=video_key, caption_key=caption_key)
    vd.CsvVideoCaptionDataset.__init__ = _patched_cap

from src.evaluation.eval_negation import main
main(sys.argv[1:])
''',
    encoding="utf-8",
)

def find_drive_ckpt(substr: str) -> Path:
    matches = [p for p in drive_dir.rglob("*.p*") if substr in str(p)]
    if not matches:
        raise FileNotFoundError(f"Could not find {substr} in {drive_dir}")
    return matches[0]

runs = [
    # (label, model_arch, pretrained_arg, force_quick_gelu, max_frames)
    ("OpenAI CLIP ViT-B/32", "ViT-B-32", "openai", False, 4),
    ("OpenAI CLIP ViT-B/32", "ViT-B-32", "openai", False, 16),
    ("OpenAI CLIP ViT-B/16", "ViT-B-16", "openai", False, 4),
    ("OpenAI CLIP ViT-B/16", "ViT-B-16", "openai", False, 16),
    ("NegCLIP (Drive, nn.GELU)", "ViT-B-32", str(find_drive_ckpt("NegCLIP/negclip.pth")), False, 4),
    ("NegCLIP (Drive, nn.GELU)", "ViT-B-32", str(find_drive_ckpt("NegCLIP/negclip.pth")), False, 16),
    ("NegCLIP (Drive, QuickGELU)", "ViT-B-32", str(find_drive_ckpt("NegCLIP/negclip.pth")), True, 4),
    ("NegCLIP (Drive, QuickGELU)", "ViT-B-32", str(find_drive_ckpt("NegCLIP/negclip.pth")), True, 16),
    ("ConCLIP (Drive, nn.GELU)", "ViT-B-32", str(find_drive_ckpt("ConCLIP/conclip_b32_openclip_version.pt")), False, 4),
    ("ConCLIP (Drive, nn.GELU)", "ViT-B-32", str(find_drive_ckpt("ConCLIP/conclip_b32_openclip_version.pt")), False, 16),
    ("CLIP + CC12M-NegFull (Drive, nn.GELU)", "ViT-B-32", str(find_drive_ckpt("CLIP_CC12M_NegFull")), False, 4),
    ("CLIP + CC12M-NegFull (Drive, nn.GELU)", "ViT-B-32", str(find_drive_ckpt("CLIP_CC12M_NegFull")), False, 16),
    ("NegCLIP + CC12M-NegFull (Drive, nn.GELU)", "ViT-B-32", str(find_drive_ckpt("NegCLIP_CC12M_NegFull")), False, 4),
    ("NegCLIP + CC12M-NegFull (Drive, nn.GELU)", "ViT-B-32", str(find_drive_ckpt("NegCLIP_CC12M_NegFull")), False, 16),
    ("NegCLIP + CC12M-NegFull (Drive, QuickGELU)", "ViT-B-32", str(find_drive_ckpt("NegCLIP_CC12M_NegFull")), True, 4),
]

logs_root = TEMP / "nb_logs"
logs_root.mkdir(exist_ok=True)
summary_lines = ["=== Part A: Official NegBench Code (eval_negation.py + decord + amp + VideoCLIP) ==="]

for idx, (label, arch, pretrained, use_qgelu, mf) in enumerate(runs):
    run_name = f"run_{idx:02d}_{mf}f"
    env = os.environ.copy()
    env["NEGBENCH_MAX_FRAMES"] = str(mf)
    env["WANDB_MODE"] = "disabled"
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    cmd = [
        sys.executable, str(launcher),
        "--model", arch,
        "--pretrained", pretrained,
        "--name", run_name,
        "--logs", str(logs_root),
        "--zeroshot-frequency", "1",
        "--msrvtt-retrieval", str(std_csv),
        "--msrvtt-negated-retrieval", str(neg_csv),
        "--video",
        "--batch-size", "64",
        "--workers", "2",
    ]
    if use_qgelu:
        cmd.append("--force-quick-gelu")
    p = subprocess.run(cmd, cwd=str(nb_dir), env=env, capture_output=True, text=True)
    res_json = logs_root / run_name / "checkpoints" / "results.jsonl"
    if p.returncode == 0 and res_json.exists():
        m = json.loads(res_json.read_text(encoding="utf-8").strip().splitlines()[-1])
        r1_neg = 100.0 * m.get("msrvtt-negated-video_retrieval_recall@1", 0.0)
        r5_neg = 100.0 * m.get("msrvtt-negated-video_retrieval_recall@5", 0.0)
        r1_std = 100.0 * m.get("msrvtt-video_retrieval_recall@1", 0.0)
        r5_std = 100.0 * m.get("msrvtt-video_retrieval_recall@5", 0.0)
        line = f"{label:42s} ({mf:2d}f) | Neg: R@1={r1_neg:.2f}% R@5={r5_neg:.2f}% | Std: R@1={r1_std:.2f}% R@5={r5_std:.2f}%"
    else:
        err_tail = (p.stderr or p.stdout)[-400:].replace("\n", " | ")
        line = f"{label:42s} ({mf:2d}f) | FAILED ({err_tail})"
    print(line, flush=True)
    summary_lines.append(line)

# 5. Part B: Evaluate OUR MACE-VR v15 at max_frames=4
summary_lines.append("")
summary_lines.append("=== Part B: MACE-VR v15 with max_frames=4 ===")
print("Installing open_clip_torch for MACE-VR v15 (max_frames=4)...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "opencv-python-headless"], check=True)

if (WORK / "method").exists():
    shutil.rmtree(WORK / "method")
method_matches = list(Path("/kaggle/input").rglob("pipeline.py"))
if method_matches:
    print(f"Found auto-unzipped method/ at: {method_matches[0].parent}", flush=True)
    shutil.copytree(method_matches[0].parent, WORK / "method", dirs_exist_ok=True)
else:
    method_zips = list(Path("/kaggle/input").rglob("method.zip"))
    if not method_zips:
        raise FileNotFoundError("Could not find pipeline.py or method.zip in /kaggle/input")
    with zipfile.ZipFile(method_zips[0], "r") as zf:
        zf.extractall(WORK)

parsed_cache_src = next(Path("/kaggle/input").rglob("parsed_cache.jsonl"))
shutil.copy2(parsed_cache_src, WORK / "parsed_cache.jsonl")

mace_env = os.environ.copy()
mace_env["PYTHONPATH"] = str(WORK)
refbank_path = TEMP / "msrvtt_refbank.pt"
subprocess.run(
    [
        sys.executable, "-m", "method.scripts.build_msrvtt_refbank",
        "--video-dir", str(msrvtt_dir / "video"),
        "--test-csv", str(DATA_IN / "msr_vtt_retrieval_rephrased_llama.csv"),
        "--out", str(refbank_path),
        "--num-clips", "2000",
        "--device", "cuda",
    ],
    cwd=str(WORK),
    env=mace_env,
    check=True,
)
p_mace = subprocess.run(
    [
        sys.executable, "-m", "method.scripts.eval_negbench_msrvtt",
        "--task", "retrieval",
        "--video-dir", str(msrvtt_dir / "video"),
        "--csv", str(DATA_IN / "msr_vtt_retrieval_rephrased_llama.csv"),
        "--refbank", str(refbank_path),
        "--parsed-cache", str(WORK / "parsed_cache.jsonl"),
        "--max-frames", "4",
        "--device", "cuda",
    ],
    cwd=str(WORK),
    env=mace_env,
    capture_output=True,
    text=True,
)
print(p_mace.stdout, flush=True)
print(p_mace.stderr, file=sys.stderr, flush=True)
summary_lines.extend(p_mace.stdout.strip().splitlines())
summary_lines.append(f"Total Elapsed: {time.time() - t0:.1f}s")

out_path = WORK / "official_audit_results.txt"
out_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
print(f"Saved audit results to {out_path}", flush=True)
