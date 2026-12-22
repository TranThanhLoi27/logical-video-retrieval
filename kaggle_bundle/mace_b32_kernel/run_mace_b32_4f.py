"""Evaluate MACE-VR v15 on CLIP ViT-B/32 (4 frames & 16 frames) on NegBench MSR-VTT Retrieval."""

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

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "nltk", "opencv-python-headless"],
    check=True,
)

# Copy method/ from auto-unzipped Kaggle dataset (or fallback to method.zip)
if (WORK / "method").exists():
    shutil.rmtree(WORK / "method")
method_matches = list(Path("/kaggle/input").rglob("pipeline.py"))
if method_matches:
    shutil.copytree(method_matches[0].parent, WORK / "method", dirs_exist_ok=True)
else:
    method_zips = list(Path("/kaggle/input").rglob("method.zip"))
    if not method_zips:
        raise FileNotFoundError("Could not find pipeline.py or method.zip in /kaggle/input")
    with zipfile.ZipFile(method_zips[0], "r") as zf:
        zf.extractall(WORK)

parsed_cache_src = next(Path("/kaggle/input").rglob("parsed_cache.jsonl"))
shutil.copy2(parsed_cache_src, WORK / "parsed_cache.jsonl")

os.chdir(WORK)
sys.path.insert(0, str(WORK))
env = os.environ.copy()
env["PYTHONPATH"] = str(WORK)

# Download MSR-VTT videos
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

# Build ViT-B/32 RefBank (2,000 non-test train clips, 7x7 patch grid)
refbank_path = TEMP / "msrvtt_refbank_b32.pt"
subprocess.run(
    [
        sys.executable, "-m", "method.scripts.build_msrvtt_refbank",
        "--clip-model", "ViT-B-32",
        "--video-dir", str(msrvtt_dir / "video"),
        "--test-csv", str(DATA_IN / "msr_vtt_retrieval_rephrased_llama.csv"),
        "--out", str(refbank_path),
        "--num-clips", "2000",
        "--device", "cuda",
    ],
    check=True,
    env=env,
)

lines = []
for mf in (4, 16):
    header = f"=== MACE-VR v15 | ViT-B/32 | max_frames={mf} ==="
    print(header, flush=True)
    lines.append(header)
    p = subprocess.run(
        [
            sys.executable, "-m", "method.scripts.eval_negbench_msrvtt",
            "--task", "retrieval",
            "--clip-model", "ViT-B-32",
            "--max-frames", str(mf),
            "--video-dir", str(msrvtt_dir / "video"),
            "--csv", str(DATA_IN / "msr_vtt_retrieval_rephrased_llama.csv"),
            "--refbank", str(refbank_path),
            "--parsed-cache", str(WORK / "parsed_cache.jsonl"),
            "--device", "cuda",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    print(p.stdout, flush=True)
    print(p.stderr, file=sys.stderr, flush=True)
    lines.extend(p.stdout.strip().splitlines())
    lines.append("")

lines.append(f"Total Elapsed: {time.time() - t0:.1f}s")
out_file = WORK / "mace_b32_results.txt"
out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Saved results to {out_file}", flush=True)
