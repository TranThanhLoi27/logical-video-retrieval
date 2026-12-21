"""Kaggle GPU runner for MACE-VR 2.0-Frame on NegBench MSR-VTT."""

import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp")
TEMP.mkdir(parents=True, exist_ok=True)

# Locate mounted dataset directory robustly
csv_matches = list(Path("/kaggle/input").rglob("msr_vtt_retrieval_rephrased_llama.csv"))
if not csv_matches:
    raise FileNotFoundError("Could not find msr_vtt_retrieval_rephrased_llama.csv in /kaggle/input")
DATA_IN = csv_matches[0].parent
print(f"Found DATA_IN at: {DATA_IN}", flush=True)

# 1. Install dependencies
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "nltk", "opencv-python-headless", "transformers", "accelerate"],
    check=True,
)

# 2. Copy exact method/ directory (avoid double method/method nesting)
if (WORK / "method").exists():
    shutil.rmtree(WORK / "method")
method_matches = list(Path("/kaggle/input").rglob("pipeline.py"))
if method_matches:
    shutil.copytree(method_matches[0].parent, WORK / "method", dirs_exist_ok=True)
elif (DATA_IN / "method.zip").exists():
    with zipfile.ZipFile(DATA_IN / "method.zip", "r") as zf:
        zf.extractall(WORK)
else:
    raise FileNotFoundError("Could not find pipeline.py or method.zip in /kaggle/input")

assert (WORK / "method" / "method1_decomposer.py").exists(), f"Missing method1_decomposer.py in {list((WORK / 'method').iterdir())}"
os.chdir(WORK)
sys.path.insert(0, str(WORK))
env = os.environ.copy()
env["PYTHONPATH"] = str(WORK)

# 3. Method 1 Offline Pre-Parse with Qwen2.5-3B-Instruct (or reuse pre-computed JSONL if provided)
parsed_cache_path = WORK / "parsed_cache.jsonl"
if (DATA_IN / "parsed_cache.jsonl").exists():
    shutil.copy2(DATA_IN / "parsed_cache.jsonl", parsed_cache_path)
    print(f"Reusing pre-computed parsed_cache.jsonl from {DATA_IN}", flush=True)
else:
    print("parsed_cache.jsonl not found in DATA_IN; running Method 1 LLM (Qwen/Qwen2.5-3B-Instruct)...", flush=True)
    subprocess.run(
        [
            sys.executable, "-m", "method.scripts.preparse_queries",
            "--retrieval-csv", str(DATA_IN / "msr_vtt_retrieval_rephrased_llama.csv"),
            "--mcq-csv", str(DATA_IN / "msr_vtt_mcq_rephrased_llama.csv"),
            "--out", str(parsed_cache_path),
            "--model", "Qwen/Qwen2.5-3B-Instruct",
            "--batch-size", "32",
        ],
        check=True,
        env=env,
    )

# 4. Download MSR-VTT videos directly on Kaggle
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

# 5. Build RefBank (2,000 non-test train clips)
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
    check=True,
    env=env,
)

# 6. Evaluate NegBench MSR-VTT (Retrieval & MCQ) using parsed_cache.jsonl
results_file = WORK / "results.txt"
with open(results_file, "w", encoding="utf-8") as log_f:
    for task, csv_name in [
        ("retrieval", "msr_vtt_retrieval_rephrased_llama.csv"),
        ("mcq", "msr_vtt_mcq_rephrased_llama.csv"),
    ]:
        p = subprocess.run(
            [
                sys.executable, "-m", "method.scripts.eval_negbench_msrvtt",
                "--task", task,
                "--video-dir", str(msrvtt_dir / "video"),
                "--csv", str(DATA_IN / csv_name),
                "--refbank", str(refbank_path),
                "--parsed-cache", str(parsed_cache_path),
                "--device", "cuda",
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        print(p.stdout, flush=True)
        print(p.stderr, file=sys.stderr, flush=True)
        log_f.write(f"=== {task.upper()} ({csv_name}) ===\n")
        log_f.write(p.stdout + "\n")
        if p.returncode != 0:
            log_f.write("STDERR:\n" + p.stderr + "\n")
print("Done! Results saved to /kaggle/working/results.txt")
