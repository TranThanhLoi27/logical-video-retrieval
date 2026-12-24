"""Clean Pass-1 preprocessing & evaluation runner for canonical MACE-VR 2.0-Frame on Kaggle GPU.

Design guarantees:
  - Extracts/mounts method/ strictly into /tmp/mace_code/method/ (ZERO code in /kaggle/working/).
  - Installs missing packages from method/requirements.txt, downloads NLTK resources,
    and runs unit tests BEFORE downloading any raw datasets.
  - Stores all raw downloads/extracts strictly in /tmp/mace_raw/ and deletes
    MSRVTT_Videos.zip immediately after extraction (flattened into /tmp/mace_raw/msrvtt/video/).
  - Runs preparse_queries and build_msrvtt_refbank in isolated subprocesses for clean VRAM release.
  - Saves only standardized compact artifacts into /kaggle/working/mace_cache/.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

WORK = Path("/kaggle/working")
CACHE_OUT = WORK / "mace_cache"
CSV_OUT = CACHE_OUT / "negbench_csvs"
CODE_TMP = Path("/tmp/mace_code")
RAW_TMP = Path("/tmp/mace_raw")
INPUT_ROOT = Path("/kaggle/input")

# Official NegBench Google Drive file IDs verified from https://github.com/m1k2zoo/negbench/blob/main/datasets.md
NEGBENCH_DRIVE_IDS = {
    "msr_vtt_retrieval_rephrased_llama.csv": "1yewqsRRY-HPTGTUucYweKeYg-Sg0ebJP",
    "msr_vtt_mcq_rephrased_llama.csv": "1OnT367Pkgh-g1N9wk1RGwjuCF9tFR0eY",
}
MSRVTT_URL = "https://huggingface.co/datasets/friedrichor/MSR-VTT/resolve/main/MSRVTT_Videos.zip"
RET_CSV_NAME = "msr_vtt_retrieval_rephrased_llama.csv"
MCQ_CSV_NAME = "msr_vtt_mcq_rephrased_llama.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024 * 1024), 4)


def find_first(filename: str, roots: List[Path]) -> Optional[Path]:
    for root in roots:
        if not root.exists():
            continue
        direct = root / filename
        if direct.exists():
            return direct
        matches = list(root.rglob(filename))
        if matches:
            return matches[0]
    return None


def setup_method_package() -> Tuple[Path, Dict[str, str]]:
    """Stage canonical method/ strictly into /tmp/mace_code/method/ (never /kaggle/working/)."""
    method_dst = CODE_TMP / "method"
    if method_dst.exists():
        shutil.rmtree(method_dst)
    CODE_TMP.mkdir(parents=True, exist_ok=True)

    pipeline_hit = find_first("pipeline.py", [INPUT_ROOT])
    if pipeline_hit is not None:
        shutil.copytree(pipeline_hit.parent, method_dst, dirs_exist_ok=True)
        print(f"Staged method/ from mounted dataset: {pipeline_hit.parent} -> {method_dst}", flush=True)
    else:
        zip_hit = find_first("method.zip", [INPUT_ROOT])
        if zip_hit is None:
            mounted = (
                [str(p.relative_to(INPUT_ROOT)) for p in INPUT_ROOT.rglob("*")][:40]
                if INPUT_ROOT.exists()
                else []
            )
            raise FileNotFoundError(
                f"Could not locate method/pipeline.py or method.zip in /kaggle/input. Found: {mounted}"
            )
        with zipfile.ZipFile(zip_hit, "r") as zf:
            zf.extractall(CODE_TMP)
        print(f"Extracted method.zip from {zip_hit} -> {CODE_TMP}", flush=True)

    assert (method_dst / "method1_decomposer.py").exists(), f"Incomplete method/ at {method_dst}"
    assert not (WORK / "method").exists(), "Refusing to leave method/ inside /kaggle/working/"

    if str(CODE_TMP) not in sys.path:
        sys.path.insert(0, str(CODE_TMP))
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{CODE_TMP}:{existing_pp}" if existing_pp else str(CODE_TMP)
    return method_dst, env


def install_missing_dependencies(method_dir: Path) -> None:
    """Install only missing packages from canonical method/requirements.txt."""
    module_map = {
        "torch": "torch",
        "open_clip_torch": "open_clip",
        "transformers": "transformers",
        "accelerate": "accelerate",
        "numpy": "numpy",
        "pillow": "PIL",
        "nltk": "nltk",
        "pandas": "pandas",
        "tqdm": "tqdm",
        "opencv-python-headless": "cv2",
    }
    req_file = method_dir / "requirements.txt"
    to_install: List[str] = []
    if req_file.exists():
        for raw_line in req_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            pkg_name = line.split(">=")[0].split("==")[0].split("<")[0].strip().lower()
            mod = module_map.get(pkg_name)
            if mod is not None and importlib.util.find_spec(mod) is None:
                to_install.append(line)
    if to_install:
        print(f"Installing missing packages: {to_install}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *to_install], check=True)
    else:
        print("All required packages from method/requirements.txt are already available.", flush=True)


def ensure_nltk_resources() -> None:
    import nltk

    for pkg, resource_path in [
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
        ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
        ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
    ]:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            print(f"Downloading NLTK resource: {pkg}", flush=True)
            nltk.download(pkg, quiet=True)


def run_preflight_unit_tests(env: Dict[str, str]) -> float:
    t0 = time.time()
    print("Running canonical unit tests in /tmp/mace_code before downloading data...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "unittest", "method/tests/test_method.py", "-v"],
        cwd=str(CODE_TMP),
        env=env,
        check=True,
    )
    elapsed = round(time.time() - t0, 2)
    print(f"Unit tests PASSED in {elapsed}s.", flush=True)
    return elapsed


def compute_live_method_provenance(method_dir: Path) -> Dict[str, Any]:
    """Compute live method_bundle_sha256 from /tmp/mace_code/method/ as fallback provenance."""
    method_files_sha256: Dict[str, str] = {}
    for p in sorted(method_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = f"method/{p.relative_to(method_dir).as_posix()}"
        method_files_sha256[rel] = sha256_file(p)
    bundle_hasher = hashlib.sha256()
    for rel_key in sorted(method_files_sha256):
        bundle_hasher.update(f"{rel_key}:{method_files_sha256[rel_key]}\n".encode("utf-8"))
    return {
        "staged_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": "unknown",
        "git_commit_sha": "unknown",
        "git_dirty": None,
        "dirty_paths": [],
        "method_bundle_sha256": bundle_hasher.hexdigest(),
        "method_files_sha256": method_files_sha256,
        "kaggle_code_dataset": "thangtran07/mace-vr-method-code",
    }


def load_code_provenance(method_dir: Path) -> Dict[str, Any]:
    """Load code_provenance.json from mounted Kaggle code dataset, falling back to live hashing."""
    prov_hit = find_first("code_provenance.json", [INPUT_ROOT])
    if prov_hit is not None:
        try:
            prov = json.loads(prov_hit.read_text(encoding="utf-8"))
            print(
                f"Loaded code_provenance.json from {prov_hit} "
                f"(commit={str(prov.get('git_commit_sha', 'unknown'))[:12]}, "
                f"dirty={prov.get('git_dirty')}, "
                f"bundle_sha256={str(prov.get('method_bundle_sha256', ''))[:12]}...)",
                flush=True,
            )
            return prov
        except Exception as exc:
            print(f"Warning: failed to read {prov_hit}: {exc}; computing live hash.", flush=True)
    return compute_live_method_provenance(method_dir)


def ensure_negbench_csvs(search_roots: List[Path]) -> Tuple[Path, Path, str]:
    # Priority 1: mounted dataset / cache (e.g., /kaggle/input/mace-vr-method-code/negbench_csvs/)
    ret_hit = find_first(RET_CSV_NAME, search_roots)
    mcq_hit = find_first(MCQ_CSV_NAME, search_roots)
    if ret_hit is not None and mcq_hit is not None:
        print(f"Reusing mounted NegBench CSVs: ret={ret_hit}, mcq={mcq_hit}", flush=True)
        return ret_hit, mcq_hit, "mounted_input"

    # Priority 2: verified official Google Drive file IDs from m1k2zoo/negbench/datasets.md
    RAW_TMP.mkdir(parents=True, exist_ok=True)
    neg_dir = RAW_TMP / "negbench_csvs"
    neg_dir.mkdir(parents=True, exist_ok=True)
    tried_urls: List[str] = []
    try:
        if importlib.util.find_spec("gdown") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown

        for name, fid in NEGBENCH_DRIVE_IDS.items():
            dst = neg_dir / name
            if not dst.exists():
                url = f"https://drive.google.com/uc?id={fid}"
                tried_urls.append(url)
                print(f"Downloading {name} from official NegBench Drive ({fid})...", flush=True)
                gdown.download(id=fid, output=str(dst), quiet=True)
    except Exception as exc:
        print(f"Official Drive fallback failed: {exc}", flush=True)

    ret_hit = find_first(RET_CSV_NAME, [neg_dir])
    mcq_hit = find_first(MCQ_CSV_NAME, [neg_dir])
    if ret_hit is None or mcq_hit is None:
        raise FileNotFoundError(
            f"Could not acquire NegBench CSVs. Searched roots={[str(r) for r in search_roots + [neg_dir]]}, "
            f"tried_urls={tried_urls}"
        )
    print(f"Acquired NegBench CSVs from official Drive: ret={ret_hit}, mcq={mcq_hit}", flush=True)
    return ret_hit, mcq_hit, "official_negbench_gdrive"


def download_with_retry(url: str, dst: Path, max_attempts: int = 3) -> None:
    for attempt in range(1, max_attempts + 1):
        try:
            print(f"Downloading {url} (attempt {attempt}/{max_attempts})...", flush=True)
            urllib.request.urlretrieve(url, str(dst))
            if not zipfile.is_zipfile(dst):
                raise zipfile.BadZipFile(f"Downloaded file is not a valid zip: {dst}")
            return
        except Exception as exc:
            print(f"Download attempt {attempt} failed: {exc}", flush=True)
            dst.unlink(missing_ok=True)
            if attempt == max_attempts:
                raise
            time.sleep(5 * attempt)


def ensure_msrvtt_videos(search_roots: List[Path]) -> Tuple[Path, str]:
    """Ensure flattened video*.mp4 files exist in a video directory under /tmp/mace_raw/ or /kaggle/input/."""
    for root in search_roots:
        if root.exists():
            hit = next(root.rglob("video0.mp4"), None)
            if hit is not None:
                print(f"Reusing mounted MSR-VTT videos at: {hit.parent}", flush=True)
                return hit.parent, "mounted_input"

    video_dir = RAW_TMP / "msrvtt" / "video"
    if video_dir.exists() and any(video_dir.glob("video*.mp4")):
        return video_dir, "tmp_existing"

    RAW_TMP.mkdir(parents=True, exist_ok=True)
    extract_root = RAW_TMP / "msrvtt_extract"
    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_TMP / "MSRVTT_Videos.zip"

    download_with_retry(MSRVTT_URL, zip_path, max_attempts=3)
    print(f"Extracting {zip_path}...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_root)
    # Delete zip immediately to conserve disk space
    zip_path.unlink(missing_ok=True)
    print("Deleted MSRVTT_Videos.zip immediately after extraction.", flush=True)

    # Flatten so all video*.mp4 sit directly in /tmp/mace_raw/msrvtt/video/
    video_dir.mkdir(parents=True, exist_ok=True)
    moved = 0
    for mp4 in extract_root.rglob("*.mp4"):
        dst = video_dir / mp4.name
        if not dst.exists():
            shutil.move(str(mp4), str(dst))
            moved += 1
    shutil.rmtree(extract_root, ignore_errors=True)
    print(f"Flattened {moved} .mp4 files into {video_dir}", flush=True)
    if moved == 0 and not any(video_dir.glob("video*.mp4")):
        raise FileNotFoundError(f"No .mp4 files found after extracting MSR-VTT into {video_dir}")
    return video_dir, "huggingface_download"


def parse_cache_stats(parsed_cache_path: Path) -> Dict[str, Any]:
    total = 0
    empty_a = 0
    has_constraints = 0
    with open(parsed_cache_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            rec = json.loads(line)
            if not str(rec.get("A", "")).strip():
                empty_a += 1
            if rec.get("constraints"):
                has_constraints += 1
    return {
        "total_queries": total,
        "empty_A_count": empty_a,
        "empty_A_rate": round(empty_a / max(1, total), 4),
        "has_constraints_count": has_constraints,
    }


def refbank_stats(refbank_path: Path, test_csv_path: Path) -> Dict[str, Any]:
    import pandas as pd
    import torch

    ckpt = torch.load(refbank_path, map_location="cpu")
    shapes = {
        k: list(v.shape)
        for k, v in ckpt.items()
        if hasattr(v, "shape")
    }
    num_clips = len(ckpt.get("captions", []))
    # Verify test IDs metadata if saved by future versions; else report explicit status
    test_ids_count = len(set(pd.read_csv(test_csv_path)["image_id"].astype(str).tolist()))
    if "train_video_ids" in ckpt:
        test_ids = set(pd.read_csv(test_csv_path)["image_id"].astype(str).tolist())
        overlap = len(set(ckpt["train_video_ids"]) & test_ids)
        zero_leak_summary = f"verified_disjoint (overlap={overlap}, excluded_test_count={test_ids_count})"
    else:
        zero_leak_summary = (
            f"enforced_at_build_time_by_canonical_script (excluded_test_count={test_ids_count}; "
            "canonical checkpoint does not store train_video_ids list)"
        )
    del ckpt
    return {
        "num_clips": num_clips,
        "tensor_shapes": shapes,
        "zero_leakage_checked": zero_leak_summary,
    }


def verify_working_dir_clean() -> None:
    allowed = {"mace_cache", "v16_overnight", "v16_final", "preprocess_done.txt", "results.txt", "metrics.json"}
    entries = {p.name for p in WORK.iterdir()} if WORK.exists() else set()
    unexpected = sorted(entries - allowed)
    if (WORK / "method").exists():
        raise RuntimeError("HYGIENE VIOLATION: method/ exists inside /kaggle/working/")
    bad_bins = [str(p.relative_to(WORK)) for p in WORK.rglob("*") if p.is_file() and p.suffix.lower() in {".mp4", ".zip"}]
    if bad_bins:
        raise RuntimeError(f"HYGIENE VIOLATION: raw video/zip in /kaggle/working/: {bad_bins}")
    if unexpected:
        print(f"Note: additional entries in /kaggle/working/: {unexpected}", flush=True)


def run_preprocess(
    env: Dict[str, str],
    mode: str,
    num_ref_clips: int,
    timings: Dict[str, float],
    peak_vram_gb: Optional[float],
    code_provenance: Dict[str, Any],
) -> Tuple[Path, Path, Path, Path, Path]:
    CACHE_OUT.mkdir(parents=True, exist_ok=True)
    CSV_OUT.mkdir(parents=True, exist_ok=True)

    ret_src, mcq_src, csv_source = ensure_negbench_csvs([CACHE_OUT, INPUT_ROOT])
    ret_dst = CSV_OUT / RET_CSV_NAME
    mcq_dst = CSV_OUT / MCQ_CSV_NAME
    if ret_src.resolve() != ret_dst.resolve():
        shutil.copy2(ret_src, ret_dst)
    if mcq_src.resolve() != mcq_dst.resolve():
        shutil.copy2(mcq_src, mcq_dst)

    # Step 1: Query pre-parsing (isolated subprocess guarantees 100% VRAM release)
    parsed_cache_path = CACHE_OUT / "parsed_cache.jsonl"
    found_parsed = find_first("parsed_cache.jsonl", [CACHE_OUT, INPUT_ROOT])
    if found_parsed is not None:
        if found_parsed.resolve() != parsed_cache_path.resolve():
            shutil.copy2(found_parsed, parsed_cache_path)
        print(f"Reusing parsed_cache.jsonl from {found_parsed}", flush=True)
        timings["preparse_queries_sec"] = 0.0
    else:
        t1 = time.time()
        print("Running canonical preparse_queries subprocess (--batch-size 16)...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "method.scripts.preparse_queries",
                "--retrieval-csv", str(ret_dst),
                "--mcq-csv", str(mcq_dst),
                "--out", str(parsed_cache_path),
                "--model", "Qwen/Qwen2.5-3B-Instruct",
                "--batch-size", "16",
            ],
            cwd=str(CODE_TMP),
            env=env,
            check=True,
        )
        timings["preparse_queries_sec"] = round(time.time() - t1, 2)

    # Step 2: Raw MSR-VTT videos (strictly in /tmp/mace_raw/ unless mounted)
    t_vid = time.time()
    video_dir, video_source = ensure_msrvtt_videos([INPUT_ROOT])
    timings["ensure_videos_sec"] = round(time.time() - t_vid, 2)

    # Step 3: Calibration RefBank (isolated subprocess)
    refbank_path = CACHE_OUT / "msrvtt_refbank.pt"
    found_ref = find_first("msrvtt_refbank.pt", [CACHE_OUT, INPUT_ROOT])
    if found_ref is not None:
        if found_ref.resolve() != refbank_path.resolve():
            shutil.copy2(found_ref, refbank_path)
        print(f"Reusing msrvtt_refbank.pt from {found_ref}", flush=True)
        timings["build_refbank_sec"] = 0.0
    else:
        t2 = time.time()
        print(f"Running canonical build_msrvtt_refbank subprocess (--num-clips {num_ref_clips})...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "method.scripts.build_msrvtt_refbank",
                "--video-dir", str(video_dir),
                "--test-csv", str(ret_dst),
                "--out", str(refbank_path),
                "--num-clips", str(num_ref_clips),
                "--device", "cuda",
            ],
            cwd=str(CODE_TMP),
            env=env,
            check=True,
        )
        timings["build_refbank_sec"] = round(time.time() - t2, 2)

    # Step 4: Write standardized preprocess_summary.json
    artifact_paths = [parsed_cache_path, refbank_path, ret_dst, mcq_dst]
    artifacts: Dict[str, Dict[str, Any]] = {}
    for p in artifact_paths:
        rel = p.relative_to(CACHE_OUT).as_posix()
        artifacts[rel] = {
            "relative_path": rel,
            "size_mb": file_size_mb(p),
            "sha256": sha256_file(p),
        }

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "code_provenance": code_provenance,
        "dataset_version_source": {
            "negbench_csvs": csv_source,
            "msrvtt_videos": video_source,
            "code_dataset": code_provenance.get("kaggle_code_dataset", "thangtran07/mace-vr-method-code"),
        },
        "artifacts": artifacts,
        "query_parse_stats": parse_cache_stats(parsed_cache_path),
        "refbank_stats": refbank_stats(refbank_path, ret_dst),
        "timings_sec": timings,
        "peak_vram_gb": peak_vram_gb,
    }
    summary_path = CACHE_OUT / "preprocess_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {summary_path}", flush=True)

    return parsed_cache_path, refbank_path, ret_dst, mcq_dst, video_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="MACE-VR 2.0-Frame Kaggle Runner")
    parser.add_argument(
        "--mode",
        choices=["preprocess", "eval", "full", "v16_overnight", "v16_final_eval"],
        default=os.environ.get("MACE_MODE", "v16_final_eval"),
    )
    parser.add_argument("--num-ref-clips", type=int, default=int(os.environ.get("MACE_REF_CLIPS", "2000")))
    parser.add_argument("--max-videos", type=int, default=int(os.environ.get("MACE_MAX_VIDEOS", "1000")))
    args = parser.parse_args()

    t_start = time.time()
    timings: Dict[str, float] = {}
    print(f"=== MACE-VR Kaggle Runner | mode={args.mode} | num_ref_clips={args.num_ref_clips} ===", flush=True)

    method_dir, env = setup_method_package()
    code_provenance = load_code_provenance(method_dir)
    install_missing_dependencies(method_dir)
    ensure_nltk_resources()
    timings["unit_tests_sec"] = run_preflight_unit_tests(env)

    peak_vram_gb: Optional[float] = None
    try:
        import torch
        if torch.cuda.is_available():
            peak_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    except Exception:
        pass

    if args.mode == "v16_final_eval":
        parsed_cache_path = find_first("parsed_cache.jsonl", [INPUT_ROOT])
        refbank_path = find_first("msrvtt_refbank.pt", [INPUT_ROOT])
        ret_csv = find_first(RET_CSV_NAME, [INPUT_ROOT])
        mcq_csv = find_first(MCQ_CSV_NAME, [INPUT_ROOT])
        std_csv = find_first("msr_vtt_retrieval.csv", [INPUT_ROOT])
        missing = [
            name
            for name, path in [
                ("parsed_cache.jsonl", parsed_cache_path),
                ("msrvtt_refbank.pt", refbank_path),
                (RET_CSV_NAME, ret_csv),
                (MCQ_CSV_NAME, mcq_csv),
            ]
            if path is None
        ]
        if missing:
            raise FileNotFoundError(f"Frozen MSR-VTT cache artifact(s) missing under /kaggle/input: {missing}")

        t_vid = time.time()
        video_dir, video_source = ensure_msrvtt_videos([INPUT_ROOT])
        timings["ensure_videos_sec"] = round(time.time() - t_vid, 2)
        print(f"Video directory ready ({video_source}): {video_dir}", flush=True)

        prov_tmp = CODE_TMP / "code_provenance.json"
        prov_tmp.write_text(json.dumps(code_provenance, indent=2), encoding="utf-8")

        out_dir = WORK / "v16_final"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-m", "method.scripts.run_v16_final_eval",
            "--video-dir", str(video_dir),
            "--retrieval-csv", str(ret_csv),
            "--mcq-csv", str(mcq_csv),
            "--refbank-vitb16", str(refbank_path),
            "--parsed-cache", str(parsed_cache_path),
            "--out-dir", str(out_dir),
            "--code-provenance", str(prov_tmp),
            "--max-videos", str(args.max_videos),
            "--device", "cuda",
        ]
        if std_csv is not None:
            cmd.extend(["--std-csv", str(std_csv)])
        subprocess.run(cmd, cwd=str(CODE_TMP), env=env, check=True)
        verify_working_dir_clean()
        done_msg = f"mode={args.mode} finished cleanly in {time.time() - t_start:.1f}s\n"
        (WORK / "preprocess_done.txt").write_text(done_msg, encoding="utf-8")
        print(done_msg.strip(), flush=True)
        return

    if args.mode == "v16_overnight":
        # Read frozen cache directly from /kaggle/input/** (ZERO copies into /kaggle/working/)
        parsed_cache_path = find_first("parsed_cache.jsonl", [INPUT_ROOT])
        refbank_path = find_first("msrvtt_refbank.pt", [INPUT_ROOT])
        ret_csv = find_first(RET_CSV_NAME, [INPUT_ROOT])
        mcq_csv = find_first(MCQ_CSV_NAME, [INPUT_ROOT])
        missing = [
            name
            for name, path in [
                ("parsed_cache.jsonl", parsed_cache_path),
                ("msrvtt_refbank.pt", refbank_path),
                (RET_CSV_NAME, ret_csv),
                (MCQ_CSV_NAME, mcq_csv),
            ]
            if path is None
        ]
        if missing:
            raise FileNotFoundError(
                f"Frozen cache artifact(s) missing under /kaggle/input: {missing}. "
                "Ensure 'thangtran07/mace-vr-msrvtt-cache' is mounted."
            )
        print(
            f"Mounted frozen cache verified:\n"
            f"  parsed_cache : {parsed_cache_path}\n"
            f"  refbank      : {refbank_path}\n"
            f"  ret_csv      : {ret_csv}\n"
            f"  mcq_csv      : {mcq_csv}",
            flush=True,
        )
        t_vid = time.time()
        video_dir, video_source = ensure_msrvtt_videos([INPUT_ROOT])
        timings["ensure_videos_sec"] = round(time.time() - t_vid, 2)
        print(f"Video directory ready ({video_source}): {video_dir}", flush=True)

        prov_tmp = CODE_TMP / "code_provenance.json"
        prov_tmp.write_text(json.dumps(code_provenance, indent=2), encoding="utf-8")

        out_dir = WORK / "v16_overnight"
        out_dir.mkdir(parents=True, exist_ok=True)
        t_eval = time.time()
        subprocess.run(
            [
                sys.executable, "-m", "method.scripts.run_v16_overnight_eval",
                "--video-dir", str(video_dir),
                "--retrieval-csv", str(ret_csv),
                "--mcq-csv", str(mcq_csv),
                "--refbank", str(refbank_path),
                "--parsed-cache", str(parsed_cache_path),
                "--out-dir", str(out_dir),
                "--code-provenance", str(prov_tmp),
                "--max-videos", str(args.max_videos),
                "--device", "cuda",
            ],
            cwd=str(CODE_TMP),
            env=env,
            check=True,
        )
        timings["v16_overnight_sec"] = round(time.time() - t_eval, 2)
        verify_working_dir_clean()
        done_msg = f"mode={args.mode} finished cleanly in {time.time() - t_start:.1f}s\n"
        (WORK / "preprocess_done.txt").write_text(done_msg, encoding="utf-8")
        print(done_msg.strip(), flush=True)
        return

    parsed_cache_path, refbank_path, ret_csv, mcq_csv, video_dir = run_preprocess(
        env=env,
        mode=args.mode,
        num_ref_clips=args.num_ref_clips,
        timings=timings,
        peak_vram_gb=peak_vram_gb,
        code_provenance=code_provenance,
    )

    if args.mode in ("eval", "full"):
        results_file = WORK / "results.txt"
        eval_metrics: Dict[str, Any] = {}
        with open(results_file, "w", encoding="utf-8") as log_f:
            for task, csv_p in [("retrieval", ret_csv), ("mcq", mcq_csv)]:
                t_eval = time.time()
                p = subprocess.run(
                    [
                        sys.executable, "-m", "method.scripts.eval_negbench_msrvtt",
                        "--task", task,
                        "--video-dir", str(video_dir),
                        "--csv", str(csv_p),
                        "--refbank", str(refbank_path),
                        "--parsed-cache", str(parsed_cache_path),
                        "--max-videos", str(args.max_videos),
                        "--device", "cuda",
                    ],
                    cwd=str(CODE_TMP),
                    capture_output=True,
                    text=True,
                    env=env,
                )
                timings[f"eval_{task}_sec"] = round(time.time() - t_eval, 2)
                print(p.stdout, flush=True)
                if p.stderr:
                    print(p.stderr, file=sys.stderr, flush=True)
                log_f.write(f"=== {task.upper()} ({csv_p.name}) ===\n{p.stdout}\n")
                eval_metrics[task] = p.stdout.strip()
                if p.returncode != 0:
                    log_f.write(f"STDERR:\n{p.stderr}\n")
                    raise RuntimeError(f"Evaluation failed for task={task} (rc={p.returncode})")

        metrics_payload = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "code_provenance": code_provenance,
            "timings_sec": timings,
            "peak_vram_gb": peak_vram_gb,
            "raw_stdout": eval_metrics,
        }
        (WORK / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    verify_working_dir_clean()
    done_msg = f"mode={args.mode} finished cleanly in {time.time() - t_start:.1f}s\n"
    (WORK / "preprocess_done.txt").write_text(done_msg, encoding="utf-8")
    print(done_msg.strip(), flush=True)


if __name__ == "__main__":
    main()
