"""Kaggle runner for MACE-VR v16_final COCO 2017 evaluation (ZERO Qwen2.5-3B runtime).

Design guarantees:
  - Mounts method/ from thangtran07/mace-vr-method-code into /tmp/mace_code/method/.
  - Runs 22/22 unit tests before downloading any images.
  - Reuses immutable coco_parsed_cache.jsonl and NegBench COCO CSVs from
    thangtran07/mace-vr-coco-cache.
  - Downloads val2017.zip (~780 MB) strictly into /tmp/mace_raw/coco/ and deletes
    the zip immediately after extraction.
  - Reuses mounted coco_refbank_*.pt if present; otherwise builds zero-leakage
    2,000-image train2017 RefBanks via coco_url (never downloading 19GB train2017.zip)
    and saves them to /kaggle/working/mace_coco_cache/ for permanent freezing.
  - Saves lightweight results strictly to /kaggle/working/v16_final_coco/.
"""

from __future__ import annotations

import argparse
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
from typing import Dict, List, Optional, Tuple

WORK = Path("/kaggle/working")
CODE_TMP = Path("/tmp/mace_code")
RAW_TMP = Path("/tmp/mace_raw/coco")
INPUT_ROOT = Path("/kaggle/input")
CACHE_OUT = WORK / "mace_coco_cache"
EVAL_OUT = WORK / "v16_final_coco"

VAL2017_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_RET_CSV = "COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv"
COCO_STD_CSV = "COCO_val_retrieval.csv"
COCO_MCQ_CSV = "COCO_val_mcq_llama3.1_rephrased.csv"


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
    method_dst = CODE_TMP / "method"
    if method_dst.exists():
        shutil.rmtree(method_dst)
    CODE_TMP.mkdir(parents=True, exist_ok=True)
    hit = find_first("pipeline.py", [INPUT_ROOT])
    if hit is None:
        raise FileNotFoundError("Could not locate method/pipeline.py in /kaggle/input.")
    shutil.copytree(hit.parent, method_dst, dirs_exist_ok=True)
    if str(CODE_TMP) not in sys.path:
        sys.path.insert(0, str(CODE_TMP))
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{CODE_TMP}:{existing_pp}" if existing_pp else str(CODE_TMP)
    return method_dst, env


def install_missing_dependencies(method_dir: Path) -> None:
    module_map = {
        "torch": "torch",
        "open_clip_torch": "open_clip",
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
        for raw in req_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            pkg = line.split(">=")[0].split("==")[0].split("<")[0].strip().lower()
            mod = module_map.get(pkg)
            if mod is not None and importlib.util.find_spec(mod) is None:
                to_install.append(line)
    if to_install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *to_install], check=True)


def ensure_nltk_resources() -> None:
    import nltk

    for pkg, res_path in [
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
        ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
        ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
    ]:
        try:
            nltk.data.find(res_path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def ensure_coco_val2017() -> Path:
    val_dir = RAW_TMP / "val2017"
    if val_dir.exists() and len(list(val_dir.glob("*.jpg"))) >= 4990:
        return val_dir
    RAW_TMP.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_TMP / "val2017.zip"
    for attempt in range(1, 4):
        try:
            print(f"Downloading {VAL2017_URL} (attempt {attempt}/3)...", flush=True)
            urllib.request.urlretrieve(VAL2017_URL, str(zip_path))
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(RAW_TMP)
            zip_path.unlink(missing_ok=True)
            print("Extracted val2017.zip and deleted zip immediately.", flush=True)
            return val_dir
        except Exception as exc:
            print(f"val2017 download attempt {attempt} failed: {exc}", flush=True)
            zip_path.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(5 * attempt)
    return val_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="MACE-VR v16_final COCO 2017 Kaggle Runner")
    parser.add_argument("--mode", choices=["coco_v16_eval"], default=os.environ.get("MACE_COCO_MODE", "coco_v16_eval"))
    args = parser.parse_args()

    t0 = time.time()
    print(f"=== MACE-VR COCO Runner | mode={args.mode} ===", flush=True)
    method_dir, env = setup_method_package()
    install_missing_dependencies(method_dir)
    ensure_nltk_resources()

    print("Running canonical unit tests in /tmp/mace_code...", flush=True)
    subprocess.run([sys.executable, "-m", "unittest", "method/tests/test_method.py", "-v"], cwd=str(CODE_TMP), env=env, check=True)

    prov_hit = find_first("code_provenance.json", [INPUT_ROOT])
    prov_tmp = CODE_TMP / "code_provenance.json"
    if prov_hit is not None:
        shutil.copy2(prov_hit, prov_tmp)

    parsed_cache = find_first("coco_parsed_cache.jsonl", [INPUT_ROOT])
    ret_csv = find_first(COCO_RET_CSV, [INPUT_ROOT])
    std_csv = find_first(COCO_STD_CSV, [INPUT_ROOT])
    mcq_csv = find_first(COCO_MCQ_CSV, [INPUT_ROOT])
    if parsed_cache is None or ret_csv is None or mcq_csv is None:
        raise FileNotFoundError(
            f"Missing COCO cache artifacts under /kaggle/input: "
            f"parsed_cache={parsed_cache}, ret_csv={ret_csv}, mcq_csv={mcq_csv}"
        )

    val_dir = ensure_coco_val2017()

    rb32 = find_first("coco_refbank_vitb32.pt", [INPUT_ROOT])
    rb16 = find_first("coco_refbank_vitb16.pt", [INPUT_ROOT])
    if rb32 is None or rb16 is None:
        print("Building missing zero-leakage COCO train2017 RefBanks -> /kaggle/working/mace_coco_cache/...", flush=True)
        CACHE_OUT.mkdir(parents=True, exist_ok=True)
        models_needed = []
        if rb32 is None:
            models_needed.append("ViT-B-32")
        if rb16 is None:
            models_needed.append("ViT-B-16")
        subprocess.run(
            [
                sys.executable, "-m", "method.scripts.build_coco_refbank",
                "--raw-dir", str(RAW_TMP),
                "--out-dir", str(CACHE_OUT),
                "--models", *models_needed,
                "--num-clips", "2000",
                "--seed", "42",
                "--device", "cuda",
            ],
            cwd=str(CODE_TMP),
            env=env,
            check=True,
        )
        rb32 = rb32 or (CACHE_OUT / "coco_refbank_vitb32.pt")
        rb16 = rb16 or (CACHE_OUT / "coco_refbank_vitb16.pt")

    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "method.scripts.run_v16_coco_eval",
        "--val-dir", str(val_dir),
        "--retrieval-csv", str(ret_csv),
        "--mcq-csv", str(mcq_csv),
        "--parsed-cache", str(parsed_cache),
        "--refbank-vitb32", str(rb32),
        "--refbank-vitb16", str(rb16),
        "--out-dir", str(EVAL_OUT),
        "--top-m", "100",
        "--device", "cuda",
    ]
    if std_csv is not None:
        cmd.extend(["--std-csv", str(std_csv)])
    if prov_tmp.exists():
        cmd.extend(["--code-provenance", str(prov_tmp)])

    subprocess.run(cmd, cwd=str(CODE_TMP), env=env, check=True)
    assert not (WORK / "method").exists(), "HYGIENE VIOLATION: method/ in /kaggle/working/"
    done_msg = f"mode={args.mode} finished cleanly in {time.time() - t0:.1f}s\n"
    (WORK / "coco_done.txt").write_text(done_msg, encoding="utf-8")
    print(done_msg.strip(), flush=True)


if __name__ == "__main__":
    main()
