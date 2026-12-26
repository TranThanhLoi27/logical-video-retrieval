"""Stage private Kaggle dataset and 2 parallel GPU runner kernels for Section 4 paper assets.

Strictly stages outside the repository (e.g., into an artifact scratch dir passed via --stage-dir)
with ZERO edits to method/*.py, ZERO secrets, and ZERO raw video/model binaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_provenance() -> Dict[str, object]:
    def _git(*args: str) -> str:
        try:
            return subprocess.check_output(["git", *args], cwd=str(REPO_ROOT), text=True).strip()
        except Exception:
            return "unknown"

    method_files: Dict[str, str] = {}
    for p in sorted((REPO_ROOT / "method").rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        method_files[rel] = _sha256_file(p)
    bh = hashlib.sha256()
    for k in sorted(method_files):
        bh.update(f"{k}:{method_files[k]}\n".encode("utf-8"))
    dirty_out = _git("status", "--porcelain")
    return {
        "staged_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_commit_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(dirty_out),
        "method_bundle_sha256": bh.hexdigest(),
        "kaggle_code_dataset": "thangtran07/mace-vr-method-code",
        "paper_eval_dataset": "thangtran07/mace-vr-paper-eval-scripts",
    }


MSRVTT_KERNEL_CODE = r'''"""Kaggle GPU Kernel 1: MSR-VTT Paper Section 4 Assets (Gaps 2B, 2C, 2D + Workstream 3)."""
from __future__ import annotations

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
from typing import Dict, List, Optional

WORK = Path("/kaggle/working")
OUT_ROOT = WORK / "paper_msrvtt"
CODE_TMP = Path("/tmp/mace_code")
RAW_TMP = Path("/tmp/mace_raw")
INPUT_ROOT = Path("/kaggle/input")

MSRVTT_URL = "https://huggingface.co/datasets/friedrichor/MSR-VTT/resolve/main/MSRVTT_Videos.zip"


def find_first(name: str) -> Optional[Path]:
    for m in sorted(INPUT_ROOT.rglob(name)):
        if m.is_file():
            return m
    return None


def stage_code() -> Dict[str, str]:
    CODE_TMP.mkdir(parents=True, exist_ok=True)
    m_dst = CODE_TMP / "method"
    if m_dst.exists():
        shutil.rmtree(m_dst)
    hit_m = find_first("pipeline.py")
    if hit_m is None:
        raise FileNotFoundError("method/pipeline.py not found in /kaggle/input")
    shutil.copytree(hit_m.parent, m_dst, dirs_exist_ok=True)

    p_dst = CODE_TMP / "paper_eval"
    if p_dst.exists():
        shutil.rmtree(p_dst)
    hit_p = find_first("run_component_ablation.py")
    if hit_p is None:
        raise FileNotFoundError("paper_eval/run_component_ablation.py not found in /kaggle/input")
    shutil.copytree(hit_p.parent, p_dst, dirs_exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{CODE_TMP}:{env.get('PYTHONPATH', '')}"
    return env


def install_deps() -> None:
    pkgs = []
    for pkg, mod in [
        ("open_clip_torch", "open_clip"),
        ("safetensors", "safetensors"),
        ("gdown", "gdown"),
        ("huggingface_hub", "huggingface_hub"),
        ("opencv-python-headless", "cv2"),
        ("nltk", "nltk"),
        ("transformers", "transformers"),
        ("accelerate", "accelerate"),
    ]:
        if importlib.util.find_spec(mod) is None:
            pkgs.append(pkg)
    if pkgs:
        print(f"Installing missing packages: {pkgs}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    import nltk
    for pkg, path in [
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
        ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
        ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def ensure_msrvtt_videos() -> Path:
    vid_root = RAW_TMP / "msrvtt"
    if (vid_root / "video").exists() and len(list((vid_root / "video").glob("*.mp4"))) >= 9000:
        return vid_root / "video"
    vid_root.mkdir(parents=True, exist_ok=True)
    zpath = RAW_TMP / "MSRVTT_Videos.zip"
    for att in range(1, 4):
        try:
            print(f"Downloading MSRVTT_Videos.zip (attempt {att}/3)...", flush=True)
            urllib.request.urlretrieve(MSRVTT_URL, str(zpath))
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(vid_root)
            zpath.unlink(missing_ok=True)
            break
        except Exception as exc:
            print(f"Download attempt {att} failed: {exc}", flush=True)
            zpath.unlink(missing_ok=True)
            if att == 3:
                raise
            time.sleep(5 * att)
    # Flatten nested video dir if needed
    vdir = vid_root / "video"
    if not vdir.exists():
        found = list(vid_root.rglob("video0.mp4"))
        if found:
            vdir = found[0].parent
    print(f"MSR-VTT video dir ready: {vdir} ({len(list(vdir.glob('*.mp4')))} mp4s)", flush=True)
    return vdir


def run_step(name: str, cmd: List[str], env: Dict[str, str], status: Dict[str, object]) -> None:
    t0 = time.time()
    print(f"\n========== STEP: {name} ==========", flush=True)
    try:
        subprocess.run(cmd, cwd=str(CODE_TMP), env=env, check=True)
        status[name] = {"status": "ok", "elapsed_sec": round(time.time() - t0, 1)}
    except Exception as exc:
        print(f"[STEP FAILED] {name}: {exc}", flush=True)
        status[name] = {"status": "error", "elapsed_sec": round(time.time() - t0, 1), "error": str(exc)}
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "step_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    env = stage_code()
    install_deps()
    vid_dir = ensure_msrvtt_videos()

    ret_csv = find_first("msr_vtt_retrieval_rephrased_llama.csv")
    std_csv = find_first("msr_vtt_retrieval.csv")
    mcq_csv = find_first("msr_vtt_mcq_rephrased_llama.csv")
    rb16 = find_first("msrvtt_refbank.pt")
    pcache = find_first("parsed_cache.jsonl")
    mace_hits = find_first("msrvtt_per_query_hits.json")
    prov = find_first("code_provenance.json")
    print(f"Inputs: ret={ret_csv}, std={std_csv}, mcq={mcq_csv}, rb16={rb16}, pcache={pcache}, mace_hits={mace_hits}", flush=True)
    assert all(x is not None for x in (ret_csv, std_csv, mcq_csv, rb16, pcache)), "Missing required MSR-VTT input!"

    status: Dict[str, object] = {}

    # 1. Gap 2B: 8 baselines on MSR-VTT MCQ (4f & 16f)
    cmd_2b = [
        sys.executable, "paper_eval/run_msrvtt_mcq_baselines.py",
        "--video-dir", str(vid_dir),
        "--mcq-csv", str(mcq_csv),
        "--out-dir", str(OUT_ROOT / "mcq_baselines"),
    ]
    if mace_hits is not None:
        cmd_2b.extend(["--mace-hits-json", str(mace_hits)])
    run_step("gap_2b_msrvtt_mcq_baselines", cmd_2b, env, status)

    # 2. Gap 2C: Controlled one-factor-at-a-time component ablation (A0..A8 + K=1..4 stress test)
    cmd_2c = [
        sys.executable, "paper_eval/run_component_ablation.py",
        "--video-dir", str(vid_dir),
        "--retrieval-csv", str(ret_csv),
        "--std-csv", str(std_csv),
        "--mcq-csv", str(mcq_csv),
        "--refbank-vitb16", str(rb16),
        "--parsed-cache", str(pcache),
        "--out-dir", str(OUT_ROOT / "component_ablation"),
    ]
    if prov is not None:
        cmd_2c.extend(["--code-provenance", str(prov)])
    run_step("gap_2c_component_ablation", cmd_2c, env, status)

    # 3. Workstream 3: MSR-VTT video qualitative case mining + heatmaps
    cmd_3 = [
        sys.executable, "paper_eval/mine_qualitative_cases.py",
        "--mode", "msrvtt",
        "--video-dir", str(vid_dir),
        "--retrieval-csv", str(ret_csv),
        "--refbank-vitb16", str(rb16),
        "--parsed-cache", str(pcache),
        "--out-dir", str(OUT_ROOT / "qualitative"),
    ]
    if mace_hits is not None:
        cmd_3.extend(["--mace-hits-json", str(mace_hits)])
    run_step("ws3_qualitative_msrvtt", cmd_3, env, status)

    # 4. Build temporary ViT-B-32 RefBank for MSR-VTT efficiency profile (deleted after)
    rb32_tmp = Path("/tmp/mace_refbanks/msrvtt_refbank_b32.pt")
    run_step(
        "tmp_build_msrvtt_rb32",
        [
            sys.executable, "-m", "method.scripts.build_msrvtt_refbank",
            "--video-dir", str(vid_dir),
            "--test-csv", str(ret_csv),
            "--out", str(rb32_tmp),
            "--clip-model", "ViT-B-32",
            "--num-clips", "2000",
            "--device", "cuda",
        ],
        env,
        status,
    )

    # 5. Gap 2D: Efficiency profile (streaming vs cached VRAM, latency, cold Qwen2.5-3B)
    cmd_2d = [
        sys.executable, "paper_eval/run_efficiency_and_val_check.py",
        "--mode", "msrvtt",
        "--video-dir", str(vid_dir),
        "--retrieval-csv", str(ret_csv),
        "--parsed-cache", str(pcache),
        "--refbank-vitb16", str(rb16),
        "--out-json", str(OUT_ROOT / "efficiency_profile_msrvtt.json"),
        "--profile-qwen",
    ]
    if rb32_tmp.exists():
        cmd_2d.extend(["--refbank-vitb32", str(rb32_tmp)])
    run_step("gap_2d_efficiency_msrvtt", cmd_2d, env, status)
    if rb32_tmp.exists():
        rb32_tmp.unlink(missing_ok=True)

    assert not (WORK / "method").exists(), "HYGIENE VIOLATION: method/ in /kaggle/working/"
    (WORK / "paper_msrvtt_done.txt").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print("\nALL MSR-VTT PAPER STEPS FINISHED:", json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''

COCO_VOC_KERNEL_CODE = r'''"""Kaggle GPU Kernel 2: COCO 25k v16_final + Qualitative + Efficiency + VOC2007 val.txt Check."""
from __future__ import annotations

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
from typing import Dict, List, Optional

WORK = Path("/kaggle/working")
OUT_ROOT = WORK / "paper_coco_voc"
CODE_TMP = Path("/tmp/mace_code")
RAW_TMP = Path("/tmp/mace_raw/coco")
INPUT_ROOT = Path("/kaggle/input")

VAL2017_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_RET_CSV = "COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv"
COCO_STD_CSV = "COCO_val_retrieval.csv"
COCO_MCQ_CSV = "COCO_val_mcq_llama3.1_rephrased.csv"


def find_first(name: str) -> Optional[Path]:
    for m in sorted(INPUT_ROOT.rglob(name)):
        if m.is_file():
            return m
    return None


def stage_code() -> Dict[str, str]:
    CODE_TMP.mkdir(parents=True, exist_ok=True)
    m_dst = CODE_TMP / "method"
    if m_dst.exists():
        shutil.rmtree(m_dst)
    hit_m = find_first("pipeline.py")
    if hit_m is None:
        raise FileNotFoundError("method/pipeline.py not found in /kaggle/input")
    shutil.copytree(hit_m.parent, m_dst, dirs_exist_ok=True)

    p_dst = CODE_TMP / "paper_eval"
    if p_dst.exists():
        shutil.rmtree(p_dst)
    hit_p = find_first("run_coco_25k_v16_final.py")
    if hit_p is None:
        raise FileNotFoundError("paper_eval/run_coco_25k_v16_final.py not found in /kaggle/input")
    shutil.copytree(hit_p.parent, p_dst, dirs_exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{CODE_TMP}:{env.get('PYTHONPATH', '')}"
    return env


def install_deps() -> None:
    pkgs = []
    for pkg, mod in [
        ("open_clip_torch", "open_clip"),
        ("safetensors", "safetensors"),
        ("gdown", "gdown"),
        ("huggingface_hub", "huggingface_hub"),
        ("opencv-python-headless", "cv2"),
        ("nltk", "nltk"),
    ]:
        if importlib.util.find_spec(mod) is None:
            pkgs.append(pkg)
    if pkgs:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    import nltk
    for pkg, path in [
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
        ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
        ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def ensure_coco_val2017() -> Path:
    val_dir = RAW_TMP / "val2017"
    if val_dir.exists() and len(list(val_dir.glob("*.jpg"))) >= 4990:
        return val_dir
    RAW_TMP.mkdir(parents=True, exist_ok=True)
    zpath = RAW_TMP / "val2017.zip"
    for att in range(1, 4):
        try:
            print(f"Downloading COCO val2017.zip (attempt {att}/3)...", flush=True)
            urllib.request.urlretrieve(VAL2017_URL, str(zpath))
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(RAW_TMP)
            zpath.unlink(missing_ok=True)
            break
        except Exception as exc:
            print(f"Attempt {att} failed: {exc}", flush=True)
            zpath.unlink(missing_ok=True)
            if att == 3:
                raise
            time.sleep(5 * att)
    return val_dir


def run_step(name: str, cmd: List[str], env: Dict[str, str], status: Dict[str, object]) -> None:
    t0 = time.time()
    print(f"\n========== STEP: {name} ==========", flush=True)
    try:
        subprocess.run(cmd, cwd=str(CODE_TMP), env=env, check=True)
        status[name] = {"status": "ok", "elapsed_sec": round(time.time() - t0, 1)}
    except Exception as exc:
        print(f"[STEP FAILED] {name}: {exc}", flush=True)
        status[name] = {"status": "error", "elapsed_sec": round(time.time() - t0, 1), "error": str(exc)}
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "step_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    env = stage_code()
    install_deps()
    val_dir = ensure_coco_val2017()

    ret_csv = find_first(COCO_RET_CSV)
    std_csv = find_first(COCO_STD_CSV)
    mcq_csv = find_first(COCO_MCQ_CSV)
    pcache = find_first("coco_parsed_cache.jsonl")
    rb32 = find_first("coco_refbank_vitb32.pt")
    rb16 = find_first("coco_refbank_vitb16.pt")
    coco_hits = find_first("coco_per_query_hits.json")
    prov = find_first("code_provenance.json")
    print(f"Inputs: ret={ret_csv}, std={std_csv}, mcq={mcq_csv}, pcache={pcache}, rb32={rb32}, rb16={rb16}", flush=True)
    assert all(x is not None for x in (ret_csv, std_csv, mcq_csv, pcache)), "Missing COCO CSV/cache!"

    status: Dict[str, object] = {}
    if rb32 is None or rb16 is None:
        rb_tmp = Path("/tmp/mace_coco_rb")
        rb_tmp.mkdir(parents=True, exist_ok=True)
        need = (["ViT-B-32"] if rb32 is None else []) + (["ViT-B-16"] if rb16 is None else [])
        run_step(
            "build_missing_coco_refbanks",
            [
                sys.executable, "-m", "method.scripts.build_coco_refbank",
                "--raw-dir", str(RAW_TMP),
                "--out-dir", str(rb_tmp),
                "--models", *need,
                "--num-clips", "2000",
                "--seed", "42",
                "--device", "cuda",
            ],
            env,
            status,
        )
        rb32 = rb32 or (rb_tmp / "coco_refbank_vitb32.pt")
        rb16 = rb16 or (rb_tmp / "coco_refbank_vitb16.pt")

    # 1. Gap 2A: Full COCO 25k retrieval for MACE-VR v16_final (B/32 & B/16)
    cmd_2a = [
        sys.executable, "paper_eval/run_coco_25k_v16_final.py",
        "--val-dir", str(val_dir),
        "--neg-ret-csv", str(ret_csv),
        "--std-ret-csv", str(std_csv),
        "--parsed-cache", str(pcache),
        "--refbank-vitb32", str(rb32),
        "--refbank-vitb16", str(rb16),
        "--out-dir", str(OUT_ROOT / "coco_25k"),
        "--top-m", "100",
    ]
    if prov is not None:
        cmd_2a.extend(["--code-provenance", str(prov)])
    run_step("gap_2a_coco_25k_v16_final", cmd_2a, env, status)

    # 2. Workstream 3: COCO qualitative case mining (live CLIP & NegCLIP+NegFull check) + WordNet UNSAT failure
    cmd_3 = [
        sys.executable, "paper_eval/mine_qualitative_cases.py",
        "--mode", "coco",
        "--val-dir", str(val_dir),
        "--neg-ret-csv", str(ret_csv),
        "--mcq-csv", str(mcq_csv),
        "--parsed-cache", str(pcache),
        "--refbank-vitb16", str(rb16),
        "--out-dir", str(OUT_ROOT / "qualitative"),
    ]
    if coco_hits is not None:
        cmd_3.extend(["--mace-hits-json", str(coco_hits)])
    run_step("ws3_qualitative_coco", cmd_3, env, status)

    # 3. Gap 2D: COCO efficiency profile + untouched VOC2007 val.txt hyperparameter stability check
    cmd_2d = [
        sys.executable, "paper_eval/run_efficiency_and_val_check.py",
        "--mode", "coco_voc",
        "--val-dir", str(val_dir),
        "--neg-ret-csv", str(ret_csv),
        "--parsed-cache", str(pcache),
        "--refbank-vitb32", str(rb32),
        "--refbank-vitb16", str(rb16),
        "--out-json", str(OUT_ROOT / "efficiency_profile_coco_voc.json"),
        "--run-voc-val-check",
    ]
    run_step("gap_2d_efficiency_coco_voc", cmd_2d, env, status)

    assert not (WORK / "method").exists(), "HYGIENE VIOLATION: method/ in /kaggle/working/"
    (WORK / "paper_coco_voc_done.txt").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print("\nALL COCO/VOC PAPER STEPS FINISHED:", json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.stage_dir.exists():
        shutil.rmtree(args.stage_dir)

    ds_dir = args.stage_dir / "dataset_scripts"
    (ds_dir / "paper_eval").mkdir(parents=True, exist_ok=True)
    (ds_dir / "ref_hits").mkdir(parents=True, exist_ok=True)
    (ds_dir / "extra_csvs").mkdir(parents=True, exist_ok=True)

    for py in sorted((REPO_ROOT / "scripts" / "paper_eval").glob("*.py")):
        shutil.copy2(py, ds_dir / "paper_eval" / py.name)

    shutil.copy2(
        REPO_ROOT / "experiments" / "runs" / "v16_final_msrvtt" / "per_query_hits.json",
        ds_dir / "ref_hits" / "msrvtt_per_query_hits.json",
    )
    shutil.copy2(
        REPO_ROOT / "experiments" / "runs" / "v16_final_coco" / "per_query_hits.json",
        ds_dir / "ref_hits" / "coco_per_query_hits.json",
    )
    std_csv = REPO_ROOT / "datasets" / "negbench" / "data" / "evaluation data" / "videos" / "msr_vtt_retrieval.csv"
    if std_csv.exists():
        shutil.copy2(std_csv, ds_dir / "extra_csvs" / "msr_vtt_retrieval.csv")

    (ds_dir / "code_provenance.json").write_text(json.dumps(_build_provenance(), indent=2), encoding="utf-8")
    (ds_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "MACE-VR Paper Section 4 Eval Scripts",
                "id": "thangtran07/mace-vr-paper-eval-scripts",
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    k1_dir = args.stage_dir / "kernel_msrvtt"
    k1_dir.mkdir(parents=True, exist_ok=True)
    (k1_dir / "run_paper_msrvtt.py").write_text(MSRVTT_KERNEL_CODE, encoding="utf-8")
    (k1_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": "thangtran07/mace-vr-paper-msrvtt",
                "title": "mace-vr-paper-msrvtt",
                "code_file": "run_paper_msrvtt.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": True,
                "dataset_sources": [
                    "thangtran07/mace-vr-method-code",
                    "thangtran07/mace-vr-msrvtt-cache",
                    "thangtran07/mace-vr-paper-eval-scripts",
                ],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    k2_dir = args.stage_dir / "kernel_coco_voc"
    k2_dir.mkdir(parents=True, exist_ok=True)
    (k2_dir / "run_paper_coco_voc.py").write_text(COCO_VOC_KERNEL_CODE, encoding="utf-8")
    (k2_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": "thangtran07/mace-vr-paper-coco-voc",
                "title": "mace-vr-paper-coco-voc",
                "code_file": "run_paper_coco_voc.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": True,
                "dataset_sources": [
                    "thangtran07/mace-vr-method-code",
                    "thangtran07/mace-vr-coco-cache",
                    "thangtran07/mace-vr-paper-eval-scripts",
                ],
                "competition_sources": [],
                "kernel_sources": [
                    "thangtran07/mace-vr-negbench-coco",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Staged Kaggle dataset & 2 kernels cleanly under {args.stage_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
