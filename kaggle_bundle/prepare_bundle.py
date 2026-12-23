"""Manage Kaggle code dataset uploads, kernel pushes, and verified local cache pulls.

Includes deterministic code provenance (`code_provenance.json`) and bundles the
two verified plain-text NegBench MSR-VTT CSV files inside the private input
dataset (`thangtran07/mace-vr-method-code/negbench_csvs/`) so Kaggle Pass 1 is
100% immune to external GitHub breakages while keeping `*.csv` gitignored.

Usage:
    python kaggle_bundle/prepare_bundle.py --dry-run
    python kaggle_bundle/prepare_bundle.py --upload-dataset
    python kaggle_bundle/prepare_bundle.py --push
    python kaggle_bundle/prepare_bundle.py --status
    python kaggle_bundle/prepare_bundle.py --pull-cache
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
METHOD_SRC = REPO_ROOT / "method"
BUNDLE_DIR = REPO_ROOT / "kaggle_bundle"
KERNEL_DIR = BUNDLE_DIR / "kernel"
KERNEL_META = KERNEL_DIR / "kernel-metadata.json"
DATASET_STAGE = BUNDLE_DIR / "dataset"
PULL_TMP = REPO_ROOT / ".tmp_kaggle_pull"

DATASET_SLUG = "mace-vr-method-code"
DATASET_TITLE = "MACE-VR 2.0-Frame Method Code"

FORBIDDEN_NAMES = {"kaggle.json", ".kaggle"}
FORBIDDEN_SUFFIXES = {".mp4", ".pt", ".pth", ".bin", ".gguf", ".zip", ".tar", ".gz", ".pyc", ".pyo"}
IGNORE_DIRS = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv"}

COCO_KERNEL_DIR = BUNDLE_DIR / "coco_kernel"
COCO_KERNEL_META = COCO_KERNEL_DIR / "kernel-metadata.json"
COCO_CACHE_STAGE = BUNDLE_DIR / "coco_dataset"
COCO_CACHE_DATASET_SLUG = "mace-vr-coco-cache"
COCO_CACHE_DATASET_TITLE = "MACE-VR COCO 2017 Parsed Cache"
COCO_PARSED_CACHE_REL = "datasets/cache/coco_parsed_cache.jsonl"
COCO_CSV_FILES: Dict[str, str] = {
    "COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv": (
        "datasets/negbench/data/evaluation data/images/COCO_val_negated_retrieval_llama3.1_rephrased_affneg_true.csv"
    ),
    "COCO_val_retrieval.csv": (
        "datasets/negbench/data/evaluation data/images/COCO_val_retrieval.csv"
    ),
    "COCO_val_mcq_llama3.1_rephrased.csv": (
        "datasets/negbench/data/evaluation data/images/COCO_val_mcq_llama3.1_rephrased.csv"
    ),
}
MSRVTT_STD_CSV_REL = "datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval.csv"

NEGBENCH_CSV_FILES: Dict[str, str] = {
    "msr_vtt_retrieval_rephrased_llama.csv": (
        "datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv"
    ),
    "msr_vtt_mcq_rephrased_llama.csv": (
        "datasets/negbench/data/evaluation data/videos/msr_vtt_mcq_rephrased_llama.csv"
    ),
}

CACHE_INSTALL_MAP: Dict[str, str] = {
    "parsed_cache.jsonl": "datasets/cache/parsed_cache.jsonl",
    "msrvtt_refbank.pt": "datasets/cache/msrvtt_refbank.pt",
    "preprocess_summary.json": "datasets/cache/preprocess_summary.json",
    "negbench_csvs/msr_vtt_retrieval_rephrased_llama.csv": (
        "datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv"
    ),
    "negbench_csvs/msr_vtt_mcq_rephrased_llama.csv": (
        "datasets/negbench/data/evaluation data/videos/msr_vtt_mcq_rephrased_llama.csv"
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_kernel_id() -> str:
    meta = json.loads(KERNEL_META.read_text(encoding="utf-8"))
    return str(meta["id"])


def get_username() -> str:
    return get_kernel_id().split("/", 1)[0]


def get_code_dataset_id() -> str:
    return f"{get_username()}/{DATASET_SLUG}"


def collect_clean_files(src_root: Path) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    for p in sorted(src_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src_root)
        if any(part in IGNORE_DIRS for part in rel.parts):
            continue
        if p.name in FORBIDDEN_NAMES or any(part in FORBIDDEN_NAMES for part in rel.parts):
            raise RuntimeError(f"SECURITY VIOLATION: refusing to bundle secret path {p}")
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            continue
        pairs.append((p, rel))
    return pairs


def build_code_provenance() -> Dict[str, Any]:
    """Compute deterministic provenance metadata for the staged canonical method/ bundle."""
    try:
        git_branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_branch = "unknown"

    try:
        git_commit_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_commit_sha = "unknown"

    dirty_paths: List[str] = []
    try:
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in status_out.splitlines():
            if line.strip():
                dirty_paths.append(line[3:].strip())
    except Exception:
        pass

    method_files_sha256: Dict[str, str] = {}
    for p, rel in collect_clean_files(METHOD_SRC):
        if p.suffix.lower() == ".py":
            method_files_sha256[f"method/{rel.as_posix()}"] = sha256_file(p)

    bundle_hasher = hashlib.sha256()
    for rel_key in sorted(method_files_sha256):
        bundle_hasher.update(f"{rel_key}:{method_files_sha256[rel_key]}\n".encode("utf-8"))

    return {
        "staged_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": git_branch,
        "git_commit_sha": git_commit_sha,
        "git_dirty": bool(dirty_paths),
        "dirty_paths": dirty_paths,
        "method_bundle_sha256": bundle_hasher.hexdigest(),
        "method_files_sha256": method_files_sha256,
        "kaggle_code_dataset": get_code_dataset_id(),
    }


def locate_local_negbench_csvs() -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for name, rel in NEGBENCH_CSV_FILES.items():
        p = REPO_ROOT / rel
        if p.exists() and p.is_file():
            found[name] = p
    return found


def dry_run_report() -> None:
    files = collect_clean_files(METHOD_SRC)
    total_bytes = sum(p.stat().st_size for p, _ in files)
    prov = build_code_provenance()
    csvs = locate_local_negbench_csvs()

    print(f"[DRY-RUN] Canonical method/ bundle: {len(files)} files ({total_bytes / 1024:.1f} KB)")
    for _, rel in files:
        print(f"  + method/{rel.as_posix()}")

    print("\n[DRY-RUN] code_provenance.json preview:")
    print(f"  git_branch           : {prov['git_branch']}")
    print(f"  git_commit_sha       : {prov['git_commit_sha']}")
    print(f"  git_dirty            : {prov['git_dirty']}")
    print(f"  method_bundle_sha256 : {prov['method_bundle_sha256']}")
    print(f"  kaggle_code_dataset  : {prov['kaggle_code_dataset']}")

    print("\n[DRY-RUN] NegBench CSVs staged from local gitignored datasets/:")
    for name, rel in NEGBENCH_CSV_FILES.items():
        if name in csvs:
            mb = csvs[name].stat().st_size / (1024 * 1024)
            print(f"  [FOUND] {name} ({mb:.2f} MB, sha256:{sha256_file(csvs[name])[:16]}...)")
        else:
            print(f"  [MISSING] {name} (expected at {rel})")


def stage_dataset_dir() -> Tuple[str, Dict[str, Any]]:
    dataset_id = get_code_dataset_id()
    if DATASET_STAGE.exists():
        shutil.rmtree(DATASET_STAGE)
    target_method = DATASET_STAGE / "method"
    files = collect_clean_files(METHOD_SRC)
    total_bytes = sum(p.stat().st_size for p, _ in files)
    for src, rel in files:
        dst = target_method / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    # Embed deterministic code provenance metadata
    prov = build_code_provenance()
    if prov["git_dirty"]:
        print(
            f"[WARNING] git_dirty=True ({prov['dirty_paths']}). "
            "Commit all tracked changes before uploading for clean reproducibility!",
            flush=True,
        )
    (DATASET_STAGE / "code_provenance.json").write_text(
        json.dumps(prov, indent=2), encoding="utf-8"
    )

    # Bundle verified plain-text NegBench CSVs into negbench_csvs/ when present locally
    csvs = locate_local_negbench_csvs()
    if len(csvs) == len(NEGBENCH_CSV_FILES):
        csv_dst_dir = DATASET_STAGE / "negbench_csvs"
        csv_dst_dir.mkdir(parents=True, exist_ok=True)
        for name, src_csv in csvs.items():
            shutil.copy2(src_csv, csv_dst_dir / name)
            total_bytes += src_csv.stat().st_size
        std_csv = REPO_ROOT / MSRVTT_STD_CSV_REL
        if std_csv.exists():
            shutil.copy2(std_csv, csv_dst_dir / std_csv.name)
            total_bytes += std_csv.stat().st_size
        print(f"Bundled {len(csvs)} verified NegBench CSVs into negbench_csvs/", flush=True)
    else:
        missing = sorted(set(NEGBENCH_CSV_FILES) - set(csvs))
        print(
            f"[WARNING] Missing local NegBench CSV(s) {missing}; Kaggle will fall back to verified public download.",
            flush=True,
        )

    metadata = {
        "title": DATASET_TITLE,
        "id": dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (DATASET_STAGE / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"Staged {len(files)} method/ files + code_provenance.json "
        f"({total_bytes / 1024:.1f} KB total) for {dataset_id}"
    )
    return dataset_id, prov


def upload_dataset(message: str = "Sync canonical method/, code_provenance.json, and NegBench CSVs") -> None:
    try:
        dataset_id, _ = stage_dataset_dir()
        check = subprocess.run(["kaggle", "datasets", "status", dataset_id], capture_output=True, text=True)
        if check.returncode == 0:
            print(f"Dataset {dataset_id} exists - uploading new version...", flush=True)
            subprocess.run(
                ["kaggle", "datasets", "version", "-p", str(DATASET_STAGE), "-m", message, "--dir-mode", "zip"],
                check=True,
            )
        else:
            print(f"Dataset {dataset_id} not found - creating private dataset...", flush=True)
            subprocess.run(
                ["kaggle", "datasets", "create", "-p", str(DATASET_STAGE), "--dir-mode", "zip"],
                check=True,
            )
    finally:
        if DATASET_STAGE.exists():
            shutil.rmtree(DATASET_STAGE)


def pull_cache() -> None:
    """Pull Kaggle Pass-1 mace_cache, verify SHA-256 checksums, and install to canonical datasets/ paths."""
    if PULL_TMP.exists():
        shutil.rmtree(PULL_TMP)
    PULL_TMP.mkdir(parents=True, exist_ok=True)
    kernel_id = get_kernel_id()
    try:
        print(f"Pulling outputs from {kernel_id} into {PULL_TMP}...", flush=True)
        subprocess.run(["kaggle", "kernels", "output", kernel_id, "-p", str(PULL_TMP)], check=True)

        for p in PULL_TMP.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".mp4", ".zip"}:
                print(f"[REJECTED] Ignoring forbidden raw artifact: {p.relative_to(PULL_TMP)}", flush=True)

        summary_matches = list(PULL_TMP.rglob("preprocess_summary.json"))
        if not summary_matches:
            found = [str(p.relative_to(PULL_TMP)) for p in PULL_TMP.rglob("*") if p.is_file()]
            raise FileNotFoundError(f"mace_cache/preprocess_summary.json not found. Pulled files: {found}")
        summary_path = summary_matches[0]
        cache_root = summary_path.parent
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        artifacts = summary.get("artifacts", {})

        for rel_key, meta in artifacts.items():
            src = cache_root / rel_key
            if not src.exists():
                raise FileNotFoundError(f"Missing artifact declared in preprocess_summary.json: {rel_key}")
            expected_sha = str(meta.get("sha256", "")).strip().lower()
            actual_sha = sha256_file(src).lower()
            if not expected_sha or actual_sha != expected_sha:
                raise RuntimeError(
                    f"SHA-256 MISMATCH for {rel_key}: expected={expected_sha}, actual={actual_sha}"
                )

        installed: List[Tuple[str, float, str]] = []
        for rel_key, dst_rel in CACHE_INSTALL_MAP.items():
            src = cache_root / rel_key
            if not src.exists():
                raise FileNotFoundError(f"Required cache file missing: {src}")
            dst = REPO_ROOT / dst_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            size_mb = dst.stat().st_size / (1024 * 1024)
            digest = sha256_file(dst)[:12]
            installed.append((dst_rel, size_mb, digest))

        print("\n=== VERIFIED LOCAL CACHE MANIFEST (SHA-256 = PASS) ===")
        for dst_rel, size_mb, digest in installed:
            print(f"  [OK] {dst_rel} ({size_mb:.2f} MB, sha256:{digest}...)")
        prov = summary.get("code_provenance", {})
        if prov:
            print(
                f"Code provenance: commit={prov.get('git_commit_sha', 'unknown')[:12]}, "
                f"dirty={prov.get('git_dirty')}, bundle_sha256={str(prov.get('method_bundle_sha256', ''))[:12]}..."
            )
        print("All artifacts installed cleanly inside gitignored datasets/ directories.")
    finally:
        if PULL_TMP.exists():
            shutil.rmtree(PULL_TMP)


def get_coco_kernel_id() -> str:
    meta = json.loads(COCO_KERNEL_META.read_text(encoding="utf-8"))
    return str(meta["id"])


def upload_coco_cache_dataset(message: str = "Sync immutable coco_parsed_cache.jsonl, COCO CSVs, and optional RefBanks") -> None:
    """Package and upload thangtran07/mace-vr-coco-cache without modifying coco_parsed_cache.jsonl."""
    dataset_id = f"{get_username()}/{COCO_CACHE_DATASET_SLUG}"
    parsed_src = REPO_ROOT / COCO_PARSED_CACHE_REL
    if not parsed_src.exists():
        raise FileNotFoundError(f"Missing immutable local COCO cache: {parsed_src}")

    if COCO_CACHE_STAGE.exists():
        shutil.rmtree(COCO_CACHE_STAGE)
    COCO_CACHE_STAGE.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(parsed_src, COCO_CACHE_STAGE / "coco_parsed_cache.jsonl")
        # Compute immutable cache stats
        total = empty_a = conflict = has_c = 0
        with open(parsed_src, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                total += 1
                if not str(rec.get("A", "")).strip():
                    empty_a += 1
                if rec.get("is_taxonomic_conflict"):
                    conflict += 1
                if rec.get("constraints"):
                    has_c += 1

        manifest_files: Dict[str, Dict[str, Any]] = {
            "coco_parsed_cache.jsonl": {
                "size_mb": round(parsed_src.stat().st_size / (1024 * 1024), 4),
                "sha256": sha256_file(parsed_src),
            }
        }

        csv_dst_dir = COCO_CACHE_STAGE / "negbench_coco_csvs"
        csv_dst_dir.mkdir(parents=True, exist_ok=True)
        for name, rel in COCO_CSV_FILES.items():
            src = REPO_ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"Missing local NegBench COCO CSV: {src}")
            shutil.copy2(src, csv_dst_dir / name)
            manifest_files[f"negbench_coco_csvs/{name}"] = {
                "size_mb": round(src.stat().st_size / (1024 * 1024), 4),
                "sha256": sha256_file(src),
            }

        # Include any already-built local coco_refbank*.pt files automatically
        cache_dir = REPO_ROOT / "datasets" / "cache"
        refbanks_staged: List[str] = []
        for rb in sorted(cache_dir.glob("coco_refbank*.pt")):
            shutil.copy2(rb, COCO_CACHE_STAGE / rb.name)
            manifest_files[rb.name] = {
                "size_mb": round(rb.stat().st_size / (1024 * 1024), 4),
                "sha256": sha256_file(rb),
            }
            refbanks_staged.append(rb.name)

        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_id": dataset_id,
            "coco_parsed_cache_stats": {
                "total_entries": total,
                "empty_A_count": empty_a,
                "has_constraints_count": has_c,
                "taxonomic_conflict_count": conflict,
            },
            "refbanks_included": refbanks_staged,
            "files": manifest_files,
        }
        (COCO_CACHE_STAGE / "coco_cache_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        metadata = {
            "title": COCO_CACHE_DATASET_TITLE,
            "id": dataset_id,
            "licenses": [{"name": "CC0-1.0"}],
        }
        (COCO_CACHE_STAGE / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        check = subprocess.run(["kaggle", "datasets", "status", dataset_id], capture_output=True, text=True)
        if check.returncode == 0:
            print(f"Dataset {dataset_id} exists - uploading new version...", flush=True)
            subprocess.run(
                ["kaggle", "datasets", "version", "-p", str(COCO_CACHE_STAGE), "-m", message, "--dir-mode", "zip"],
                check=True,
            )
        else:
            print(f"Dataset {dataset_id} not found - creating private dataset...", flush=True)
            subprocess.run(
                ["kaggle", "datasets", "create", "-p", str(COCO_CACHE_STAGE), "--dir-mode", "zip"],
                check=True,
            )
        subprocess.run(["kaggle", "datasets", "status", dataset_id], check=True)
    finally:
        if COCO_CACHE_STAGE.exists():
            shutil.rmtree(COCO_CACHE_STAGE)


def pull_coco_cache() -> None:
    """Pull built coco_refbank_*.pt from COCO kernel output into datasets/cache/ with SHA-256 check."""
    if PULL_TMP.exists():
        shutil.rmtree(PULL_TMP)
    PULL_TMP.mkdir(parents=True, exist_ok=True)
    kernel_id = get_coco_kernel_id()
    try:
        subprocess.run(["kaggle", "kernels", "output", kernel_id, "-p", str(PULL_TMP)], check=True)
        sum_hits = list(PULL_TMP.rglob("coco_refbank_summary.json"))
        if not sum_hits:
            raise FileNotFoundError("coco_refbank_summary.json not found in COCO kernel output.")
        summary = json.loads(sum_hits[0].read_text(encoding="utf-8"))
        cache_root = sum_hits[0].parent
        dst_dir = REPO_ROOT / "datasets" / "cache"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fname, meta in summary.get("refbanks", {}).items():
            src = cache_root / fname
            if not src.exists():
                raise FileNotFoundError(f"Missing RefBank {fname} in COCO kernel output.")
            actual = sha256_file(src).lower()
            expected = str(meta.get("sha256", "")).lower()
            if expected and actual != expected:
                raise RuntimeError(f"SHA-256 mismatch for {fname}: expected={expected}, actual={actual}")
            dst = dst_dir / fname
            shutil.copy2(src, dst)
            print(f"  [OK] datasets/cache/{fname} ({meta.get('size_mb')} MB, sha256:{actual[:12]}...)")
    finally:
        if PULL_TMP.exists():
            shutil.rmtree(PULL_TMP)


def pull_results(out_dir_name: str = "kaggle_results_v16", kernel_id: Optional[str] = None) -> None:
    """Pull lightweight Kaggle evaluation outputs without touching datasets/."""
    dst = REPO_ROOT / out_dir_name
    dst.mkdir(parents=True, exist_ok=True)
    target_kernel = kernel_id or get_kernel_id()
    print(f"Pulling evaluation outputs from {target_kernel} into {dst}...", flush=True)
    subprocess.run(["kaggle", "kernels", "output", target_kernel, "-p", str(dst)], check=True)
    kept = []
    for p in sorted(dst.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".mp4", ".zip"}:
            print(f"[REJECTED] Removing forbidden raw artifact: {p.relative_to(dst)}", flush=True)
            p.unlink(missing_ok=True)
            continue
        kb = p.stat().st_size / 1024.0
        kept.append((p.relative_to(dst).as_posix(), kb))
    print(f"\n=== PULLED RESULTS ({len(kept)} files in {out_dir_name}/) ===")
    for rel, kb in kept:
        print(f"  [OK] {rel} ({kb:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage MACE-VR Kaggle bundle and cache sync.")
    parser.add_argument("--dry-run", action="store_true", help="Report canonical method/ bundle and provenance.")
    parser.add_argument("--upload-dataset", action="store_true", help="Upload canonical method/ dataset.")
    parser.add_argument("--upload-coco-cache-dataset", action="store_true", help="Upload thangtran07/mace-vr-coco-cache.")
    parser.add_argument("--push", action="store_true", help="Push MSR-VTT Kaggle kernel.")
    parser.add_argument("--status", action="store_true", help="Check MSR-VTT Kaggle kernel status.")
    parser.add_argument("--push-coco", action="store_true", help="Push COCO 2017 Kaggle kernel.")
    parser.add_argument("--status-coco", action="store_true", help="Check COCO 2017 Kaggle kernel status.")
    parser.add_argument("--pull-cache", action="store_true", help="Pull & verify preprocessed mace_cache locally.")
    parser.add_argument("--pull-coco-cache", action="store_true", help="Pull & verify built coco_refbank_*.pt locally.")
    parser.add_argument("--pull-results", action="store_true", help="Pull lightweight MSR-VTT outputs locally.")
    parser.add_argument("--pull-coco-results", action="store_true", help="Pull lightweight COCO outputs locally.")
    parser.add_argument("--out-dir", type=str, default="kaggle_results_v16", help="Target directory for --pull-results / --pull-coco-results.")
    args = parser.parse_args()

    if args.upload_dataset:
        upload_dataset()
        return
    if args.upload_coco_cache_dataset:
        upload_coco_cache_dataset()
        return
    if args.push:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(KERNEL_DIR)], check=True)
        return
    if args.status:
        subprocess.run(["kaggle", "kernels", "status", get_kernel_id()], check=True)
        return
    if args.push_coco:
        subprocess.run(["kaggle", "kernels", "push", "-p", str(COCO_KERNEL_DIR)], check=True)
        return
    if args.status_coco:
        subprocess.run(["kaggle", "kernels", "status", get_coco_kernel_id()], check=True)
        return
    if args.pull_cache:
        pull_cache()
        return
    if args.pull_coco_cache:
        pull_coco_cache()
        return
    if args.pull_results:
        pull_results(args.out_dir, kernel_id=get_kernel_id())
        return
    if args.pull_coco_results:
        target_dir = args.out_dir if args.out_dir != "kaggle_results_v16" else "kaggle_results_v16_final_coco"
        pull_results(target_dir, kernel_id=get_coco_kernel_id())
        return
    dry_run_report()


if __name__ == "__main__":
    main()
