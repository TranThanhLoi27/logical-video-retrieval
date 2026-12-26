"""Pull completed outputs from the two parallel Kaggle GPU kernels, merge efficiency profiles,
archive compact JSONs (< 5 MB) into canonical repo paths, and rebuild LNCS figures + SSOT JSON.

Usage:
    python scripts/paper_eval/pull_kaggle_paper_results.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 5 * 1024 * 1024


def _run(cmd: list[str]) -> int:
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, check=False).returncode


def _copy_if_ok(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    if src.stat().st_size > MAX_BYTES:
        print(f"  [SKIP >5MB] {src} ({src.stat().st_size / 1e6:.2f} MB)")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  [ARCHIVED] {dst.relative_to(REPO_ROOT)} ({src.stat().st_size / 1024:.1f} KB)")
    return True


def main() -> int:
    tmp_root = REPO_ROOT / ".tmp_kaggle_paper_pull"
    k1_dir = tmp_root / "msrvtt"
    k2_dir = tmp_root / "coco_voc"
    k1_dir.mkdir(parents=True, exist_ok=True)
    k2_dir.mkdir(parents=True, exist_ok=True)

    _run(["kaggle", "kernels", "status", "thangtran07/mace-vr-paper-msrvtt"])
    _run(["kaggle", "kernels", "status", "thangtran07/mace-vr-paper-coco-voc"])
    _run(["kaggle", "kernels", "output", "thangtran07/mace-vr-paper-msrvtt", "-p", str(k1_dir), "--force"])
    _run(["kaggle", "kernels", "output", "thangtran07/mace-vr-paper-coco-voc", "-p", str(k2_dir), "--force"])

    # Archive Gap 2B: MSR-VTT MCQ 8 baselines
    for f in ("summary.json", "per_query_hits.json"):
        _copy_if_ok(k1_dir / "paper_msrvtt" / "mcq_baselines" / f, REPO_ROOT / "experiments" / "runs" / "v16_final_msrvtt_mcq_baselines" / f)

    # Archive Gap 2C: Component ablation
    for f in ("summary.json", "per_query_hits.json"):
        _copy_if_ok(k1_dir / "paper_msrvtt" / "component_ablation" / f, REPO_ROOT / "experiments" / "runs" / "v16_final_component_ablation" / f)

    # Archive Gap 2A: COCO 25k v16_final
    for f in ("summary.json", "per_query_hits.json"):
        _copy_if_ok(k2_dir / "paper_coco_voc" / "coco_25k" / f, REPO_ROOT / "experiments" / "runs" / "v16_final_coco_25k" / f)

    # Merge Gap 2D efficiency profiles
    eff_ms = k1_dir / "paper_msrvtt" / "efficiency_profile_msrvtt.json"
    eff_co = k2_dir / "paper_coco_voc" / "efficiency_profile_coco_voc.json"
    merged = {"merged_utc": datetime.now(timezone.utc).isoformat()}
    if eff_ms.exists():
        merged["msrvtt"] = json.loads(eff_ms.read_text(encoding="utf-8"))
    if eff_co.exists():
        merged["coco_voc"] = json.loads(eff_co.read_text(encoding="utf-8"))
    if len(merged) > 1:
        out_eff = REPO_ROOT / "experiments" / "paper_assets" / "efficiency_profile.json"
        out_eff.parent.mkdir(parents=True, exist_ok=True)
        out_eff.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(f"  [MERGED] {out_eff.relative_to(REPO_ROOT)}")

    # Archive Workstream 3 qualitative cases + raw PNG/NPZ frames
    _copy_if_ok(
        k1_dir / "paper_msrvtt" / "qualitative" / "qualitative_cases_msrvtt.json",
        REPO_ROOT / "experiments" / "paper_assets" / "qualitative_cases_msrvtt.json",
    )
    _copy_if_ok(
        k2_dir / "paper_coco_voc" / "qualitative" / "qualitative_cases_coco.json",
        REPO_ROOT / "experiments" / "paper_assets" / "qualitative_cases_coco.json",
    )
    raw_dst = REPO_ROOT / "paper_assets" / "Figures" / "qualitative_raw"
    for src_raw in (
        k1_dir / "paper_msrvtt" / "qualitative" / "qualitative_raw",
        k2_dir / "paper_coco_voc" / "qualitative" / "qualitative_raw",
    ):
        if src_raw.exists():
            for fp in sorted(src_raw.iterdir()):
                if fp.is_file():
                    _copy_if_ok(fp, raw_dst / fp.name)

    # Rebuild figures & master SSOT pack
    _run([sys.executable, str(REPO_ROOT / "scripts" / "paper_eval" / "generate_lncs_figures.py")])
    _run([sys.executable, str(REPO_ROOT / "scripts" / "paper_eval" / "build_section4_ssot.py")])
    _run([sys.executable, str(REPO_ROOT / "scripts" / "audit_repo_consistency.py")])
    print("Done. Inspect paper_assets/Figures/*.png and remove .tmp_kaggle_paper_pull/ before committing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
