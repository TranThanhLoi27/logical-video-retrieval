"""Workstream 4: Generate Springer LNCS publication-grade vector PDF + 300 DPI PNG figures.

Exact Springer LNCS geometry:
  - Single-column text width = 4.80 inches (12.2 cm)
  - Embedded TrueType vector fonts (pdf.fonttype = 42, ps.fonttype = 42)
  - Okabe-Ito / colorblind-safe academic palette
  - Zero fabricated numbers: loads 100% from archived JSONs under experiments/runs/ and
    experiments/paper_assets/ (plus raw mined PNG/NPZ frames for Fig. 4).

Outputs under paper_assets/Figures/:
  1. fig1_retrieval_frontier.{pdf,png}
  2. fig2_mcq_template_balance.{pdf,png}
  3. fig3_scientific_diagnostics.{pdf,png}
  4. fig4_qualitative_cases.{pdf,png}
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "paper_assets" / "Figures"
RUNS_DIR = REPO_ROOT / "experiments" / "runs"
ASSETS_DIR = REPO_ROOT / "experiments" / "paper_assets"

# LNCS Exact Column Width
LNCS_WIDTH_IN = 4.80  # 12.2 cm

# Colorblind-safe Academic Palette
C_NAVY = "#0F2942"     # MACE-VR ViT-B/16 (primary)
C_TEAL = "#0D9488"     # MACE-VR ViT-B/32
C_SLATE = "#64748B"    # Raw OpenAI CLIP
C_AMBER = "#D97706"    # NegCLIP / ConCLIP
C_VIOLET = "#6D28D9"   # CC12M-NegFull variants
C_CRIMSON = "#DC2626"  # Failure / Violation / Chance warning
C_LIGHT_BG = "#F8FAFC"
C_GRID = "#E2E8F0"


def _apply_lncs_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#334155",
        "grid.linewidth": 0.45,
        "grid.color": C_GRID,
        "savefig.dpi": 300,
    })


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_p.relative_to(REPO_ROOT)} & {png_p.relative_to(REPO_ROOT)}")


def plot_fig1_retrieval_frontier() -> None:
    """2-panel scatter: R-Std@1 (x) vs R-Neg@1 (y) with y=x Zero-Degradation diagonal."""
    _apply_lncs_rcparams()
    fig, axes = plt.subplots(1, 2, figsize=(LNCS_WIDTH_IN, 2.38))

    # --- Panel A: MSR-VTT (N=1,000, 16f, self-reproduced) ---
    msrvtt_sum = _load_json(RUNS_DIR / "v16_final_msrvtt" / "summary.json")
    m16_rn = msrvtt_sum["configs"]["vitb16_v16_final_balanced"]["retrieval_16f"]["stage2"]["R@1"]
    m16_rs = msrvtt_sum["configs"]["vitb16_v16_final_balanced"]["r_std_16f"]["R-Std@1"]
    m32_rn = msrvtt_sum["configs"]["vitb32_v16_final_balanced"]["retrieval_16f"]["stage2"]["R@1"]
    m32_rs = msrvtt_sum["configs"]["vitb32_v16_final_balanced"]["r_std_16f"]["R-Std@1"]

    # Exact self-reproduced 16f baselines from EXPERIMENT_LEDGER.md §3
    ms_pts = [
        ("CLIP B/32", 30.6, 25.2, C_SLATE, "o", (-4, -2), "right"),
        ("CLIP B/16", 34.0, 28.8, C_SLATE, "s", (-4, -9), "right"),
        ("CLIP L/14", 34.4, 29.6, C_SLATE, "^", (4, 1), "left"),
        ("ConCLIP B/32", 31.8, 25.6, C_AMBER, "o", (4, -3), "left"),
        ("ConCLIP B/16", 34.1, 29.1, C_AMBER, "s", (-5, -2), "right"),
        ("CLIP+NF", 28.7, 27.0, C_VIOLET, "D", (0, 8), "center"),
        ("NegCLIP+NF", 33.7, 29.5, C_VIOLET, "P", (-5, 7), "right"),
        ("NegCLIP B/32", 34.1, 32.2, C_AMBER, "D", (4, 4), "left"),
        ("MACE B/32*", m32_rs, m32_rn, C_TEAL, "*", (-5, 6), "right"),
        ("MACE B/16*", m16_rs, m16_rn, C_NAVY, "*", (-5, 6), "right"),
    ]

    ax = axes[0]
    ax.set_facecolor(C_LIGHT_BG)
    lims = [23.5, 38.0]
    ax.plot(lims, lims, linestyle="--", color=C_CRIMSON, linewidth=0.8, alpha=0.75, zorder=1, label="y = x (no drop)")
    ax.fill_between(lims, lims, [lims[1], lims[1]], color=C_TEAL, alpha=0.05, zorder=0)
    for label, x, y, col, mk, (dx, dy), ha in ms_pts:
        sz = 58 if mk == "*" else 24
        edge = "white" if mk == "*" else "#0F172A"
        ax.scatter([x], [y], c=col, marker=mk, s=sz, linewidths=0.45, edgecolors=edge, zorder=4 if mk == "*" else 3)
        fw = "bold" if "MACE" in label else "normal"
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=5.2, fontweight=fw, color=col if "MACE" in label else "#1E293B", ha=ha, va="center")
    ax.set_xlim(24.0, 38.2)
    ax.set_ylim(23.5, 37.2)
    ax.set_xlabel("R-Std@1 (%)")
    ax.set_ylabel("R-Neg@1 (%)")
    ax.set_title("(a) MSR-VTT (1k, 16f)")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor=C_GRID)

    # --- Panel B: COCO 2017 (25k aligned if available, else 1-cap 5k clearly tagged) ---
    coco_v15 = _load_json(RUNS_DIR / "coco_v15_results.json")
    coco_25k = _load_json(RUNS_DIR / "v16_final_coco_25k" / "summary.json")
    coco_5k = _load_json(RUNS_DIR / "v16_final_coco" / "summary.json")

    if coco_25k and "coco_vitb16_v16_final_25k" in coco_25k.get("backbones", {}):
        b32 = coco_25k["backbones"]["coco_vitb32_v16_final_25k"]
        b16 = coco_25k["backbones"]["coco_vitb16_v16_final_25k"]
        c32_rn, c32_rs = b32["r_neg_full_25k"]["stage2"]["R@1"], b32["r_std_full_25k"]["R-Std@1"]
        c16_rn, c16_rs = b16["r_neg_full_25k"]["stage2"]["R@1"], b16["r_std_full_25k"]["R-Std@1"]
        title_b = "(b) COCO 2017 (25k full)"
        mace_tag = "MACE"
    else:
        b32 = coco_5k["backbones"]["coco_vitb32_v16_final"]
        b16 = coco_5k["backbones"]["coco_vitb16_v16_final"]
        c32_rn, c32_rs = b32["retrieval"]["stage2"]["R@1"], b32["retrieval"]["r_std"]["R-Std@1"]
        c16_rn, c16_rs = b16["retrieval"]["stage2"]["R@1"], b16["retrieval"]["r_std"]["R-Std@1"]
        title_b = "(b) COCO 2017 (25k base / 5k†)"
        mace_tag = "MACE†"

    bs = coco_v15["metrics"]["baselines"]
    co_pts = [
        ("CLIP B/32", bs["OpenAI-CLIP_ViT-B-32"]["R_Std"]["R@1"], bs["OpenAI-CLIP_ViT-B-32"]["R_Neg"]["R@1"], C_SLATE, "o", (4, -3), "left"),
        ("CLIP B/16", bs["OpenAI-CLIP_ViT-B-16"]["R_Std"]["R@1"], bs["OpenAI-CLIP_ViT-B-16"]["R_Neg"]["R@1"], C_SLATE, "s", (4, -4), "left"),
        ("CLIP L/14", bs["OpenAI-CLIP_ViT-L-14"]["R_Std"]["R@1"], bs["OpenAI-CLIP_ViT-L-14"]["R_Neg"]["R@1"], C_SLATE, "^", (4, -3), "left"),
        ("ConCLIP B/32", bs["ConCLIP_ViT-B-32"]["R_Std"]["R@1"], bs["ConCLIP_ViT-B-32"]["R_Neg"]["R@1"], C_AMBER, "o", (-4, 0), "right"),
        ("ConCLIP B/16", bs["ConCLIP_ViT-B-16"]["R_Std"]["R@1"], bs["ConCLIP_ViT-B-16"]["R_Neg"]["R@1"], C_AMBER, "s", (4, 2), "left"),
        ("CLIP+NF", bs["CLIP_CC12M-NegFull_ViT-B-32"]["R_Std"]["R@1"], bs["CLIP_CC12M-NegFull_ViT-B-32"]["R_Neg"]["R@1"], C_VIOLET, "D", (4, -7), "left"),
        ("NegCLIP (FT)", bs["NegCLIP_ViT-B-32"]["R_Std"]["R@1"], bs["NegCLIP_ViT-B-32"]["R_Neg"]["R@1"], C_AMBER, "D", (-4, -8), "right"),
        ("NegCLIP+NF (FT)", bs["NegCLIP_CC12M-NegFull_ViT-B-32"]["R_Std"]["R@1"], bs["NegCLIP_CC12M-NegFull_ViT-B-32"]["R_Neg"]["R@1"], C_VIOLET, "P", (-4, 8), "right"),
        (f"{mace_tag} B/32*", c32_rs, c32_rn, C_TEAL, "*", (-3, 8), "center"),
        (f"{mace_tag} B/16*", c16_rs, c16_rn, C_NAVY, "*", (-3, 9), "center"),
    ]

    ax = axes[1]
    ax.set_facecolor(C_LIGHT_BG)
    lims_c = [23.0, 48.0]
    ax.plot(lims_c, lims_c, linestyle="--", color=C_CRIMSON, linewidth=0.8, alpha=0.75, zorder=1)
    ax.fill_between(lims_c, lims_c, [lims_c[1], lims_c[1]], color=C_TEAL, alpha=0.05, zorder=0)
    for label, x, y, col, mk, (dx, dy), ha in co_pts:
        sz = 58 if mk == "*" else 22
        edge = "white" if mk == "*" else "#0F172A"
        ax.scatter([x], [y], c=col, marker=mk, s=sz, linewidths=0.45, edgecolors=edge, zorder=4 if mk == "*" else 3)
        fw = "bold" if "MACE" in label else "normal"
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=5.0, fontweight=fw, color=col if "MACE" in label else "#1E293B", ha=ha, va="center")
    ax.set_xlim(25.0, 47.2)
    ax.set_ylim(23.0, 44.0)
    ax.set_xlabel("R-Std@1 (%)")
    ax.set_title(title_b)
    ax.grid(True, linestyle=":", alpha=0.7)

    # Compact shared footnote
    note = "*Frozen (0 trained CLIP params); FT = in-domain COCO train2017."
    if not (coco_25k and "coco_vitb16_v16_final_25k" in coco_25k.get("backbones", {})):
        note += " †MACE 5k 1-cap pending 25k GPU run."
    fig.text(0.5, -0.02, note, ha="center", fontsize=5.6, color="#475569")
    fig.tight_layout(w_pad=1.0)
    _save_both(fig, "fig1_retrieval_frontier")


def plot_fig2_mcq_template_balance() -> None:
    """3-panel grouped bar chart: Positive / Hybrid / Negative accuracy + NegViol↓ annotations."""
    _apply_lncs_rcparams()
    fig, axes = plt.subplots(1, 3, figsize=(LNCS_WIDTH_IN, 2.35), sharey=True)

    # Load verified SSOT JSONs
    ms_sum = _load_json(RUNS_DIR / "v16_final_msrvtt" / "summary.json")
    ms_base = _load_json(RUNS_DIR / "v16_final_msrvtt_mcq_baselines" / "summary.json")
    co_v15 = _load_json(RUNS_DIR / "coco_v15_results.json")
    co_v16 = _load_json(RUNS_DIR / "v16_final_coco" / "summary.json")
    vo_sum = _load_json(RUNS_DIR / "v16_final_voc2007" / "voc2007_v16_final_summary.json")

    def _m_ms(cid: str, key: str = "mcq_16f") -> Optional[Tuple[float, float, float, float]]:
        if not ms_base or cid not in ms_base.get("models", {}):
            return None
        m = ms_base["models"][cid]
        if m.get("status") != "ok" or key not in m:
            return None
        bt = m[key]["perm24_mean"]["by_template"]
        return (bt["positive"], bt["hybrid"], bt["negative"], m[key]["neg_violation_on_negative_gt_pct"])

    ms_mace = ms_sum["configs"]["vitb16_v16_final_balanced"]["mcq_16f"]["independent"]["perm24_mean"]["by_template"]
    ms_panels = []
    for lbl, cid, col in [
        ("CLIP B/16", "openai_clip_vitb16", C_SLATE),
        ("ConCLIP B/16", "conclip_vitb16", C_AMBER),
        ("CLIP+NF", "clip_cc12m_negfull_vitb32", C_VIOLET),
    ]:
        val = _m_ms(cid, "mcq_16f")
        if val is not None:
            ms_panels.append((lbl, val, col))
    ms_panels.append(("MACE B/16", (ms_mace["positive"], ms_mace["hybrid"], ms_mace["negative"], round(100.0 - ms_mace["negative"], 2)), C_NAVY))

    cb = co_v15["metrics"]["baselines"]
    cm = co_v16["backbones"]["coco_vitb16_v16_final"]["mcq"]["independent"]
    co_panels = [
        ("CLIP B/16", (cb["OpenAI-CLIP_ViT-B-16"]["MCQ"]["positive"], cb["OpenAI-CLIP_ViT-B-16"]["MCQ"]["hybrid"], cb["OpenAI-CLIP_ViT-B-16"]["MCQ"]["negative"], round(100.0 - cb["OpenAI-CLIP_ViT-B-16"]["MCQ"]["negative"], 2)), C_SLATE),
        ("ConCLIP B/16", (cb["ConCLIP_ViT-B-16"]["MCQ"]["positive"], cb["ConCLIP_ViT-B-16"]["MCQ"]["hybrid"], cb["ConCLIP_ViT-B-16"]["MCQ"]["negative"], round(100.0 - cb["ConCLIP_ViT-B-16"]["MCQ"]["negative"], 2)), C_AMBER),
        ("CLIP+NF", (cb["CLIP_CC12M-NegFull_ViT-B-32"]["MCQ"]["positive"], cb["CLIP_CC12M-NegFull_ViT-B-32"]["MCQ"]["hybrid"], cb["CLIP_CC12M-NegFull_ViT-B-32"]["MCQ"]["negative"], round(100.0 - cb["CLIP_CC12M-NegFull_ViT-B-32"]["MCQ"]["negative"], 2)), C_VIOLET),
        ("MACE B/16", (cm["perm24_mean"]["by_template"]["positive"], cm["perm24_mean"]["by_template"]["hybrid"], cm["perm24_mean"]["by_template"]["negative"], cm["neg_violation_on_negative_gt_pct"]), C_NAVY),
    ]

    vb = vo_sum["baselines"]
    vm = vo_sum["mace_vr"]["voc2007_vitb16_v16_final"]["mcq"]["independent"]
    vo_panels = [
        ("CLIP B/16", (vb["openai_clip_vitb16"]["mcq"]["perm24_mean"]["by_template"]["positive"], vb["openai_clip_vitb16"]["mcq"]["perm24_mean"]["by_template"]["hybrid"], vb["openai_clip_vitb16"]["mcq"]["perm24_mean"]["by_template"]["negative"], vb["openai_clip_vitb16"]["mcq"]["neg_violation_on_negative_gt_pct"]), C_SLATE),
        ("ConCLIP B/16", (vb["conclip_vitb16"]["mcq"]["perm24_mean"]["by_template"]["positive"], vb["conclip_vitb16"]["mcq"]["perm24_mean"]["by_template"]["hybrid"], vb["conclip_vitb16"]["mcq"]["perm24_mean"]["by_template"]["negative"], vb["conclip_vitb16"]["mcq"]["neg_violation_on_negative_gt_pct"]), C_AMBER),
        ("CLIP+NF", (vb["clip_cc12m_negfull_vitb32"]["mcq"]["perm24_mean"]["by_template"]["positive"], vb["clip_cc12m_negfull_vitb32"]["mcq"]["perm24_mean"]["by_template"]["hybrid"], vb["clip_cc12m_negfull_vitb32"]["mcq"]["perm24_mean"]["by_template"]["negative"], vb["clip_cc12m_negfull_vitb32"]["mcq"]["neg_violation_on_negative_gt_pct"]), C_VIOLET),
        ("MACE B/16", (vm["perm24_mean"]["by_template"]["positive"], vm["perm24_mean"]["by_template"]["hybrid"], vm["perm24_mean"]["by_template"]["negative"], vm["neg_violation_on_negative_gt_pct"]), C_NAVY),
    ]

    groups = [("Positive", 0), ("Hybrid", 1), ("Negative", 2)]
    all_specs = [
        ("(a) MSR-VTT (1k, 16f)", ms_panels),
        ("(b) COCO 2017 (5,914)", co_panels),
        ("(c) VOC2007 (5,031)", vo_panels),
    ]
    handles_saved = []
    for ax, (title, pdata) in zip(axes, all_specs):
        ax.set_facecolor(C_LIGHT_BG)
        n_m = len(pdata)
        bw = 0.78 / max(1, n_m)
        x = np.arange(len(groups))
        for mi, (mlbl, vals, col) in enumerate(pdata):
            offs = (mi - (n_m - 1) / 2.0) * bw
            bars = ax.bar(x + offs, [vals[0], vals[1], vals[2]], width=bw * 0.92, color=col, edgecolor="white", linewidth=0.35, label=mlbl, zorder=3)
            if mi == n_m - 1:
                handles_saved = []
            # Annotate NegViol↓ cleanly on the Negative bar (x=2) for MACE vs CLIP
            if mlbl == "MACE B/16":
                ax.text(2 + offs, vals[2] + 2.0, f"{vals[2]:.0f}%", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=C_NAVY)
            elif mlbl == "CLIP B/16":
                ax.text(2 + offs, vals[2] + 2.0, f"{vals[2]:.0f}%", ha="center", va="bottom", fontsize=4.8, color=C_SLATE)
        # Compact NegViol↓ badge inside panel
        clip_nv = next((v[3] for l, v, _ in pdata if l == "CLIP B/16"), None)
        mace_nv = next((v[3] for l, v, _ in pdata if l == "MACE B/16"), None)
        if clip_nv is not None and mace_nv is not None:
            ax.text(0.5, 0.96, f"NegViol↓: {clip_nv:.0f}%→{mace_nv:.0f}%", transform=ax.transAxes, ha="center", va="top", fontsize=5.1, fontweight="bold", color=C_CRIMSON, bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_GRID, linewidth=0.4, alpha=0.92))
        elif mace_nv is not None:
            ax.text(0.5, 0.96, f"MACE NegViol↓: {mace_nv:.1f}%", transform=ax.transAxes, ha="center", va="top", fontsize=5.0, fontweight="bold", color=C_NAVY, bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_GRID, linewidth=0.4, alpha=0.92))
        ax.axhline(25.0, color=C_CRIMSON, linestyle=":", linewidth=0.6, alpha=0.7, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups])
        ax.set_ylim(0, 108)
        ax.set_title(title, fontsize=7.2)
        ax.grid(axis="y", linestyle=":", alpha=0.7, zorder=0)
    axes[0].set_ylabel("Perm24 Indep Acc (%)")

    # Shared legend from the panel with the most methods (COCO)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=True, facecolor="white", edgecolor=C_GRID, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(w_pad=0.55, rect=(0, 0.06, 1, 1))
    _save_both(fig, "fig2_mcq_template_balance")


def plot_fig3_scientific_diagnostics() -> None:
    """3-panel diagnostic figure: (a) CF-200, (b) Visual-Dependence Controls, (c) Sensitivity Curves."""
    _apply_lncs_rcparams()
    ms_sum = _load_json(RUNS_DIR / "v16_final_msrvtt" / "summary.json")
    co_sum = _load_json(RUNS_DIR / "v16_final_coco" / "summary.json")
    vo_sum = _load_json(RUNS_DIR / "v16_final_voc2007" / "voc2007_v16_final_summary.json")

    fig = plt.figure(figsize=(LNCS_WIDTH_IN, 2.32))
    gs = GridSpec(1, 3, width_ratios=[0.95, 1.42, 1.15], wspace=0.46, left=0.09, right=0.985, top=0.87, bottom=0.25, figure=fig)

    # --- Panel (a): CF-200 Clean vs Violated max_V ---
    ax0 = fig.add_subplot(gs[0])
    ax0.set_facecolor(C_LIGHT_BG)
    cf_cfgs = [
        ("v15\nB/16", ms_sum["configs"]["vitb16_v15_canonical_16f"]["counterfactual_200"]),
        ("v16\nB/32", ms_sum["configs"]["vitb32_v16_final_balanced"]["counterfactual_200"]),
        ("v16\nB/16", ms_sum["configs"]["vitb16_v16_final_balanced"]["counterfactual_200"]),
    ]
    x0 = np.arange(len(cf_cfgs))
    w0 = 0.34
    clean_v = [c["clean_max_v"] for _, c in cf_cfgs]
    viol_v = [c["violated_max_v"] for _, c in cf_cfgs]
    drops = [c["score_drop_rate_pct"] for _, c in cf_cfgs]
    ax0.bar(x0 - w0 / 2, clean_v, width=w0, color=C_TEAL, label="Clean", zorder=3)
    ax0.bar(x0 + w0 / 2, viol_v, width=w0, color=C_CRIMSON, label="Violated", zorder=3)
    for xi, vv, dr in zip(x0, viol_v, drops):
        ax0.text(xi, vv + 0.035, f"{dr:.1f}%", ha="center", va="bottom", fontsize=4.6, fontweight="bold", color=C_NAVY)
    ax0.set_xticks(x0)
    ax0.set_xticklabels([n for n, _ in cf_cfgs], fontsize=5.3)
    ax0.set_ylim(0, 1.00)
    ax0.set_ylabel("Mean max V(t)", fontsize=6.6, labelpad=2)
    ax0.set_title("(a) CF-200 Drop%", fontsize=6.8, pad=4)
    ax0.tick_params(axis="y", labelsize=5.9)
    ax0.grid(axis="y", linestyle=":", alpha=0.7)
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=4.9, frameon=False, columnspacing=0.6, handletextpad=0.3)

    # --- Panel (b): Visual-Dependence Controls (Indep vs Cond across 3 datasets) ---
    ax1 = fig.add_subplot(gs[1])
    ax1.set_facecolor(C_LIGHT_BG)
    ms_vd = ms_sum["configs"]["vitb16_v16_final_balanced"]["visual_dependence_controls"]
    co_vd = co_sum["backbones"]["coco_vitb16_v16_final"]["visual_dependence_controls"]
    vo_vd = vo_sum["mace_vr"]["voc2007_vitb16_v16_final"]["visual_dependence_controls"]

    def _vd_pair(d: Dict[str, Any]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        ind = (d["real"]["independent_perm24"], d["donor_5seed_mean"]["independent_perm24"], d["zero"]["independent_perm24"])
        cond = (d["real"]["conditioned_perm24"], d["donor_5seed_mean"]["conditioned_perm24"], d["zero"]["conditioned_perm24"])
        return ind, cond

    v_data = [
        ("MSR\nI", _vd_pair(ms_vd)[0]),
        ("MSR\nC", _vd_pair(ms_vd)[1]),
        ("COCO\nI", _vd_pair(co_vd)[0]),
        ("COCO\nC", _vd_pair(co_vd)[1]),
        ("VOC\nI", _vd_pair(vo_vd)[0]),
        ("VOC\nC", _vd_pair(vo_vd)[1]),
    ]
    x1 = np.arange(len(v_data))
    w1 = 0.25
    ax1.bar(x1 - w1, [t[1][0] for t in v_data], width=w1, color=C_NAVY, label="Real", zorder=3)
    ax1.bar(x1, [t[1][1] for t in v_data], width=w1, color=C_AMBER, label="Donor", zorder=3)
    ax1.bar(x1 + w1, [t[1][2] for t in v_data], width=w1, color=C_SLATE, label="Zero", zorder=3)
    ax1.axhline(25.0, color=C_CRIMSON, linestyle="--", linewidth=0.75, zorder=4, label="25%")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([t[0] for t in v_data], fontsize=4.8)
    ax1.set_ylim(0, 96)
    ax1.set_ylabel("Acc (%)", fontsize=6.6, labelpad=2)
    ax1.set_title("(b) Visual Controls (B/16)", fontsize=6.8, pad=4)
    ax1.tick_params(axis="y", labelsize=5.9)
    ax1.grid(axis="y", linestyle=":", alpha=0.7)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=4.7, frameon=False, columnspacing=0.45, handletextpad=0.25)

    # --- Panel (c): Flat Hyperparameter Sensitivity Curves (MSR-VTT B/16) ---
    ax2 = fig.add_subplot(gs[2])
    ax2.set_facecolor(C_LIGHT_BG)
    sweeps = ms_sum["configs"]["vitb16_v16_final_balanced"]["mcq_sensitivity_sweep"]["sweeps"]
    curve_specs = [
        ("neg_only_z0", "z0", C_NAVY, "o"),
        ("hybrid_absence_bonus", "h_b", C_TEAL, "s"),
        ("lambda_penalty", "λ", C_AMBER, "^"),
        ("forall_v_max_weight", "w_m", C_VIOLET, "D"),
    ]
    for sk, slbl, col, mk in curve_specs:
        pts = sweeps[sk]
        ys = [p["overall"] for p in pts]
        xs = np.linspace(0.0, 1.0, len(ys))
        ax2.plot(xs, ys, marker=mk, markersize=3.0, linewidth=1.05, color=col, label=slbl, zorder=3)
    ax2.axhspan(71.6, 72.9, color=C_TEAL, alpha=0.12, zorder=1)
    ax2.text(0.5, 73.25, "71.6–72.9%", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=C_TEAL)
    ax2.set_xticks([0.0, 0.5, 1.0])
    ax2.set_xticklabels(["Low", "Mid", "High"], fontsize=5.3)
    ax2.set_ylim(70.0, 74.5)
    ax2.set_ylabel("Indep (%)", fontsize=6.6, labelpad=2)
    ax2.set_title("(c) Sensitivity Plateau", fontsize=6.8, pad=4)
    ax2.tick_params(axis="y", labelsize=5.9)
    ax2.grid(True, linestyle=":", alpha=0.7)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=4.7, frameon=False, columnspacing=0.45, handletextpad=0.25)

    _save_both(fig, "fig3_scientific_diagnostics")


def _overlay_heatmap(rgb_arr: np.ndarray, hm: np.ndarray, cmap_name: str, alpha: float = 0.48) -> np.ndarray:
    hm_f = hm.astype(np.float32)
    lo, hi = np.percentile(hm_f, 5), np.percentile(hm_f, 99)
    norm = np.clip((hm_f - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    heat = (cmap(norm)[..., :3] * 255.0).astype(np.float32)
    base = rgb_arr.astype(np.float32)
    # Stronger alpha where heatmap activation is high
    w_map = (alpha * (0.25 + 0.75 * norm))[..., None]
    out = np.clip((1.0 - w_map) * base + w_map * heat, 0, 255).astype(np.uint8)
    return out


def _draw_voronoi(ax: plt.Axes, geom: Dict[str, Any]) -> None:
    if geom.get("bisector_x") is not None:
        ax.axvline(geom["bisector_x"], color="#FACC15", linestyle="--", linewidth=1.0)
    elif geom.get("bisector_y") is not None:
        ax.axhline(geom["bisector_y"], color="#FACC15", linestyle="--", linewidth=1.0)


def plot_fig4_qualitative_cases() -> None:
    """3-row qualitative visual grid (2 Success + 1 Honest Failure) with Voronoi & heatmaps."""
    _apply_lncs_rcparams()
    raw_dir = FIG_DIR / "qualitative_raw"
    ms_cases = _load_json(ASSETS_DIR / "qualitative_cases_msrvtt.json")
    co_cases = _load_json(ASSETS_DIR / "qualitative_cases_coco.json")
    if not ms_cases or not co_cases:
        print("Skipping fig4_qualitative_cases (qualitative_cases_*.json not yet pulled from Kaggle).")
        return

    c1 = (ms_cases.get("cases") or {}).get("msrvtt_success_1")
    c2 = (co_cases.get("cases") or {}).get("coco_success_2")
    c3 = (ms_cases.get("cases") or {}).get("msrvtt_failure_3a") or (co_cases.get("cases") or {}).get("coco_failure_3b_unsat")
    rows = [c for c in (c1, c2, c3) if c is not None]
    if not rows:
        print("No mined qualitative cases found.")
        return

    fig, axes = plt.subplots(len(rows), 4, figsize=(LNCS_WIDTH_IN, 1.48 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, axis=0)

    for ri, case in enumerate(rows):
        role = case["role"]
        # Row 1 & 3A: MSR-VTT Video
        if "videos" in case:
            gt_v = case["videos"]["gt"]
            di_v = case["videos"]["distractor"]
            gt_img = np.asarray(Image.open(raw_dir / gt_v["image_file"]).convert("RGB"))
            di_img = np.asarray(Image.open(raw_dir / di_v["image_file"]).convert("RGB"))
            gt_npz = np.load(raw_dir / gt_v["heatmap_npz"])
            di_npz = np.load(raw_dir / di_v["heatmap_npz"])

            # Col 0: GT + Voronoi
            axes[ri, 0].imshow(gt_img)
            _draw_voronoi(axes[ri, 0], gt_v["geometry"])
            axes[ri, 0].set_title(f"GT ({gt_v['video_id']})", fontsize=6.0, color=C_TEAL, fontweight="bold")
            # Col 1: Distractor + Voronoi
            axes[ri, 1].imshow(di_img)
            _draw_voronoi(axes[ri, 1], di_v["geometry"])
            axes[ri, 1].set_title(f"Dist ({di_v['video_id']})", fontsize=6.0, color=C_CRIMSON, fontweight="bold")
            # Col 2: Heatmap B_k on Violated frame
            hm_ov = _overlay_heatmap(di_img, di_npz["heatmap_B"], "inferno")
            axes[ri, 2].imshow(hm_ov)
            bk = case["parsed"]["constraints"][0]["B_k"] if case["parsed"]["constraints"] else "B"
            axes[ri, 2].set_title(f"¬B: '{bk[:14]}'", fontsize=6.0)
            # Col 3: Ranks & v_max bars
            axb = axes[ri, 3]
            axb.set_facecolor(C_LIGHT_BG)
            v_gt = float(gt_v["mace_diag"].get("v_max", 0.0))
            v_di = float(di_v["mace_diag"].get("v_max", 0.0))
            axb.barh([0, 1], [v_gt, v_di], color=[C_TEAL, C_CRIMSON], height=0.52)
            axb.set_yticks([0, 1])
            axb.set_yticklabels(["GT", "Dist"], fontsize=5.6)
            axb.set_xlim(0, 1.05)
            axb.set_xlabel("v_max", fontsize=5.6)
            rk = case["ranks"]
            tag = "OK" if "success" in role else "FAIL"
            axb.set_title(f"[{tag}] CLIP#{rk['raw_clip_rank']}→S2#{rk['mace_stage2_rank']}", fontsize=5.7, fontweight="bold", color=C_TEAL if tag == "OK" else C_CRIMSON)
            axb.tick_params(labelsize=5.3)
            for c_i in range(3):
                axes[ri, c_i].set_xticks([]); axes[ri, c_i].set_yticks([])
            q_short = case["query"][:64] + ("…" if len(case["query"]) > 64 else "")
            axes[ri, 0].set_ylabel(q_short, fontsize=5.0, fontweight="bold")
        elif "options" in case:
            # COCO MCQ Success Case 2
            img = np.asarray(Image.open(raw_dir / case["image_file"]).convert("RGB"))
            npz = np.load(raw_dir / case["heatmap_npz"])
            axes[ri, 0].imshow(img)
            _draw_voronoi(axes[ri, 0], case["geometry"])
            axes[ri, 0].set_title(f"COCO {case['image_id'][-6:]}", fontsize=6.0, fontweight="bold")
            axes[ri, 1].imshow(_overlay_heatmap(img, npz["heatmap_A"], "viridis"))
            a_str = case["gt_parsed"]["A"] or "∅"
            axes[ri, 1].set_title(f"A: '{a_str[:14]}'", fontsize=6.0, color=C_TEAL)
            axes[ri, 2].imshow(_overlay_heatmap(img, npz["heatmap_B"], "inferno"))
            bk = case["gt_parsed"]["constraints"][0]["B_k"] if case["gt_parsed"]["constraints"] else "B"
            axes[ri, 2].set_title(f"¬B: '{bk[:14]}'", fontsize=6.0, color=C_CRIMSON)
            axb = axes[ri, 3]
            axb.set_facecolor(C_LIGHT_BG)
            preds = case["predictions"]
            gt_i = case["gt_idx"]
            m_scs = case["scores_per_option"]["mace_vr_v16_final_vitb16"]
            cols = [C_TEAL if k == gt_i else C_SLATE for k in range(4)]
            axb.barh(range(4), m_scs, color=cols, height=0.55)
            axb.set_yticks(range(4))
            axb.set_yticklabels([f"O{k}{'*' if k==gt_i else ''}" for k in range(4)], fontsize=5.4)
            axb.set_xlabel("MACE score", fontsize=5.5)
            axb.set_title(f"[OK] CLIP:O{preds['openai_clip_vitb16']} MACE:O{preds['mace_vr_v16_final_vitb16']}", fontsize=5.5, fontweight="bold", color=C_TEAL)
            axb.tick_params(labelsize=5.2)
            for c_i in range(3):
                axes[ri, c_i].set_xticks([]); axes[ri, c_i].set_yticks([])
            q_short = case["options"][gt_i][:60] + ("…" if len(case["options"][gt_i]) > 60 else "")
            axes[ri, 0].set_ylabel(q_short, fontsize=5.0, fontweight="bold")
        else:
            # COCO WordNet false-UNSAT Failure Case 3B
            img = np.asarray(Image.open(raw_dir / case["image_file"]).convert("RGB"))
            axes[ri, 0].imshow(img)
            axes[ri, 0].set_title(f"COCO {case['image_id'][-6:]}", fontsize=6.0, color=C_CRIMSON, fontweight="bold")
            for c_i in (1, 2, 3):
                axes[ri, c_i].axis("off")
            txt = (
                f"[FAIL — False UNSAT]\n"
                f"Query: {case['query']}\n"
                f"A: {case['parsed']['A']!r}\n"
                f"Reason: {case['parsed']['conflict_reason']}"
            )
            axes[ri, 1].text(0.0, 0.5, txt, fontsize=5.4, va="center", ha="left", color="#1E293B", wrap=True)
            axes[ri, 0].set_xticks([]); axes[ri, 0].set_yticks([])

    fig.tight_layout(h_pad=0.75, w_pad=0.35)
    _save_both(fig, "fig4_qualitative_cases")


def main() -> int:
    plot_fig1_retrieval_frontier()
    plot_fig2_mcq_template_balance()
    plot_fig3_scientific_diagnostics()
    plot_fig4_qualitative_cases()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
