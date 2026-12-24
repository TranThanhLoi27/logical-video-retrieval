"""COCO 2017 MACE-VR v16_final evaluation (ViT-B-32 & ViT-B-16, ZERO Qwen2.5 re-run).

Reuses the user's immutable coco_parsed_cache.jsonl and mounted/built zero-leakage
COCO train2017 RefBanks. Evaluates:
  - Retrieval R-Neg@1/5/10/50/100 (Stage 1 & Stage 2), R-Std@1/5/10, UNSAT%
  - Full MCQ (5,914 questions): Orig & Perm24, Overall / Pos / Hybrid / Neg,
    Neg Violation, BOTH Independent AND [CANDIDATE-CONDITIONED DIAGNOSTIC]
  - Visual-Dependence Controls (Real, Donor 5-seed mean, Zero on stratified N=500)
  - Compact per_query_hits.json for zero-rerun future paired CIs
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from method.calibration_bank import quantize_int8_torch
from method.clearclip_extractor import ClearCLIPExtractor
from method.config import MACEConfig, NegationConstraint, ParsedQuery, infer_patch_grid_size
from method.method1_decomposer import QueryDecomposer
from method.pipeline import FrameItem, MACEVRPipeline
from method.scoring_pipeline import stage1_rank_frames
from method.scripts.eval_negbench_msrvtt import load_refbank, parse_caption_field
from method.scripts.run_v16_overnight_eval import _safe_pct, build_prepacked_cls, compute_perm24_mcq_hit
from method.tiling_voronoi import compute_voronoi_mask, extract_tiles


def load_coco_cache_readonly(jsonl_path: Path) -> Tuple[QueryDecomposer, Dict[str, str]]:
    """Load coco_parsed_cache.jsonl read-only with exact + stripped-key lookup mapping."""
    dec = QueryDecomposer()
    exact_keys: Set[str] = set()
    strip_map: Dict[str, str] = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rq = rec["raw_query"]
            pq = ParsedQuery(
                raw_query=rq,
                A=rec.get("A", ""),
                constraints=[
                    NegationConstraint(
                        B_k=c["B_k"],
                        H_k=c.get("H_k", []),
                        C_keep=c.get("C_keep", []),
                        E_lex=c.get("E_lex", [c["B_k"]]),
                        rel_k=c.get("rel_k", "global"),
                        scope_k=c.get("scope_k", "static_frame"),
                    )
                    for c in rec.get("constraints", [])
                ],
                is_taxonomic_conflict=bool(rec.get("is_taxonomic_conflict", False)),
                conflict_reason=rec.get("conflict_reason"),
            )
            dec._cache[rq] = pq
            exact_keys.add(rq)
            rs = rq.strip()
            if rs not in dec._cache:
                dec._cache[rs] = pq
                strip_map[rs] = rq
    print(
        f"Loaded {len(exact_keys)} exact entries from immutable {jsonl_path.name} "
        f"(+{len(strip_map)} stripped aliases in RAM only).",
        flush=True,
    )
    return dec, {"exact_count": len(exact_keys)}  # type: ignore[return-value]


def measure_coverage(queries: List[str], dec: QueryDecomposer) -> Dict[str, Any]:
    exact = strip_hit = miss = 0
    for q in queries:
        if q in dec._cache:
            exact += 1
        elif q.strip() in dec._cache:
            strip_hit += 1
        else:
            miss += 1
    n = max(1, len(queries))
    return {
        "total": len(queries),
        "exact_or_strip_hits": exact + strip_hit,
        "heuristic_misses": miss,
        "cache_hit_rate_pct": round(100.0 * (exact + strip_hit) / n, 2),
    }


def extract_coco_val_features(
    val_dir: Path,
    image_ids: List[str],
    extractor: ClearCLIPExtractor,
    cfg: MACEConfig,
) -> Tuple[List[FrameItem], Dict[str, List[FrameItem]]]:
    """Extract T=1 Multi-Tile Voronoi ClearCLIP int8 features ONCE per backbone."""
    all_frames: List[FrameItem] = []
    img_map: Dict[str, List[FrameItem]] = {}
    t0 = time.time()
    for rel_name in tqdm(image_ids, desc=f"Extracting COCO val2017 ({cfg.clip_model_name}, grid={cfg.patch_grid_size})"):
        fname = Path(rel_name).name
        img_id = Path(fname).stem
        if img_id in img_map:
            continue
        p = val_dir / fname
        if not p.exists():
            img_map[img_id] = []
            continue
        img = Image.open(p).convert("RGB")
        w, h = img.size
        tiles, centers = extract_tiles(
            img,
            tile_size=cfg.tile_input_size,
            single_thresh=cfg.aspect_single_threshold,
            min_overlap=cfg.tile_overlap_min,
        )
        cls_f, patch_f = extractor.extract_tiles(tiles)
        pq, ps = quantize_int8_torch(patch_f)
        vor_m = compute_voronoi_mask(w, h, centers, cfg.patch_grid_size)
        fr = FrameItem(
            video_id=img_id,
            frame_idx=0,
            timestamp=0.0,
            cls_feats=cls_f.cpu(),
            patch_q=pq.cpu(),
            patch_scale=ps.cpu(),
            vor_mask=vor_m,
        )
        img_map[img_id] = [fr]
        all_frames.append(fr)
    print(f"Indexed {len(all_frames)} COCO val2017 images in {time.time() - t0:.1f}s.", flush=True)
    return all_frames, img_map


def eval_coco_retrieval(
    pipe: MACEVRPipeline,
    df_ret: pd.DataFrame,
    df_std: Optional[pd.DataFrame],
    all_frames: List[FrameItem],
    prepacked_cls: Tuple[torch.Tensor, torch.Tensor],
    label: str,
) -> Tuple[Dict[str, Any], Dict[str, List[int]]]:
    pipe._cls_pack_cache[(id(all_frames), len(all_frames))] = prepacked_cls
    ks = [1, 5, 10, 50, 100]
    s1_hits = {k: [] for k in ks}
    s2_hits = {k: [] for k in ks}
    unsat_cnt = conflict_cnt = 0
    queries_seen: List[str] = []

    t0 = time.time()
    for _, row in tqdm(df_ret.iterrows(), total=len(df_ret), desc=f"[{label}] COCO R-Neg"):
        gt_id = Path(str(row["filepath"])).stem
        q = parse_caption_field(row["captions"]).strip()
        queries_seen.append(q)
        res = pipe.retrieve_videos(q, all_frames, mode="forall", return_diagnostics=False)
        if res.get("unsatisfiable"):
            unsat_cnt += 1
            if res.get("parsed") is None:
                conflict_cnt += 1

        s1_list = [v for v, _ in res.get("stage1_ranked_videos", [])]
        s2_list = [v for v, _ in res.get("ranked_videos", [])]
        s1_rank = s1_list.index(gt_id) + 1 if gt_id in s1_list else len(s1_list) + 1
        s2_rank = s2_list.index(gt_id) + 1 if gt_id in s2_list else len(s1_list) + 1
        for k in ks:
            s1_hits[k].append(1 if s1_rank <= k else 0)
            s2_hits[k].append(1 if s2_rank <= k else 0)

    n = len(df_ret)
    out: Dict[str, Any] = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n": n,
        "top_m_videos": pipe.cfg.top_m_videos,
        "stage1": {f"R@{k}": _safe_pct(sum(s1_hits[k]), n) for k in ks},
        "stage2": {f"R@{k}": _safe_pct(sum(s2_hits[k]), n) for k in ks},
        "UNSAT%": _safe_pct(unsat_cnt, n),
        "taxonomic_conflict_count": conflict_cnt,
        "coverage": measure_coverage(queries_seen, pipe.decomposer),
    }

    if df_std is not None:
        cls_all = [f.cls_feats for f in all_frames]
        vid_ids = [f.video_id for f in all_frames]
        r1 = r5 = r10 = 0
        for _, row in tqdm(df_std.iterrows(), total=len(df_std), desc=f"[{label}] COCO R-Std"):
            gt_id = Path(str(row["filepath"])).stem
            q_s = parse_caption_field(row["captions"]).strip()
            p_s = ParsedQuery(raw_query=q_s, A=q_s, constraints=[])
            if pipe.cfg.stage1_prompt_fusion:
                e1 = pipe.extractor.encode_text([q_s])[0]
                e2 = pipe.extractor.encode_text([f"a photo of {q_s}"])[0]
                s1, _, _ = stage1_rank_frames(cls_all, None, p_s, e1, [], pipe.cfg, prepacked_cls=prepacked_cls)
                s2, _, _ = stage1_rank_frames(cls_all, None, p_s, e2, [], pipe.cfg, prepacked_cls=prepacked_cls)
                p1 = pipe._average_ranks_desc({vid_ids[i]: float(s1[i]) for i in range(len(vid_ids))})
                p2 = pipe._average_ranks_desc({vid_ids[i]: float(s2[i]) for i in range(len(vid_ids))})
                ranked = sorted(vid_ids, key=lambda v: 0.5 * (p1[v] + p2[v]))
            else:
                ea = pipe.extractor.encode_text([q_s])[0]
                sa, _, _ = stage1_rank_frames(cls_all, None, p_s, ea, [], pipe.cfg, prepacked_cls=prepacked_cls)
                ranked = [vid_ids[i] for i in np.argsort(-sa).tolist()]
            if gt_id in ranked[:1]:
                r1 += 1
            if gt_id in ranked[:5]:
                r5 += 1
            if gt_id in ranked[:10]:
                r10 += 1
        ns = len(df_std)
        out["r_std"] = {"R-Std@1": _safe_pct(r1, ns), "R-Std@5": _safe_pct(r5, ns), "R-Std@10": _safe_pct(r10, ns)}

    raw = {"s2_r1": s2_hits[1], "s2_r5": s2_hits[5], "s2_r10": s2_hits[10]}
    return out, raw


def eval_coco_mcq(
    pipe: MACEVRPipeline,
    df_mcq: pd.DataFrame,
    img_map: Dict[str, List[FrameItem]],
    label: str,
) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    ind_orig, ind_p24 = [], []
    ca_orig, ca_p24 = [], []
    cn_orig, cn_p24 = [], []
    templates: List[str] = []
    fallbacks = 0
    queries_seen: List[str] = []

    t0 = time.time()
    for _, row in tqdm(df_mcq.iterrows(), total=len(df_mcq), desc=f"[{label}] COCO MCQ (5,914)"):
        img_id = Path(str(row["image_path"])).stem
        gt_idx = int(row["correct_answer"])
        tmpl = str(row.get("correct_answer_template", "all"))
        opts = [str(row[f"caption_{i}"]).strip() for i in range(4)]
        queries_seen.extend(opts)
        templates.append(tmpl)
        frames_i = img_map.get(img_id, [])

        out = pipe.score_mcq_options(opts, frames_i, mcq_mode="conditioned", conditioned_scope="all_options")
        ind_sc = out["independent_scores"]
        ca_sc = out["scores"]
        if out["used_fallback"]:
            fallbacks += 1
        ods = out["option_diags"]
        cn_sc = [
            ca_sc[k] if (not ods[k]["has_a"] and ods[k]["has_c"]) else ind_sc[k]
            for k in range(4)
        ]

        ind_orig.append(1.0 if int(np.argmax(ind_sc)) == gt_idx else 0.0)
        ind_p24.append(compute_perm24_mcq_hit(ind_sc, gt_idx))
        ca_orig.append(1.0 if int(np.argmax(ca_sc)) == gt_idx else 0.0)
        ca_p24.append(compute_perm24_mcq_hit(ca_sc, gt_idx))
        cn_orig.append(1.0 if int(np.argmax(cn_sc)) == gt_idx else 0.0)
        cn_p24.append(compute_perm24_mcq_hit(cn_sc, gt_idx))

    n = len(df_mcq)

    def _pack(ov: List[float], pv: List[float]) -> Dict[str, Any]:
        bt_o, bt_p = {}, {}
        for tname in sorted(set(templates)):
            idxs = [i for i, t in enumerate(templates) if t == tname]
            bt_o[tname] = _safe_pct(sum(ov[i] for i in idxs), len(idxs))
            bt_p[tname] = _safe_pct(sum(pv[i] for i in idxs), len(idxs))
        neg_idxs = [i for i, t in enumerate(templates) if t == "negative"]
        hyb_idxs = [i for i, t in enumerate(templates) if t == "hybrid"]
        nh_idxs = neg_idxs + hyb_idxs
        neg_viol_on_neg = round(100.0 * (1.0 - sum(pv[i] for i in neg_idxs) / max(1, len(neg_idxs))), 2)
        neg_viol_on_nh = round(100.0 * (1.0 - sum(pv[i] for i in nh_idxs) / max(1, len(nh_idxs))), 2)
        return {
            "original_order": {"overall": _safe_pct(sum(ov), n), "by_template": bt_o},
            "perm24_mean": {"overall": _safe_pct(sum(pv), n), "by_template": bt_p},
            "neg_violation_on_negative_gt_pct": neg_viol_on_neg,
            "neg_violation_on_neg_and_hybrid_gt_pct": neg_viol_on_nh,
        }

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n": n,
        "coverage": measure_coverage(queries_seen, pipe.decomposer),
        "independent": _pack(ind_orig, ind_p24),
        "conditioned_all_options": _pack(ca_orig, ca_p24),
        "conditioned_neg_only": _pack(cn_orig, cn_p24),
        "conditioned_fallbacks": fallbacks,
    }
    raw = {
        "ind_perm24": [round(x, 4) for x in ind_p24],
        "cond_all_perm24": [round(x, 4) for x in ca_p24],
        "cond_neg_perm24": [round(x, 4) for x in cn_p24],
    }
    return summary, raw


def eval_coco_controls(
    pipe: MACEVRPipeline,
    df_mcq: pd.DataFrame,
    img_map: Dict[str, List[FrameItem]],
    n_sample: int = 500,
) -> Dict[str, Any]:
    rng_sub = np.random.default_rng(42)
    sub_idx = sorted(rng_sub.choice(len(df_mcq), size=min(n_sample, len(df_mcq)), replace=False).tolist())
    valid_ids = [k for k, v in img_map.items() if v]

    def _run_case(mode_name: str, seed: int = 0) -> Tuple[float, float]:
        rng = np.random.default_rng(seed)
        ih, ch = [], []
        for idx in sub_idx:
            row = df_mcq.iloc[idx]
            img_id = Path(str(row["image_path"])).stem
            gt_idx = int(row["correct_answer"])
            opts = [str(row[f"caption_{i}"]).strip() for i in range(4)]
            real_f = img_map.get(img_id, [])
            if not real_f:
                continue
            if mode_name == "real":
                use_f = real_f
            elif mode_name == "donor":
                d_id = img_id
                while d_id == img_id and len(valid_ids) > 1:
                    d_id = valid_ids[int(rng.integers(0, len(valid_ids)))]
                use_f = img_map[d_id]
            else:
                use_f = [
                    FrameItem(
                        video_id=real_f[0].video_id, frame_idx=0, timestamp=0.0,
                        cls_feats=torch.zeros_like(real_f[0].cls_feats),
                        patch_q=torch.zeros_like(real_f[0].patch_q) if real_f[0].patch_q is not None else None,
                        patch_scale=torch.ones_like(real_f[0].patch_scale) if real_f[0].patch_scale is not None else None,
                        vor_mask=real_f[0].vor_mask,
                    )
                ]
            out = pipe.score_mcq_options(opts, use_f, mcq_mode="conditioned", conditioned_scope="all_options")
            ih.append(compute_perm24_mcq_hit(out["independent_scores"], gt_idx))
            ch.append(compute_perm24_mcq_hit(out["scores"], gt_idx))
        return _safe_pct(sum(ih), len(ih)), _safe_pct(sum(ch), len(ch))

    r_i, r_c = _run_case("real")
    z_i, z_c = _run_case("zero")
    dis, dcs = [], []
    for sd in range(5):
        di, dc = _run_case("donor", seed=200 + sd)
        dis.append(di)
        dcs.append(dc)
    return {
        "control_n": len(sub_idx),
        "real": {"independent_perm24": r_i, "conditioned_perm24": r_c},
        "donor_5seed_mean": {
            "independent_perm24": round(sum(dis) / len(dis), 2),
            "conditioned_perm24": round(sum(dcs) / len(dcs), 2),
        },
        "zero": {"independent_perm24": z_i, "conditioned_perm24": z_c},
    }


def write_coco_summary_md(out_path: Path, payload: Dict[str, Any]) -> None:
    lines = [
        "# MACE-VR v16_final COCO 2017 Evaluation Summary",
        "",
        f"- **Updated UTC:** `{payload.get('updated_utc', '')}`",
        f"- **Commit SHA:** `{payload.get('code_provenance', {}).get('git_commit_sha', 'unknown')}` (dirty=`{payload.get('code_provenance', {}).get('git_dirty')}`)",
        "",
        "| Backbone | S1 R@1 | S2 R@1 | S2 R@5 | S2 R@10 | R-Std@1/5/10 | MCQ Indep | NegViol↓ | MCQ Cond(All) | MCQ Cond(NegOnly) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cid, c in payload.get("backbones", {}).items():
        r = c.get("retrieval", {})
        rs = r.get("r_std", {})
        rs_s = f"{rs.get('R-Std@1','-')}/{rs.get('R-Std@5','-')}/{rs.get('R-Std@10','-')}" if rs else "-"
        m = c.get("mcq", {})
        ind = m.get("independent", {})
        ca = m.get("conditioned_all_options", {})
        cn = m.get("conditioned_neg_only", {})
        lines.append(
            f"| `{cid}` | {r.get('stage1',{}).get('R@1','-')} | {r.get('stage2',{}).get('R@1','-')} "
            f"| {r.get('stage2',{}).get('R@5','-')} | {r.get('stage2',{}).get('R@10','-')} | {rs_s} "
            f"| {ind.get('perm24_mean',{}).get('overall','-')} | {ind.get('neg_violation_on_negative_gt_pct','-')} "
            f"| {ca.get('perm24_mean',{}).get('overall','-')} | {cn.get('perm24_mean',{}).get('overall','-')} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MACE-VR v16_final COCO 2017 evaluation.")
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--retrieval-csv", type=Path, required=True)
    parser.add_argument("--std-csv", type=Path, default=None)
    parser.add_argument("--mcq-csv", type=Path, required=True)
    parser.add_argument("--parsed-cache", type=Path, required=True)
    parser.add_argument("--refbank-vitb32", type=Path, required=True)
    parser.add_argument("--refbank-vitb16", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--code-provenance", type=Path, default=None)
    parser.add_argument("--top-m", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    code_provenance = json.loads(args.code_provenance.read_text(encoding="utf-8")) if (args.code_provenance and args.code_provenance.exists()) else {}

    decomposer, _ = load_coco_cache_readonly(args.parsed_cache)
    df_ret = pd.read_csv(args.retrieval_csv)
    df_mcq = pd.read_csv(args.mcq_csv)
    df_std = pd.read_csv(args.std_csv) if (args.std_csv and args.std_csv.exists()) else None
    all_img_paths = list(dict.fromkeys(df_ret["filepath"].astype(str).tolist() + df_mcq["image_path"].astype(str).tolist()))
    val_ids_int: Set[int] = {int(Path(p).stem) for p in all_img_paths if Path(p).stem.isdigit()}
    print(f"COCO val2017: ret={len(df_ret)}, mcq={len(df_mcq)}, unique_imgs={len(all_img_paths)}", flush=True)

    payload: Dict[str, Any] = {
        "run_id": "v16_final_coco",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "code_provenance": code_provenance,
        "backbones": {},
    }
    per_query_hits: Dict[str, Any] = {}

    def _flush() -> None:
        payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
        (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (args.out_dir / "per_query_hits.json").write_text(json.dumps(per_query_hits), encoding="utf-8")
        write_coco_summary_md(args.out_dir / "summary_table.md", payload)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for model_name, ref_path in [("ViT-B-32", args.refbank_vitb32), ("ViT-B-16", args.refbank_vitb16)]:
        cid = f"coco_{model_name.lower().replace('-', '')}_v16_final"
        grid = infer_patch_grid_size(model_name)
        print(f"\n================ COCO BACKBONE: {model_name} (grid={grid}) ================", flush=True)
        cfg = MACEConfig.v16_final(clip_model_name=model_name, top_m_videos=args.top_m, device=args.device)
        ckpt_meta = torch.load(ref_path, map_location="cpu")
        if "train_image_ids" in ckpt_meta:
            overlap = len({int(x) for x in ckpt_meta["train_image_ids"]} & val_ids_int)
            assert overlap == 0, f"DATA LEAKAGE DETECTED in {ref_path}: overlap={overlap}"
            print(f"Verified zero leakage for {ref_path.name}: overlap=0", flush=True)
        del ckpt_meta

        extractor = ClearCLIPExtractor(model_name=model_name, pretrained=cfg.clip_pretrained, device=str(device), use_fp16=cfg.use_fp16)
        ref_bank = load_refbank(ref_path, str(device), cfg)
        all_frames, img_map = extract_coco_val_features(args.val_dir, all_img_paths, extractor, cfg)
        prepack = build_prepacked_cls(all_frames, device)
        pipe = MACEVRPipeline(cfg, extractor, ref_bank, decomposer=decomposer)
        try:
            ret_res, ret_raw = eval_coco_retrieval(pipe, df_ret, df_std, all_frames, prepack, cid)
            mcq_res, mcq_raw = eval_coco_mcq(pipe, df_mcq, img_map, cid)
            ctrl_res = eval_coco_controls(pipe, df_mcq, img_map, n_sample=500)
            entry = {
                "config_id": cid,
                "clip_model_name": model_name,
                "patch_grid_size": grid,
                "full_config": asdict(cfg),
                "retrieval": ret_res,
                "mcq": mcq_res,
                "visual_dependence_controls": ctrl_res,
            }
            (args.out_dir / f"{cid}.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
            payload["backbones"][cid] = entry
            per_query_hits[cid] = {**ret_raw, **mcq_raw}
            _flush()
            print(f"[FLUSHED] {cid}", flush=True)
        finally:
            del pipe, all_frames, img_map, prepack, ref_bank, extractor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    payload["total_elapsed_sec"] = round(time.time() - t_all, 2)
    _flush()
    print(f"\nALL COCO v16_final EVALS COMPLETE in {payload['total_elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
