"""Gap 2D (P1): Efficiency profiling (VRAM, latency breakdown, disk/RAM footprint)
and clean held-out validation stability check on untouched VOC2007 val.txt.

Supports two independent modes:
  --mode msrvtt : Single-query streaming vs cached batch VRAM, Stage-1/Stage-2/Method-1-cache
                  vs cold Qwen2.5-3B-Instruct latency, and int8 index/RefBank footprint (ViT-B/32 & ViT-B/16).
  --mode coco_voc : COCO 5,000-image VRAM/latency (ViT-B/32 & ViT-B/16) + clean held-out VOC2007 val.txt
                    hyperparameter stability sweep (train.txt RefBank, 0% overlap with val.txt and test.txt).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import subprocess
import sys
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from method.calibration_bank import CalibrationRefBank, quantize_int8, quantize_int8_torch
from method.clearclip_extractor import ClearCLIPExtractor
from method.config import MACEConfig, NegationConstraint, ParsedQuery, infer_patch_grid_size
from method.method1_decomposer import QueryDecomposer
from method.pipeline import FrameItem, MACEVRPipeline
from method.scripts.eval_negbench_msrvtt import load_refbank, parse_caption_field, resolve_video_path
from method.scripts.run_v16_overnight_eval import _safe_pct, build_prepacked_cls, compute_perm24_mcq_hit, extract_all_video_features
from method.tiling_voronoi import compute_voronoi_mask, extract_tiles

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
VOC_ALIASES = {
    "aeroplane": "airplane",
    "diningtable": "dining table",
    "pottedplant": "potted plant",
    "tvmonitor": "tv monitor",
    "motorbike": "motorcycle",
}


def _tensor_nbytes(frames: Sequence[FrameItem]) -> Dict[str, float]:
    cls_b = sum(f.cls_feats.element_size() * f.cls_feats.nelement() for f in frames if f.cls_feats is not None)
    pq_b = sum(f.patch_q.element_size() * f.patch_q.nelement() for f in frames if f.patch_q is not None)
    ps_b = sum(f.patch_scale.element_size() * f.patch_scale.nelement() for f in frames if f.patch_scale is not None)
    return {
        "cls_mb": round(cls_b / (1024 ** 2), 2),
        "patch_int8_mb": round((pq_b + ps_b) / (1024 ** 2), 2),
        "total_index_mb": round((cls_b + pq_b + ps_b) / (1024 ** 2), 2),
    }


def _stats_ms(samples_sec: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(samples_sec, dtype=np.float64) * 1000.0
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def _profile_gpu_info() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    props = torch.cuda.get_device_properties(0)
    return {
        "device_name": props.name,
        "total_vram_gb": round(props.total_memory / (1024 ** 3), 3),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def _benchmark_pipeline_latency_vram(
    label: str,
    cfg: MACEConfig,
    extractor: ClearCLIPExtractor,
    ref_bank: CalibrationRefBank,
    decomposer: QueryDecomposer,
    all_frames: List[FrameItem],
    queries: Sequence[str],
    streaming_mode: bool,
) -> Dict[str, Any]:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    pipe = MACEVRPipeline(cfg, extractor, ref_bank, decomposer=decomposer)
    if streaming_mode:
        # Disable gallery-wide GPU retention to measure genuine single-query streaming VRAM
        pipe._int8_gpu_limit = 0
        pipe._patch_gpu_limit = 0
    prepacked = build_prepacked_cls([f.cls_feats for f in all_frames], extractor.device)
    pipe._cls_pack_cache[(id(all_frames), len(all_frames))] = prepacked
    pipe._cls_pack_cache[("__sig__", (id(all_frames), len(all_frames)))] = (
        id(all_frames[0].cls_feats),
        id(all_frames[-1].cls_feats),
    )

    # Warmup 5 queries
    for q in queries[:5]:
        pipe.retrieve_videos(q, all_frames, mode="forall", return_diagnostics=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    m1_times, s1_times, s2_times, tot_times = [], [], [], []
    # Measure breakdown cleanly over up to 50 queries
    bench_qs = list(queries[5:55]) if len(queries) > 10 else list(queries)
    for q in bench_qs:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        parsed = pipe.decomposer.parse(q)
        t1 = time.perf_counter()
        m1_times.append(t1 - t0)
        if parsed.is_taxonomic_conflict:
            continue
        # Time end-to-end retrieve_videos (cached parse lookup is sub-ms)
        t_e0 = time.perf_counter()
        res = pipe.retrieve_videos(q, all_frames, mode="forall", return_diagnostics=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_e1 = time.perf_counter()
        tot_times.append(t_e1 - t_e0)

        # Separate Stage 1 measurement (top_m=0 equivalent via stage1_rank_frames)
        e_a, _, c_vecs = pipe._prepare_query_vectors(parsed)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        from method.scoring_pipeline import stage1_rank_frames

        stage1_rank_frames([f.cls_feats for f in all_frames], None, parsed, e_a, c_vecs, cfg, prepacked_cls=prepacked)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts1 = time.perf_counter()
        s1_times.append(ts1 - ts0)
        # Approximate Stage 2 rerank time = total - stage1 - parse (exclude _prepare_query_vectors ~tiny overhead disclosed)
        s2_times.append(max(0.0, (t_e1 - t_e0) - (ts1 - ts0) - (t1 - t0)))

    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "label": label,
        "streaming_int8_cache_limit_0": streaming_mode,
        "peak_vram_gb": peak_gb,
        "peak_vram_mb": round(peak_gb * 1024.0, 1),
        "method1_cache_lookup": _stats_ms(m1_times),
        "stage1_rank": _stats_ms(s1_times),
        "stage2_rerank_residual": _stats_ms(s2_times),
        "end_to_end_cached": _stats_ms(tot_times),
    }


def _profile_cold_qwen25(sample_queries: Sequence[str]) -> Dict[str, Any]:
    """Measure cold Qwen/Qwen2.5-3B-Instruct FP16 parse VRAM & latency in an isolated subprocess."""
    code = r"""
import json, sys, time, torch
queries = json.loads(sys.argv[1])
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
t_load0 = time.perf_counter()
from method.method1_decomposer import QueryDecomposer
dec = QueryDecomposer()
dec.load_hf_model("Qwen/Qwen2.5-3B-Instruct")
torch.cuda.synchronize()
load_sec = time.perf_counter() - t_load0
# Warmup 2
for q in queries[:2]:
    dec._cache.clear()
    dec.parse(q)
torch.cuda.synchronize()
times = []
for q in queries[2:22]:
    dec._cache.clear()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dec.parse(q)
    torch.cuda.synchronize()
    times.append((time.perf_counter() - t0) * 1000.0)
import numpy as np
arr = np.asarray(times)
print(json.dumps({
    "model": "Qwen/Qwen2.5-3B-Instruct",
    "load_sec": round(load_sec, 2),
    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
    "n_measured": len(times),
    "mean_ms": round(float(arr.mean()), 1),
    "median_ms": round(float(np.median(arr)), 1),
    "p95_ms": round(float(np.percentile(arr, 95)), 1),
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code, json.dumps(list(sample_queries[:24]))],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {"status": "error", "stderr_tail": proc.stderr[-500:]}
    last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")][-1]
    return json.loads(last_line)


def run_msrvtt_mode(args: argparse.Namespace) -> Dict[str, Any]:
    df_ret = pd.read_csv(args.retrieval_csv)
    queries = [parse_caption_field(c) for c in df_ret["captions"].tolist()[:60]]
    video_paths = list(dict.fromkeys(resolve_video_path(p, args.video_dir) for p in df_ret["filepath"]))
    decomposer = QueryDecomposer()
    decomposer.load_cache_jsonl(str(args.parsed_cache))

    out: Dict[str, Any] = {
        "mode": "msrvtt",
        "gpu": _profile_gpu_info(),
        "parsed_cache_mb": round(args.parsed_cache.stat().st_size / (1024 ** 2), 2),
        "backbones": {},
    }

    for cm, rb_path in [("ViT-B-32", args.refbank_vitb32), ("ViT-B-16", args.refbank_vitb16)]:
        if rb_path is None or not rb_path.exists():
            continue
        cfg = MACEConfig.v16_final(clip_model_name=cm, patch_grid_size=infer_patch_grid_size(cm, 224), device="cuda", top_m_videos=200)
        extractor = ClearCLIPExtractor(cm, "openai", device="cuda", use_fp16=True)
        rb = load_refbank(rb_path, "cuda", cfg)
        all_f, _ = extract_all_video_features(video_paths, extractor, cfg, max_frames=16)

        stream_prof = _benchmark_pipeline_latency_vram(
            f"msrvtt_{cm}_streaming", cfg, extractor, rb, decomposer, all_f, queries, streaming_mode=True
        )
        cached_prof = _benchmark_pipeline_latency_vram(
            f"msrvtt_{cm}_cached", cfg, extractor, rb, decomposer, all_f, queries, streaming_mode=False
        )
        out["backbones"][cm] = {
            "refbank_disk_mb": round(rb_path.stat().st_size / (1024 ** 2), 2),
            "n_videos": len(video_paths),
            "n_total_frames_16f": len(all_f),
            "avg_frames_per_video_16f": round(len(all_f) / max(1, len(video_paths)), 3),
            "avg_tiles_per_frame": round(float(np.mean([int(f.cls_feats.shape[0]) for f in all_f])), 3),
            "index_ram_footprint": _tensor_nbytes(all_f),
            "streaming": stream_prof,
            "full_gallery_cached": cached_prof,
        }
        del extractor, rb, all_f
        gc.collect()
        torch.cuda.empty_cache()

    if args.profile_qwen:
        print("Profiling cold Qwen2.5-3B-Instruct parse latency/VRAM in isolated subprocess...", flush=True)
        out["cold_qwen25_parse"] = _profile_cold_qwen25(queries)

    return out


def _ensure_voc_trainval(raw_root: Path) -> Path:
    voc_dir = raw_root / "VOCdevkit" / "VOC2007"
    if (voc_dir / "ImageSets" / "Main" / "val.txt").exists():
        return voc_dir
    raw_root.mkdir(parents=True, exist_ok=True)
    tar_path = raw_root / "VOCtrainval_06-Nov-2007.tar"
    urls = [
        "https://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
        "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
        "http://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar",
    ]
    for url in urls:
        try:
            print(f"Downloading VOCtrainval_06-Nov-2007.tar from {url}...", flush=True)
            urllib.request.urlretrieve(url, str(tar_path))
            with tarfile.open(tar_path, "r") as tf:
                tf.extractall(raw_root)
            tar_path.unlink(missing_ok=True)
            if (voc_dir / "ImageSets" / "Main" / "val.txt").exists():
                return voc_dir
        except Exception as exc:
            print(f"  Mirror failed: {exc}", flush=True)
            tar_path.unlink(missing_ok=True)
    raise RuntimeError("Could not download VOCtrainval_06-Nov-2007.tar from any mirror.")


def _voc_xml_objects(xml_path: Path) -> List[str]:
    root = ET.parse(xml_path).getroot()
    objs = sorted({obj.findtext("name", "").strip().lower() for obj in root.findall("object")})
    return [o for o in objs if o in VOC_CLASSES]


def _run_voc_val_stability_check(raw_root: Path, device: str = "cuda") -> Dict[str, Any]:
    """Clean hyperparameter stability check strictly on untouched VOC2007 val.txt (RefBank strictly from train.txt)."""
    voc_dir = _ensure_voc_trainval(raw_root)
    train_ids = [ln.strip() for ln in (voc_dir / "ImageSets" / "Main" / "train.txt").read_text().splitlines() if ln.strip()]
    val_ids = [ln.strip() for ln in (voc_dir / "ImageSets" / "Main" / "val.txt").read_text().splitlines() if ln.strip()]
    assert len(set(train_ids) & set(val_ids)) == 0, "VOC train/val overlap!"

    rng = random.Random(42)
    rb_ids = rng.sample(train_ids, min(2000, len(train_ids)))
    cfg_base = MACEConfig.v16_final(clip_model_name="ViT-B-16", patch_grid_size=14, device=device)
    extractor = ClearCLIPExtractor("ViT-B-16", "openai", device=device, use_fp16=True)

    # Build strict train.txt RefBank in RAM
    max_tiles, ppt, d_clip = 4, 196, 512
    c_q_l, c_s_l, c_len, p_q_l, p_s_l, p_len, caps = [], [], [], [], [], [], []
    for iid in tqdm(rb_ids, desc="VOC val-check RefBank (train.txt)"):
        img = Image.open(voc_dir / "JPEGImages" / f"{iid}.jpg").convert("RGB")
        tiles, _ = extract_tiles(img, cfg_base.tile_input_size, cfg_base.aspect_single_threshold, cfg_base.tile_overlap_min)
        tiles = tiles[:max_tiles]
        cf, pf = extractor.extract_tiles(tiles)
        nt = int(cf.shape[0])
        cq, cs = quantize_int8(cf.cpu().numpy())
        pq, ps = quantize_int8(pf.reshape(nt * ppt, d_clip).cpu().numpy())
        cpq = np.zeros((max_tiles, d_clip), dtype=np.int8); cps = np.zeros((max_tiles,), dtype=np.float16)
        cpq[:nt] = cq; cps[:nt] = cs
        ppq = np.zeros((max_tiles * ppt, d_clip), dtype=np.int8); pps = np.zeros((max_tiles * ppt,), dtype=np.float16)
        ppq[: nt * ppt] = pq; pps[: nt * ppt] = ps
        c_q_l.append(cpq); c_s_l.append(cps); c_len.append(nt)
        p_q_l.append(ppq); p_s_l.append(pps); p_len.append(nt * ppt)
        objs = _voc_xml_objects(voc_dir / "Annotations" / f"{iid}.xml")
        alias_str = " ".join(f"{o} {VOC_ALIASES.get(o, '')}".strip() for o in objs)
        caps.append(alias_str)

    rb = CalibrationRefBank(
        captions=caps,
        patch_q=torch.from_numpy(np.stack(p_q_l)).to(device),
        patch_scale=torch.from_numpy(np.stack(p_s_l)).to(device),
        patch_valid_len=torch.tensor(p_len, dtype=torch.int32, device=device),
        cls_q=torch.from_numpy(np.stack(c_q_l)).to(device),
        cls_scale=torch.from_numpy(np.stack(c_s_l)).to(device),
        cls_valid_len=torch.tensor(c_len, dtype=torch.int32, device=device),
        chunk_size=cfg_base.ref_chunk_size,
        top_trim_frac=cfg_base.top_cls_trim_frac,
        min_neg_samples=cfg_base.min_neg_samples,
        patch_grid_size=14,
    )

    # Construct deterministic balanced N=600 (200 Pos / 200 Hyb / 200 Neg) XML-template MCQ strictly from untouched val.txt
    val_objs_map = {iid: set(_voc_xml_objects(voc_dir / "Annotations" / f"{iid}.xml")) for iid in val_ids}
    val_pool = [iid for iid in val_ids if 1 <= len(val_objs_map[iid]) <= 16]
    rng.shuffle(val_pool)

    # Pre-build exact parsed cache (deterministic XML templates — zero LLM needed, disclosed explicitly)
    dec = QueryDecomposer()
    mcq_items: List[Tuple[str, List[str], int, str]] = []
    buckets = {"positive": 0, "hybrid": 0, "negative": 0}
    target_per_bucket = 200

    def _reg_pos(obj: str) -> str:
        name = VOC_ALIASES.get(obj, obj)
        q = f"a photo of a {name}"
        dec._cache[q] = ParsedQuery(raw_query=q, A=q, constraints=[])
        return q

    def _reg_neg(obj: str) -> str:
        name = VOC_ALIASES.get(obj, obj)
        q = f"a photo with no {name}"
        dec._cache[q] = ParsedQuery(raw_query=q, A="", constraints=[NegationConstraint(B_k=name, E_lex=[name], rel_k="global", scope_k="static_frame")])
        return q

    def _reg_hyb(a_obj: str, b_obj: str) -> str:
        an, bn = VOC_ALIASES.get(a_obj, a_obj), VOC_ALIASES.get(b_obj, b_obj)
        q = f"a photo of a {an}, with no {bn}"
        dec._cache[q] = ParsedQuery(raw_query=q, A=f"a photo of a {an}", constraints=[NegationConstraint(B_k=bn, E_lex=[bn], rel_k="global", scope_k="static_frame")])
        return q

    for iid in val_pool:
        if all(v >= target_per_bucket for v in buckets.values()):
            break
        pres = sorted(val_objs_map[iid])
        abse = sorted(set(VOC_CLASSES) - val_objs_map[iid])
        if len(pres) < 1 or len(abse) < 3:
            continue
        if buckets["positive"] < target_per_bucket:
            gt_o = rng.choice(pres)
            d_os = rng.sample(abse, 3)
            opts = [_reg_pos(gt_o)] + [_reg_pos(o) for o in d_os]
            mcq_items.append((iid, opts, 0, "positive"))
            buckets["positive"] += 1
        elif buckets["negative"] < target_per_bucket:
            if len(pres) < 3:
                continue
            gt_o = rng.choice(abse)
            d_os = rng.sample(pres, 3)
            opts = [_reg_neg(gt_o)] + [_reg_neg(o) for o in d_os]
            mcq_items.append((iid, opts, 0, "negative"))
            buckets["negative"] += 1
        elif buckets["hybrid"] < target_per_bucket:
            a_ok = rng.choice(pres)
            b_ok = rng.choice(abse)
            a_bad = rng.choice(abse)
            b_bad = rng.choice(pres)
            opts = [_reg_hyb(a_ok, b_ok), _reg_hyb(a_ok, b_bad), _reg_hyb(a_bad, b_ok), _reg_hyb(a_bad, b_bad)]
            mcq_items.append((iid, opts, 0, "hybrid"))
            buckets["hybrid"] += 1

    # Extract features ONCE for the selected validation images
    val_frames: Dict[str, List[FrameItem]] = {}
    for iid in tqdm(sorted({x[0] for x in mcq_items}), desc="VOC val-check image extraction"):
        img = Image.open(voc_dir / "JPEGImages" / f"{iid}.jpg").convert("RGB")
        w, h = img.size
        tiles, centers = extract_tiles(img, cfg_base.tile_input_size, cfg_base.aspect_single_threshold, cfg_base.tile_overlap_min)
        tiles, centers = tiles[:4], centers[:4]
        cf, pf = extractor.extract_tiles(tiles)
        pq, ps = quantize_int8_torch(pf)
        val_frames[iid] = [FrameItem(video_id=iid, frame_idx=0, timestamp=0.0, cls_feats=cf.cpu(), patch_q=pq.cpu(), patch_scale=ps.cpu(), vor_mask=compute_voronoi_mask(w, h, centers, 14))]

    # Sweep each hyperparameter independently around MACEConfig.v16_final()
    sweeps_spec = {
        "tau_p": [0.020, 0.030, 0.035, 0.050],
        "lambda_penalty": [0.30, 0.40, 0.45, 0.60],
        "neg_only_z0": [1.6, 2.0, 2.4],
        "hybrid_absence_bonus": [0.00, 0.04, 0.08, 0.12],
    }
    sweeps_out: Dict[str, List[Dict[str, Any]]] = {}
    for pname, vals in sweeps_spec.items():
        rows = []
        for v in vals:
            cfg = MACEConfig.v16_final(clip_model_name="ViT-B-16", patch_grid_size=14, device=device, **{pname: v})
            pipe = MACEVRPipeline(cfg, extractor, rb, decomposer=dec)
            by_t: Dict[str, List[float]] = {"positive": [], "hybrid": [], "negative": []}
            all_h: List[float] = []
            for iid, opts, gt_i, tmpl in mcq_items:
                out_s = pipe.score_mcq_options(opts, val_frames[iid], mcq_mode="independent")
                _, ph = compute_perm24_mcq_hit(out_s["independent_scores"], gt_i)
                by_t[tmpl].append(ph)
                all_h.append(ph)
            rows.append({
                "value": v,
                "overall": _safe_pct(sum(all_h), len(all_h)),
                "positive": _safe_pct(sum(by_t["positive"]), len(by_t["positive"])),
                "hybrid": _safe_pct(sum(by_t["hybrid"]), len(by_t["hybrid"])),
                "negative": _safe_pct(sum(by_t["negative"]), len(by_t["negative"])),
            })
            print(f"  [VOC val.txt] {pname}={v} -> {rows[-1]}", flush=True)
            del pipe
        sweeps_out[pname] = rows

    del extractor, rb, val_frames
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "split": "VOC2007 val.txt (strictly untouched held-out split; RefBank strictly from train.txt, 0 overlap with val/test)",
        "construction": "Deterministic balanced XML-template 4-choice MCQ (N=600: 200 Pos / 200 Hyb / 200 Neg, seed=42; exact XML parse, zero LLM re-run)",
        "bucket_counts": buckets,
        "base_config": "MACEConfig.v16_final(ViT-B-16)",
        "sweeps": sweeps_out,
    }


def run_coco_voc_mode(args: argparse.Namespace) -> Dict[str, Any]:
    df_ret = pd.read_csv(args.neg_ret_csv)
    queries = [parse_caption_field(c).strip() for c in df_ret["captions"].tolist()[:60]]
    img_paths = list(dict.fromkeys(args.val_dir / Path(str(p)).name for p in df_ret["filepath"]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_coco_25k_v16_final import extract_coco_val_features, load_coco_cache_readonly

    dec = load_coco_cache_readonly(args.parsed_cache)
    out: Dict[str, Any] = {
        "mode": "coco_voc",
        "gpu": _profile_gpu_info(),
        "parsed_cache_mb": round(args.parsed_cache.stat().st_size / (1024 ** 2), 2),
        "coco_backbones": {},
    }

    for cm, rb_path in [("ViT-B-32", args.refbank_vitb32), ("ViT-B-16", args.refbank_vitb16)]:
        if rb_path is None or not rb_path.exists():
            continue
        cfg = MACEConfig.v16_final(clip_model_name=cm, patch_grid_size=infer_patch_grid_size(cm, 224), device="cuda", top_m_videos=100)
        extractor = ClearCLIPExtractor(cm, "openai", device="cuda", use_fp16=True)
        rb = load_refbank(rb_path, "cuda", cfg)
        all_f, _, _ = extract_coco_val_features(args.val_dir, img_paths, extractor, cfg)
        stream_prof = _benchmark_pipeline_latency_vram(
            f"coco_{cm}_streaming", cfg, extractor, rb, dec, all_f, queries, streaming_mode=True
        )
        cached_prof = _benchmark_pipeline_latency_vram(
            f"coco_{cm}_cached", cfg, extractor, rb, dec, all_f, queries, streaming_mode=False
        )
        out["coco_backbones"][cm] = {
            "refbank_disk_mb": round(rb_path.stat().st_size / (1024 ** 2), 2),
            "n_images": len(all_f),
            "avg_tiles_per_image": round(float(np.mean([int(f.cls_feats.shape[0]) for f in all_f])), 3),
            "index_ram_footprint": _tensor_nbytes(all_f),
            "streaming": stream_prof,
            "full_gallery_cached": cached_prof,
        }
        del extractor, rb, all_f
        gc.collect()
        torch.cuda.empty_cache()

    if args.run_voc_val_check:
        out["voc2007_val_stability_check"] = _run_voc_val_stability_check(args.voc_raw_dir, device="cuda")

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Gap 2D: Efficiency profile + VOC2007 val.txt stability check.")
    parser.add_argument("--mode", choices=["msrvtt", "coco_voc"], required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    # MSR-VTT args
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--retrieval-csv", type=Path, default=None)
    parser.add_argument("--profile-qwen", action="store_true")
    # COCO / VOC args
    parser.add_argument("--val-dir", type=Path, default=None)
    parser.add_argument("--neg-ret-csv", type=Path, default=None)
    parser.add_argument("--run-voc-val-check", action="store_true")
    parser.add_argument("--voc-raw-dir", type=Path, default=Path("/tmp/mace_raw/voc2007"))
    # Shared args
    parser.add_argument("--parsed-cache", type=Path, required=True)
    parser.add_argument("--refbank-vitb32", type=Path, default=None)
    parser.add_argument("--refbank-vitb16", type=Path, default=None)
    args = parser.parse_args()

    res = run_msrvtt_mode(args) if args.mode == "msrvtt" else run_coco_voc_mode(args)
    res["generated_utc"] = datetime.now(timezone.utc).isoformat()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved efficiency profile -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
