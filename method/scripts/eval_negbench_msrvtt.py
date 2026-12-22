"""Run MACE-VR 2.0-Frame evaluation directly on NegBench MSR-VTT (Retrieval & MCQ)."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from method.calibration_bank import CalibrationRefBank, quantize_int8_torch
from method.clearclip_extractor import ClearCLIPExtractor
from method.config import MACEConfig
from method.method1_decomposer import QueryDecomposer
from method.pipeline import FrameItem, MACEVRPipeline
from method.tiling_voronoi import compute_voronoi_mask, extract_tiles


def resolve_video_path(raw_filepath: str, video_dir: Path) -> Path:
    """Remap NegBench CSV filepath (data/video/MSRVTT/videos/all/videoX.mp4) to local dir."""
    return video_dir / Path(raw_filepath).name


def _compute_dhash_64(bgr: np.ndarray) -> int:
    """Compute a 64-bit difference hash (9x8 grayscale) for fast shot/change detection."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def sample_video_frames(
    video_path: Path,
    video_id: str,
    stride_sec: float = 1.0,
    max_frames: int = 16,
    min_bit_change: int = 4,
    use_dhash: bool = False,
) -> List[FrameItem]:
    """
    Extract video frames with black-frame skipping and optional dHash + Laplacian blur selection.
      - use_dhash=False (default): uniform sampling matching verified v10 Stage 1/2 config.
      - use_dhash=True: dense sampling + Laplacian blur filter + 64-bit dHash transition selection.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps if fps > 0 else 0.0
    if duration <= 0.0:
        cap.release()
        return []

    if not use_dhash:
        items: List[FrameItem] = []
        n_target = min(max_frames, max(1, int(round(duration / max(stride_sec, 0.25)))))
        if duration <= stride_sec or n_target == 1:
            timestamps = [0.5 * duration]
        else:
            margin = min(0.25, 0.1 * duration)
            timestamps = list(np.linspace(margin, max(margin, duration - margin), n_target))
        for t in timestamps:
            f_idx = min(total - 1, int(round(t * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, bgr = cap.read()
            if ok and bgr is not None and float(bgr.std()) >= 5.0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                items.append(
                    FrameItem(
                        video_id=video_id,
                        frame_idx=f_idx,
                        timestamp=float(t),
                        image=Image.fromarray(rgb),
                    )
                )
        cap.release()
        return items

    eff_stride = max(stride_sec, duration / 40.0)
    raw_cands = []
    t = 0.25
    while t < duration and len(raw_cands) < 40:
        f_idx = min(total - 1, int(round(t * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, bgr = cap.read()
        if ok and bgr is not None and float(bgr.std()) >= 5.0:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            dhash = _compute_dhash_64(bgr)
            raw_cands.append((f_idx, float(t), bgr, lap_var, dhash))
        t += eff_stride
    cap.release()

    if not raw_cands:
        return []

    # Filter severe motion blur relative to the video's own median sharpness
    med_lap = float(np.median([c[3] for c in raw_cands]))
    blur_thresh = min(15.0, 0.25 * med_lap)
    sharp_cands = [c for c in raw_cands if c[3] >= blur_thresh] or raw_cands

    # Deduplicate near-identical static frames via 64-bit Hamming distance, retaining change spikes
    kept = []
    last_hash = None
    last_t = -1e9
    for idx_c, cand in enumerate(sharp_cands):
        f_idx, ts, bgr, lap_var, dhash = cand
        bit_diff = 64 if last_hash is None else (dhash ^ last_hash).bit_count()
        if last_hash is None or bit_diff >= min_bit_change or (ts - last_t) >= 2.0:
            kept.append((bit_diff, idx_c, cand))
            last_hash = dhash
            last_t = ts

    # If still > max_frames, retain first + last + highest bit-change transitions, sorted chronologically
    if len(kept) > max_frames:
        middle = kept[1:-1]
        middle_top = sorted(middle, key=lambda x: x[0], reverse=True)[: max_frames - 2]
        selected = [kept[0]] + middle_top + [kept[-1]]
        selected.sort(key=lambda x: x[1])
    else:
        selected = kept

    items: List[FrameItem] = []
    for _, _, (f_idx, ts, bgr, _, _) in selected:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        items.append(
            FrameItem(
                video_id=video_id,
                frame_idx=f_idx,
                timestamp=ts,
                image=Image.fromarray(rgb),
            )
        )
    return items


def parse_caption_field(val: str) -> str:
    """Extract query string from NegBench CSV caption list or plain string."""
    s = str(val).strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list) and parsed:
                return str(parsed[0])
        except Exception:
            pass
    return s


def load_refbank(path: Path, device: str, cfg: MACEConfig) -> CalibrationRefBank:
    data = torch.load(path, map_location=device)
    return CalibrationRefBank(
        captions=data["captions"],
        patch_q=data["patch_q"].to(device),
        patch_scale=data["patch_scale"].to(device),
        patch_valid_len=data["patch_valid_len"].to(device),
        cls_q=data["cls_q"].to(device),
        cls_scale=data["cls_scale"].to(device),
        cls_valid_len=data["cls_valid_len"].to(device),
        chunk_size=cfg.ref_chunk_size,
        top_trim_frac=cfg.top_cls_trim_frac,
        min_neg_samples=cfg.min_neg_samples,
        patch_grid_size=int(data.get("patch_grid_size", cfg.patch_grid_size)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MACE-VR 2.0-Frame on NegBench MSR-VTT.")
    parser.add_argument("--task", choices=["retrieval", "mcq"], default="retrieval")
    parser.add_argument("--video-dir", type=Path, default=Path("datasets/msrvtt/video"))
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("datasets/negbench/data/evaluation data/videos/msr_vtt_retrieval_rephrased_llama.csv"),
    )
    parser.add_argument(
        "--std-csv",
        type=Path,
        default=None,
        help="Optional standard affirmative CSV (auto-detects msr_vtt_retrieval.csv beside --csv).",
    )
    parser.add_argument("--refbank", type=Path, default=Path("datasets/cache/msrvtt_refbank.pt"))
    parser.add_argument("--clip-model", type=str, default="ViT-B-16")
    parser.add_argument("--qwen-gguf", type=str, default=None)
    parser.add_argument("--hf-model", type=str, default=None)
    parser.add_argument("--parsed-cache", type=Path, default=None)
    parser.add_argument("--stride-sec", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--use-dhash", action="store_true")
    parser.add_argument("--no-dual-scale-cls", action="store_true")
    parser.add_argument("--no-naclip", action="store_true")
    parser.add_argument("--no-auto-orth", action="store_true")
    parser.add_argument("--no-strict-concept", action="store_true")
    parser.add_argument("--max-videos", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    patch_grid = 7 if "32" in args.clip_model else 14
    cfg = MACEConfig(
        clip_model_name=args.clip_model,
        patch_grid_size=patch_grid,
        device=args.device,
        qwen_gguf_path=args.qwen_gguf,
        dual_scale_global_cls=not args.no_dual_scale_cls,
        naclip_spatial_smooth=not args.no_naclip,
        auto_context_orthogonal=not args.no_auto_orth,
        strict_primary_concept=not args.no_strict_concept,
    )
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    extractor = ClearCLIPExtractor(
        model_name=cfg.clip_model_name,
        pretrained=cfg.clip_pretrained,
        device=str(device),
        use_fp16=cfg.use_fp16,
    )
    # Sanity-check that ClearCLIPExtractor [CLS] matches open_clip.encode_image (>0.999 cosine)
    with torch.inference_mode():
        _dummy = Image.new("RGB", (224, 224), color=(120, 160, 200))
        _cls_test, _ = extractor.extract_tiles([_dummy])
        _inp = extractor.preprocess(_dummy).unsqueeze(0).to(extractor.device, dtype=extractor.dtype)
        _ref = torch.nn.functional.normalize(extractor.model.encode_image(_inp).float(), dim=-1)
        _cos = float(torch.nn.functional.cosine_similarity(_cls_test.float(), _ref, dim=-1).item())
        print(f"ClearCLIP [CLS] vs open_clip.encode_image cosine: {_cos:.6f} (batch_first={extractor.batch_first})", flush=True)
        assert _cos > 0.999, f"ClearCLIP [CLS] mismatch: cosine={_cos:.6f}"
    ref_bank = load_refbank(args.refbank, str(device), cfg)
    decomposer = QueryDecomposer(gguf_path=cfg.qwen_gguf_path, hf_model_id=args.hf_model)
    if args.parsed_cache and args.parsed_cache.exists():
        n_loaded = decomposer.load_cache_jsonl(str(args.parsed_cache))
        print(f"Loaded {n_loaded} pre-parsed queries from {args.parsed_cache}")
    pipeline = MACEVRPipeline(cfg, extractor, ref_bank, decomposer=decomposer)

    df = pd.read_csv(args.csv).head(args.max_videos)
    print(f"Loaded {len(df)} rows from {args.csv}")

    # Pre-extract Stage 1 [CLS] + int8 quantized Stage 2 ClearCLIP patches in batches per video
    all_frames: List[FrameItem] = []
    vid_frames_map: Dict[str, List[FrameItem]] = {}
    path_col = "filepath" if "filepath" in df.columns else "image_path"

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Indexing Test Videos"):
        vp = resolve_video_path(row[path_col], args.video_dir)
        vid = vp.stem
        if vid in vid_frames_map:
            continue
        items = sample_video_frames(
            vp,
            vid,
            stride_sec=args.stride_sec,
            max_frames=args.max_frames,
            use_dhash=args.use_dhash,
        )
        if items:
            video_tiles = []
            tile_slices = []
            vor_masks = []
            for item in items:
                w, h = item.image.size
                tiles, centers = extract_tiles(
                    item.image,
                    tile_size=cfg.tile_input_size,
                    single_thresh=cfg.aspect_single_threshold,
                    min_overlap=cfg.tile_overlap_min,
                )
                start_idx = len(video_tiles)
                video_tiles.extend(tiles)
                tile_slices.append((start_idx, len(video_tiles)))
                vor_masks.append(compute_voronoi_mask(w, h, centers, cfg.patch_grid_size))
                item.image = None  # Free raw PIL RAM immediately after tiling

            # Process tiles in GPU-safe chunks (<= 64 tiles per forward)
            cls_chunks, q_chunks, s_chunks = [], [], []
            for b_start in range(0, len(video_tiles), 64):
                c_b, p_b = extractor.extract_tiles(video_tiles[b_start : b_start + 64])
                pq_b, ps_b = quantize_int8_torch(p_b)
                cls_chunks.append(c_b.cpu())
                q_chunks.append(pq_b.cpu())
                s_chunks.append(ps_b.cpu())
            all_cls = torch.cat(cls_chunks, dim=0)
            all_pq = torch.cat(q_chunks, dim=0)
            all_ps = torch.cat(s_chunks, dim=0)

            for item, (s_i, e_i), vor_m in zip(items, tile_slices, vor_masks):
                item.cls_feats = all_cls[s_i:e_i]
                item.patch_q = all_pq[s_i:e_i]
                item.patch_scale = all_ps[s_i:e_i]
                item.vor_mask = vor_m
        vid_frames_map[vid] = items
        all_frames.extend(items)

    if args.task == "retrieval":
        r1 = r5 = r10 = unsat_cnt = 0
        s1_r1 = s1_r5 = s1_r10 = s1_r100 = 0
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating Retrieval"):
            gt_vid = resolve_video_path(row[path_col], args.video_dir).stem
            query = parse_caption_field(row["captions"])
            res = pipeline.retrieve_videos(query, all_frames, mode="forall")
            if res.get("unsatisfiable"):
                unsat_cnt += 1
            s1_vids = [v for v, _ in res.get("stage1_ranked_videos", [])]
            if gt_vid in s1_vids[:1]:
                s1_r1 += 1
            if gt_vid in s1_vids[:5]:
                s1_r5 += 1
            if gt_vid in s1_vids[:10]:
                s1_r10 += 1
            if gt_vid in s1_vids[:100]:
                s1_r100 += 1

            ranked_vids = [v for v, _ in res["ranked_videos"]]
            if gt_vid in ranked_vids[:1]:
                r1 += 1
            if gt_vid in ranked_vids[:5]:
                r5 += 1
            if gt_vid in ranked_vids[:10]:
                r10 += 1

        n = len(df)
        print(
            f"[Stage 1 Coarse (R-Neg) | N={n}] "
            f"R-Neg@1={100*s1_r1/n:.2f}% | R-Neg@5={100*s1_r5/n:.2f}% | R-Neg@10={100*s1_r10/n:.2f}% | R-Neg@100={100*s1_r100/n:.2f}%"
        )
        print(
            f"[NegBench MSR-VTT Retrieval (R-Neg) | N={n}] "
            f"R-Neg@1={100*r1/n:.2f}% | R-Neg@5={100*r5/n:.2f}% | R-Neg@10={100*r10/n:.2f}% | UNSAT={100*unsat_cnt/n:.2f}%"
        )

        # Standard affirmative retrieval (R-Std@1/5/10) on the same indexed videos
        std_csv_path = args.std_csv if args.std_csv is not None else (args.csv.parent / "msr_vtt_retrieval.csv")
        if std_csv_path.exists() and std_csv_path.resolve() != args.csv.resolve():
            from method.config import ParsedQuery
            from method.scoring_pipeline import stage1_rank_frames

            df_std = pd.read_csv(std_csv_path).head(args.max_videos)
            cls_all = [f.cls_feats for f in all_frames]
            cache_key = (id(all_frames), len(all_frames))
            prepacked = pipeline._cls_pack_cache.get(cache_key)
            vid_to_indices: Dict[str, List[int]] = {}
            for idx_f, f_item in enumerate(all_frames):
                vid_to_indices.setdefault(f_item.video_id, []).append(idx_f)

            std_r1 = std_r5 = std_r10 = 0
            for _, row_s in tqdm(df_std.iterrows(), total=len(df_std), desc="Evaluating R-Std"):
                gt_vid_s = resolve_video_path(row_s[path_col], args.video_dir).stem
                q_std = parse_caption_field(row_s["captions"])
                parsed_std = ParsedQuery(raw_query=q_std, A=q_std, constraints=[])
                e_a_s = extractor.encode_text([q_std])[0]
                s_a_s, _, _ = stage1_rank_frames(
                    cls_all, None, parsed_std, e_a_s, [], cfg, prepacked_cls=prepacked
                )
                vid_scores = []
                for v_id, idxs_v in vid_to_indices.items():
                    a_vals = s_a_s[idxs_v]
                    k_top = min(len(a_vals), max(2, len(a_vals) // 3))
                    top_k_mean = float(np.mean(np.sort(a_vals)[-k_top:]))
                    vid_scores.append((v_id, 0.5 * float(np.mean(a_vals)) + 0.5 * top_k_mean))
                vid_scores.sort(key=lambda x: x[1], reverse=True)
                ranked_std = [v for v, _ in vid_scores[:10]]
                if gt_vid_s in ranked_std[:1]:
                    std_r1 += 1
                if gt_vid_s in ranked_std[:5]:
                    std_r5 += 1
                if gt_vid_s in ranked_std[:10]:
                    std_r10 += 1
            n_s = len(df_std)
            print(
                f"[NegBench MSR-VTT Retrieval (R-Std) | N={n_s}] "
                f"R-Std@1={100*std_r1/n_s:.2f}% | R-Std@5={100*std_r5/n_s:.2f}% | R-Std@10={100*std_r10/n_s:.2f}%"
            )

        # Counterfactual Negation Sanity Check on real GT videos (A="" clean negative_concept vs violated positive_concept1)
        if "positive_concept1" in df.columns and "negative_concept" in df.columns:
            from method.config import NegationConstraint, ParsedQuery
            from method.scoring_pipeline import aggregate_video_score

            cf_clean_v, cf_bad_v = [], []
            cf_dropped = 0
            cf_n = 0
            for _, row in df.head(min(200, n)).iterrows():
                gt_vid = resolve_video_path(row[path_col], args.video_dir).stem
                pos1 = str(row.get("positive_concept1", "")).strip()
                neg_c = str(row.get("negative_concept", "")).strip()
                v_frames = vid_frames_map.get(gt_vid, [])
                if not pos1 or not neg_c or not v_frames:
                    continue
                p_clean = ParsedQuery(
                    raw_query=f"No {neg_c}",
                    A="",
                    constraints=[NegationConstraint(B_k=neg_c, E_lex=[neg_c], rel_k="global", scope_k="static_frame")],
                )
                p_viol = ParsedQuery(
                    raw_query=f"No {pos1}",
                    A="",
                    constraints=[NegationConstraint(B_k=pos1, E_lex=[pos1], rel_k="global", scope_k="static_frame")],
                )
                idxs_v = list(range(len(v_frames)))
                ea_c, as_c, cv_c = pipeline._prepare_query_vectors(p_clean)
                sc_c, vt_c, _, _ = pipeline.score_frames_stage2_batch(idxs_v, v_frames, p_clean, ea_c, as_c, cv_c)
                ea_b, as_b, cv_b = pipeline._prepare_query_vectors(p_viol)
                sc_b, vt_b, _, _ = pipeline.score_frames_stage2_batch(idxs_v, v_frames, p_viol, ea_b, as_b, cv_b)
                if vt_c and vt_b:
                    sp_c = [s + cfg.lambda_penalty * v for s, v in zip(sc_c, vt_c)]
                    sp_b = [s + cfg.lambda_penalty * v for s, v in zip(sc_b, vt_b)]
                    agg_c = aggregate_video_score(sp_c, vt_c, has_positive_a=False, mode="forall", lambda_penalty=cfg.lambda_penalty)
                    agg_b = aggregate_video_score(sp_b, vt_b, has_positive_a=False, mode="forall", lambda_penalty=cfg.lambda_penalty)
                    cf_n += 1
                    if agg_b < agg_c - 1e-4:
                        cf_dropped += 1
                    cf_clean_v.append(max(vt_c))
                    cf_bad_v.append(max(vt_b))
            if cf_n > 0:
                print(
                    f"[Counterfactual Negation Check | N={cf_n}] "
                    f"Clean max_V={sum(cf_clean_v)/len(cf_clean_v):.4f} | "
                    f"Violated max_V={sum(cf_bad_v)/len(cf_bad_v):.4f} | "
                    f"ScoreDropRate={100*cf_dropped/cf_n:.2f}%"
                )
    else:
        correct = 0
        by_tmpl: Dict[str, List[int]] = {}
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating MCQ"):
            vid = resolve_video_path(row[path_col], args.video_dir).stem
            gt_idx = int(row["correct_answer"])
            tmpl = str(row.get("correct_answer_template", "all"))
            vid_frames = vid_frames_map[vid]
            scores = []
            for c_i in range(4):
                q_str = str(row[f"caption_{c_i}"])
                res = pipeline.retrieve_videos(q_str, vid_frames, mode="forall")
                sc = res["ranked_videos"][0][1] if res["ranked_videos"] else -1e4
                scores.append(sc)
            pred = int(np.argmax(scores))
            hit = int(pred == gt_idx)
            correct += hit
            by_tmpl.setdefault(tmpl, []).append(hit)

        n = len(df)
        print(f"[NegBench MSR-VTT MCQ | N={n}] Overall Acc = {100*correct/n:.2f}%")
        for k, vals in by_tmpl.items():
            print(f"  - {k} (N={len(vals)}): {100*sum(vals)/len(vals):.2f}%")


if __name__ == "__main__":
    main()
