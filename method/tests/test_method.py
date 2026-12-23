"""Unit tests verifying mathematical invariants of MACE-VR 2.0-Frame (method/)."""

import unittest

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from method.calibration_bank import dequantize_int8, quantize_int8
from method.config import MACEConfig
from method.method1_decomposer import QueryDecomposer, check_taxonomic_conflict, fold_double_negations
from method.scoring_pipeline import (
    aggregate_video_score,
    check_unsatisfiable,
    combine_noisy_or,
    compute_constraint_violation,
    compute_protected_residual,
    select_v_eval_for_video,
    temporal_nms,
)
from method.spatial_grounding import dilate_4_neighbor_soft, evaluate_raw_1x1_max
from method.tiling_voronoi import compute_num_tiles, compute_voronoi_mask, extract_tiles


class TestMACEVRMath(unittest.TestCase):
    def test_tiling_and_voronoi_overlap(self):
        self.assertEqual(compute_num_tiles(500, 500), 1)
        self.assertEqual(compute_num_tiles(1280, 720), 2)   # 16:9
        self.assertEqual(compute_num_tiles(720, 1280), 2)   # 9:16
        self.assertEqual(compute_num_tiles(854, 480), 2)    # 854x480
        self.assertEqual(compute_num_tiles(195, 100), 3)    # > 1.78
        self.assertEqual(compute_num_tiles(2560, 1080), 3)  # 21:9

        img = Image.new("RGB", (1280, 720))
        tiles, centers = extract_tiles(img)
        self.assertEqual(len(tiles), 2)
        vor = compute_voronoi_mask(1280, 720, centers, grid_size=14)
        self.assertEqual(vor.shape, (2, 14, 14))
        # Exact 14x24 = 336 patches, 0% double counting
        self.assertEqual(int(vor.sum()), 336)

    def test_double_negation_and_decomposer(self):
        self.assertEqual(
            fold_double_negations("a man wearing a shirt not without sleeves"),
            "a man wearing a shirt wearing a sleeved shirt",
        )
        dec = QueryDecomposer()
        parsed = dec.parse("a bareheaded man not wearing a red jacket")
        self.assertGreaterEqual(len(parsed.constraints), 2)
        self.assertFalse(parsed.is_taxonomic_conflict)

    def test_dilation_075_crosses_threshold(self):
        m = torch.zeros((1, 5, 5), dtype=torch.float32)
        m[0, 2, 2] = 0.90
        dil = dilate_4_neighbor_soft(m, weight=0.75, steps=2)
        # 1-hop neighbor: 0.75 * 0.90 = 0.675 >= 0.50
        self.assertGreaterEqual(float(dil[0, 2, 3].item()), 0.50)
        # 2-hop neighbor: 0.75^2 * 0.90 = 0.50625 >= 0.50
        self.assertGreaterEqual(float(dil[0, 2, 4].item()), 0.50)

    def test_protected_residual_norm_gate(self):
        e_b = torch.tensor([1.0, 0.0, 0.0])
        c_keep = [torch.tensor([1.0, 0.0, 0.0])]
        res = compute_protected_residual(e_b, c_keep, norm_min=0.15)
        # Residual norm < 0.15 => falls back to e_b
        self.assertTrue(torch.allclose(res, e_b))

    def test_floor_adjusted_hinge_and_noisy_or_bounded(self):
        # Different N_neg across synonyms must never exceed [0, 1]
        v_k = compute_constraint_violation(
            p_eff_list=[0.0011, 0.0198],
            p_min_list=[0.0011, 0.0198],
            tau_p=0.08,
        )
        self.assertGreaterEqual(v_k, 0.0)
        self.assertLessEqual(v_k, 1.0)
        self.assertAlmostEqual(v_k, 1.0, places=5)

        v_tot = combine_noisy_or([1.0, 0.5, 0.25, 0.0])
        self.assertGreaterEqual(v_tot, 0.0)
        self.assertLessEqual(v_tot, 1.0)
        self.assertAlmostEqual(v_tot, 1.0, places=5)

    def test_video_aggregation_and_unsat(self):
        cfg = MACEConfig()
        # Forall A=empty uses min(s_pos) - lambda * max(V)
        sc_clean = aggregate_video_score([0.85, 0.85], [0.0, 0.0], has_positive_a=False, mode="forall")
        sc_dirty = aggregate_video_score([0.99, 0.081], [0.0, 0.0], has_positive_a=False, mode="forall")
        self.assertGreater(sc_clean, sc_dirty)

        self.assertTrue(check_unsatisfiable(True, [0.005], [3.5], [0.50], cfg))
        self.assertFalse(check_unsatisfiable(True, [0.005], [3.5], [0.02], cfg))
        self.assertTrue(check_unsatisfiable(False, [1.0], [0.0], [0.20], cfg))
        self.assertFalse(check_unsatisfiable(False, [1.0], [0.0], [0.02], cfg))

    def test_quantize_int8_accuracy(self):
        rng = np.random.default_rng(42)
        vecs = rng.normal(size=(32, 768)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=-1, keepdims=True)
        q, sc = quantize_int8(vecs)
        deq = dequantize_int8(torch.from_numpy(q), torch.from_numpy(sc))
        cos_sim = F.cosine_similarity(torch.from_numpy(vecs), deq, dim=-1)
        self.assertGreater(float(cos_sim.min().item()), 0.998)

    def test_v_eval_round_robin_and_temporal_nms(self):
        s_a = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        z_k = np.array([[0.1, 0.2], [0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
        s1 = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        chosen = select_v_eval_for_video([0, 1, 2, 3, 4], s_a, z_k, s1, True, mode="forall", max_frames=4)
        self.assertEqual(len(chosen), 4)
        self.assertEqual(len(set(chosen)), 4)

        kept = temporal_nms([(0, 1.0, 0.9), (1, 1.5, 0.85), (2, 3.0, 0.8)], min_gap_sec=1.5)
        self.assertEqual([x[0] for x in kept], [0, 2])

    def test_post_validate_and_repair_negbench_guard(self):
        d = QueryDecomposer()
        q1 = "A cartoon clip shows Pokémon dancing, with no hiking scenes present."
        repaired1, flag1 = d.post_validate_and_repair(q1, {"A": "", "constraints": [{"B_k": "hiking"}]})
        self.assertTrue(flag1)
        self.assertIn("Pokémon dancing", repaired1["A"])
        self.assertEqual(repaired1["constraints"][0]["B_k"], "hiking")

        q2 = "No puzzle is present, instead a video game car is driving recklessly."
        repaired2, flag2 = d.post_validate_and_repair(q2, {"A": "", "constraints": []})
        self.assertTrue(flag2)
        self.assertIn("video game car", repaired2["A"])
        self.assertEqual(repaired2["constraints"][0]["B_k"], "puzzle")

        # False self-contradiction from leaked negative suffix in A
        repaired3, _ = d.post_validate_and_repair(
            "A planet from space outside, with no storm in sight.",
            {"A": "A planet from space outside, with no storm", "constraints": [{"B_k": "storm"}]},
        )
        self.assertEqual(repaired3["A"], "A planet from space outside")
        is_conf, _ = check_taxonomic_conflict(repaired3["A"], "storm", "A planet from space outside, with no storm in sight.")
        self.assertFalse(is_conf)

        # Compound modifier in B_k ("desert landscape" vs "serene landscape") & style contrast ("cartoon" vs "movie")
        self.assertFalse(check_taxonomic_conflict("A serene landscape of mountains", "desert landscape")[0])
        self.assertFalse(check_taxonomic_conflict("A martial arts cartoon plays", "movie")[0])

        # Pure negation "Dancing is absent." & no-negation-cue hallucination guard
        repaired4, _ = d.post_validate_and_repair(
            "Dancing is absent.",
            {"A": "Dancing is absent", "constraints": [{"B_k": "dancing"}]},
        )
        self.assertEqual(repaired4["A"], "")
        self.assertEqual(repaired4["constraints"][0]["B_k"], "dancing")

        repaired5, _ = d.post_validate_and_repair(
            "Get ready for a hiking adventure here",
            {"A": "Get ready for a hiking adventure here", "constraints": [{"B_k": "hiking"}]},
        )
        self.assertEqual(repaired5["constraints"], [])

        # Multi-clause Retrieval queries starting with "No X ..." must keep affirmative anchor A
        q6 = "No bicycle is present in the video, where a man drives a car and discusses it."
        repaired6, _ = d.post_validate_and_repair(
            q6,
            {"A": "a man drives a car and discusses it", "constraints": [{"B_k": "bicycle", "E_lex": ["bicycle"]}]},
        )
        self.assertIn("man drives a car", repaired6["A"])

        q7 = "No football appears in this video montage of various sports vines."
        repaired7, _ = d.post_validate_and_repair(
            q7,
            {"A": "a video montage of various sports vines", "constraints": [{"B_k": "football", "E_lex": ["football"]}]},
        )
        self.assertIn("sports vines", repaired7["A"])

        # Drop drifted secondary E_lex colliding with A & always keep B_k at index 0
        q8 = "No instrument appears in the video, only a woman carefully crafting a fondant baby."
        repaired8, _ = d.post_validate_and_repair(
            q8,
            {"A": "a woman carefully crafting a fondant baby", "constraints": [{"B_k": "instrument", "E_lex": ["tool", "crafting tool"]}]},
        )
        self.assertEqual(repaired8["constraints"][0]["E_lex"][0], "instrument")
        self.assertNotIn("crafting tool", repaired8["constraints"][0]["E_lex"])

        # Speech/topic exclusion prevents false UNSAT (#608)
        self.assertFalse(
            check_taxonomic_conflict(
                "A man speaks about driving and showcases a car model",
                "driving",
                "A man speaks about driving and showcases a car model, but there's no actual driving in the video.",
            )[0]
        )

    def test_spatial_support_top2_resists_single_patch_spike(self):
        patch_feats = torch.zeros((1, 14, 14, 4), dtype=torch.float32)
        patch_feats[:, :, :, 0] = 1.0  # orthogonal background
        # Single isolated outlier patch spike
        patch_feats[0, 3, 3, 0] = 0.0
        patch_feats[0, 3, 3, 1] = 1.0
        target = torch.tensor([0.0, 1.0, 0.0, 0.0])
        vor = np.ones((1, 14, 14), dtype=bool)
        sc_spike, m_act = evaluate_raw_1x1_max(patch_feats, target, None, vor)
        self.assertEqual(m_act, 196)
        self.assertAlmostEqual(sc_spike, 0.5, places=5)  # 0.5*1.0 + 0.5*0.0 damped vs 1.0!

        # Multi-frame persistence aggregation resists single-frame borderline noise
        v_persist = aggregate_video_score([1.0, 1.0, 1.0], [0.9, 0.9, 0.0], has_positive_a=True, mode="forall", lambda_penalty=0.55)
        v_one_spike = aggregate_video_score([1.0, 1.0, 1.0], [0.2, 0.0, 0.0], has_positive_a=True, mode="forall", lambda_penalty=0.55)
        self.assertGreater(v_one_spike, v_persist)
        self.assertGreater(v_one_spike, 0.90)  # minor single-frame spike keeps > 0.90 score!

    def test_vectorized_stage1_and_synthetic_r1(self):
        from method.pipeline import FrameItem, MACEVRPipeline
        from method.calibration_bank import CalibrationRefBank, quantize_int8

        torch.manual_seed(0)
        d = 64
        # Orthogonal basis for A and B
        e_A = torch.zeros(d); e_A[0] = 1.0
        e_B = torch.zeros(d); e_B[1] = 1.0

        # Build 120-clip RefBank with random noise orthogonal to e_A, e_B plus small background
        n_ref = 120
        cls_raw = np.random.RandomState(42).randn(n_ref, 1, d).astype(np.float32) * 0.1
        cls_raw /= np.linalg.norm(cls_raw, axis=-1, keepdims=True)
        cls_q, cls_s = quantize_int8(cls_raw)
        patch_raw = np.random.RandomState(7).randn(n_ref, 196, d).astype(np.float32) * 0.1
        patch_raw /= np.linalg.norm(patch_raw, axis=-1, keepdims=True)
        p_q, p_s = quantize_int8(patch_raw)

        bank = CalibrationRefBank(
            captions=[""] * n_ref,
            patch_q=torch.from_numpy(p_q),
            patch_scale=torch.from_numpy(p_s),
            patch_valid_len=torch.full((n_ref,), 196, dtype=torch.int32),
            cls_q=torch.from_numpy(cls_q),
            cls_scale=torch.from_numpy(cls_s),
            cls_valid_len=torch.ones(n_ref, dtype=torch.int32),
        )

        # Video 0 (GT): high A, zero B
        v0_cls = (0.9 * e_A + 0.1 * torch.randn(d))
        v0_cls = (v0_cls / v0_cls.norm()).unsqueeze(0)
        v0_patch = torch.randn(1, 14, 14, d) * 0.05
        v0_patch = v0_patch / v0_patch.norm(dim=-1, keepdim=True)

        # Video 1 (Distractor): high A AND high B (violates constraint)
        v1_cls = (0.85 * e_A + 0.5 * e_B)
        v1_cls = (v1_cls / v1_cls.norm()).unsqueeze(0)
        v1_patch = torch.zeros(1, 14, 14, d)
        v1_patch[:, :, :, 1] = 1.0  # strong B everywhere

        vor = np.ones((1, 14, 14), dtype=bool)
        frames = [
            FrameItem(video_id="gt_vid", frame_idx=0, timestamp=0.5, cls_feats=v0_cls, patch_feats=v0_patch, vor_mask=vor),
            FrameItem(video_id="bad_vid", frame_idx=0, timestamp=0.5, cls_feats=v1_cls, patch_feats=v1_patch, vor_mask=vor),
        ]

        class DummyExtractor:
            device = torch.device("cpu")
            def encode_text(self, texts):
                out = []
                for t in texts:
                    out.append(e_B if "hat" in t else e_A)
                return torch.stack(out, dim=0)

        cfg = MACEConfig(device="cpu", use_fp16=False)
        pipe = MACEVRPipeline(cfg, DummyExtractor(), bank)
        res = pipe.retrieve_videos("A man walking, without a hat", frames, mode="forall")
        self.assertEqual(res["ranked_videos"][0][0], "gt_vid")
        self.assertFalse(res["unsatisfiable"])

        # Pure negation (A="", B="hat" absent) should outscore absent-anchor positive distractor (A="hat")
        res_neg = pipe.retrieve_videos("There is no hat in this video.", [frames[0]], mode="forall")
        res_false_pos = pipe.retrieve_videos("A hat is showcased throughout.", [frames[0]], mode="forall")
        self.assertGreater(res_neg["ranked_videos"][0][1], res_false_pos["ranked_videos"][0][1])

        # Verify vectorized score_frames_stage2_batch matches score_single_frame_stage2 across mixed tile counts & H_k
        e_H = torch.zeros(d); e_H[2] = 1.0
        f_two_tiles = FrameItem(
            video_id="v_mix",
            frame_idx=0,
            timestamp=1.0,
            cls_feats=F.normalize(torch.cat([v0_cls, v1_cls], dim=0), dim=-1),
            patch_feats=torch.cat([v0_patch, v1_patch], dim=0),
            vor_mask=np.ones((2, 14, 14), dtype=bool),
        )
        # Mark anchor H on tile 1 for fallback/spatial mask check
        f_two_tiles.patch_feats[1, 5, 5, 2] = 1.0
        f_two_tiles.patch_feats[1, 5, 5, :] = F.normalize(f_two_tiles.patch_feats[1, 5, 5, :], dim=-1)

        from method.calibration_bank import quantize_int8_torch
        pq, ps = quantize_int8_torch(f_two_tiles.patch_feats)
        f_quant = FrameItem(
            video_id="v_quant",
            frame_idx=1,
            timestamp=2.0,
            cls_feats=f_two_tiles.cls_feats,
            patch_q=pq,
            patch_scale=ps,
            vor_mask=f_two_tiles.vor_mask,
        )

        test_frames = [frames[0], frames[1], f_two_tiles, f_quant]
        parsed_q = pipe.decomposer.parse("A man wearing a shirt without a hat")
        e_a, a_st, c_vecs = pipe._prepare_query_vectors(parsed_q)
        b_sc, b_vt, b_pa, b_za = pipe.score_frames_stage2_batch([0, 1, 2, 3], test_frames, parsed_q, e_a, a_st, c_vecs, batch_size=2)
        for i, fr in enumerate(test_frames):
            s_sc, s_vt, s_pa, s_za = pipe.score_single_frame_stage2(fr, parsed_q, e_a, a_st, c_vecs)
            self.assertAlmostEqual(b_sc[i], s_sc, places=4)
            self.assertAlmostEqual(b_vt[i], s_vt, places=4)
            self.assertAlmostEqual(b_pa[i], s_pa, places=4)
            self.assertAlmostEqual(b_za[i], s_za, places=4)

    def test_v15_naclip_smoothing_refbank_cache_and_batch_equivalence(self):
        from method.calibration_bank import CalibrationRefBank, quantize_int8
        from method.config import NegationConstraint, ParsedQuery
        from method.pipeline import FrameItem, MACEVRPipeline
        from method.spatial_grounding import evaluate_raw_1x1_max, evaluate_smoothed_1x1_max

        # 1. NACLIP 3x3 suppresses isolated 1x1 outlier spike vs contiguous 3x3 object
        target = torch.tensor([0.0, 1.0, 0.0, 0.0])
        vor = np.ones((1, 14, 14), dtype=bool)

        p_spike = torch.zeros((1, 14, 14, 4), dtype=torch.float32)
        p_spike[:, :, :, 0] = 1.0
        p_spike[0, 5, 5, :] = target
        p_spike[0, 5, 6, :] = target
        raw_sc, _ = evaluate_raw_1x1_max(p_spike, target, None, vor)
        naclip_sc, _ = evaluate_smoothed_1x1_max(p_spike, target, None, vor, use_naclip=True)
        self.assertAlmostEqual(raw_sc, 1.0, places=5)
        self.assertLess(naclip_sc, 0.55)  # isolated 2-pixel pair strongly damped

        p_block = torch.zeros((1, 14, 14, 4), dtype=torch.float32)
        p_block[:, :, :, 0] = 1.0
        p_block[0, 4:7, 4:7, :] = target  # solid 3x3 object: center=1.0, edge=0.8 => 0.90
        naclip_3x3, _ = evaluate_smoothed_1x1_max(p_block, target, None, vor, use_naclip=True)
        self.assertAlmostEqual(naclip_3x3, 0.90, places=5)

        p_block4 = torch.zeros((1, 14, 14, 4), dtype=torch.float32)
        p_block4[:, :, :, 0] = 1.0
        p_block4[0, 4:8, 4:8, :] = target  # solid 4x4 object: >=2 interior centers => 1.00
        naclip_4x4, _ = evaluate_smoothed_1x1_max(p_block4, target, None, vor, use_naclip=True)
        self.assertAlmostEqual(naclip_4x4, 1.0, places=5)

        # 2. Vector-aware cache keys distinguish different residual directions for same concept string
        d = 64
        n_ref = 110
        rng = np.random.RandomState(11)
        cls_raw = rng.randn(n_ref, 1, d).astype(np.float32) * 0.1
        cls_raw[:, 0, 1] += rng.uniform(0.0, 0.4, size=n_ref)
        cls_raw /= np.linalg.norm(cls_raw, axis=-1, keepdims=True)
        cls_q, cls_s = quantize_int8(cls_raw)

        patch_raw = rng.randn(n_ref, 196, d).astype(np.float32) * 0.1
        patch_raw[:, :, 1] += 0.3
        patch_raw /= np.linalg.norm(patch_raw, axis=-1, keepdims=True)
        p_q, p_s = quantize_int8(patch_raw)

        bank = CalibrationRefBank(
            captions=[""] * n_ref,
            patch_q=torch.from_numpy(p_q),
            patch_scale=torch.from_numpy(p_s),
            patch_valid_len=torch.full((n_ref,), 196, dtype=torch.int32),
            cls_q=torch.from_numpy(cls_q),
            cls_scale=torch.from_numpy(cls_s),
            cls_valid_len=torch.ones(n_ref, dtype=torch.int32),
            min_neg_samples=100,
        )
        v1 = torch.zeros(d); v1[1] = 1.0
        v2 = torch.zeros(d); v2[3] = 1.0
        mu1, _, _ = bank.compute_cls_stats("boxing", v1)
        mu2, _, _ = bank.compute_cls_stats("boxing", v2)
        self.assertGreater(abs(mu1 - mu2), 0.1)
        null1 = bank.compute_patch_frame_max_null("boxing", v1, use_naclip=True)
        null2 = bank.compute_patch_frame_max_null("boxing", v2, use_naclip=True)
        self.assertGreater(abs(float(null1.mean()) - float(null2.mean())), 0.1)

        # 3. Strict concept guard & batch-single equivalence across multi-anchor + H_k=[] Fisher dual-scale
        class MultiDummyExtractor:
            device = torch.device("cpu")
            def encode_text(self, texts):
                out = []
                for t in texts:
                    vec = torch.zeros(d)
                    tl = t.lower()
                    if "woman" in tl:
                        vec[2] = 1.0
                    elif "man" in tl:
                        vec[4] = 1.0
                    elif "hat" in tl or "smiling" in tl:
                        vec[1] = 1.0
                    else:
                        vec[0] = 1.0
                    out.append(vec)
                return torch.stack(out, dim=0)

        cfg = MACEConfig(device="cpu", use_fp16=False)
        pipe = MACEVRPipeline(cfg, MultiDummyExtractor(), bank)

        p_conc = ParsedQuery(
            raw_query="No instrument, crafting",
            A="crafting",
            constraints=[NegationConstraint(B_k="instrument", E_lex=["instrument", "tool"])],
        )
        _, _, c_vecs_conc = pipe._prepare_query_vectors(p_conc)
        self.assertEqual(c_vecs_conc[0]["eval_lex"], ["instrument"])

        p_morph = ParsedQuery(
            raw_query="A bareheaded man",
            A="a man",
            constraints=[NegationConstraint(B_k="bareheaded", E_lex=["hat", "cap", "helmet", "hood"], H_k=["man"])],
        )
        _, _, c_vecs_morph = pipe._prepare_query_vectors(p_morph)
        self.assertEqual(len(c_vecs_morph[0]["eval_lex"]), 4)

        f0 = FrameItem(
            video_id="va", frame_idx=0, timestamp=0.5,
            cls_feats=F.normalize(torch.tensor([[1.0] + [0.0]*(d-1)]), dim=-1),
            patch_feats=F.normalize(torch.randn(1, 14, 14, d) * 0.05 + torch.eye(d)[0], dim=-1),
            vor_mask=vor,
        )
        f1 = FrameItem(
            video_id="vb", frame_idx=0, timestamp=1.0,
            cls_feats=F.normalize(torch.tensor([[0.6, 0.8] + [0.0]*(d-2)]), dim=-1),
            patch_feats=F.normalize(torch.zeros(1, 14, 14, d) + torch.eye(d)[1] + 0.5*torch.eye(d)[2], dim=-1),
            vor_mask=vor,
        )
        p_multi_h = ParsedQuery(
            raw_query="A woman and man talking, no one smiling",
            A="A woman and man talking",
            constraints=[NegationConstraint(B_k="smiling", E_lex=["smiling", "laughing"], H_k=["woman", "man"], rel_k="intrinsic_attr")],
        )
        for p_test in [p_conc, p_multi_h]:
            ea, ast_, cvs = pipe._prepare_query_vectors(p_test)
            bsc, bvt, bpa, bza = pipe.score_frames_stage2_batch([0, 1], [f0, f1], p_test, ea, ast_, cvs, batch_size=2)
            for idx_f, fr in enumerate([f0, f1]):
                ssc, svt, spa, sza = pipe.score_single_frame_stage2(fr, p_test, ea, ast_, cvs)
                self.assertAlmostEqual(bsc[idx_f], ssc, places=4)
                self.assertAlmostEqual(bvt[idx_f], svt, places=4)
                self.assertAlmostEqual(bpa[idx_f], spa, places=4)
                self.assertAlmostEqual(bza[idx_f], sza, places=4)

    def test_v16_stage1_lb_static_fallback(self):
        from method.config import NegationConstraint, ParsedQuery
        from method.scoring_pipeline import stage1_rank_frames

        d = 16
        e_A = torch.zeros(d); e_A[0] = 1.0
        e_B = torch.zeros(d); e_B[1] = 1.0
        cls_feats = [F.normalize(torch.tensor([[0.8, 0.6] + [0.0] * (d - 2)]), dim=-1)]
        c_vecs = [
            {
                "r_vecs": [e_B],
                "cls_stats": [(0.0, 0.1)],
                "lb_vecs": [],
                "lb_stats": [],
            }
        ]
        for scope in ("micro_temporal", "hybrid_AND"):
            pq = ParsedQuery(
                raw_query=f"A man, no running ({scope})",
                A="a man",
                constraints=[NegationConstraint(B_k="running", scope_k=scope)],
            )
            # v15 default produces -1e4 sentinel when lb_feats_all is None
            cfg_v15 = MACEConfig(device="cpu", use_fp16=False, stage1_lb_static_fallback=False)
            _, zk_v15, _ = stage1_rank_frames(cls_feats, None, pq, e_A, c_vecs, cfg_v15)
            self.assertLessEqual(float(zk_v15[0, 0]), -1e3)

            # v16 fallback produces finite non--1e4 Z-score from static CLIP [CLS]
            cfg_v16 = MACEConfig(device="cpu", use_fp16=False, stage1_lb_static_fallback=True)
            _, zk_v16, _ = stage1_rank_frames(cls_feats, None, pq, e_A, c_vecs, cfg_v16)
            self.assertTrue(np.isfinite(zk_v16[0, 0]))
            self.assertAlmostEqual(float(zk_v16[0, 0]), 6.0, places=4)

    def test_v16_probit_reflect_monotonic_and_scale(self):
        from method.scoring_pipeline import probit_from_p

        ps = [0.001, 0.005, 0.02, 0.03, 0.031, 0.10, 0.50, 0.90]
        zs = [probit_from_p(p) for p in ps]
        # Strictly decreasing in p
        for i in range(len(zs) - 1):
            self.assertGreater(zs[i], zs[i + 1])
        # Key reference landmarks
        self.assertAlmostEqual(probit_from_p(0.001), 3.0902, places=3)
        self.assertAlmostEqual(probit_from_p(0.50), 0.0, places=5)
        self.assertAlmostEqual(probit_from_p(0.90), -1.2816, places=3)
        # Continuous across tau_p (no cliff between 0.03 and 0.031)
        self.assertLess(abs(probit_from_p(0.03) - probit_from_p(0.031)), 0.05)

        # Clean pure-negation (p~0.5) outscores violated (p~0.005) on 0.20*z scale
        z0 = 2.0
        s_clean = 0.20 * max(-5.0, min(5.0, z0 - probit_from_p(0.50)))
        s_viol = 0.20 * max(-5.0, min(5.0, z0 - probit_from_p(0.005)))
        self.assertAlmostEqual(s_clean, 0.40, places=4)
        self.assertGreater(s_clean, s_viol)
        self.assertLess(s_viol, 0.0)

    def test_v16_fisher_dual_scale_exact(self):
        import math
        from method.scoring_pipeline import combine_dual_scale_p, combine_dual_scale_p_batch

        p_f, p_min_f = combine_dual_scale_p(0.1, 0.1, 1000, 1000, l_k=1, mode="fisher")
        expected = 0.01 * (1.0 - math.log(0.01))
        self.assertAlmostEqual(p_f, expected, places=6)
        self.assertAlmostEqual(p_f, 0.0560517, places=5)

        # Exact match with batched tensor helper
        p_fb, p_min_fb = combine_dual_scale_p_batch(
            torch.tensor([0.1, 0.5]), torch.tensor([0.1, 0.2]), 1000, 1000, l_k=1, mode="fisher"
        )
        self.assertAlmostEqual(float(p_fb[0].item()), p_f, places=6)
        self.assertAlmostEqual(p_min_fb, p_min_f, places=8)
        p_f2, _ = combine_dual_scale_p(0.5, 0.2, 1000, 1000, l_k=1, mode="fisher")
        self.assertAlmostEqual(float(p_fb[1].item()), p_f2, places=6)

        # geom_mean preserves exact v15 sqrt(p1*p2)
        p_g, _ = combine_dual_scale_p(0.04, 0.25, 1000, 1000, l_k=1, mode="geom_mean")
        self.assertAlmostEqual(p_g, 0.10, places=6)

        # patch_only ignores p_cls
        p_po, p_min_po = combine_dual_scale_p(0.07, 0.99, 1000, 1000, l_k=2, mode="patch_only")
        self.assertAlmostEqual(p_po, 0.14, places=6)
        self.assertAlmostEqual(p_min_po, 2.0 / 1001.0, places=6)

    def test_v16_hybrid_sigmoid_bonus_and_forall_weight(self):
        import math
        from method.scoring_pipeline import aggregate_video_score

        # forall_v_max_weight interpolates smoothly between 0.2 and 1.0
        s_w02 = aggregate_video_score([1.0, 1.0], [1.0, 0.0], True, mode="forall", lambda_penalty=0.5, forall_v_max_weight=0.2)
        s_w05 = aggregate_video_score([1.0, 1.0], [1.0, 0.0], True, mode="forall", lambda_penalty=0.5, forall_v_max_weight=0.5)
        s_w10 = aggregate_video_score([1.0, 1.0], [1.0, 0.0], True, mode="forall", lambda_penalty=0.5, forall_v_max_weight=1.0)
        self.assertAlmostEqual(s_w02, 0.90, places=5)
        self.assertAlmostEqual(s_w05, 0.75, places=5)
        self.assertAlmostEqual(s_w10, 0.50, places=5)
        self.assertGreater(s_w02, s_w05)
        self.assertGreater(s_w05, s_w10)

        # Hybrid sigmoid bonus rewards high z_A clean video, suppresses when z_A is low,
        # and NEVER suppresses violation penalty when v_agg is high
        def calc_bonus(z_a: float, z_ev: float, bonus: float = 0.08, z0: float = 2.0) -> float:
            g_a = 1.0 / (1.0 + math.exp(-(z_a - 1.0)))
            margin = max(0.0, min(1.0, (z0 - z_ev) / z0))
            return bonus * g_a * margin

        b_high_clean = calc_bonus(z_a=3.0, z_ev=0.0)
        b_low_clean = calc_bonus(z_a=-1.0, z_ev=0.0)
        b_high_viol = calc_bonus(z_a=3.0, z_ev=2.5)
        self.assertGreater(b_high_clean, 0.06)
        self.assertLess(b_low_clean, 0.015)
        self.assertAlmostEqual(b_high_viol, 0.0, places=6)

        sc_clean = aggregate_video_score([0.6, 0.6], [0.0, 0.0], True, mode="forall", lambda_penalty=0.55, forall_v_max_weight=0.5, hybrid_bonus=b_high_clean)
        sc_viol = aggregate_video_score([0.6, 0.6], [0.9, 0.9], True, mode="forall", lambda_penalty=0.55, forall_v_max_weight=0.5, hybrid_bonus=b_high_viol)
        self.assertGreater(sc_clean - sc_viol, 0.55)

        # Pure negation override uses forall_v_max_weight smoothly instead of hard max_t
        pn_override = aggregate_video_score([0.0, 0.0], [1.0, 0.0], False, mode="forall", lambda_penalty=0.5, forall_v_max_weight=0.5, s_neg_only_override=0.4)
        self.assertAlmostEqual(pn_override, 0.4 - 0.5 * 0.5, places=5)

    def test_v16_single_frame_batch_equivalence(self):
        from method.calibration_bank import CalibrationRefBank, quantize_int8
        from method.config import NegationConstraint, ParsedQuery
        from method.pipeline import FrameItem, MACEVRPipeline

        d = 64
        n_ref = 110
        rng = np.random.RandomState(23)
        cls_raw = rng.randn(n_ref, 1, d).astype(np.float32) * 0.1
        cls_raw /= np.linalg.norm(cls_raw, axis=-1, keepdims=True)
        cls_q, cls_s = quantize_int8(cls_raw)

        patch_raw = rng.randn(n_ref, 196, d).astype(np.float32) * 0.1
        patch_raw /= np.linalg.norm(patch_raw, axis=-1, keepdims=True)
        p_q, p_s = quantize_int8(patch_raw)

        bank = CalibrationRefBank(
            captions=[""] * n_ref,
            patch_q=torch.from_numpy(p_q),
            patch_scale=torch.from_numpy(p_s),
            patch_valid_len=torch.full((n_ref,), 196, dtype=torch.int32),
            cls_q=torch.from_numpy(cls_q),
            cls_scale=torch.from_numpy(cls_s),
            cls_valid_len=torch.ones(n_ref, dtype=torch.int32),
            min_neg_samples=100,
        )

        class DummyExt:
            device = torch.device("cpu")
            def encode_text(self, texts):
                out = []
                for t in texts:
                    v = torch.zeros(d)
                    tl = t.lower()
                    if "man" in tl:
                        v[2] = 1.0
                    elif "hat" in tl:
                        v[1] = 1.0
                    else:
                        v[0] = 1.0
                    out.append(v)
                return torch.stack(out, dim=0)

        cfg = MACEConfig(
            device="cpu",
            use_fp16=False,
            stage1_lb_static_fallback=True,
            stage1_prompt_fusion=True,
            single_mad_eps=True,
            dual_scale_mode="fisher",
            forall_v_max_weight=0.50,
            neg_only_mode="probit_reflect",
            neg_only_z0=2.0,
            hybrid_absence_bonus=0.08,
            tau_p=0.040,
            lambda_penalty=0.55,
        )
        pipe = MACEVRPipeline(cfg, DummyExt(), bank)
        vor = np.ones((1, 14, 14), dtype=bool)
        torch.manual_seed(7)
        f0 = FrameItem(
            video_id="va", frame_idx=0, timestamp=0.5,
            cls_feats=F.normalize(torch.tensor([[0.9, 0.2] + [0.0] * (d - 2)]), dim=-1),
            patch_feats=F.normalize(torch.randn(1, 14, 14, d) * 0.05 + torch.eye(d)[0], dim=-1),
            vor_mask=vor,
        )
        f1 = FrameItem(
            video_id="vb", frame_idx=0, timestamp=1.0,
            cls_feats=F.normalize(torch.tensor([[0.2, 0.9] + [0.0] * (d - 2)]), dim=-1),
            patch_feats=F.normalize(torch.zeros(1, 14, 14, d) + torch.eye(d)[1] + 0.4 * torch.eye(d)[2], dim=-1),
            vor_mask=vor,
        )

        queries = [
            ParsedQuery(raw_query="No hat", A="", constraints=[NegationConstraint(B_k="hat")]),
            ParsedQuery(
                raw_query="A man without a hat",
                A="a man",
                constraints=[NegationConstraint(B_k="hat", H_k=["man"], rel_k="co_object")],
            ),
            ParsedQuery(raw_query="No hat globally", A="", constraints=[NegationConstraint(B_k="hat", rel_k="global")]),
        ]
        for pq in queries:
            ea, ast_, cvs = pipe._prepare_query_vectors(pq)
            bsc, bvt, bpa, bza, bmp = pipe.score_frames_stage2_batch_detailed(
                [0, 1], [f0, f1], pq, ea, ast_, cvs, batch_size=2
            )
            for idx_f, fr in enumerate([f0, f1]):
                ssc, svt, spa, sza = pipe.score_single_frame_stage2(fr, pq, ea, ast_, cvs)
                self.assertAlmostEqual(bsc[idx_f], ssc, places=4)
                self.assertAlmostEqual(bvt[idx_f], svt, places=4)
                self.assertAlmostEqual(bpa[idx_f], spa, places=4)
                self.assertAlmostEqual(bza[idx_f], sza, places=4)
                self.assertGreaterEqual(bmp[idx_f], 0.0)
                self.assertLessEqual(bmp[idx_f], 1.0)

    def test_v16_final_blom_null_mean(self):
        from method.scoring_pipeline import expected_top2_mean_blend_null

        m1 = expected_top2_mean_blend_null(1)
        m4 = expected_top2_mean_blend_null(4)
        m12 = expected_top2_mean_blend_null(12)
        m16 = expected_top2_mean_blend_null(16)
        self.assertEqual(m1, 0.0)
        self.assertGreaterEqual(m4, 0.30)
        self.assertLessEqual(m4, 0.37)
        self.assertGreaterEqual(m12, 0.65)
        self.assertLessEqual(m12, 0.72)
        self.assertLess(m1, m4)
        self.assertLess(m4, m12)
        self.assertLess(m12, m16)

    def test_v16_final_probit_reflect_centered_zero_bias(self):
        from method.scoring_pipeline import expected_top2_mean_blend_null, probit_from_p

        # Uniform quantiles p_i = (i + 0.5) / 12 represent an exact H0 clean 12-frame sample
        ps = [(i + 0.5) / 12.0 for i in range(12)]
        zevs = [probit_from_p(p) for p in ps]
        top2 = sorted(zevs, reverse=True)[:2]
        z_ev_vid = 0.5 * (sum(top2) / len(top2)) + 0.5 * (sum(zevs) / len(zevs))
        mu12 = expected_top2_mean_blend_null(12)
        self.assertLess(abs(z_ev_vid - mu12), 0.15)
        # Single-image COCO (T=1) has zero shift
        self.assertEqual(expected_top2_mean_blend_null(1), 0.0)

    def test_v16_final_retrieval_rank_fusion_and_single_video_continuity(self):
        from method.calibration_bank import CalibrationRefBank, quantize_int8
        from method.pipeline import FrameItem, MACEVRPipeline

        d = 32
        n_ref = 110
        rng = np.random.RandomState(31)
        cls_raw = rng.randn(n_ref, 1, d).astype(np.float32) * 0.1
        cls_raw /= np.linalg.norm(cls_raw, axis=-1, keepdims=True)
        cls_q, cls_s = quantize_int8(cls_raw)
        patch_raw = rng.randn(n_ref, 196, d).astype(np.float32) * 0.1
        patch_raw /= np.linalg.norm(patch_raw, axis=-1, keepdims=True)
        p_q, p_s = quantize_int8(patch_raw)

        bank = CalibrationRefBank(
            captions=[""] * n_ref,
            patch_q=torch.from_numpy(p_q),
            patch_scale=torch.from_numpy(p_s),
            patch_valid_len=torch.full((n_ref,), 196, dtype=torch.int32),
            cls_q=torch.from_numpy(cls_q),
            cls_scale=torch.from_numpy(cls_s),
            cls_valid_len=torch.ones(n_ref, dtype=torch.int32),
            min_neg_samples=100,
        )

        e_A = torch.zeros(d); e_A[0] = 1.0
        e_A2 = F.normalize(torch.tensor([0.9, 0.0, 0.4] + [0.0] * (d - 3)), dim=0)
        e_B = torch.zeros(d); e_B[1] = 1.0

        class DualViewExt:
            device = torch.device("cpu")
            def encode_text(self, texts):
                out = []
                for t in texts:
                    tl = t.lower()
                    if "hat" in tl:
                        out.append(e_B)
                    elif tl.startswith("a photo of"):
                        out.append(e_A2)
                    else:
                        out.append(e_A)
                return torch.stack(out, dim=0)

        vor = np.ones((1, 14, 14), dtype=bool)
        f_gt = FrameItem(
            video_id="gt", frame_idx=0, timestamp=0.5,
            cls_feats=F.normalize(torch.tensor([[0.95, 0.0, 0.2] + [0.0] * (d - 3)]), dim=-1),
            patch_feats=F.normalize(torch.zeros(1, 14, 14, d) + torch.eye(d)[0], dim=-1),
            vor_mask=vor,
        )
        f_mid = FrameItem(
            video_id="mid", frame_idx=0, timestamp=0.5,
            cls_feats=F.normalize(torch.tensor([[0.5, 0.0, 0.1, 0.8] + [0.0] * (d - 4)]), dim=-1),
            patch_feats=F.normalize(torch.zeros(1, 14, 14, d) + torch.eye(d)[0], dim=-1),
            vor_mask=vor,
        )
        f_bad = FrameItem(
            video_id="bad", frame_idx=0, timestamp=0.5,
            cls_feats=F.normalize(torch.tensor([[0.7, 0.7, 0.0] + [0.0] * (d - 3)]), dim=-1),
            patch_feats=F.normalize(torch.zeros(1, 14, 14, d) + torch.eye(d)[1], dim=-1),
            vor_mask=vor,
        )

        cfg = MACEConfig.v16_final(device="cpu", use_fp16=False)
        pipe = MACEVRPipeline(cfg, DualViewExt(), bank)

        # Multi-video input produces rank-fused ordering with gt at rank 1
        res_multi = pipe.retrieve_videos("A man walking, without a hat", [f_gt, f_mid, f_bad], mode="forall")
        self.assertEqual(res_multi["ranked_videos"][0][0], "gt")

        # Single-video MCQ input returns continuous calibrated scalar (NOT negative rank -1.0)
        res_gt = pipe.retrieve_videos("A man walking, without a hat", [f_gt], mode="forall")
        res_mid = pipe.retrieve_videos("A man walking, without a hat", [f_mid], mode="forall")
        sc_gt = res_gt["ranked_videos"][0][1]
        sc_mid = res_mid["ranked_videos"][0][1]
        self.assertNotAlmostEqual(sc_gt, -1.0, places=3)
        self.assertGreater(sc_gt, sc_mid)

    def test_v16_final_score_mcq_options_both_modes(self):
        from method.calibration_bank import CalibrationRefBank, quantize_int8
        from method.config import infer_patch_grid_size
        from method.pipeline import FrameItem, MACEVRPipeline

        # Verify MACEConfig.v16_final() preset & infer_patch_grid_size
        self.assertEqual(infer_patch_grid_size("ViT-B-32"), 7)
        self.assertEqual(infer_patch_grid_size("ViT-B-16"), 14)
        self.assertEqual(infer_patch_grid_size("ViT-L-14"), 16)
        cfg_l14 = MACEConfig.v16_final(clip_model_name="ViT-L-14", device="cpu", use_fp16=False)
        self.assertEqual(cfg_l14.patch_grid_size, 16)
        self.assertEqual(cfg_l14.alpha_steer, 0.0)
        self.assertEqual(cfg_l14.neg_only_mode, "probit_reflect_centered")
        self.assertTrue(cfg_l14.retrieval_rank_fusion)
        self.assertTrue(cfg_l14.prompt_z_fusion)

        # Verify MACEConfig() defaults remain 100% canonical v15
        cfg_v15 = MACEConfig()
        self.assertEqual(cfg_v15.alpha_steer, 0.008)
        self.assertEqual(cfg_v15.neg_only_mode, "v15_min_p")
        self.assertFalse(cfg_v15.retrieval_rank_fusion)
        self.assertFalse(cfg_v15.prompt_z_fusion)

        d = 32
        n_ref = 110
        rng = np.random.RandomState(41)
        cls_raw = rng.randn(n_ref, 1, d).astype(np.float32) * 0.1
        cls_raw /= np.linalg.norm(cls_raw, axis=-1, keepdims=True)
        cls_q, cls_s = quantize_int8(cls_raw)
        patch_raw = rng.randn(n_ref, 196, d).astype(np.float32) * 0.1
        patch_raw /= np.linalg.norm(patch_raw, axis=-1, keepdims=True)
        p_q, p_s = quantize_int8(patch_raw)
        bank = CalibrationRefBank(
            captions=[""] * n_ref,
            patch_q=torch.from_numpy(p_q),
            patch_scale=torch.from_numpy(p_s),
            patch_valid_len=torch.full((n_ref,), 196, dtype=torch.int32),
            cls_q=torch.from_numpy(cls_q),
            cls_scale=torch.from_numpy(cls_s),
            cls_valid_len=torch.ones(n_ref, dtype=torch.int32),
            min_neg_samples=100,
        )

        class OptExt:
            device = torch.device("cpu")
            def encode_text(self, texts):
                out = []
                for t in texts:
                    v = torch.zeros(d)
                    tl = t.lower()
                    if "cat" in tl:
                        v[1] = 1.0
                    elif "dog" in tl:
                        v[0] = 1.0
                    else:
                        v[2] = 1.0
                    out.append(v)
                return torch.stack(out, dim=0)

        cfg = MACEConfig.v16_final(device="cpu", use_fp16=False)
        pipe = MACEVRPipeline(cfg, OptExt(), bank)
        vor = np.ones((1, 14, 14), dtype=bool)
        img_single = [
            FrameItem(
                video_id="img0", frame_idx=0, timestamp=0.0,
                cls_feats=F.normalize(torch.eye(d)[0:1], dim=-1),
                patch_feats=F.normalize(torch.zeros(1, 14, 14, d) + torch.eye(d)[0], dim=-1),
                vor_mask=vor,
            )
        ]
        vid_multi = [
            FrameItem(
                video_id="vid0", frame_idx=k, timestamp=float(k),
                cls_feats=F.normalize(torch.eye(d)[0:1], dim=-1),
                patch_feats=F.normalize(torch.zeros(1, 14, 14, d) + torch.eye(d)[0], dim=-1),
                vor_mask=vor,
            )
            for k in range(4)
        ]
        opts = [
            "This image features a dog, with no cat.",
            "This image features a cat, with no dog.",
            "This image features a cat.",
            "This image does not feature a dog.",
        ]
        for frames_case in (img_single, vid_multi):
            out_ind = pipe.score_mcq_options(opts, frames_case, mcq_mode="independent")
            out_cond = pipe.score_mcq_options(opts, frames_case, mcq_mode="conditioned", conditioned_scope="all_options")
            self.assertEqual(len(out_ind["scores"]), 4)
            self.assertEqual(len(out_cond["scores"]), 4)
            self.assertEqual(int(np.argmax(out_ind["scores"])), 0)
            self.assertEqual(int(np.argmax(out_cond["scores"])), 0)
            self.assertFalse(out_cond["used_fallback"])

    def test_v16_final_multibackbone_grid_sizes(self):
        from method.calibration_bank import CalibrationRefBank, quantize_int8
        from method.pipeline import FrameItem, MACEVRPipeline

        for model_name, grid, dim in [
            ("ViT-B-32", 7, 512),
            ("ViT-B-16", 14, 512),
            ("ViT-L-14", 16, 768),
        ]:
            n_patch = grid * grid
            n_ref = 105
            rng = np.random.RandomState(51 + grid)
            cls_raw = rng.randn(n_ref, 1, dim).astype(np.float32) * 0.05
            cls_raw /= np.linalg.norm(cls_raw, axis=-1, keepdims=True)
            cls_q, cls_s = quantize_int8(cls_raw)
            patch_raw = rng.randn(n_ref, n_patch, dim).astype(np.float32) * 0.05
            patch_raw /= np.linalg.norm(patch_raw, axis=-1, keepdims=True)
            p_q, p_s = quantize_int8(patch_raw)
            bank = CalibrationRefBank(
                captions=[""] * n_ref,
                patch_q=torch.from_numpy(p_q),
                patch_scale=torch.from_numpy(p_s),
                patch_valid_len=torch.full((n_ref,), n_patch, dtype=torch.int32),
                cls_q=torch.from_numpy(cls_q),
                cls_scale=torch.from_numpy(cls_s),
                cls_valid_len=torch.ones(n_ref, dtype=torch.int32),
                min_neg_samples=100,
                patch_grid_size=grid,
            )

            class BBExt:
                device = torch.device("cpu")
                def __init__(self, d_out: int) -> None:
                    self._d = d_out
                def encode_text(self, texts):
                    out = []
                    for t in texts:
                        v = torch.zeros(self._d)
                        v[1 if "hat" in t.lower() else 0] = 1.0
                        out.append(v)
                    return torch.stack(out, dim=0)

            cfg = MACEConfig.v16_final(clip_model_name=model_name, device="cpu", use_fp16=False)
            self.assertEqual(cfg.patch_grid_size, grid)
            pipe = MACEVRPipeline(cfg, BBExt(dim), bank)
            vor = np.ones((1, grid, grid), dtype=bool)
            e0 = torch.zeros(dim); e0[0] = 1.0
            e1 = torch.zeros(dim); e1[1] = 1.0
            fr_gt = FrameItem(
                video_id=f"gt_{grid}", frame_idx=0, timestamp=0.0,
                cls_feats=e0.unsqueeze(0),
                patch_feats=torch.zeros(1, grid, grid, dim) + e0,
                vor_mask=vor,
            )
            fr_bad = FrameItem(
                video_id=f"bad_{grid}", frame_idx=0, timestamp=0.0,
                cls_feats=F.normalize(0.7 * e0 + 0.7 * e1, dim=0).unsqueeze(0),
                patch_feats=torch.zeros(1, grid, grid, dim) + e1,
                vor_mask=vor,
            )
            res = pipe.retrieve_videos("A person, without a hat", [fr_gt, fr_bad], mode="forall")
            self.assertEqual(res["ranked_videos"][0][0], f"gt_{grid}")


if __name__ == "__main__":
    unittest.main()
