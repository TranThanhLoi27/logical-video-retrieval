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


if __name__ == "__main__":
    unittest.main()
