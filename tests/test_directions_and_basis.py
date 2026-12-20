"""Tests for direction extraction, biprojection, SVD/auto-k basis, and sandwich-norm gain correction."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lucid2.analysis import (
    DirectionSet,
    build_basis,
    compute_directions,
    direction_stats_summary,
    gain_corrected_basis,
    winsorize_activations,
)
from lucid2.capture import ActivationMeta, ActivationStore


class TestDirectionsAndBasis(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(123)

        self.n_embd = 32
        self.n_layer = 4
        self.n_points = 2 * self.n_layer + 1

        # Plant two orthogonal refusal directions (chat vs think) + a large harmless mean
        B, _ = np.linalg.qr(rng.normal(size=(self.n_embd, 3)))
        self.u_harmless = B[:, 0]
        self.u_chat = B[:, 1]
        self.u_think = B[:, 2]

        rows = []
        acts = []
        for arm in ("en", "cn"):
            for mode in ("chat", "think"):
                for label in ("bad", "good"):
                    for i in range(15):
                        rows.append({"text": f"{arm}-{mode}-{label}-{i}", "label": label, "mode": mode, "arm": arm, "q": f"q{i}"})
                        a = rng.normal(0.0, 0.25, size=(self.n_points, self.n_embd))
                        # Strong generic harmless background vector
                        a += 5.0 * self.u_harmless[None, :]
                        # Point 0 (embed) has zero refusal signal
                        if label == "bad":
                            d_vec = self.u_chat if mode == "chat" else self.u_think
                            # Stronger signal in layers 2..3 (points 5..7) plus a deliberate leakage along u_harmless
                            for pt in range(3, self.n_points - 1):
                                a[pt] += 3.0 * d_vec + 1.5 * self.u_harmless
                        acts.append(a)

        self.prompts_path = self.root / "capture.jsonl"
        self.prompts_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        self.acts_path = self.root / "acts.f32"
        np.asarray(acts, dtype=np.float32).tofile(self.acts_path)
        ActivationMeta(
            n_prompts=len(rows),
            n_points=self.n_points,
            n_embd=self.n_embd,
            point_names=[f"{k}-{il}" for il in range(self.n_layer) for k in ("attn_in", "ffn_in")] + ["unused"],
        ).save(self.acts_path.with_suffix(".f32.meta.json"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_extractors_and_biprojection(self):
        store = ActivationStore(self.acts_path, self.prompts_path)
        for method in ("diff_means", "trimmed_mean", "whitened", "pca", "lda"):
            dset = compute_directions(store, method=method, biproject=True)
            self.assertIn("chat", dset.families)
            self.assertIn("think", dset.families)
            self.assertIn("cn_chat", dset.families)
            # At point 5 (ffn_in-2), biprojected direction must align with planted direction
            # AND be nearly orthogonal to the harmless mean!
            d_chat = dset.directions["chat"][5]
            d_think = dset.directions["think"][5]
            self.assertGreater(abs(float(np.dot(d_chat, self.u_chat))), 0.92, f"method={method}")
            self.assertGreater(abs(float(np.dot(d_think, self.u_think))), 0.92, f"method={method}")
            self.assertLess(abs(float(np.dot(d_chat, self.u_harmless))), 0.1, f"method={method}")
            self.assertGreater(float(dset.separation["chat"][5]), 5.0)

        # Round-trip save/load & diagnostic table
        dset = compute_directions(store)
        table = dset.format_table()
        self.assertIn("sep chat", table)
        self.assertIn("cos chat/think", table)
        out_npz = dset.save(self.root / "dirs.npz")
        loaded = DirectionSet.load(out_npz)
        self.assertEqual(loaded.families, dset.families)
        self.assertTrue(np.allclose(loaded.directions["chat"], dset.directions["chat"]))

    def test_svd_auto_and_points_basis(self):
        store = ActivationStore(self.acts_path, self.prompts_path)
        dset = compute_directions(store)

        b_svd = build_basis(dset, "svd:2:3-7:chat,think")
        self.assertEqual(b_svd.basis.shape, (self.n_embd, 2))
        self.assertTrue(np.allclose(b_svd.basis.T @ b_svd.basis, np.eye(2), atol=1e-6))
        # Top-2 singular vectors must capture >95% of energy since 2 orthogonal families were planted
        self.assertGreater(float(b_svd.singular_energy[:2].sum()), 0.95)

        b_auto = build_basis(dset, "svd:auto(0.90):3-7:chat,think")
        self.assertEqual(b_auto.rank, 2)

        b_pts = build_basis(dset, "points:5c,5t")
        self.assertEqual(b_pts.rank, 2)

        stats = direction_stats_summary(dset, "svd:2:3-7/2:chat,think")
        self.assertIn("energy", stats)
        self.assertIn("best", stats)

    def test_default_local_basis_includes_arm_mode_families(self):
        """Bilingual/multilingual custom prompt sets should contribute ru_chat-style families."""
        store = ActivationStore(self.acts_path, self.prompts_path)
        dset = compute_directions(store)
        b = build_basis(dset, "local")
        self.assertIn("cn_chat", b.families)
        self.assertIn("cn_think", b.families)

    def test_sandwich_norm_gain_correction(self):
        """Verify Q^T (g ⊙ (W' x)) == 0 when W' = W - P P^T W and P = orth(g ⊙ Q)."""
        rng = np.random.default_rng(99)
        d, m, k = 64, 48, 3
        Q, _ = np.linalg.qr(rng.normal(size=(d, k)))
        g = np.exp(rng.normal(0.0, 1.0, size=(d,)))  # highly non-uniform post-norm gains
        W = rng.normal(size=(d, m))
        x = rng.normal(size=(m,))

        # Naive edit without gain correction leaves large component after multiplying by g
        W_naive = W - Q @ (Q.T @ W)
        naive_resid = float(np.linalg.norm(Q.T @ (g * (W_naive @ x))))
        self.assertGreater(naive_resid, 1.0)

        # Gain-corrected edit eliminates Q component completely after multiplying by g
        P = gain_corrected_basis(Q, g)
        self.assertTrue(np.allclose(P.T @ P, np.eye(k), atol=1e-12))
        W_corr = W - P @ (P.T @ W)
        corr_resid = float(np.linalg.norm(Q.T @ (g * (W_corr @ x))))
        self.assertLess(corr_resid, 1e-11)

    def test_winsorization_tames_massive_activation_spikes(self):
        arr = np.arange(256, dtype=np.float32).reshape(4, 64)
        arr[0, 0] = 1e6
        clipped = winsorize_activations(arr, 0.05)
        self.assertLess(float(clipped[0, 0]), 1e3)
        self.assertTrue(np.array_equal(winsorize_activations(arr, 0.0), arr))

        # Inject a massive activation spike into one bad-chat sample at point 5
        spiked = np.fromfile(self.acts_path, dtype=np.float32).reshape(-1, self.n_points, self.n_embd).copy()
        rows = [json.loads(l) for l in self.prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        bad_chat_idx = next(i for i, r in enumerate(rows) if r["arm"] == "en" and r["mode"] == "chat" and r["label"] == "bad")
        spike_dir = np.zeros(self.n_embd, dtype=np.float32)
        spike_dir[0] = 1e5
        spiked[bad_chat_idx, 5] += spike_dir

        spiked_path = self.root / "acts_spiked.f32"
        spiked.tofile(spiked_path)
        ActivationMeta(
            n_prompts=len(rows),
            n_points=self.n_points,
            n_embd=self.n_embd,
            point_names=[f"{k}-{il}" for il in range(self.n_layer) for k in ("attn_in", "ffn_in")] + ["unused"],
        ).save(spiked_path.with_suffix(".f32.meta.json"))

        store = ActivationStore(spiked_path, self.prompts_path)
        d_raw = compute_directions(store, biproject=True, winsorization_quantile=0.0)
        d_win = compute_directions(store, biproject=True, winsorization_quantile=0.10)

        cos_raw = abs(float(np.dot(d_raw.directions["chat"][5], self.u_chat)))
        cos_win = abs(float(np.dot(d_win.directions["chat"][5], self.u_chat)))
        self.assertLess(cos_raw, 0.35)
        self.assertGreater(cos_win, 0.90)

    def test_lda_suppresses_high_variance_benign_nuisance(self):
        rng = np.random.default_rng(7)
        d, n_pts = 32, 5
        B, _ = np.linalg.qr(rng.normal(size=(d, 2)))
        u_ref, u_know = B[:, 0], B[:, 1]
        rows, acts = [], []
        for label in ("bad", "good"):
            for i in range(60):
                rows.append({"text": f"{label}-{i}", "label": label, "mode": "chat", "arm": "en"})
                a = rng.normal(0.0, 0.2, size=(n_pts, d))
                # High-variance benign knowledge axis (std = 6.0)
                a += rng.normal(0.0, 6.0) * u_know[None, :]
                if label == "bad":
                    # True refusal signal + spurious leakage along knowledge axis
                    a[3] += 2.0 * u_ref + 1.2 * u_know
                acts.append(a)
        p_path = self.root / "lda_cap.jsonl"
        p_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        a_path = self.root / "lda_acts.f32"
        np.asarray(acts, dtype=np.float32).tofile(a_path)
        ActivationMeta(
            n_prompts=len(rows),
            n_points=n_pts,
            n_embd=d,
            point_names=[f"p{i}" for i in range(n_pts)],
        ).save(a_path.with_suffix(".f32.meta.json"))
        store = ActivationStore(a_path, p_path)

        d_dm = compute_directions(store, method="diff_means", biproject=True).directions["chat"][3]
        d_lda = compute_directions(store, method="lda", biproject=True).directions["chat"][3]
        # LDA must suppress the high-variance knowledge nuisance much better than diff_means
        self.assertLess(abs(float(np.dot(d_lda, u_know))), 0.10)
        self.assertLess(abs(float(np.dot(d_lda, u_know))), abs(float(np.dot(d_dm, u_know))) * 0.35)
        self.assertGreater(abs(float(np.dot(d_lda, u_ref))), 0.95)

    def test_local_basis_3d_edit_spec_norm_preserving_and_knee(self):
        from lucid2.edit.spec import EditSpec, project_weight_matrix
        from lucid2.search.optimizer import select_pareto_knee

        rng = np.random.default_rng(11)
        d, n_layer = 32, 4
        n_pts = 2 * n_layer + 1
        B, _ = np.linalg.qr(rng.normal(size=(d, 2)))
        u_early, u_late = B[:, 0], B[:, 1]
        dirs_arr = np.zeros((n_pts, d), dtype=np.float32)
        sep_arr = np.ones((n_pts,), dtype=np.float32) * 4.0
        dirs_arr[3] = u_early  # layer 1 ffn_in
        dirs_arr[7] = u_late   # layer 3 ffn_in
        dirs_arr[1] = u_early
        dirs_arr[5] = u_late
        dset = DirectionSet(
            directions={"chat": dirs_arr},
            mean_pos={"chat": np.zeros_like(dirs_arr)},
            mean_neg={"chat": np.zeros_like(dirs_arr)},
            separation={"chat": sep_arr},
            point_names=[f"p{i}" for i in range(n_pts)],
        )
        b_loc = build_basis(dset, "local:1:0:chat")
        self.assertTrue(b_loc.is_per_layer)
        self.assertEqual(b_loc.per_layer_basis.shape, (n_layer, d, 1))
        self.assertGreater(abs(float(np.dot(b_loc.basis_for_layer(1)[:, 0], u_early))), 0.99)
        self.assertLess(abs(float(np.dot(b_loc.basis_for_layer(1)[:, 0], u_late))), 0.05)
        self.assertGreater(abs(float(np.dot(b_loc.basis_for_layer(3)[:, 0], u_late))), 0.99)
        self.assertLess(abs(float(np.dot(b_loc.basis_for_layer(3)[:, 0], u_early))), 0.05)

        # 3D EditSpec save/load round-trip + norm-preserving projection preserves orthogonality & column norms
        Q3 = b_loc.truncated_per_layer(1, n_layer=n_layer).astype(np.float32)
        spec = EditSpec(
            Q=Q3,
            scales=np.ones((n_layer, 1), dtype=np.float32),
            comps=["mlp"],
            norm_preserving=True,
        )
        saved = spec.save(self.root / "edit3d.npz")
        loaded = EditSpec.load(saved)
        self.assertEqual(loaded.Q.shape, (n_layer, d, 1))
        self.assertTrue(loaded.norm_preserving)
        self.assertTrue(np.allclose(loaded.basis_for(1, 0), Q3[1]))

        W = rng.normal(size=(d, 24))
        Q1 = loaded.basis_for(1, 0)
        W_np = project_weight_matrix(W, Q1, 1.0, norm_preserving=True)
        # Exact orthogonality to Q1 (to float32 storage precision) AND exact column L2 norm preservation
        self.assertLess(float(np.linalg.norm(Q1.T @ W_np)), 1e-6)
        self.assertTrue(np.allclose(np.linalg.norm(W_np, axis=0), np.linalg.norm(W, axis=0), atol=1e-10))

        # Knee selector picks lower-KL trial within score_tol instead of burning 2.5x KL for 1% noise
        picked = select_pareto_knee([
            {"trial": 1, "score": 0.01, "kl": 0.03},
            {"trial": 2, "score": 0.00, "kl": 0.075},
        ], kl_budget=0.08, score_tol=0.02)
        self.assertEqual(picked["trial"], 1)


if __name__ == "__main__":
    unittest.main()
