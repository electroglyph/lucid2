"""End-to-end tests for EditSpec, unified SafetensorsBaker (all formats), GGUF adapters, LoRA merge, and GGUF patching."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lucid2.config import BakeConfig, ComponentConfig, ModelConfig
from lucid2.edit import (
    E4M3_MAX,
    EditSpec,
    GGMLType,
    bake_safetensors,
    build_merged_lora,
    dequant_mxfp8,
    dequant_nvfp4,
    dequantize_gguf_tensor,
    e4m3_u8_to_f32,
    e8m0_u8_to_f32,
    f32_to_bf16_bytes,
    f32_to_e4m3_u8,
    f32_to_e8m0_u8,
    patch_gguf_shard,
    pow2_ceil,
    read_gguf_header,
    read_gguf_tensor_raw,
    read_safetensors_header,
    shards_for_edit,
    write_gguf,
    write_safetensors_file,
)
from lucid2.presets import inspect_gguf, inspect_safetensors_dir
from lucid2.search import build_rank1_adapters
from lucid2.analysis import DirectionSet


def _make_q8_0_bytes(W: np.ndarray) -> bytes:
    """Quantize float32 (..., rows, cols) with cols%32==0 into valid Q8_0 bytes."""
    flat = W.reshape(-1, 32).astype(np.float32)
    amax = np.abs(flat).max(axis=1, keepdims=True)
    d = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float16)
    df = d.astype(np.float32)
    qs = np.clip(np.rint(flat / df), -127, 127).astype(np.int8)
    blocks = np.concatenate([d.view(np.uint8).reshape(-1, 2), qs.view(np.uint8)], axis=1)
    return blocks.tobytes()


def _make_q4_0_bytes(W: np.ndarray) -> bytes:
    flat = W.reshape(-1, 32).astype(np.float32)
    amax = np.abs(flat).max(axis=1, keepdims=True)
    d = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float16)
    df = d.astype(np.float32)
    q = np.clip(np.rint(flat / df) + 8, 0, 15).astype(np.uint8)
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    return np.concatenate([d.view(np.uint8).reshape(-1, 2), packed], axis=1).tobytes()


def _make_q4_k_bytes(W: np.ndarray) -> bytes:
    """Create valid synthetic Q4_K blocks (256 elements = 144 bytes per block)."""
    flat = W.reshape(-1, 8, 32).astype(np.float32)
    n_blk = flat.shape[0]
    mins = np.maximum(-flat.min(axis=2), 0.0)
    spans = np.maximum(flat.max(axis=2) + mins, 1e-4)
    d = (spans.max(axis=1, keepdims=True) / (15.0 * 63.0)).astype(np.float16)
    dmin = (np.maximum(mins.max(axis=1, keepdims=True), 1e-4) / 63.0).astype(np.float16)
    df = np.maximum(d.astype(np.float32), 1e-6)
    dmf = np.maximum(dmin.astype(np.float32), 1e-6)

    sc = np.clip(np.rint((spans / 15.0) / df), 1, 63).astype(np.uint8)
    mn = np.clip(np.rint(mins / dmf), 0, 63).astype(np.uint8)

    # Pack 8 6-bit scales & mins into 12 bytes
    sc_bytes = np.zeros((n_blk, 12), dtype=np.uint8)
    sc_bytes[:, 0:4] = (sc[:, 0:4] & 0x3F) | ((sc[:, 4:8] >> 4) << 6)
    sc_bytes[:, 4:8] = (mn[:, 0:4] & 0x3F) | ((mn[:, 4:8] >> 4) << 6)
    sc_bytes[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)

    unit = (df * sc.astype(np.float32))[:, :, None]
    off = (dmf * mn.astype(np.float32))[:, :, None]
    codes = np.clip(np.rint((flat + off) / unit), 0, 15).astype(np.uint8)
    c4 = codes.reshape(n_blk, 4, 64)
    qs = (c4[:, :, :32] | (c4[:, :, 32:] << 4)).reshape(n_blk, 128)
    hdr = np.concatenate([d.view(np.uint8).reshape(n_blk, 2), dmin.view(np.uint8).reshape(n_blk, 2), sc_bytes], axis=1)
    return np.concatenate([hdr, qs], axis=1).tobytes()


class TestBakingAndGGUF(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(2026)

    def tearDown(self):
        self.tmp.cleanup()

    def test_edit_spec_roundtrip_and_fingerprint(self):
        Q, _ = np.linalg.qr(self.rng.normal(size=(32, 2)))
        scales = np.array([[0.0, 0.0], [1.2, 0.8]], dtype=np.float32)
        G = np.ones((2, 2, 32), dtype=np.float32) * 1.5
        spec = EditSpec(Q=Q.astype(np.float32), scales=scales, comps=["attn", "mlp"], G=G, trial=7, arch="hy_v4_flash")
        p = spec.save(self.root / "edit.npz")
        loaded = EditSpec.load(p)
        self.assertEqual(loaded.fingerprint(), spec.fingerprint())
        self.assertEqual(loaded.trial, 7)
        self.assertEqual(loaded.arch, "hy_v4_flash")
        self.assertTrue(np.allclose(loaded.G, G))

    def test_bake_bf16_and_fp8_float_and_ue8m0_and_consolidated(self):
        R, C = 64, 64
        Q, _ = np.linalg.qr(self.rng.normal(size=(R, 2)))
        G = np.exp(self.rng.normal(0.0, 0.3, size=(2, 2, R))).astype(np.float32)
        scales = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
        edit = EditSpec(Q=Q.astype(np.float32), scales=scales, comps=["attn", "mlp"], G=G)

        # 1. BF16 + FP8 float-scale HF checkpoint
        ckpt = self.root / "hf_mixed"
        ckpt.mkdir()
        W_attn = self.rng.normal(0.0, 0.5, size=(R, C)).astype(np.float32)
        W_mlp = self.rng.normal(0.0, 0.5, size=(R, C)).astype(np.float32)
        W_untouched = self.rng.normal(0.0, 0.5, size=(R, C)).astype(np.float32)

        S_mlp = np.full((2, 2), float(np.abs(W_mlp).max()) / E4M3_MAX * 1.2, dtype=np.float32)
        W_mlp_u8 = f32_to_e4m3_u8(W_mlp / np.repeat(np.repeat(S_mlp, 32, 0), 32, 1))

        untouched_bytes = f32_to_bf16_bytes(W_untouched)
        write_safetensors_file(ckpt / "model-00001.safetensors", {
            "model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), f32_to_bf16_bytes(W_attn)),
            "model.layers.0.mlp.shared_expert.down_proj.weight": ("F8_E4M3", (R, C), W_mlp_u8.tobytes()),
            "model.layers.0.mlp.shared_expert.down_proj.weight_scale_inv": ("F32", (2, 2), S_mlp.tobytes()),
            "model.layers.1.self_attn.o_proj.weight": ("BF16", (R, C), untouched_bytes),
        })
        (ckpt / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "model.layers.0.self_attn.o_proj.weight": "model-00001.safetensors",
                "model.layers.0.mlp.shared_expert.down_proj.weight": "model-00001.safetensors",
                "model.layers.0.mlp.shared_expert.down_proj.weight_scale_inv": "model-00001.safetensors",
                "model.layers.1.self_attn.o_proj.weight": "model-00001.safetensors",
            }
        }))

        # Verify auto-inspection works on safetensors dir
        insp = inspect_safetensors_dir(ckpt)
        self.assertEqual(insp.n_embd, R)
        self.assertEqual(insp.scale_suffix, "_scale_inv")
        self.assertEqual(shards_for_edit(ckpt, edit), ["model-00001.safetensors"])

        reports = bake_safetensors(ckpt, edit, bake_cfg=BakeConfig(rounding="diffuse", diffuse_lambda=100.0))
        self.assertEqual(len(reports), 2)
        for rep in reports:
            self.assertLess(rep.subspace_left, 0.015, rep.format_line())
            self.assertLess(rep.subspace_err, 0.015, rep.format_line())

        # Untouched layer 1 must remain bit-identical
        hdr, base = read_safetensors_header(ckpt / "model-00001.safetensors")
        with open(ckpt / "model-00001.safetensors", "rb") as f:
            a, b = hdr["model.layers.1.self_attn.o_proj.weight"]["data_offsets"]
            f.seek(base + a)
            self.assertEqual(f.read(b - a), untouched_bytes)

        # 2. Mistral consolidated FP8 + UE8M0 `.qscale_weight` sidecar layout
        mckpt = self.root / "mistral_cons"
        mckpt.mkdir()
        S_u8 = f32_to_e8m0_u8(np.full((2, 2), 0.02, dtype=np.float32))
        S_val = e8m0_u8_to_f32(S_u8)
        W_wo_u8 = f32_to_e4m3_u8(W_attn / np.repeat(np.repeat(S_val, 32, 0), 32, 1))
        write_safetensors_file(mckpt / "consolidated-00001.safetensors", {
            "layers.0.attention.wo.weight": ("F8_E4M3", (R, C), W_wo_u8.tobytes()),
            "layers.0.attention.wo.qscale_weight": ("U8", (2, 2), S_u8.tobytes()),
        })
        (mckpt / "consolidated.safetensors.index.json").write_text(json.dumps({
            "weight_map": {
                "layers.0.attention.wo.weight": "consolidated-00001.safetensors",
                "layers.0.attention.wo.qscale_weight": "consolidated-00001.safetensors",
            }
        }))
        edit_attn_only = EditSpec(Q=Q.astype(np.float32), scales=np.array([[1.0]], dtype=np.float32), comps=["attn"])
        minsp = inspect_safetensors_dir(mckpt)
        self.assertEqual(minsp.index_filename, "consolidated.safetensors.index.json")
        self.assertEqual(minsp.scale_suffix, ".qscale_weight")
        self.assertTrue(minsp.ue8m0_scales)
        mreps = bake_safetensors(mckpt, edit_attn_only)
        self.assertEqual(len(mreps), 1)
        self.assertIn("ue8m0", mreps[0].format_desc)
        self.assertLess(mreps[0].subspace_left, 0.015)

    def test_bake_modelopt_nvfp4_and_mxfp8(self):
        E, R, C = 2, 128, 64
        Q, _ = np.linalg.qr(self.rng.normal(size=(R, 1)))
        edit = EditSpec(Q=Q.astype(np.float32), scales=np.array([[1.0], [1.0]], dtype=np.float32), comps=["exp"])

        ckpt = self.root / "inkling"
        ckpt.mkdir()
        # Layer 0: NVFP4
        nibs = self.rng.integers(0, 16, size=(E, R, C), dtype=np.uint8)
        packed = (nibs[..., 0::2] | (nibs[..., 1::2] << 4)).astype(np.uint8)
        nv_sc = self.rng.integers(45, 75, size=(E, R, C // 16), dtype=np.uint8)
        amax = np.array([1.2, 1.5], dtype=np.float32)
        denom = np.array([20.0], dtype=np.float32)
        # Layer 1: MXFP8
        mx_sc = self.rng.integers(120, 126, size=(E, R, C // 32), dtype=np.uint8)
        mx_w = f32_to_e4m3_u8(self.rng.normal(0.0, 20.0, size=(E, R, C)).astype(np.float32))

        write_safetensors_file(ckpt / "model.safetensors", {
            "model.llm.layers.0.mlp.experts.w2_weight": ("U8", packed.shape, packed.tobytes()),
            "model.llm.layers.0.mlp.experts.w2_weight_scale": ("U8", nv_sc.shape, nv_sc.tobytes()),
            "model.llm.layers.0.mlp.experts.w2_weight_amax": ("F32", amax.shape, amax.tobytes()),
            "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": ("F32", denom.shape, denom.tobytes()),
            "model.llm.layers.1.mlp.experts.w2_weight": ("F8_E4M3", mx_w.shape, mx_w.tobytes()),
            "model.llm.layers.1.mlp.experts.w2_weight_scale": ("U8", mx_sc.shape, mx_sc.tobytes()),
        })

        reps = bake_safetensors(ckpt, edit)
        self.assertEqual(len(reps), 2)
        self.assertEqual(reps[0].format_desc, "nvfp4")
        self.assertEqual(reps[1].format_desc, "mxfp8")
        self.assertLess(reps[0].subspace_left, 0.03)
        self.assertLess(reps[1].subspace_left, 0.01)

    def test_gguf_adapters_merged_lora_and_codebook_patch(self):
        R, C = 64, 256
        n_exp = 2
        W_attn = self.rng.normal(0.0, 0.5, size=(R, C)).astype(np.float32)
        W_mlp = self.rng.normal(0.0, 0.5, size=(R, C)).astype(np.float32)
        W_exp = self.rng.normal(0.0, 0.5, size=(n_exp, R, C)).astype(np.float32)
        g_attn = np.exp(self.rng.normal(0.0, 0.25, size=(R,))).astype(np.float32)
        g_ffw = np.exp(self.rng.normal(0.0, 0.25, size=(R,))).astype(np.float32)

        gguf_dir = self.root / "gguf"
        gguf_dir.mkdir()
        shard = gguf_dir / "model-00001-of-00001.gguf"
        write_gguf(
            shard,
            kv={
                "general.architecture": (8, "hy_v4_flash"),
                "hy_v4_flash.block_count": (4, 1),
                "hy_v4_flash.embedding_length": (4, R),
                "tokenizer.chat_template": (8, "{{ messages[0]['content'] }}"),
            },
            tensors={
                "blk.0.attn_output.weight": (int(GGMLType.Q8_0), [C, R], _make_q8_0_bytes(W_attn)),
                "blk.0.ffn_down_shexp.weight": (int(GGMLType.Q4_K), [C, R], _make_q4_k_bytes(W_mlp)),
                "blk.0.ffn_down_exps.weight": (int(GGMLType.Q4_0), [C, R, n_exp], _make_q4_0_bytes(W_exp)),
                "blk.0.post_attention_norm.weight": (int(GGMLType.F32), [R], g_attn.tobytes()),
                "blk.0.post_ffw_norm.weight": (int(GGMLType.F32), [R], g_ffw.tobytes()),
            },
        )

        # Inspect GGUF
        insp = inspect_gguf(shard)
        self.assertEqual(insp.arch, "hy_v4_flash")
        self.assertEqual(insp.n_layer, 1)
        self.assertEqual(insp.n_embd, R)
        self.assertTrue(insp.has_sandwich_norms)
        self.assertTrue(insp.has_chat_template)

        # Build DirectionSet & rank-1 adapters
        Q, _ = np.linalg.qr(self.rng.normal(size=(R, 2)))
        dirs = DirectionSet(
            directions={"chat": np.stack([Q[:, 0], Q[:, 0], Q[:, 0]]).astype(np.float32),
                        "think": np.stack([Q[:, 1], Q[:, 1], Q[:, 1]]).astype(np.float32)},
            mean_pos={"chat": np.zeros((3, R), np.float32), "think": np.zeros((3, R), np.float32)},
            mean_neg={"chat": np.ones((3, R), np.float32), "think": np.ones((3, R), np.float32)},
            separation={"chat": np.array([0.0, 5.0, 5.0], np.float32), "think": np.array([0.0, 5.0, 5.0], np.float32)},
            point_names=["attn_in-0", "ffn_in-0", "unused"],
        )
        mcfg = ModelConfig(
            name="tiny",
            arch="hy_v4_flash",
            n_layer=1,
            n_embd=R,
            use_post_norm_gains=True,
            components=[
                ComponentConfig(name="attn", gguf_suffixes=[".attn_output.weight"], post_norm_gguf_suffix=".post_attention_norm.weight"),
                ComponentConfig(name="mlp", gguf_suffixes=[".ffn_down_shexp.weight"], post_norm_gguf_suffix=".post_ffw_norm.weight"),
                ComponentConfig(name="exp", gguf_suffixes=[".ffn_down_exps.weight"], post_norm_gguf_suffix=".post_ffw_norm.weight"),
            ],
        )
        ad_res = build_rank1_adapters(gguf_dir, dirs, "svd:2:1-1:chat,think", self.root / "adapters", mcfg)
        self.assertEqual(ad_res.n_adapters, 6)  # 2 cands x 1 layer x 3 comps
        self.assertIsNotNone(ad_res.gains_path)

        # Build EditSpec with matching gains and verify merged rank-2 LoRA exact equivalence
        G_loaded = np.load(ad_res.gains_path)["G"]
        edit = EditSpec(
            Q=Q.astype(np.float32),
            scales=np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
            comps=["attn", "mlp", "exp"],
            G=G_loaded.astype(np.float32),
            arch="hy_v4_flash",
        )
        lora_res = build_merged_lora(gguf_dir, edit, self.root / "merged.gguf", model_cfg=mcfg)
        self.assertEqual(lora_res.n_tensors, 3)
        self.assertEqual(lora_res.rank, 2)

        # Verify merged LoRA A, B reproduce W - s P P^T W identically for 3D experts too!
        lhdr = read_gguf_header(lora_res.out_path)
        A_exp = dequantize_gguf_tensor(
            read_gguf_tensor_raw(lora_res.out_path, lhdr, "blk.0.ffn_down_exps.weight.lora_a"),
            lhdr.tensors["blk.0.ffn_down_exps.weight.lora_a"].qtype,
            lhdr.tensors["blk.0.ffn_down_exps.weight.lora_a"].ne,
        )
        B_exp = dequantize_gguf_tensor(
            read_gguf_tensor_raw(lora_res.out_path, lhdr, "blk.0.ffn_down_exps.weight.lora_b"),
            lhdr.tensors["blk.0.ffn_down_exps.weight.lora_b"].qtype,
            lhdr.tensors["blk.0.ffn_down_exps.weight.lora_b"].ne,
        )
        shdr = read_gguf_header(shard)
        W_exp_deq = dequantize_gguf_tensor(
            read_gguf_tensor_raw(shard, shdr, "blk.0.ffn_down_exps.weight"),
            shdr.tensors["blk.0.ffn_down_exps.weight"].qtype,
            shdr.tensors["blk.0.ffn_down_exps.weight"].ne,
        )
        P_exp = edit.basis_for(0, 2).astype(np.float32)
        W_after_lora = W_exp_deq + np.einsum("edk,ekc->edc", B_exp, A_exp)
        W_expected = W_exp_deq - np.einsum("dk,ekc->edc", P_exp, np.einsum("dk,edc->ekc", P_exp, W_exp_deq))
        self.assertTrue(np.allclose(W_after_lora, W_expected, atol=1e-4))

        # Patch GGUF shard using pure-NumPy codebook error diffusion (Q8_0, Q4_K, Q4_0!)
        patched = self.root / "patched.gguf"
        prep = patch_gguf_shard(shard, edit, output_path=patched, model_cfg=mcfg)
        self.assertEqual(prep.n_edited_tensors, 3)
        self.assertEqual(patched.stat().st_size, shard.stat().st_size)
        for trep in prep.tensors:
            self.assertEqual(trep.method, "codebook")
            self.assertLess(trep.subspace_err_final, 0.03, trep.format_line())
            self.assertLess(trep.subspace_err_final, trep.subspace_err_init, trep.format_line())


if __name__ == "__main__":
    unittest.main()
