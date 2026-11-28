#  Copyright 2026 The HuggingFace Team. All rights reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""Unit & real-OpenVINO export/parity tests for Qwen3-TTS production export features.

These tests construct lightweight synthetic PyTorch modules mirroring Qwen3-TTS's exact module
interfaces so they run fast on CPU without downloading checkpoints or requiring `qwen-tts`.
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openvino as ov
import torch
from torch import nn


def _load_qwen3_tts_utils():
    try:
        import optimum.exporters.openvino.qwen3_tts_utils as mod

        return mod
    except ModuleNotFoundError:
        mod_name = "_qwen3_tts_utils_standalone"
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        utils_path = Path(__file__).resolve().parents[2] / "optimum/exporters/openvino/qwen3_tts_utils.py"
        spec = importlib.util.spec_from_file_location(mod_name, utils_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod


class _TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        return self.weight * (x.to(torch.float32) * torch.rsqrt(var + self.eps)).to(x.dtype)


class _TinyRotaryEmb(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor):
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(hidden_states.dtype), emb.sin().to(hidden_states.dtype)


class _TinyAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.num_key_value_groups = num_heads // num_kv_heads
        self.scaling = head_dim**-0.5
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = _TinyRMSNorm(head_dim)
        self.k_norm = _TinyRMSNorm(head_dim)


class _TinyMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(hidden_size)
        self.self_attn = _TinyAttention(hidden_size, num_heads, num_kv_heads, head_dim)
        self.post_attention_layernorm = _TinyRMSNorm(hidden_size)
        self.mlp = _TinyMLP(hidden_size, intermediate_size)


class _TinyCodePredictorModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rotary_emb = _TinyRotaryEmb(config.head_dim)
        self.layers = nn.ModuleList(
            [
                _TinyDecoderLayer(
                    config.hidden_size,
                    config.intermediate_size,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm = _TinyRMSNorm(config.hidden_size)
        self.codec_embedding = nn.ModuleList(
            [nn.Embedding(config.vocab_size, config.talker_hidden_size) for _ in range(config.num_code_groups - 1)]
        )

    def get_input_embeddings(self):
        return self.codec_embedding


class _TinyCodePredictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = _TinyCodePredictorModel(config)
        self.small_to_mtp_projection = nn.Linear(config.talker_hidden_size, config.hidden_size, bias=False)
        self.lm_head = nn.ModuleList(
            [nn.Linear(config.hidden_size, config.vocab_size, bias=False) for _ in range(config.num_code_groups - 1)]
        )

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()


class _TinyTalker(nn.Module):
    def __init__(self, talker_hidden: int = 32, cp_hidden: int = 16, num_groups: int = 6, vocab_size: int = 24):
        super().__init__()
        cp_cfg = SimpleNamespace(
            hidden_size=cp_hidden,
            intermediate_size=cp_hidden * 2,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=cp_hidden // 4,
            num_code_groups=num_groups,
            vocab_size=vocab_size,
            talker_hidden_size=talker_hidden,
        )
        self.config = SimpleNamespace(
            hidden_size=talker_hidden,
            num_code_groups=num_groups,
            vocab_size=vocab_size,
            text_vocab_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=talker_hidden // 4,
            code_predictor_config=cp_cfg,
        )
        self.model = SimpleNamespace(config=self.config)
        self.codec_embedding = nn.Embedding(vocab_size, talker_hidden)
        self.code_predictor = _TinyCodePredictor(cp_cfg)

    def get_input_embeddings(self):
        return self.codec_embedding


class _GreedySubcodeWrapper(nn.Module):
    """Wraps `_run_fused_loop` for direct TorchScript/OpenVINO conversion testing."""

    def __init__(self, talker, run_fn, sampled: bool = False, top_k: int = 8):
        super().__init__()
        self.talker = talker
        self.run_fn = run_fn
        self.sampled = sampled
        self.top_k = top_k

    def forward(self, past_hidden, first_code, tts_pad_embed, uniform_noise=None, temperature=None):
        if self.sampled:
            return self.run_fn(
                self.talker,
                past_hidden,
                first_code,
                tts_pad_embed,
                uniform_noise=uniform_noise,
                temperature=temperature,
                top_k=self.top_k,
            )
        return self.run_fn(self.talker, past_hidden, first_code, tts_pad_embed)


class Qwen3TTSFusedSubcodeTest(unittest.TestCase):
    def _load_fused_loop(self):
        return _load_qwen3_tts_utils().run_fused_subcode_loop

    def test_fused_subcode_greedy_export_and_batch_parity(self):
        torch.manual_seed(42)
        talker = _TinyTalker().eval()
        run_fn = self._load_fused_loop()
        wrapper = _GreedySubcodeWrapper(talker, run_fn, sampled=False).eval()

        h = talker.config.hidden_size
        example_inputs = (
            torch.randn(2, 1, h, dtype=torch.float32),
            torch.tensor([[3], [7]], dtype=torch.long),
            torch.randn(1, 1, h, dtype=torch.float32),
        )
        ov_model = ov.convert_model(
            wrapper,
            example_input=example_inputs,
            input=[
                ov.PartialShape([-1, 1, h]),
                ov.PartialShape([-1, 1]),
                ov.PartialShape([1, 1, h]),
            ],
        )
        for port, name in zip(ov_model.inputs, ["past_hidden", "first_code", "tts_pad_embed"]):
            port.get_tensor().set_names({name})
        for port, name in zip(ov_model.outputs, ["codes", "next_embed"]):
            port.get_tensor().set_names({name})

        compiled = ov.Core().compile_model(ov_model, "CPU")
        # Verify dynamic batch works for both batch=1 (single-stream) and batch=3 (continuous batching).
        for batch_size in (1, 3):
            past_hidden = torch.randn(batch_size, 1, h, dtype=torch.float32)
            first_code = torch.randint(0, talker.config.vocab_size, (batch_size, 1), dtype=torch.long)
            tts_pad = torch.randn(1, 1, h, dtype=torch.float32)

            with torch.no_grad():
                ref_codes, ref_embed = wrapper(past_hidden, first_code, tts_pad)

            res = compiled(
                {
                    "past_hidden": past_hidden.numpy(),
                    "first_code": first_code.numpy(),
                    "tts_pad_embed": tts_pad.numpy(),
                }
            )
            ov_codes = torch.from_numpy(res[compiled.output("codes")])
            ov_embed = torch.from_numpy(res[compiled.output("next_embed")])

            self.assertEqual(tuple(ov_codes.shape), (batch_size, talker.config.num_code_groups))
            self.assertEqual(tuple(ov_embed.shape), (batch_size, 1, h))
            self.assertTrue(torch.equal(ov_codes, ref_codes), f"codes mismatch at batch={batch_size}")
            torch.testing.assert_close(ov_embed, ref_embed, atol=1e-4, rtol=1e-4)

    def test_fused_subcode_sampled_export_and_parity(self):
        torch.manual_seed(7)
        talker = _TinyTalker().eval()
        run_fn = self._load_fused_loop()
        wrapper = _GreedySubcodeWrapper(talker, run_fn, sampled=True, top_k=8).eval()

        h = talker.config.hidden_size
        num_sub = talker.config.num_code_groups - 1
        vocab = talker.config.vocab_size
        example_inputs = (
            torch.randn(2, 1, h, dtype=torch.float32),
            torch.tensor([[1], [4]], dtype=torch.long),
            torch.randn(1, 1, h, dtype=torch.float32),
            torch.full((2, num_sub, vocab), 0.5, dtype=torch.float32),
            torch.tensor([0.9], dtype=torch.float32),
        )
        ov_model = ov.convert_model(
            wrapper,
            example_input=example_inputs,
            input=[
                ov.PartialShape([-1, 1, h]),
                ov.PartialShape([-1, 1]),
                ov.PartialShape([1, 1, h]),
                ov.PartialShape([-1, num_sub, vocab]),
                ov.PartialShape([1]),
            ],
        )
        compiled = ov.Core().compile_model(ov_model, "CPU")

        rng = np.random.default_rng(123)
        for batch_size in (1, 2):
            past_hidden = torch.randn(batch_size, 1, h, dtype=torch.float32)
            first_code = torch.randint(0, vocab, (batch_size, 1), dtype=torch.long)
            tts_pad = torch.randn(1, 1, h, dtype=torch.float32)
            noise = torch.from_numpy(rng.uniform(0.05, 0.95, size=(batch_size, num_sub, vocab)).astype(np.float32))
            temp = torch.tensor([0.85], dtype=torch.float32)

            with torch.no_grad():
                ref_codes, ref_embed = wrapper(past_hidden, first_code, tts_pad, noise, temp)

            res = compiled([past_hidden.numpy(), first_code.numpy(), tts_pad.numpy(), noise.numpy(), temp.numpy()])
            ov_codes = torch.from_numpy(res[0])
            ov_embed = torch.from_numpy(res[1])

            self.assertTrue(torch.equal(ov_codes, ref_codes), f"sampled codes mismatch at batch={batch_size}")
            torch.testing.assert_close(ov_embed, ref_embed, atol=1e-4, rtol=1e-4)

            # temperature=0.0 must fall back cleanly to greedy argmax (no FP16 1/1e-6 overflow) even with random noise.
            zero_temp = torch.tensor([0.0], dtype=torch.float32)
            greedy_wrapper = _GreedySubcodeWrapper(talker, run_fn, sampled=False).eval()
            with torch.no_grad():
                greedy_codes, greedy_embed = greedy_wrapper(past_hidden, first_code, tts_pad)
            res_zero = compiled(
                [past_hidden.numpy(), first_code.numpy(), tts_pad.numpy(), noise.numpy(), zero_temp.numpy()]
            )
            self.assertTrue(
                torch.equal(torch.from_numpy(res_zero[0]), greedy_codes),
                f"temperature=0.0 greedy fallback mismatch at batch={batch_size}",
            )
            torch.testing.assert_close(torch.from_numpy(res_zero[1]), greedy_embed, atol=1e-4, rtol=1e-4)


class _TinyCodecDecoder(nn.Module):
    """Lightweight channel-first [B, Q, T] -> [B, 1, T * upsample] synthetic codec decoder."""

    def __init__(self, num_quantizers: int = 16, codebook_size: int = 32, hidden: int = 16, upsample: int = 16):
        super().__init__()
        self.num_quantizers = num_quantizers
        self.total_upsample = upsample
        self.embs = nn.ModuleList([nn.Embedding(codebook_size, hidden) for _ in range(num_quantizers)])
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.upsample = nn.ConvTranspose1d(hidden, 1, kernel_size=upsample, stride=upsample)

    def forward(self, audio_codes: torch.Tensor) -> torch.Tensor:
        # audio_codes: [B, Q, T]
        acc = self.embs[0](audio_codes[:, 0, :])
        for q in range(1, self.num_quantizers):
            acc = acc + self.embs[q](audio_codes[:, q, :])
        x = torch.tanh(self.conv(acc.transpose(1, 2)))
        return self.upsample(x)


class _StaticStreamDecoderWrapper(nn.Module):
    def __init__(self, decoder: nn.Module, run_fn, left_context_frames: int, upsample: int):
        super().__init__()
        self.decoder = decoder
        self.run_fn = run_fn
        self.left_context_frames = left_context_frames
        self.upsample = upsample

    def forward(self, audio_codes: torch.Tensor) -> torch.Tensor:
        return self.run_fn(self.decoder, audio_codes, self.left_context_frames, self.upsample)


class Qwen3TTSStaticStreamDecoderTest(unittest.TestCase):
    def _load_utils(self):
        return _load_qwen3_tts_utils()

    def test_parse_stream_decoder_specs(self):
        mod = self._load_utils()
        default_specs = mod.parse_stream_decoder_specs(True)
        self.assertEqual(
            [(s.left_context_frames, s.chunk_frames, s.total_frames, s.filename) for s in default_specs],
            [
                (0, 8, 8, "openvino_codec_decoder_stream_c0_t8.xml"),
                (25, 12, 37, "openvino_codec_decoder_stream_c25_t12.xml"),
                (25, 24, 49, "openvino_codec_decoder_stream_c25_t24.xml"),
            ],
        )
        self.assertEqual(mod.parse_stream_decoder_specs("c0_t8,c25_t12,c25_t24"), default_specs)
        self.assertEqual(
            mod.parse_stream_decoder_specs([{"left_context": 0, "chunk_frames": 8}, (25, 24)]),
            [mod.StreamDecoderSpec(0, 8), mod.StreamDecoderSpec(25, 24)],
        )
        self.assertEqual(mod.parse_stream_decoder_specs(False), [])
        with self.assertRaises(ValueError):
            mod.parse_stream_decoder_specs("bad_spec")

    def test_static_stream_decoders_npu_shapes_and_parity(self):
        mod = self._load_utils()
        torch.manual_seed(11)
        upsample = 16
        decoder = _TinyCodecDecoder(num_quantizers=16, codebook_size=32, hidden=16, upsample=upsample).eval()
        core = ov.Core()

        for spec in mod.DEFAULT_STREAM_DECODER_SPECS:
            wrapper = _StaticStreamDecoderWrapper(
                decoder, mod.run_static_stream_codec_decoder, spec.left_context_frames, upsample
            ).eval()
            example = torch.randint(0, 32, (1, 16, spec.total_frames), dtype=torch.long)
            ov_model = ov.convert_model(
                wrapper,
                example_input=(example,),
                input=[ov.PartialShape([1, 16, spec.total_frames])],
            )
            ov_model.inputs[0].get_tensor().set_names({"audio_codes"})
            ov_model.outputs[0].get_tensor().set_names({"waveform"})

            # Strictly static shapes on every port are mandatory for Intel NPU compilation.
            self.assertTrue(ov_model.inputs[0].get_partial_shape().is_static, spec.filename)
            self.assertTrue(ov_model.outputs[0].get_partial_shape().is_static, spec.filename)
            self.assertEqual(list(ov_model.inputs[0].get_shape()), [1, 16, spec.total_frames])
            self.assertEqual(list(ov_model.outputs[0].get_shape()), [1, 1, spec.chunk_frames * upsample])

            compiled = core.compile_model(ov_model, "CPU")
            test_codes = torch.randint(0, 32, (1, 16, spec.total_frames), dtype=torch.long)
            with torch.no_grad():
                full_ref = decoder(test_codes)
                ref_sliced = full_ref[:, :, spec.left_context_frames * upsample :]

            ov_wav = torch.from_numpy(compiled({"audio_codes": test_codes.numpy()})[compiled.output("waveform")])
            self.assertEqual(tuple(ov_wav.shape), (1, 1, spec.chunk_frames * upsample))
            torch.testing.assert_close(ov_wav, ref_sliced, atol=1e-4, rtol=1e-4)

    def test_write_qwen3_tts_openvino_config_metadata(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        mod = self._load_utils()
        specs = mod.parse_stream_decoder_specs(True)
        meta = mod.build_qwen3_tts_openvino_config_metadata(
            stream_specs=specs,
            decode_upsample_rate=1920,
            fused_subcode_mode="greedy",
            fused_subcode_top_k=50,
        )
        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "openvino_config.json").write_text(json.dumps({"optimum_version": "2.0.0"}), encoding="utf-8")
            out_path = mod.write_qwen3_tts_openvino_config(tmp, meta, dtype="fp16")
            self.assertEqual(out_path, tmp / "openvino_config.json")
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(data["optimum_version"], "2.0.0")
            self.assertEqual(data["dtype"], "fp16")
            self.assertEqual(data["streaming_codec_decoders"]["input_layout"], "BQT")
            self.assertEqual(data["streaming_codec_decoders"]["input_shape"], "static")
            self.assertEqual(data["streaming_codec_decoders"]["decode_upsample_rate"], 1920)
            self.assertEqual(
                [g["file"] for g in data["streaming_codec_decoders"]["graphs"]],
                [
                    "openvino_codec_decoder_stream_c0_t8.xml",
                    "openvino_codec_decoder_stream_c25_t12.xml",
                    "openvino_codec_decoder_stream_c25_t24.xml",
                ],
            )
            self.assertEqual(data["code_predictor_fused"]["file"], "openvino_code_predictor_fused.xml")
            self.assertEqual(data["code_predictor_fused"]["mode"], "greedy")


if __name__ == "__main__":
    unittest.main()
