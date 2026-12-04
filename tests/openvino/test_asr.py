#  Copyright 2021 The HuggingFace Team. All rights reserved.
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

import gc
import subprocess
import unittest
from pathlib import Path

import numpy as np
import openvino
import pytest
import torch
from parameterized import parameterized
from transformers import AutoProcessor, set_seed
from utils_tests import (
    _ARCHITECTURES_TO_EXPECTED_INT8,
    F32_CONFIG,
    MODEL_NAMES,
    OPENVINO_DEVICE,
    SEED,
    get_num_quantized_nodes,
)

from optimum.exporters.openvino import main_export
from optimum.intel import OVModelForQwen3ASRForcedAligner, OVModelForSpeechSeq2Seq, OVModelForTokenClassification
from optimum.intel.openvino.utils import TemporaryDirectory
from optimum.intel.utils.import_utils import is_transformers_version


class OVASRTest(unittest.TestCase):
    """
    Test ASR model types (Qwen3-ASR, FunASR).
    Compares OpenVINO model output to original PyTorch model output.
    """

    SUPPORTED_ARCHITECTURES = ("qwen3_asr", "fun_asr", "sense_voice")

    def _generate_audio_data(self):
        np.random.seed(SEED)
        sample_rate = 16000
        duration = 120
        t = np.linspace(0, 1.0, sample_rate * duration, endpoint=False)
        audio_data = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        return audio_data, sample_rate

    def _generate_varying_audio_data(self):
        """Speech-like signal whose spectral content varies across attention windows.

        Generates a 120-second linear signal with an instantaneous frequency
        sweeping from 200 Hz to 3000 Hz at a 16 kHz sample rate. This provides
        varying spectral content across attention windows.
        """
        np.random.seed(SEED)
        sample_rate = 16000
        duration = 120
        t = np.linspace(0, duration, sample_rate * duration, endpoint=False)
        f0, f1 = 200.0, 3000.0
        sweep_rate = (f1 - f0) / duration
        instantaneous_phase = 2 * np.pi * (f0 * t + 0.5 * sweep_rate * t**2)
        envelope = 0.5 * (1.0 + 0.5 * np.sin(2 * np.pi * 0.5 * t))
        audio_data = (envelope * np.sin(instantaneous_phase)).astype(np.float32)
        return audio_data, sample_rate

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @pytest.mark.skipif(
        is_transformers_version("<", "4.57") or is_transformers_version(">=", "4.58"),
        reason="Currently, we support Qwen3-ASR and FunASR only for transformers==4.57 since they are trust-remote-code models.",
    )
    def test_compare_to_transformers(self, model_arch):
        model_id = MODEL_NAMES[model_arch]
        set_seed(SEED)

        ref = self._get_pt_reference(model_arch)

        ov_model = OVModelForSpeechSeq2Seq.from_pretrained(
            model_id, export=True, trust_remote_code=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        # For models with standalone preprocess_input, verify it reproduces the reference inputs.
        if ref.get("preprocess_check") is not None:
            pc = ref["preprocess_check"]
            ov_inputs = ov_model.preprocess_input(pc["waveform"], pc["sampling_rate"], language="中文")
            self.assertEqual(ov_inputs["input_features"].shape, ref["input_features"].shape)
            self.assertTrue(torch.equal(ov_inputs["decoder_input_ids"], ref["decoder_input_ids"]))

        # Generate with OV model using the exact PT-produced inputs.
        ov_gen_kwargs = {
            "input_features": ref["input_features"],
            **ref["gen_kwargs"],
        }
        if ref.get("decoder_input_ids") is not None:
            ov_gen_kwargs["decoder_input_ids"] = ref["decoder_input_ids"]

        if ref.get("speech_lengths") is not None:
            ov_gen_kwargs["speech_lengths"] = ref["speech_lengths"]

        if ref["attention_mask"] is not None:
            ov_gen_kwargs["attention_mask"] = ref["attention_mask"]

        ov_generated_ids = ov_model.generate(**ov_gen_kwargs)
        if hasattr(ov_generated_ids, "sequences"):
            ov_generated_ids = ov_generated_ids.sequences

        if ref.get("decoder_input_ids") is not None:
            prompt_len = ref["decoder_input_ids"].shape[1]
        else:
            prompt_len = None
        ov_text = ref["decode_fn"](ov_generated_ids, prompt_len)

        self.assertEqual(ref["pt_text"], ov_text)

        del ref["pt_model"]
        del ov_model
        gc.collect()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @pytest.mark.skipif(
        is_transformers_version("<", "4.57") or is_transformers_version(">=", "4.58"),
        reason="Currently, we support Qwen3-ASR and FunASR only for transformers==4.57 since they are trust-remote-code models.",
    )
    def test_compile_false(self, model_arch):
        model_id = MODEL_NAMES[model_arch]
        set_seed(SEED)

        ref = self._get_pt_reference(model_arch)

        ov_model = OVModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            export=True,
            trust_remote_code=True,
            ov_config=F32_CONFIG,
            device=OPENVINO_DEVICE,
            compile=False,
        )

        ov_gen_kwargs = {"input_features": ref["input_features"], **ref["gen_kwargs"]}
        if ref.get("decoder_input_ids") is not None:
            ov_gen_kwargs["decoder_input_ids"] = ref["decoder_input_ids"]
        if ref.get("speech_lengths") is not None:
            ov_gen_kwargs["speech_lengths"] = ref["speech_lengths"]
        if ref["attention_mask"] is not None:
            ov_gen_kwargs["attention_mask"] = ref["attention_mask"]

        ov_generated_ids = ov_model.generate(**ov_gen_kwargs)
        if hasattr(ov_generated_ids, "sequences"):
            ov_generated_ids = ov_generated_ids.sequences

        prompt_len = ref["decoder_input_ids"].shape[1] if ref.get("decoder_input_ids") is not None else None
        ov_text = ref["decode_fn"](ov_generated_ids, prompt_len)
        self.assertEqual(ref["pt_text"], ov_text)

        del ref["pt_model"]
        del ov_model
        gc.collect()

    @pytest.mark.skipif(
        is_transformers_version("<", "4.57") or is_transformers_version(">=", "4.58"),
        reason="Currently, we support Qwen3-ASR and FunASR only for transformers==4.57 since they are trust-remote-code models.",
    )
    def test_fun_asr_audio_features_truncated_to_prompt_length(self):
        """Regression test for the FunASR OpenVINO decoder runaway / WER inflation.

        The exported audio encoder emits one feature per frame, which can be longer than the
        number of audio placeholder tokens the prompt reserves (``fake_token_len`` in native
        FunASR). Native inference splices only the first ``fake_token_len`` adaptor frames into
        the LLM input embeddings. The OpenVINO path used to instead *expand* the audio
        placeholder run up to the full encoder length, feeding extra, misaligned audio frames
        into the decoder. On some utterances this made greedy decoding fall into a repetition
        loop (e.g. "shame on you ... on you on you ...") and inflated WER. The fix truncates the
        encoder features to the prompt's placeholder count; this test asserts that invariant.
        """
        from optimum.intel.openvino import modeling_seq2seq

        model_id = MODEL_NAMES["fun_asr"]
        set_seed(SEED)
        ov_model = OVModelForSpeechSeq2Seq.from_pretrained(
            model_id, export=True, trust_remote_code=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        audio_token_id = getattr(ov_model.config, "audio_token_id", 0)

        audio_data, sample_rate = self._generate_audio_data()
        inputs = ov_model.preprocess_input(audio_data, sample_rate, language="中文")
        input_features = inputs["input_features"]

        # Number of audio feature frames produced by the exported encoder.
        encoder_outputs = ov_model.encoder(input_ids=input_features)
        enc_hidden = (
            encoder_outputs.last_hidden_state if hasattr(encoder_outputs, "last_hidden_state") else encoder_outputs[0]
        )
        num_encoder_features = enc_hidden.shape[1]
        self.assertGreater(num_encoder_features, 1)

        # Build a prompt whose audio placeholder run is shorter than the encoder output,
        # reproducing the native situation where fake_token_len < encoder length.
        target_audio_tokens = max(1, num_encoder_features // 2)
        self.assertLess(target_audio_tokens, num_encoder_features)
        decoder_input_ids = torch.tensor(
            [[1, 2, 3] + [audio_token_id] * target_audio_tokens + [4, 5]], dtype=torch.long
        )
        decoder_attention_mask = torch.ones_like(decoder_input_ids)

        # Capture what the FunASR forward passes down to the base seq2seq forward.
        captured = {}
        orig_forward = modeling_seq2seq.OVModelForSpeechSeq2Seq.forward

        def capturing_forward(self, *args, **kwargs):
            did = kwargs.get("decoder_input_ids")
            enc_out = kwargs.get("encoder_outputs")
            enc_h = enc_out.last_hidden_state if hasattr(enc_out, "last_hidden_state") else enc_out[0]
            captured["audio_count"] = int((did == audio_token_id).sum(dim=-1).max())
            captured["encoder_len"] = int(torch.as_tensor(enc_h).shape[1])
            return orig_forward(self, *args, **kwargs)

        modeling_seq2seq.OVModelForSpeechSeq2Seq.forward = capturing_forward
        try:
            ov_model.forward(
                input_features=input_features,
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
            )
        finally:
            modeling_seq2seq.OVModelForSpeechSeq2Seq.forward = orig_forward

        # Native behavior: the placeholder run is kept as-is (NOT expanded to the encoder
        # length) and the encoder features are truncated to match the placeholder count.
        self.assertEqual(captured["audio_count"], target_audio_tokens)
        self.assertEqual(captured["encoder_len"], target_audio_tokens)
        self.assertNotEqual(captured["encoder_len"], num_encoder_features)

        del ov_model
        gc.collect()

    @pytest.mark.skipif(
        is_transformers_version("<", "4.57") or is_transformers_version(">=", "4.58"),
        reason="Currently, we support FunASR only for transformers==4.57 since it is a trust-remote-code model.",
    )
    def test_fun_asr_activations_scale_factor(self):
        # The Fun-ASR-Nano decoder overflows fp16 on GPU without activation scaling, and the GPU plugin
        # ignores the default 8.0 for LLM-like models, so the decoder must carry a non-default value.
        ov_model = OVModelForSpeechSeq2Seq.from_pretrained(
            MODEL_NAMES["fun_asr"], export=True, trust_remote_code=True, compile=False
        )
        decoder_rt_info = ov_model.decoder.model.get_rt_info()
        self.assertEqual(decoder_rt_info["runtime_options"]["ACTIVATIONS_SCALE_FACTOR"].value, "4.0")
        self.assertFalse(ov_model.encoder.model.has_rt_info(["runtime_options", "ACTIVATIONS_SCALE_FACTOR"]))

        del ov_model
        gc.collect()

    @pytest.mark.skipif(
        is_transformers_version("<", "4.57") or is_transformers_version(">=", "4.58"),
        reason="Currently, we support Qwen3-ASR only for transformers==4.57 since it is a trust-remote-code model.",
    )
    def test_qwen3_asr_audio_encoder_cross_chunk_attention(self):
        """Regression test for Qwen3-ASR cross-chunk audio-encoder attention.

        The exported audio encoder convolves each ``n_window * 2`` frame window as a separate batch
        element, but the reference encoder (``qwen_asr``) groups the post-convolution tokens of all
        conv chunks inside one ``n_window_infer`` window into a single attention sequence, so tokens
        attend across conv chunks within a window (and are isolated between windows). A per-chunk
        export limits self-attention to a single chunk and drops this cross-chunk attention. This
        test asserts (1) the exported encoder reproduces the reference audio features, and (2) that
        attention genuinely crosses conv chunks inside a window while staying isolated across
        windows.
        """
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
            Qwen3ASRAudioAttention,
            Qwen3ASRForConditionalGeneration,
        )

        model_id = MODEL_NAMES["qwen3_asr"]
        set_seed(SEED)

        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        audio_data, sample_rate = self._generate_varying_audio_data()
        text_prompt = processor.apply_chat_template(
            [
                {"role": "system", "content": ""},
                {"role": "user", "content": [{"type": "audio", "audio": ""}]},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = processor(text=text_prompt, audio=audio_data, sampling_rate=sample_rate, return_tensors="pt")
        input_features = inputs["input_features"]
        feature_attention_mask = inputs["feature_attention_mask"]

        pt_model = Qwen3ASRForConditionalGeneration.from_pretrained(model_id, trust_remote_code=True).eval()
        orig_attn_forward = Qwen3ASRAudioAttention.forward

        # Qwen3ASRAudioAttention.forward is patched to enable windowed path, as
        # original `_attn_implementation="flash_attention_2"` which uses windowed path
        # requires CUDA. The patched block-diagonal mask produces identical windowing.
        def windowed_attn_forward(self, hidden_states, cu_seqlens=None, attention_mask=None, **kwargs):
            if attention_mask is None and cu_seqlens is not None:
                seq_length = hidden_states.shape[0]
                attention_mask = torch.full(
                    (1, 1, seq_length, seq_length),
                    torch.finfo(hidden_states.dtype).min,
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                for i in range(1, len(cu_seqlens)):
                    start, end = int(cu_seqlens[i - 1]), int(cu_seqlens[i])
                    attention_mask[..., start:end, start:end] = 0
            return orig_attn_forward(
                self, hidden_states, cu_seqlens=cu_seqlens, attention_mask=attention_mask, **kwargs
            )

        audio_tower = pt_model.thinker.audio_tower
        audio_tower.config._attn_implementation = "eager"
        for layer in audio_tower.layers:
            layer.self_attn.config._attn_implementation = "eager"
        Qwen3ASRAudioAttention.forward = windowed_attn_forward
        try:
            with torch.no_grad():
                ref_features = pt_model.thinker.get_audio_features(
                    input_features, feature_attention_mask=feature_attention_mask
                )
        finally:
            Qwen3ASRAudioAttention.forward = orig_attn_forward

        ov_model = OVModelForSpeechSeq2Seq.from_pretrained(
            model_id, export=True, trust_remote_code=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        encoder = ov_model.audio_encoder

        ov_features, _ = encoder.encode(input_features, feature_attention_mask)
        ov_features = torch.as_tensor(ov_features)

        # (1) The exported encoder must reproduce the reference (cross-chunk) audio features.
        # A per-chunk export diverges here because each window spans several conv chunks.
        self.assertEqual(tuple(ov_features.shape), tuple(ref_features.shape))
        max_abs_diff = float((ov_features - ref_features.to(ov_features.dtype)).abs().max())
        self.assertLess(max_abs_diff, 1e-3, msg=f"OV audio features diverge from reference: {max_abs_diff}")

        # (2) Explicit cross-chunk / window-isolation probe on the exported graph.
        audio_config = getattr(getattr(ov_model.config, "thinker_config", ov_model.config), "audio_config", None)
        chunks_per_window = audio_config.n_window_infer // (audio_config.n_window * 2)
        self.assertGreaterEqual(chunks_per_window, 2, "fixture must group >=2 conv chunks per window")

        enc_inputs, _, chunk_output_lens = encoder._prepare_inputs(input_features, feature_attention_mask)
        num_chunks = enc_inputs["padded_feature"].shape[0]
        self.assertGreater(num_chunks, chunks_per_window, "need conv chunks beyond the first window")

        def run_raw(padded_feature):
            local = dict(enc_inputs)
            local["padded_feature"] = padded_feature
            return torch.as_tensor(encoder.forward(**local))

        base = run_raw(enc_inputs["padded_feature"])
        len0 = int(chunk_output_lens[0])

        # Perturb a chunk inside the SAME window as chunk 0 -> chunk 0 output must change.
        same_window = enc_inputs["padded_feature"].clone()
        same_window[1] = 10.0 * torch.randn_like(same_window[1]) + 20.0
        same_change = float((base[0, :len0] - run_raw(same_window)[0, :len0]).abs().max())

        # Perturb a chunk in a DIFFERENT window -> chunk 0 output must stay unchanged.
        other_window = enc_inputs["padded_feature"].clone()
        other_window[chunks_per_window] = 10.0 * torch.randn_like(other_window[chunks_per_window]) + 20.0
        other_change = float((base[0, :len0] - run_raw(other_window)[0, :len0]).abs().max())

        self.assertLess(other_change, 1e-6, "attention leaked across windows")
        self.assertGreater(same_change, 1e-6, "cross-chunk attention missing within a window")
        self.assertGreater(
            same_change, 1e3 * other_change, "within-window response not dominated by cross-chunk attention"
        )

        del pt_model, ov_model
        gc.collect()

    @pytest.mark.skipif(
        is_transformers_version("<", "4.57") or is_transformers_version(">=", "4.58"),
        reason="Currently, we support FunASR only for transformers==4.57 since it is a trust-remote-code model.",
    )
    def test_sense_voice_activations_scale_factor(self):
        ov_model = OVModelForSpeechSeq2Seq.from_pretrained(
            MODEL_NAMES["sense_voice"], export=True, trust_remote_code=True, compile=False
        )
        rt_info = ov_model.model.get_rt_info()
        self.assertEqual(rt_info["runtime_options"]["ACTIVATIONS_SCALE_FACTOR"].value, "4.0")

        del ov_model
        gc.collect()

    def _get_pt_reference(self, model_arch):
        if model_arch == "fun_asr":
            return self._get_pt_reference_funasr()
        if model_arch == "sense_voice":
            return self._get_pt_reference_sense_voice()
        else:
            return self._get_pt_reference_qwen3_asr()

    def _get_pt_reference_funasr(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout

        from funasr import AutoModel as FunASRAutoModel

        model_id = MODEL_NAMES["fun_asr"]
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            funasr_model = FunASRAutoModel(
                model=model_id, hub="hf", trust_remote_code=True, device="cpu", disable_update=True
            )
        core = funasr_model.model
        kwargs = dict(funasr_model.kwargs)
        tokenizer = kwargs["tokenizer"]

        audio_data, sample_rate = self._generate_audio_data()
        audio_tensor = torch.from_numpy(audio_data)

        captured = {}
        orig_prepare = core.inference_prepare

        def _capture(*args, **kw):
            inputs_embeds, contents, batch, source_ids, meta = orig_prepare(*args, **kw)
            captured["speech"] = batch["speech"]
            captured["source_ids"] = source_ids
            return inputs_embeds, contents, batch, source_ids, meta

        gen_kwargs = {"max_new_tokens": 64}

        core.inference_prepare = _capture
        # The funasr library prints verbose progress/debug output
        # to stdout and stderr during inference (progress bars,
        # per-step logs). The redirect suppresses that noise
        # so it doesn't pollute the test output.
        with redirect_stdout(buf), redirect_stderr(buf):
            pt_result = funasr_model.generate(
                input=[audio_tensor],
                cache={},
                batch_size=1,
                language="中文",
                itn=True,
                max_length=gen_kwargs["max_new_tokens"],
            )
        core.inference_prepare = orig_prepare
        pt_text = pt_result[0]["text"].strip()

        return {
            "input_features": captured["speech"].float(),
            "decoder_input_ids": captured["source_ids"],
            "attention_mask": None,
            "pt_text": pt_text,
            "gen_kwargs": gen_kwargs,
            "decode_fn": lambda ids, prompt_len: tokenizer.decode(
                ids[0][prompt_len:].tolist(), skip_special_tokens=True
            ).strip(),
            "preprocess_check": {"waveform": audio_data, "sampling_rate": sample_rate},
            "pt_model": funasr_model,
        }

    def _get_pt_reference_qwen3_asr(self):
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration

        model_id = MODEL_NAMES["qwen3_asr"]
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

        audio_data, sample_rate = self._generate_audio_data()
        text_prompt = processor.apply_chat_template(
            [
                {"role": "system", "content": ""},
                {"role": "user", "content": [{"type": "audio", "audio": ""}]},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = processor(
            text=text_prompt,
            audio=audio_data,
            sampling_rate=sample_rate,
            return_tensors="pt",
        )

        transformers_model = Qwen3ASRForConditionalGeneration.from_pretrained(model_id, trust_remote_code=True)
        transformers_model.eval()

        gen_kwargs = {"max_new_tokens": 10}

        with torch.no_grad():
            pt_generated_ids = transformers_model.generate(
                input_ids=inputs["input_ids"],
                input_features=inputs["input_features"],
                feature_attention_mask=inputs["feature_attention_mask"],
                attention_mask=inputs["attention_mask"],
                **gen_kwargs,
            )
        if hasattr(pt_generated_ids, "sequences"):
            pt_generated_ids = pt_generated_ids.sequences

        prompt_len = inputs["input_ids"].shape[1]
        pt_text = processor.batch_decode(pt_generated_ids[:, prompt_len:], skip_special_tokens=True)[0]

        return {
            "input_features": inputs["input_features"],
            "decoder_input_ids": inputs["input_ids"],
            "attention_mask": inputs.get("feature_attention_mask"),
            "pt_text": pt_text,
            "gen_kwargs": gen_kwargs,
            "decode_fn": lambda ids, prompt_len: processor.batch_decode(ids[:, prompt_len:], skip_special_tokens=True)[
                0
            ],
            "preprocess_check": None,
            "pt_model": transformers_model,
        }

    def _get_pt_reference_sense_voice(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout

        from funasr import AutoModel
        from funasr.utils.load_utils import extract_fbank

        model_id = MODEL_NAMES["sense_voice"]
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            pt_model = AutoModel(model=model_id, hub="hf", trust_remote_code=True, device="cpu", disable_update=True)

        audio_data, sample_rate = self._generate_audio_data()
        audio_tensor = torch.from_numpy(audio_data)

        speech, speech_lengths = extract_fbank(audio_tensor, data_type="sound", frontend=pt_model.kwargs["frontend"])

        with redirect_stdout(buf), redirect_stderr(buf):
            args = pt_model.kwargs
            args["data_type"] = "fbank"
            pt_result = pt_model.model.inference(speech, speech_lengths, **args)
        pt_text = pt_result[0][0]["text"]

        return {
            "input_features": speech,
            "speech_lengths": speech_lengths,
            "decode_fn": lambda ids, prompt_len: ids[0],
            "pt_text": pt_text,
            "preprocess_check": None,
            "gen_kwargs": {},
            "pt_model": pt_model,
            "attention_mask": None,
        }


@pytest.mark.skipif(
    is_transformers_version("<", "5.13"),
    reason="HuggingFace-native Qwen3-ASR checkpoints need transformers>=5.13.",
)
class OVQwen3ASRHFTest(unittest.TestCase):
    """
    HuggingFace-native Qwen3-ASR (`Qwen3ASRForConditionalGeneration`) and the Qwen3 forced aligner
    (`Qwen3ASRForTokenClassification`), exported as audio encoder, text embeddings and language model.
    """

    # the default CPU key/value cache precision is compressed, which moves the decode logits by about 1e-4
    F32_KV_CONFIG = {**F32_CONFIG, "KV_CACHE_PRECISION": "f32"}

    def _generate_audio_data(self):
        # long enough for several attention windows, with spectral content that changes over time
        sample_rate = 16000
        duration = 30
        t = np.linspace(0, duration, sample_rate * duration, endpoint=False)
        audio_data = (0.5 * np.sin(2 * np.pi * (200 + 40 * t) * t)).astype(np.float32)
        return audio_data, sample_rate

    def _get_asr_inputs(self, processor, audio_data, context=""):
        # `apply_transcription_request(audio, prompt=context)` writes the context into the system message; the tiny
        # fixture's chat template predates that call, so the same chat is built here
        text_prompt = processor.apply_chat_template(
            [
                {"role": "system", "content": context},
                {"role": "user", "content": [{"type": "audio", "audio": ""}]},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        self.assertIn(context, text_prompt)
        return processor(text=text_prompt, audio=audio_data, return_tensors="pt")

    @parameterized.expand([("no_context", ""), ("context", "Vocabulary: OpenVINO, Qwen.")])
    def test_compare_to_transformers(self, test_name, context):
        from transformers import Qwen3ASRForConditionalGeneration

        model_id = MODEL_NAMES["qwen3_asr_hf"]
        set_seed(SEED)
        processor = AutoProcessor.from_pretrained(model_id)
        audio_data, _ = self._generate_audio_data()
        inputs = self._get_asr_inputs(processor, audio_data, context)

        pt_model = Qwen3ASRForConditionalGeneration.from_pretrained(model_id, dtype=torch.float32).eval()
        ov_model = OVModelForSpeechSeq2Seq.from_pretrained(
            model_id, export=True, ov_config=self.F32_KV_CONFIG, device=OPENVINO_DEVICE
        )
        self.assertEqual(sorted(ov_model.ov_models), ["audio_encoder", "language_model", "text_embeddings"])

        # the audio encoder graph ends with the multi-modal projector
        with torch.no_grad():
            pt_features = pt_model.get_audio_features(
                inputs["input_features"], inputs["input_features_mask"]
            ).pooler_output
        ov_features, _ = ov_model.audio_encoder.encode(inputs["input_features"], inputs["input_features_mask"])
        ov_features = torch.as_tensor(ov_features)
        self.assertEqual(tuple(ov_features.shape), tuple(pt_features.shape))
        torch.testing.assert_close(ov_features, pt_features, atol=1e-4, rtol=1e-4)

        gen_kwargs = {"max_new_tokens": 10, "do_sample": False, "output_logits": True, "return_dict_in_generate": True}
        with torch.no_grad():
            pt_outputs = pt_model.generate(**inputs, **gen_kwargs)
        ov_outputs = ov_model.generate(**inputs, **gen_kwargs)
        self.assertTrue(torch.equal(pt_outputs.sequences, ov_outputs.sequences))
        for pt_logits, ov_logits in zip(pt_outputs.logits, ov_outputs.logits):
            torch.testing.assert_close(ov_logits, pt_logits, atol=1e-4, rtol=1e-4)

        del pt_model, ov_model
        gc.collect()

    def test_save_and_load(self):
        model_id = MODEL_NAMES["qwen3_asr_hf"]
        processor = AutoProcessor.from_pretrained(model_id)
        inputs = self._get_asr_inputs(processor, self._generate_audio_data()[0])
        ov_model = OVModelForSpeechSeq2Seq.from_pretrained(
            model_id, export=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        expected = ov_model.generate(**inputs, max_new_tokens=5, do_sample=False)
        with TemporaryDirectory() as tmp_dir:
            ov_model.save_pretrained(tmp_dir)
            loaded = OVModelForSpeechSeq2Seq.from_pretrained(tmp_dir, ov_config=F32_CONFIG, device=OPENVINO_DEVICE)
            self.assertEqual(type(loaded).__name__, "_OVModelForQwen3ASR")
            self.assertTrue(torch.equal(loaded.generate(**inputs, max_new_tokens=5, do_sample=False), expected))
            del loaded
        del ov_model
        gc.collect()

    def test_forced_aligner_compare_to_transformers(self):
        from transformers import Qwen3ASRForTokenClassification

        model_id = MODEL_NAMES["qwen3_asr_forced_aligner"]
        set_seed(SEED)
        processor = AutoProcessor.from_pretrained(model_id)
        audio_data, _ = self._generate_audio_data()
        inputs, word_lists = processor.prepare_forced_aligner_inputs(
            audio=audio_data, transcript="hello world this is a test", language="English"
        )

        pt_model = Qwen3ASRForTokenClassification.from_pretrained(model_id, dtype=torch.float32).eval()
        ov_model = OVModelForQwen3ASRForcedAligner.from_pretrained(
            model_id, export=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        with torch.no_grad():
            pt_logits = pt_model(**inputs).logits
        ov_logits = ov_model(**inputs).logits
        torch.testing.assert_close(ov_logits, pt_logits, atol=1e-4, rtol=1e-4)

        timestamp_token_id = pt_model.config.timestamp_token_id
        pt_timestamps = processor.decode_forced_alignment(
            logits=pt_logits,
            input_ids=inputs["input_ids"],
            word_lists=word_lists,
            timestamp_token_id=timestamp_token_id,
        )
        ov_timestamps = processor.decode_forced_alignment(
            logits=ov_logits,
            input_ids=inputs["input_ids"],
            word_lists=word_lists,
            timestamp_token_id=ov_model.config.timestamp_token_id,
        )
        self.assertEqual(pt_timestamps, ov_timestamps)

        # a second call starts from a fresh language model state
        torch.testing.assert_close(ov_model(**inputs).logits, ov_logits)

        with TemporaryDirectory() as tmp_dir:
            ov_model.save_pretrained(tmp_dir)
            loaded = OVModelForQwen3ASRForcedAligner.from_pretrained(
                tmp_dir, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
            )
            torch.testing.assert_close(loaded(**inputs).logits, ov_logits)
            del loaded

        del pt_model, ov_model
        gc.collect()

    @parameterized.expand(
        [
            ("qwen3_asr_hf", "automatic-speech-recognition-with-past"),
            ("qwen3_asr_forced_aligner", "token-classification"),
        ]
    )
    def test_exporters_cli_int8(self, model_arch, task):
        with TemporaryDirectory() as tmpdir:
            subprocess.run(
                f"optimum-cli export openvino --model {MODEL_NAMES[model_arch]} --task {task} --weight-format int8 {tmpdir}",
                shell=True,
                check=True,
            )
            for part, expected in _ARCHITECTURES_TO_EXPECTED_INT8[model_arch].items():
                file_name = "openvino_language_model.xml" if part == "language_model" else f"openvino_{part}_model.xml"
                model = openvino.Core().read_model(Path(tmpdir) / file_name)
                self.assertEqual(get_num_quantized_nodes(model)[1]["int8"], expected, part)

            processor = AutoProcessor.from_pretrained(tmpdir)
            audio_data, _ = self._generate_audio_data()
            if model_arch == "qwen3_asr_forced_aligner":
                ov_model = OVModelForQwen3ASRForcedAligner.from_pretrained(tmpdir, device=OPENVINO_DEVICE)
                inputs, _ = processor.prepare_forced_aligner_inputs(
                    audio=audio_data, transcript="hello world", language="English"
                )
                self.assertEqual(ov_model(**inputs).logits.shape[:2], inputs["input_ids"].shape)
            else:
                ov_model = OVModelForSpeechSeq2Seq.from_pretrained(tmpdir, device=OPENVINO_DEVICE)
                inputs = self._get_asr_inputs(processor, audio_data)
                outputs = ov_model.generate(**inputs, max_new_tokens=3, do_sample=False)
                self.assertEqual(outputs.shape[1], inputs["input_ids"].shape[1] + 3)
            del ov_model
            gc.collect()

    def test_load_with_the_wrong_class(self):
        # the speech recognition model and the forced aligner share `model_type`, only `architectures` tells them apart
        with TemporaryDirectory() as asr_dir, TemporaryDirectory() as aligner_dir:
            OVModelForSpeechSeq2Seq.from_pretrained(MODEL_NAMES["qwen3_asr_hf"], export=True).save_pretrained(asr_dir)
            OVModelForQwen3ASRForcedAligner.from_pretrained(
                MODEL_NAMES["qwen3_asr_forced_aligner"], export=True
            ).save_pretrained(aligner_dir)

            with self.assertRaisesRegex(ValueError, "OVModelForQwen3ASRForcedAligner"):
                OVModelForSpeechSeq2Seq.from_pretrained(aligner_dir)
            with self.assertRaisesRegex(ValueError, "OVModelForSpeechSeq2Seq"):
                OVModelForQwen3ASRForcedAligner.from_pretrained(asr_dir)
            with self.assertRaisesRegex(ValueError, "OVModelForSpeechSeq2Seq"):
                OVModelForTokenClassification.from_pretrained(asr_dir)
            self.assertIsInstance(
                OVModelForTokenClassification.from_pretrained(aligner_dir), OVModelForQwen3ASRForcedAligner
            )

    def test_qwen_asr_checkpoint_needs_transformers_4_57_6(self):
        # the `qwen_asr` layout is only exported with transformers==4.57.6: the error names that version instead of
        # failing later on the missing `thinker` submodule
        with TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "transformers==4.57.6"):
                main_export(
                    model_name_or_path=MODEL_NAMES["qwen3_asr"], output=tmpdir, task="automatic-speech-recognition"
                )
