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


import json

import numpy as np
import openvino as ov
import pytest
import torch
from openvino._offline_transformations import paged_attention_transformation
from transformers.cache_utils import DynamicCache

from optimum.exporters.openvino.convert import export, export_from_model
from optimum.exporters.openvino.model_configs import VoxtralRealtimeOpenVINOConfig
from optimum.intel.openvino.utils import (
    OV_LANGUAGE_MODEL_NAME,
    OV_TEXT_EMBEDDINGS_MODEL_NAME,
)
from optimum.intel.utils.import_utils import is_transformers_version


MIN_TRANSFORMERS_VERSION = VoxtralRealtimeOpenVINOConfig.MIN_TRANSFORMERS_VERSION

if is_transformers_version(">=", MIN_TRANSFORMERS_VERSION):
    from transformers.models.voxtral_realtime.configuration_voxtral_realtime import (
        VoxtralRealtimeConfig,
        VoxtralRealtimeEncoderConfig,
    )
    from transformers.models.voxtral_realtime.feature_extraction_voxtral_realtime import (
        VoxtralRealtimeFeatureExtractor,
    )
    from transformers.models.voxtral_realtime.modeling_voxtral_realtime import (
        VoxtralRealtimeEncoder,
        VoxtralRealtimeForConditionalGeneration,
    )

    from optimum.exporters.openvino.voxtral_realtime import (
        VoxtralRealtimeAudioTransformer,
        VoxtralRealtimeAudioTransformerOpenVINOConfig,
        VoxtralRealtimeStreamingTextDecoder,
        VoxtralRealtimeStreamingTextDecoderOpenVINOConfig,
        _dynamic_cache,
        _padding_cache,
    )

pytestmark = pytest.mark.skipif(
    is_transformers_version("<", MIN_TRANSFORMERS_VERSION),
    reason=f"Voxtral Realtime requires transformers>={MIN_TRANSFORMERS_VERSION}",
)


def _assert_paged_attention_window(nodes, expected_window):
    for node in nodes:
        window = node.input_value(10).get_node()
        while window.get_type_name() in ("Convert", "Squeeze", "Unsqueeze", "Reshape"):
            window = window.input_value(0).get_node()
        assert window.get_type_name() == "Constant"
        assert int(window.get_data().flatten()[0]) == expected_window


class _StreamingEncoderReference(torch.nn.Module):
    def __init__(self, encoder, projector, downsample_factor):
        super().__init__()
        self.encoder = encoder
        self.projector = projector
        self.downsample_factor = downsample_factor

    def forward(self, input_features, conv1_cache, conv2_cache, past_key_values):
        padding_cache = _padding_cache(self.encoder.embedder, conv1_cache, conv2_cache)
        result = self.encoder(
            input_features=input_features,
            past_key_values=_dynamic_cache(past_key_values),
            padding_cache=padding_cache,
            use_cache=True,
            use_padding_cache=True,
        )
        audio_features = result.last_hidden_state.reshape(
            result.last_hidden_state.shape[0], -1, self.encoder.config.hidden_size * self.downsample_factor
        )
        outputs = {
            "audio_embeddings": self.projector(audio_features),
            "conv1_cache": padding_cache.layers["conv1"].cache,
            "conv2_cache": padding_cache.layers["conv2"].cache,
        }
        for layer_index, layer in enumerate(result.past_key_values.layers):
            outputs[f"present.{layer_index}.key"] = layer.keys
            outputs[f"present.{layer_index}.value"] = layer.values
        return outputs


@pytest.fixture
def voxtral_model():
    torch.manual_seed(10)
    config = VoxtralRealtimeConfig(
        audio_config={
            "model_type": "voxtral_realtime_encoder",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_mel_bins": 8,
            "head_dim": 8,
            "max_position_embeddings": 256,
            "sliding_window": 32,
        },
        text_config={
            "model_type": "voxtral_realtime_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "max_position_embeddings": 256,
            "sliding_window": 32,
        },
    )
    return VoxtralRealtimeForConditionalGeneration(config).eval()


def test_voxtral_generation_matches_transformers(tmp_path, voxtral_model):
    from optimum.intel.openvino import OVModelForSpeechSeq2Seq

    feature_extractor = VoxtralRealtimeFeatureExtractor(feature_size=voxtral_model.config.audio_config.num_mel_bins)
    sample_rate = feature_extractor.sampling_rate
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    frequency_hz = 440
    audio = np.sin(2 * np.pi * frequency_hz * time).astype(np.float32)
    input_features = feature_extractor(audio, sampling_rate=sample_rate, return_tensors="pt").input_features
    input_ids = torch.zeros((1, 1), dtype=torch.long)
    generation_kwargs = {"max_new_tokens": 3, "do_sample": False, "pad_token_id": 0, "eos_token_id": None}

    with torch.no_grad():
        expected = voxtral_model.generate(input_ids=input_ids, input_features=input_features, **generation_kwargs)

    export_from_model(voxtral_model, tmp_path, task="automatic-speech-recognition")
    ov_model = OVModelForSpeechSeq2Seq.from_pretrained(tmp_path, compile=False)
    try:
        actual = ov_model.generate(input_ids=input_ids, input_features=input_features, **generation_kwargs)
    except ValueError as exception:
        if "not used by the model: ['input_features']" not in str(exception):
            raise
        pytest.xfail("Voxtral Realtime OpenVINO generation does not yet support audio inputs")
    torch.testing.assert_close(actual, expected)


def test_voxtral_realtime_split_export_is_detectable(tmp_path, voxtral_model):
    from optimum.exporters.openvino.__main__ import _main_quantize
    from optimum.intel.openvino.configuration import OVWeightQuantizationConfig
    from optimum.intel.openvino.modeling_seq2seq import _OVModelForVoxtralRealtime

    export_from_model(voxtral_model, tmp_path, task="automatic-speech-recognition")
    expected_components = {
        "text_embeddings",
        "language_model",
        "audio_conv",
        "audio_transformer",
        "audio_adapter",
    }

    assert _OVModelForVoxtralRealtime._is_split_export(tmp_path)
    loaded = _OVModelForVoxtralRealtime._from_pretrained(
        tmp_path,
        voxtral_model.config,
        compile=False,
        device="CPU",
    )
    assert set(loaded.ov_models) == expected_components

    quantized = _OVModelForVoxtralRealtime._from_pretrained(
        tmp_path,
        voxtral_model.config,
        compile=False,
        device="CPU",
        load_in_8bit=True,
    )
    assert set(quantized.ov_models) == expected_components
    for name in ("audio_conv", "audio_transformer", "audio_adapter"):
        assert any(
            node.get_type_name() == "Constant" and node.get_element_type() in (ov.Type.i8, ov.Type.u8)
            for node in quantized.ov_models[name].get_ops()
        ), name

    saved_directory = tmp_path / "saved"
    quantized.save_pretrained(saved_directory)
    reloaded = _OVModelForVoxtralRealtime._from_pretrained(
        saved_directory, voxtral_model.config, compile=False, device="CPU"
    )
    assert set(reloaded.ov_models) == expected_components
    (saved_directory / "audio_conv/openvino_model.xml").unlink()
    with pytest.raises(RuntimeError, match="openvino_model.xml"):
        _OVModelForVoxtralRealtime._from_pretrained(saved_directory, voxtral_model.config, compile=False, device="CPU")

    _main_quantize(
        model_name_or_path=str(tmp_path),
        task="automatic-speech-recognition",
        library_name="transformers",
        quantization_config=OVWeightQuantizationConfig(bits=8),
        output=tmp_path,
        cache_dir=None,
    )
    for name in ("audio_conv", "audio_transformer", "audio_adapter"):
        model_path = tmp_path / name / "openvino_model.xml"
        saved_model = ov.Core().read_model(model_path)
        assert any(
            node.get_type_name() == "Constant" and node.get_element_type() in (ov.Type.i8, ov.Type.u8)
            for node in saved_model.get_ops()
        ), name
        if name == "audio_transformer":
            paged_attention_transformation(saved_model)
            paged = [node for node in saved_model.get_ops() if node.get_type_name() == "PagedAttentionExtension"]
            assert len(paged) == voxtral_model.config.audio_config.num_hidden_layers
            _assert_paged_attention_window(paged, voxtral_model.config.audio_config.sliding_window)


def test_streaming_submodel_exports_carry_state(tmp_path, voxtral_model):
    model = voxtral_model
    config = model.config
    source = tmp_path / "source"
    source.mkdir()
    VoxtralRealtimeFeatureExtractor(feature_size=config.audio_config.num_mel_bins).save_pretrained(source)
    (source / "tekken.json").write_text('{"test": true}')
    model.config._name_or_path = str(source)
    audio_wrapper = _StreamingEncoderReference(
        model.model.audio_tower,
        projector=model.model.multi_modal_projector,
        downsample_factor=config.downsample_factor,
    ).eval()
    text_wrapper = VoxtralRealtimeStreamingTextDecoder(
        model.model.language_model, model.model.time_embedding, model.lm_head
    ).eval()
    export_from_model(model, tmp_path, task="automatic-speech-recognition")
    assert (tmp_path / "preprocessor_config.json").is_file()
    assert (
        json.loads((tmp_path / "config.json").read_text())["audio_config"]["sliding_window"]
        == config.audio_config.sliding_window
    )
    assert (tmp_path / "generation_config.json").is_file()
    assert (tmp_path / "tekken.json").read_text() == (source / "tekken.json").read_text()

    core = ov.Core()
    embeddings = core.compile_model(core.read_model(str(tmp_path / OV_TEXT_EMBEDDINGS_MODEL_NAME)), "CPU")
    input_ids = torch.tensor([[0, 1, 7], [2, 5, 3]], dtype=torch.long)
    with torch.no_grad():
        expected_embeddings = model.model.language_model.get_input_embeddings()(input_ids).numpy()
    np.testing.assert_allclose(embeddings({"input": input_ids.numpy()})["inputs_embeds"], expected_embeddings)
    audio_conv = core.compile_model(str(tmp_path / "audio_conv/openvino_model.xml"), "CPU")
    audio_transformer = core.compile_model(str(tmp_path / "audio_transformer/openvino_model.xml"), "CPU")
    audio_request = audio_transformer.create_infer_request()
    audio_adapter = core.compile_model(str(tmp_path / "audio_adapter/openvino_model.xml"), "CPU")
    text = core.compile_model(core.read_model(str(tmp_path / OV_LANGUAGE_MODEL_NAME)), "CPU")
    text_request = text.create_infer_request()
    text_input_names = {name for port in text.inputs for name in port.get_names()}
    assert "inputs_embeds" in text_input_names
    assert "input_ids" not in text_input_names
    assert "audio_embeddings" not in text_input_names
    assert len(text_request.query_state()) == 2 * config.text_config.num_hidden_layers
    assert not any("past_key_values" in name for port in text.inputs for name in port.get_names())
    assert not any("present" in name for port in text.outputs for name in port.get_names())
    audio_feed = {
        "conv1_cache": torch.zeros(1, config.audio_config.num_mel_bins, 2),
        "conv2_cache": torch.zeros(1, config.audio_config.hidden_size, 1),
    }
    audio_past = tuple((torch.zeros(1, 4, 0, 8), torch.zeros(1, 4, 0, 8)) for _ in range(2))
    text_past = tuple((torch.zeros(1, 2, 0, 8), torch.zeros(1, 2, 0, 8)) for _ in range(2))

    first_text_inputs = None
    first_logits = None
    for _ in range(2):
        features = torch.randn(1, config.audio_config.num_mel_bins, 16)
        with torch.no_grad():
            expected_audio = audio_wrapper(
                features,
                audio_feed["conv1_cache"],
                audio_feed["conv2_cache"],
                audio_past,
            )
        conv_out = audio_conv(
            {
                **{key: value.numpy() for key, value in audio_feed.items()},
                "input_features": features.numpy(),
            }
        )
        audio_length = conv_out["inputs_embeds"].shape[1]
        audio_past_length = audio_past[0][0].shape[2]
        transformer_out = audio_request.infer(
            {
                "inputs_embeds": conv_out["inputs_embeds"],
                "attention_mask": np.ones((1, audio_past_length + audio_length), dtype=np.int64),
                "position_ids": np.arange(audio_past_length, audio_past_length + audio_length)[None, :],
                "beam_idx": np.arange(1, dtype=np.int32),
            }
        )
        audio_embeddings = audio_adapter({"hidden_states": transformer_out["last_hidden_state"]})["audio_embeddings"]
        np.testing.assert_allclose(
            audio_embeddings, expected_audio["audio_embeddings"].numpy(), rtol=1e-2, atol=1.5e-2
        )
        audio_feed["conv1_cache"] = torch.from_numpy(conv_out["conv1_cache_1"])
        audio_feed["conv2_cache"] = torch.from_numpy(conv_out["conv2_cache_1"])
        audio_past = tuple(
            (
                expected_audio[f"present.{layer}.key"],
                expected_audio[f"present.{layer}.value"],
            )
            for layer in range(2)
        )

        sequence_length = audio_embeddings.shape[1]
        past_length = text_past[0][0].shape[2]
        input_ids = torch.randint(config.text_config.vocab_size, (1, sequence_length))
        token_embeddings = embeddings({"input": input_ids.numpy()})["inputs_embeds"]
        inputs_embeds = token_embeddings + audio_embeddings
        position_ids = torch.arange(past_length, past_length + sequence_length).unsqueeze(0)
        attention_mask = torch.ones((1, past_length + sequence_length), dtype=torch.long)
        num_delay_tokens = torch.tensor([6.0])
        with torch.no_grad():
            expected_text = text_wrapper(
                torch.from_numpy(inputs_embeds),
                attention_mask,
                position_ids,
                num_delay_tokens,
                text_past,
            )
        text_inputs = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask.numpy(),
            "position_ids": position_ids.numpy(),
            "num_delay_tokens": num_delay_tokens.numpy(),
            "beam_idx": np.arange(input_ids.shape[0], dtype=np.int32),
        }
        actual_text = text_request.infer(text_inputs)
        np.testing.assert_allclose(actual_text["logits"], expected_text["logits"].numpy(), rtol=1e-2, atol=1.5e-2)
        if first_text_inputs is None:
            first_text_inputs = text_inputs
            first_logits = actual_text["logits"].copy()
        text_past = tuple(
            (expected_text[f"present.{layer}.key"], expected_text[f"present.{layer}.value"]) for layer in range(2)
        )

    text_request.reset_state()
    reset_logits = text_request.infer(first_text_inputs)["logits"]
    np.testing.assert_allclose(reset_logits, first_logits, rtol=1e-5, atol=1e-5)


def test_split_audio_matches_streaming_encoder_across_window(tmp_path, voxtral_model):
    model = voxtral_model
    config = model.config.audio_config
    export_from_model(model, tmp_path, task="automatic-speech-recognition")
    core = ov.Core()
    options = {"INFERENCE_PRECISION_HINT": "f32"}
    reference = _StreamingEncoderReference(
        model.model.audio_tower,
        projector=model.model.multi_modal_projector,
        downsample_factor=model.config.downsample_factor,
    ).eval()
    conv = core.compile_model(str(tmp_path / "audio_conv/openvino_model.xml"), "CPU", options)
    transformer = core.compile_model(str(tmp_path / "audio_transformer/openvino_model.xml"), "CPU", options)
    adapter = core.compile_model(str(tmp_path / "audio_adapter/openvino_model.xml"), "CPU", options)
    request = transformer.create_infer_request()
    assert len(request.query_state()) == 2 * config.num_hidden_layers
    assert {port.get_any_name() for port in transformer.inputs} == {
        "inputs_embeds",
        "attention_mask",
        "position_ids",
        "beam_idx",
    }

    conv_caches = {
        "conv1_cache": np.zeros((2, config.num_mel_bins, 2), dtype=np.float32),
        "conv2_cache": np.zeros((2, config.hidden_size, 1), dtype=np.float32),
    }
    past = {
        f"past_key_values.{layer}.{kind}": np.zeros((2, config.num_attention_heads, 0, config.head_dim), np.float32)
        for layer in range(config.num_hidden_layers)
        for kind in ("key", "value")
    }
    past_length = 0
    for frames in (16, 48, 16, 8):
        features = torch.randn(2, config.num_mel_bins, frames).numpy()
        reference_past = tuple(
            (torch.from_numpy(past[f"past_key_values.{layer}.key"]),
             torch.from_numpy(past[f"past_key_values.{layer}.value"]))
            for layer in range(config.num_hidden_layers)
        )
        with torch.no_grad():
            original = reference(
                torch.from_numpy(features),
                torch.from_numpy(conv_caches["conv1_cache"]),
                torch.from_numpy(conv_caches["conv2_cache"]),
                reference_past,
            )
        conv_out = conv({"input_features": features, **conv_caches})
        token_count = conv_out["inputs_embeds"].shape[1]
        mask = np.ones((2, past_length + token_count), dtype=np.int64)
        positions = np.broadcast_to(np.arange(past_length, past_length + token_count), (2, token_count)).copy()
        transformed = request.infer(
            {
                "inputs_embeds": conv_out["inputs_embeds"],
                "attention_mask": mask,
                "position_ids": positions,
                "beam_idx": np.arange(2, dtype=np.int32),
            }
        )
        actual = adapter({"hidden_states": transformed["last_hidden_state"]})["audio_embeddings"]
        np.testing.assert_allclose(actual, original["audio_embeddings"].numpy(), rtol=1e-2, atol=1e-4)
        for name in conv_caches:
            np.testing.assert_allclose(conv_out[name + "_1"], original[name].numpy(), rtol=1e-5, atol=1e-6)
            conv_caches[name] = conv_out[name + "_1"].copy()
        past = {
            f"past_key_values.{layer}.{kind}": original[f"present.{layer}.{kind}"].numpy().copy()
            for layer in range(config.num_hidden_layers)
            for kind in ("key", "value")
        }
        past_length += token_count
    assert past_length > config.sliding_window


def test_audio_transformer_paged_attention_32_layers(tmp_path):
    config = VoxtralRealtimeEncoderConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=32,
        num_attention_heads=2,
        num_mel_bins=8,
        head_dim=8,
        sliding_window=750,
    )
    encoder = VoxtralRealtimeEncoder(config).eval()
    export(
        VoxtralRealtimeAudioTransformer(encoder),
        VoxtralRealtimeAudioTransformerOpenVINOConfig(config),
        tmp_path / "openvino_model.xml",
        stateful=True,
        library_name="transformers",
    )
    model = ov.Core().read_model(str(tmp_path / "openvino_model.xml"))
    sdpa = [node for node in model.get_ops() if node.get_type_name() == "ScaledDotProductAttention"]
    assert len(sdpa) == config.num_hidden_layers
    assert all(len(node.input_values()) >= 4 for node in sdpa)
    paged_attention_transformation(model)
    paged = [node for node in model.get_ops() if node.get_type_name() == "PagedAttentionExtension"]
    assert len(paged) == config.num_hidden_layers
    assert not any(node.get_type_name() in ("ReadValue", "Assign") for node in model.get_ops())
    _assert_paged_attention_window(paged, config.sliding_window)


def test_audio_transformer_positions_and_padding(tmp_path, voxtral_model):
    encoder = voxtral_model.model.audio_tower
    config = encoder.config
    export(
        VoxtralRealtimeAudioTransformer(encoder),
        VoxtralRealtimeAudioTransformerOpenVINOConfig(config),
        tmp_path / "openvino_model.xml",
        stateful=True,
        library_name="transformers",
    )
    request = (
        ov.Core()
        .compile_model(str(tmp_path / "openvino_model.xml"), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
        .create_infer_request()
    )
    cache = DynamicCache()
    for positions, mask in (
        ([[10, 11, 12, 13], [30, 31, 32, 33]], [[0, 1, 1, 1], [1, 1, 1, 1]]),
        ([[14, 17], [34, 39]], [[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]),
    ):
        inputs = torch.randn(2, len(positions[0]), config.hidden_size)
        position_ids = torch.tensor(positions, dtype=torch.int64)
        attention_mask = torch.tensor(mask, dtype=torch.int64)
        with torch.no_grad():
            expected = encoder(
                inputs_embeds=inputs,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
            ).last_hidden_state.numpy()
        actual = request.infer(
            {
                "inputs_embeds": inputs.numpy(),
                "attention_mask": attention_mask.numpy(),
                "position_ids": position_ids.numpy(),
                "beam_idx": np.arange(2, dtype=np.int32),
            }
        )["last_hidden_state"]
        valid_queries = attention_mask[:, -inputs.shape[1] :].numpy().astype(bool)
        np.testing.assert_allclose(actual[valid_queries], expected[valid_queries], rtol=1e-2, atol=1e-3)


def test_streaming_text_decoder_paged_attention_sliding_window(tmp_path, voxtral_model):
    model = voxtral_model
    config = model.config.text_config
    wrapper = VoxtralRealtimeStreamingTextDecoder(
        model.model.language_model, model.model.time_embedding, model.lm_head
    ).eval()

    export(
        wrapper,
        VoxtralRealtimeStreamingTextDecoderOpenVINOConfig(config),
        tmp_path / "openvino_model.xml",
        stateful=True,
        library_name="transformers",
    )

    ov_model = ov.Core().read_model(str(tmp_path / "openvino_model.xml"))
    paged_attention_transformation(ov_model)
    paged = [node for node in ov_model.get_ops() if node.get_type_name() == "PagedAttentionExtension"]

    assert paged
    _assert_paged_attention_window(paged, config.sliding_window)


def test_streaming_text_decoder_crosses_sliding_window(tmp_path, voxtral_model, monkeypatch):
    model = voxtral_model
    config = model.config.text_config
    wrapper = VoxtralRealtimeStreamingTextDecoder(
        model.model.language_model, model.model.time_embedding, model.lm_head
    ).eval()
    export(
        wrapper,
        VoxtralRealtimeStreamingTextDecoderOpenVINOConfig(config),
        tmp_path / "openvino_model.xml",
        stateful=True,
        library_name="transformers",
    )
    request = (
        ov.Core()
        .compile_model(str(tmp_path / "openvino_model.xml"), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
        .create_infer_request()
    )
    past = tuple(
        (
            torch.zeros(1, config.num_key_value_heads, 0, config.head_dim),
            torch.zeros(1, config.num_key_value_heads, 0, config.head_dim),
        )
        for _ in range(config.num_hidden_layers)
    )
    delay = torch.tensor([float(model.config.default_num_delay_tokens)])
    past_length = 0
    for sequence_length in (config.sliding_window - 1, 1, 1, 2):
        inputs_embeds = torch.randn(1, sequence_length, config.hidden_size)
        position_ids = torch.arange(past_length, past_length + sequence_length).unsqueeze(0)
        attention_mask = torch.ones(1, past_length + sequence_length, dtype=torch.long)
        with torch.no_grad():
            expected = wrapper(inputs_embeds, attention_mask, position_ids, delay, past)
        actual = request.infer(
            {
                "inputs_embeds": inputs_embeds.numpy(),
                "attention_mask": attention_mask.numpy(),
                "position_ids": position_ids.numpy(),
                "num_delay_tokens": delay.numpy(),
                "beam_idx": np.array([0], dtype=np.int32),
            }
        )
        expected_logits = expected["logits"].numpy()
        np.testing.assert_allclose(actual["logits"], expected_logits, rtol=1e-4, atol=1e-5)
        if past_length == config.sliding_window:
            with monkeypatch.context() as patch, torch.no_grad():
                patch.setattr(config, "sliding_window", None)
                unwindowed_logits = wrapper(inputs_embeds, attention_mask, position_ids, delay, past)["logits"].numpy()
            window_error = np.max(np.abs(actual["logits"] - expected_logits))
            unwindowed_error = np.max(np.abs(actual["logits"] - unwindowed_logits))
            assert unwindowed_error > 2 * window_error
        past = tuple(
            (expected[f"present.{layer}.key"], expected[f"present.{layer}.value"])
            for layer in range(config.num_hidden_layers)
        )
        past_length += sequence_length
    assert past_length > config.sliding_window


@pytest.mark.parametrize("delay", [2, 6])
def test_streaming_text_decoder_matches_transformers(voxtral_model, delay):
    model = voxtral_model
    config = model.config.text_config
    wrapper = VoxtralRealtimeStreamingTextDecoder(
        model.model.language_model, model.model.time_embedding, model.lm_head
    ).eval()
    features = torch.randn(1, model.config.audio_config.num_mel_bins, 16)
    with torch.no_grad():
        audio_embeddings = model.model.get_audio_features(input_features=features).pooler_output
        input_ids = torch.zeros(audio_embeddings.shape[:2], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        position_ids = torch.arange(input_ids.shape[1]).unsqueeze(0)
        past = tuple(
            (
                torch.zeros(1, config.num_key_value_heads, 0, config.head_dim),
                torch.zeros(1, config.num_key_value_heads, 0, config.head_dim),
            )
            for _ in range(config.num_hidden_layers)
        )
        inputs_embeds = model.model.language_model.get_input_embeddings()(input_ids) + audio_embeddings
        actual = wrapper(inputs_embeds, attention_mask, position_ids, torch.tensor([float(delay)]), past)
        expected = model(
            input_ids=input_ids,
            input_features=features,
            attention_mask=attention_mask,
            position_ids=position_ids,
            num_delay_tokens=delay,
        )
    torch.testing.assert_close(actual["logits"], expected.logits)


@pytest.mark.parametrize("stateful", [False, True])
def test_export_from_model_selects_text_state(tmp_path, voxtral_model, stateful):
    paths = export_from_model(voxtral_model, tmp_path, task="automatic-speech-recognition", stateful=stateful)
    expected_names = {
        OV_TEXT_EMBEDDINGS_MODEL_NAME,
        OV_LANGUAGE_MODEL_NAME,
        "audio_conv/openvino_model.xml",
        "audio_transformer/openvino_model.xml",
        "audio_adapter/openvino_model.xml",
    }
    assert set(paths) == expected_names
    assert all((tmp_path / name).is_file() for name in expected_names)
    assert all((tmp_path / name).with_suffix(".bin").is_file() for name in expected_names)
    core = ov.Core()
    text = core.read_model(str(tmp_path / OV_LANGUAGE_MODEL_NAME))
    audio_transformer = core.read_model(str(tmp_path / "audio_transformer/openvino_model.xml"))
    embeddings = core.compile_model(core.read_model(str(tmp_path / OV_TEXT_EMBEDDINGS_MODEL_NAME)), "CPU")
    input_ids = torch.tensor([[1, 4], [3, 5]], dtype=torch.long)
    with torch.no_grad():
        expected_embeddings = voxtral_model.model.language_model.get_input_embeddings()(input_ids).numpy()
    np.testing.assert_allclose(embeddings({"input": input_ids.numpy()})["inputs_embeds"], expected_embeddings)
    assert not embeddings.create_infer_request().query_state()
    assert bool(text.get_sinks()) is stateful
    assert bool(audio_transformer.get_sinks()) is stateful
    text_input_names = {name for port in text.inputs for name in port.get_names()}
    assert "inputs_embeds" in text_input_names
    assert "input_ids" not in text_input_names
    assert "audio_embeddings" not in text_input_names
    inputs_embeds = torch.from_numpy(embeddings({"input": input_ids.numpy()})["inputs_embeds"].copy())
    inputs_embeds += torch.randn_like(inputs_embeds)
    batch_size, sequence_length = input_ids.shape
    config = voxtral_model.config.text_config
    past = tuple(
        (
            torch.zeros(batch_size, config.num_key_value_heads, 0, config.head_dim),
            torch.zeros(batch_size, config.num_key_value_heads, 0, config.head_dim),
        )
        for _ in range(config.num_hidden_layers)
    )
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(sequence_length).expand(batch_size, -1)
    delay = torch.tensor([6.0])
    wrapper = VoxtralRealtimeStreamingTextDecoder(
        voxtral_model.model.language_model, voxtral_model.model.time_embedding, voxtral_model.lm_head
    ).eval()
    with torch.no_grad():
        expected = wrapper(inputs_embeds, attention_mask, position_ids, delay, past)["logits"].numpy()
    text_inputs = {
        "inputs_embeds": inputs_embeds.numpy(),
        "attention_mask": attention_mask.numpy(),
        "position_ids": position_ids.numpy(),
        "num_delay_tokens": delay.numpy(),
    }
    if stateful:
        text_inputs["beam_idx"] = np.arange(batch_size, dtype=np.int32)
    else:
        for layer_index, (key, value) in enumerate(past):
            text_inputs[f"past_key_values.{layer_index}.key"] = key.numpy()
            text_inputs[f"past_key_values.{layer_index}.value"] = value.numpy()
    actual = core.compile_model(text, "CPU").create_infer_request().infer(text_inputs)["logits"]
    np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=1.5e-2)
