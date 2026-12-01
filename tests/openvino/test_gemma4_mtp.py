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

"""Tests of Gemma4 MTP (multi-token prediction) speculative decoding: the stateless assistant model and its target."""

import unittest
from pathlib import Path
from unittest.mock import patch

import openvino as ov
import torch
from parameterized import parameterized
from transformers import AutoConfig, AutoModelForCausalLM
from utils_tests import (
    _ARCHITECTURES_TO_EXPECTED_INT8,
    F32_CONFIG,
    GEMMA4_MTP_MODELS,
    MODEL_NAMES,
    SEED,
    check_compression_state_per_model,
    get_num_quantized_nodes,
)

from optimum.exporters.openvino import main_export
from optimum.intel import (
    OVAssistantForCausalLM,
    OVConfig,
    OVGemma4AssistantForCausalLM,
    OVModelForCausalLM,
    OVModelForVisualCausalLM,
    OVWeightQuantizationConfig,
)
from optimum.intel.openvino.modeling_gemma4_mtp import (
    ASSISTANT_INPUT_NAMES,
    ASSISTANT_OUTPUT_NAMES,
    get_shared_kv_source_layers,
    is_gemma4_assistant,
)
from optimum.intel.openvino.utils import TemporaryDirectory
from optimum.intel.utils.import_utils import is_transformers_version


ASSISTANT_ARCH, TARGET_ARCH = GEMMA4_MTP_MODELS["gemma4_assistant"]


def _random_assistant_inputs(config, batch_size, kv_length, query_length=1, seed=SEED):
    """Random inputs of the assistant, shaped like the ones the MTP candidate generator feeds it."""
    generator = torch.Generator().manual_seed(seed)
    text_config = config.get_text_config()
    # the sliding-attention cache of the target holds at most `sliding_window - 1` positions
    sliding_length = min(kv_length, text_config.sliding_window - 1)
    global_head_dim = text_config.global_head_dim
    num_global_kv_heads = text_config.num_global_key_value_heads or text_config.num_key_value_heads

    def rand(*shape):
        return torch.randn(*shape, generator=generator)

    attention_mask = torch.ones(batch_size, kv_length, dtype=torch.long)
    if batch_size > 1:
        # left padding of the first sequence
        attention_mask[0, :2] = 0
    return {
        "inputs_embeds": rand(batch_size, query_length, 2 * config.backbone_hidden_size),
        "position_ids": torch.full((batch_size, query_length), kv_length, dtype=torch.long),
        "attention_mask": attention_mask,
        "shared_kv_states": {
            "full_attention": (
                rand(batch_size, num_global_kv_heads, kv_length, global_head_dim),
                rand(batch_size, num_global_kv_heads, kv_length, global_head_dim),
            ),
            "sliding_attention": (
                rand(batch_size, text_config.num_key_value_heads, sliding_length, text_config.head_dim),
                rand(batch_size, text_config.num_key_value_heads, sliding_length, text_config.head_dim),
            ),
        },
    }


@unittest.skipIf(is_transformers_version("<", "5.8"), "Gemma4 assistants need transformers >= 5.8")
class OVGemma4AssistantTest(unittest.TestCase):
    """The assistant: export, the exported contract, inference against transformers, compression."""

    @classmethod
    def setUpClass(cls):
        cls.model_id = MODEL_NAMES[ASSISTANT_ARCH]
        cls.config = AutoConfig.from_pretrained(cls.model_id)
        cls.reference = AutoModelForCausalLM.from_pretrained(cls.model_id, dtype=torch.float32).eval()

    def _export(self, tmpdir, **kwargs):
        # float32 keeps the comparison with transformers tight
        main_export(self.model_id, output=tmpdir, task="text-generation", ov_config=OVConfig(dtype="fp32"), **kwargs)
        return Path(tmpdir)

    def test_export_contract(self):
        text_config = self.config.get_text_config()
        with TemporaryDirectory() as tmpdir:
            model = ov.Core().read_model(self._export(tmpdir) / "openvino_model.xml")

            self.assertEqual(tuple(port.get_any_name() for port in model.inputs), ASSISTANT_INPUT_NAMES)
            self.assertEqual(tuple(port.get_any_name() for port in model.outputs), ASSISTANT_OUTPUT_NAMES)
            # the key/value states come from the target, so the assistant keeps no state
            self.assertEqual(len(model.get_variables()), 0)

            shapes = {port.get_any_name(): port.get_partial_shape() for port in model.inputs}
            shapes.update({port.get_any_name(): port.get_partial_shape() for port in model.outputs})
            num_global_kv_heads = text_config.num_global_key_value_heads or text_config.num_key_value_heads
            expected = {
                "inputs_embeds": [-1, -1, 2 * self.config.backbone_hidden_size],
                "position_ids": [-1, -1],
                "attention_mask": [-1, -1],
                "full_attention_key": [-1, num_global_kv_heads, -1, text_config.global_head_dim],
                "full_attention_value": [-1, num_global_kv_heads, -1, text_config.global_head_dim],
                "sliding_attention_key": [-1, text_config.num_key_value_heads, -1, text_config.head_dim],
                "sliding_attention_value": [-1, text_config.num_key_value_heads, -1, text_config.head_dim],
                "logits": [-1, -1, text_config.vocab_size],
                "last_hidden_state": [-1, -1, self.config.backbone_hidden_size],
            }
            for name, expected_shape in expected.items():
                actual = [dim.get_length() if dim.is_static else -1 for dim in shapes[name]]
                self.assertEqual(actual, expected_shape, name)

    def test_export_has_no_constant_folded_masked_embedder(self):
        # The logits outside of the clusters selected by the masked embedder are filled with a value computed from
        # the inputs. Frozen by tracing, it would be a constant of the dummy inputs of the export: the fill must
        # follow the logits of the selected clusters.
        with TemporaryDirectory() as tmpdir:
            model = OVGemma4AssistantForCausalLM.from_pretrained(self._export(tmpdir), ov_config=F32_CONFIG)
            inputs = _random_assistant_inputs(self.config, batch_size=1, kv_length=6)
            scaled = dict(inputs)
            scaled["inputs_embeds"] = inputs["inputs_embeds"] * 4.0
            logits = model(**inputs).logits
            scaled_logits = model(**scaled).logits
            # not the same fill value for different inputs
            self.assertNotEqual(logits.min().item(), scaled_logits.min().item())

    def test_loading_dispatches_to_gemma4_assistant(self):
        self.assertTrue(is_gemma4_assistant(self.model_id))
        with TemporaryDirectory() as tmpdir, TemporaryDirectory() as saved_dir:
            self._export(tmpdir)
            for model_class in (OVGemma4AssistantForCausalLM, OVAssistantForCausalLM):
                with self.subTest(model_class=model_class.__name__):
                    model = model_class.from_pretrained(tmpdir, ov_config=F32_CONFIG)
                    self.assertIsInstance(model, OVGemma4AssistantForCausalLM)

            # export on the fly, save and load again
            model = OVAssistantForCausalLM.from_pretrained(self.model_id, export=True, ov_config=F32_CONFIG)
            self.assertIsInstance(model, OVGemma4AssistantForCausalLM)
            model.save_pretrained(saved_dir)
            self.assertTrue((Path(saved_dir) / "openvino_model.xml").is_file())
            reloaded = OVAssistantForCausalLM.from_pretrained(saved_dir, ov_config=F32_CONFIG)
            self.assertIsInstance(reloaded, OVGemma4AssistantForCausalLM)
            inputs = _random_assistant_inputs(self.config, batch_size=1, kv_length=6)
            self.assertTrue(torch.equal(model(**inputs).logits, reloaded(**inputs).logits))

    def test_rejects_a_model_that_is_not_an_assistant(self):
        with TemporaryDirectory() as tmpdir:
            OVModelForCausalLM.from_pretrained(MODEL_NAMES["gpt2"], export=True).save_pretrained(tmpdir)
            self.assertFalse(is_gemma4_assistant(tmpdir))
            with self.assertRaisesRegex(ValueError, "not a Gemma4 assistant"):
                OVGemma4AssistantForCausalLM.from_pretrained(tmpdir)

    @parameterized.expand(
        [
            # (batch_size, kv_length, query_length): the assistant drafts from a single position
            ("single_sequence", 1, 6, 1),
            ("batch_with_padding", 2, 17, 1),
            ("longer_context", 1, 64, 1),
            # the sliding-attention cache of the target is shorter than the sequence
            ("beyond_sliding_window", 1, 600, 1),
        ]
    )
    def test_inference_matches_transformers(self, _, batch_size, kv_length, query_length):
        inputs = _random_assistant_inputs(self.config, batch_size, kv_length, query_length)
        with torch.no_grad():
            expected = self.reference(**inputs)

        with TemporaryDirectory() as tmpdir:
            model = OVGemma4AssistantForCausalLM.from_pretrained(self._export(tmpdir), ov_config=F32_CONFIG)
            result = model(**inputs)

        self.assertEqual(result.logits.shape, expected.logits.shape)
        self.assertEqual(result.last_hidden_state.shape, expected.last_hidden_state.shape)
        self.assertTrue(
            torch.allclose(result.last_hidden_state, expected.last_hidden_state, atol=1e-4, rtol=1e-3),
            f"max |diff| of last_hidden_state: {(result.last_hidden_state - expected.last_hidden_state).abs().max()}",
        )
        self.assertTrue(
            torch.allclose(result.logits, expected.logits, atol=1e-4, rtol=1e-3),
            f"max |diff| of logits: {(result.logits - expected.logits).abs().max()}",
        )
        # the same tokens are drafted
        self.assertTrue(torch.equal(result.logits.argmax(-1), expected.logits.argmax(-1)))

    def test_inference_with_dynamic_shapes(self):
        # one exported model serves different batch sizes and cache lengths
        with TemporaryDirectory() as tmpdir:
            model = OVGemma4AssistantForCausalLM.from_pretrained(self._export(tmpdir), ov_config=F32_CONFIG)
            for batch_size, kv_length in ((1, 5), (3, 11), (1, 5), (2, 40)):
                with self.subTest(batch_size=batch_size, kv_length=kv_length):
                    inputs = _random_assistant_inputs(self.config, batch_size, kv_length)
                    with torch.no_grad():
                        expected = self.reference(**inputs)
                    result = model(**inputs)
                    self.assertTrue(torch.allclose(result.logits, expected.logits, atol=1e-4, rtol=1e-3))

    def test_attention_mask_is_optional(self):
        inputs = _random_assistant_inputs(self.config, batch_size=1, kv_length=8)
        with TemporaryDirectory() as tmpdir:
            model = OVGemma4AssistantForCausalLM.from_pretrained(self._export(tmpdir), ov_config=F32_CONFIG)
            with_mask = model(**inputs)
            inputs.pop("attention_mask")
            without_mask = model(**inputs)
        self.assertTrue(torch.equal(with_mask.logits, without_mask.logits))

    @parameterized.expand([("int8", 8, -1), ("int4", 4, 16)])
    def test_weight_compression(self, _, bits, group_size):
        with TemporaryDirectory() as tmpdir:
            self._export(tmpdir)
            model = OVGemma4AssistantForCausalLM.from_pretrained(
                tmpdir,
                quantization_config=OVWeightQuantizationConfig(bits=bits, group_size=group_size, sym=False),
                ov_config=F32_CONFIG,
            )
            _, num_weight_nodes = get_num_quantized_nodes(model)
            self.assertGreater(num_weight_nodes[f"int{bits}"], 0)

            inputs = _random_assistant_inputs(self.config, batch_size=1, kv_length=6)
            with torch.no_grad():
                expected = self.reference(**inputs)
            result = model(**inputs)
            self.assertEqual(result.logits.shape, expected.logits.shape)
            self.assertTrue(torch.isfinite(result.logits).all())
            # compression is lossy, but the projected hidden state stays close to the reference
            cosine = torch.nn.functional.cosine_similarity(
                result.last_hidden_state.flatten(), expected.last_hidden_state.flatten(), dim=0
            )
            self.assertGreater(cosine.item(), 0.9 if bits == 8 else 0.5)

    def test_int8_weight_compression_node_count(self):
        with TemporaryDirectory() as tmpdir:
            self._export(tmpdir)
            model = OVGemma4AssistantForCausalLM.from_pretrained(
                tmpdir, quantization_config=OVWeightQuantizationConfig(bits=8), ov_config=F32_CONFIG
            )
            expected_int8 = {k: {"int8": v} for k, v in _ARCHITECTURES_TO_EXPECTED_INT8[ASSISTANT_ARCH].items()}
            check_compression_state_per_model(self, model.ov_models, expected_int8)


@unittest.skipIf(is_transformers_version("<", "5.8"), "Gemma4 assistants need transformers >= 5.8")
class OVGemma4MTPTest(unittest.TestCase):
    """The target with an assistant: shared key/value states and lossless speculative decoding."""

    def test_shared_kv_source_layers(self):
        text_config = AutoConfig.from_pretrained(MODEL_NAMES[TARGET_ARCH]).get_text_config()
        # tiny gemma4: [sliding, full, full] with the last layer sharing the cache of an earlier one
        self.assertEqual(
            text_config.layer_types[: -text_config.num_kv_shared_layers], ["sliding_attention", "full_attention"]
        )
        self.assertEqual(get_shared_kv_source_layers(text_config), {"full_attention": 1, "sliding_attention": 0})

        text_config.layer_types = [
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ]
        text_config.num_kv_shared_layers = 2
        self.assertEqual(get_shared_kv_source_layers(text_config), {"full_attention": 2, "sliding_attention": 1})

        # a target whose layers with their own cache have no full-attention layer cannot feed the assistant
        text_config.layer_types = ["sliding_attention", "sliding_attention", "full_attention", "full_attention"]
        with self.assertRaises(ValueError):
            get_shared_kv_source_layers(text_config)

    def test_speculative_decoding_is_lossless(self):
        with TemporaryDirectory() as tmpdirname:
            tmpdirname = Path(tmpdirname)
            target_dir, assistant_dir = tmpdirname / "target", tmpdirname / "assistant"
            # Export uncompressed: the fixtures are randomly initialized, so their logits sit very close to each
            # other and compression would let a numeric difference flip an argmax tie.
            fp32 = OVConfig(dtype="fp32")
            main_export(MODEL_NAMES[TARGET_ARCH], output=target_dir, task="image-text-to-text", ov_config=fp32)
            main_export(MODEL_NAMES[ASSISTANT_ARCH], output=assistant_dir, task="text-generation", ov_config=fp32)

            model = OVModelForVisualCausalLM.from_pretrained(target_dir, ov_config=F32_CONFIG)
            assistant = OVAssistantForCausalLM.from_pretrained(assistant_dir, ov_config=F32_CONFIG)
            self.assertIsInstance(assistant, OVGemma4AssistantForCausalLM)

            generator = torch.Generator().manual_seed(SEED)
            input_ids = torch.randint(10, 1000, (1, 12), generator=generator)
            inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

            baseline = model.generate(**inputs, max_new_tokens=16, do_sample=False)
            with patch.object(
                OVGemma4AssistantForCausalLM,
                "forward",
                autospec=True,
                side_effect=OVGemma4AssistantForCausalLM.forward,
            ) as assistant_forward:
                speculative = model.generate(**inputs, max_new_tokens=16, do_sample=False, assistant_model=assistant)

            # the assistant did draft tokens, and greedy speculative decoding reproduces the target's own continuation
            self.assertGreater(assistant_forward.call_count, 0)
            self.assertEqual(baseline.shape, speculative.shape)
            self.assertTrue(torch.equal(baseline, speculative))

            # the target generates as before once it has been set up for MTP
            self.assertTrue(torch.equal(baseline, model.generate(**inputs, max_new_tokens=16, do_sample=False)))

    def test_generation_without_assistant_is_unchanged(self):
        with TemporaryDirectory() as tmpdirname:
            main_export(
                MODEL_NAMES[TARGET_ARCH],
                output=tmpdirname,
                task="image-text-to-text",
                ov_config=OVConfig(dtype="fp32"),
            )
            model = OVModelForVisualCausalLM.from_pretrained(tmpdirname, ov_config=F32_CONFIG)
            self.assertIsNone(getattr(model.language_model, "_mtp_hidden_state_name", None))
            input_ids = torch.randint(10, 1000, (1, 8), generator=torch.Generator().manual_seed(SEED))
            model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), max_new_tokens=4)
            # nothing is added to the graph unless an assistant is passed
            self.assertIsNone(getattr(model.language_model, "_mtp_hidden_state_name", None))
            self.assertNotIn(
                "hidden_state", " ".join(name for port in model.language_model.model.outputs for name in port.names)
            )

