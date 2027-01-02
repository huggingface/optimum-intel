# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
from types import SimpleNamespace

from optimum.exporters.openvino.convert import _set_runtime_options


class SetRuntimeOptionsStatefulTest(unittest.TestCase):
    def test_multimodal_asr_use_past_language_model_gets_decoder_options(self):
        audio_cfg = SimpleNamespace()
        embed_cfg = SimpleNamespace()
        lm_cfg = SimpleNamespace(use_past=True)
        submodels = {
            "audio_encoder_model": (None, audio_cfg),
            "text_embeddings_model": (None, embed_cfg),
            "language_model": (None, lm_cfg),
        }

        _set_runtime_options(
            submodels,
            task="automatic-speech-recognition-with-past",
            library_name="transformers",
            quantized_model=False,
        )

        self.assertEqual(audio_cfg.runtime_options, {})
        self.assertEqual(embed_cfg.runtime_options, {})
        self.assertEqual(
            lm_cfg.runtime_options,
            {"ACTIVATIONS_SCALE_FACTOR": "8.0", "KV_CACHE_PRECISION": "f16"},
        )

    def test_quantized_use_past_submodel_skips_kv_cache_precision_override(self):
        lm_cfg = SimpleNamespace(use_past=True)
        submodels = {"language_model": (None, lm_cfg)}

        _set_runtime_options(
            submodels,
            task="automatic-speech-recognition-with-past",
            library_name="transformers",
            quantized_model=True,
        )

        self.assertEqual(lm_cfg.runtime_options, {"ACTIVATIONS_SCALE_FACTOR": "8.0"})

    def test_qwen3_tts_kv_cache_decoders_non_quantized_and_quantized(self):
        for quantized, expected_decoder_opts in [
            (False, {"ACTIVATIONS_SCALE_FACTOR": "8.0", "KV_CACHE_PRECISION": "f16"}),
            (True, {"ACTIVATIONS_SCALE_FACTOR": "8.0"}),
        ]:
            with self.subTest(quantized=quantized):
                talker_cfg = SimpleNamespace(inputs={"past_key_values.0.key": {}})
                code_pred_cfg = SimpleNamespace(inputs={"past_key_values.0.key": {}})
                encoder_cfg = SimpleNamespace()
                submodels = {
                    "talker_model": (None, talker_cfg),
                    "code_predictor_model": (None, code_pred_cfg),
                    "speaker_encoder": (None, encoder_cfg),
                }

                _set_runtime_options(
                    submodels,
                    task="text-to-audio",
                    library_name="qwen3_tts",
                    quantized_model=quantized,
                )

                self.assertEqual(talker_cfg.runtime_options, expected_decoder_opts)
                self.assertEqual(code_pred_cfg.runtime_options, expected_decoder_opts)
                self.assertEqual(encoder_cfg.runtime_options, {})

    def test_funasr_preserves_activation_scale_override_and_kv_cache_precision(self):
        encoder_cfg = SimpleNamespace()
        decoder_cfg = SimpleNamespace(use_past=True, _config=SimpleNamespace(export_model_type="fun_asr"))
        submodels = {
            "encoder_model": (None, encoder_cfg),
            "decoder_model": (None, decoder_cfg),
        }

        _set_runtime_options(
            submodels,
            task="automatic-speech-recognition-with-past",
            library_name="funasr",
            quantized_model=False,
        )

        self.assertEqual(encoder_cfg.runtime_options, {})
        self.assertEqual(
            decoder_cfg.runtime_options,
            {"ACTIVATIONS_SCALE_FACTOR": "4.0", "KV_CACHE_PRECISION": "f16"},
        )

    def test_speecht5_stateful_decoder_only(self):
        encoder_cfg = SimpleNamespace()
        decoder_cfg = SimpleNamespace(use_past=True)
        postnet_cfg = SimpleNamespace()
        vocoder_cfg = SimpleNamespace()
        submodels = {
            "encoder_model": (None, encoder_cfg),
            "decoder_model": (None, decoder_cfg),
            "postnet": (None, postnet_cfg),
            "vocoder": (None, vocoder_cfg),
        }

        _set_runtime_options(
            submodels,
            task="text-to-audio",
            library_name="transformers",
            quantized_model=False,
        )

        self.assertEqual(encoder_cfg.runtime_options, {})
        self.assertEqual(
            decoder_cfg.runtime_options,
            {"ACTIVATIONS_SCALE_FACTOR": "8.0", "KV_CACHE_PRECISION": "f16"},
        )
        self.assertEqual(postnet_cfg.runtime_options, {})
        self.assertEqual(vocoder_cfg.runtime_options, {})

    def test_backward_compat_config_stateful_attribute(self):
        decoder_cfg = SimpleNamespace(stateful=True)
        submodels = {"decoder_model": (None, decoder_cfg)}

        _set_runtime_options(
            submodels,
            task="automatic-speech-recognition-with-past",
            library_name="transformers",
            quantized_model=False,
        )

        self.assertEqual(
            decoder_cfg.runtime_options,
            {"ACTIVATIONS_SCALE_FACTOR": "8.0", "KV_CACHE_PRECISION": "f16"},
        )

    def test_markov_head_is_still_excluded(self):
        markov_cfg = SimpleNamespace(markov_head_model=True)
        submodels = {"markov_head_model": (None, markov_cfg)}

        _set_runtime_options(
            submodels,
            task="text-generation-with-past",
            library_name="transformers",
            quantized_model=False,
        )

        self.assertEqual(markov_cfg.runtime_options, {})

    def test_dflash2_skips_activation_scale_but_keeps_kv_cache_precision(self):
        dflash_cfg = SimpleNamespace(dflash2=True, use_past=True)
        submodels = {"language_model": (None, dflash_cfg)}

        _set_runtime_options(
            submodels,
            task="automatic-speech-recognition-with-past",
            library_name="transformers",
            quantized_model=False,
        )

        self.assertEqual(dflash_cfg.runtime_options, {"KV_CACHE_PRECISION": "f16"})

    def test_diffusers_stateful_kv_cache_transformer_is_excluded(self):
        transformer_cfg = SimpleNamespace(
            STATEFUL_KV_CACHE=True,
            inputs={"hidden_states": {}, "past_key_values.0.key": {}, "past_key_values.0.value": {}},
        )
        submodels = {"transformer": (None, transformer_cfg)}

        _set_runtime_options(
            submodels,
            task="text-to-image",
            library_name="diffusers",
            quantized_model=False,
        )

        self.assertEqual(transformer_cfg.runtime_options, {})


if __name__ == "__main__":
    unittest.main()
