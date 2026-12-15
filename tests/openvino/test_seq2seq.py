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

import copy
import functools
import gc
import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import openvino
import pytest
import requests
import torch
from huggingface_hub import hf_hub_download
from parameterized import parameterized
from PIL import Image
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    PretrainedConfig,
    pipeline,
    set_seed,
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
from transformers.testing_utils import slow
from transformers.utils import http_user_agent
from utils_tests import (
    F32_CONFIG,
    MODEL_NAMES,
    OPENVINO_DEVICE,
    REMOTE_CODE_MODELS,
    SEED,
    TEST_IMAGE_URL,
    TEST_NAME_TO_MODEL_TYPE,
    Timer,
    get_num_quantized_nodes,
    get_supported_model_for_library,
    is_model_type_transformers_compatible,
)

from optimum.exporters.openvino import main_export
from optimum.exporters.openvino.stateful import model_has_state
from optimum.exporters.openvino.utils import ONNX_SUPPORTED_ARCHITECTURES
from optimum.exporters.tasks import TasksManager
from optimum.intel import (
    OVModelForImageTextToText,
    OVModelForMultimodalLM,
    OVModelForSeq2SeqLM,
    OVModelForSpeechSeq2Seq,
    OVModelForVisualCausalLM,
    OVModelForVisualSequenceClassification,
)
from optimum.intel.openvino.modeling_seq2seq import OVDecoder, OVEncoder
from optimum.intel.openvino.modeling_visual_language import (
    MODEL_PARTS_CLS_MAPPING,
    MODEL_TYPE_TO_CLS_MAPPING,
    SEQUENCE_CLASSIFICATION_MODEL_TYPE_TO_CLS_MAPPING,
    _OVLfm3OmniForCausalLM,
    _OVQwen3OmniMoeForCausalLM,
)
from optimum.intel.pipelines import pipeline as optimum_pipeline
from optimum.intel.utils.import_utils import (
    is_compressed_tensors_available,
    is_openvino_version,
    is_transformers_version,
)


if is_transformers_version("<=", "4.52"):
    from transformers.image_utils import load_video
else:
    from transformers.video_utils import load_video


os.environ["TOKENIZERS_PARALLELISM"] = "false"


class OVSeq2SeqTestMixin(unittest.TestCase):
    SUPPORTED_ARCHITECTURES = None

    # TODO : Add phi4_multimodal (transformers modeling) not tested and needs to be fixed (converted model outputs not matching original model)
    UNSUPPORTED_ARCHITECTURES = {"phi4_multimodal"}
    if is_openvino_version(">=", "2025.3.0") and is_openvino_version("<", "2025.5.0"):
        UNSUPPORTED_ARCHITECTURES.add("marian")

    def _check_openvino_model_attributes(self, openvino_model, use_cache: bool = True, stateful: bool = True):
        self.assertIsInstance(openvino_model, self.OVMODEL_CLASS)
        self.assertIsInstance(openvino_model.config, PretrainedConfig)
        self.assertIsInstance(openvino_model.generation_config, GenerationConfig)

        self.assertIsInstance(openvino_model.encoder, OVEncoder)
        self.assertIsInstance(openvino_model.decoder, OVDecoder)
        self.assertIsInstance(openvino_model.encoder.model, openvino.Model)
        self.assertIsInstance(openvino_model.decoder.model, openvino.Model)

        if not stateful and use_cache:
            self.assertIsInstance(openvino_model.decoder_with_past, OVDecoder)
            self.assertIsInstance(openvino_model.decoder_with_past.model, openvino.Model)
        else:
            self.assertIsNone(openvino_model.decoder_with_past)

        self.assertEqual(openvino_model.use_cache, use_cache)
        self.assertEqual(openvino_model.decoder.stateful, stateful)
        self.assertEqual(model_has_state(openvino_model.decoder.model), stateful)

    def _test_find_untested_architectures(self):
        if len(self.SUPPORTED_ARCHITECTURES) != len(set(self.SUPPORTED_ARCHITECTURES)):
            raise ValueError(
                f"For the task `{self.TASK}`, some architectures are duplicated in the list of tested architectures: "
                f"{self.SUPPORTED_ARCHITECTURES}.\n"
            )

        tested_architectures = set(self.SUPPORTED_ARCHITECTURES)
        transformers_architectures = set(CONFIG_MAPPING_NAMES.keys())
        ov_architectures = {
            model_type
            for model_type in TasksManager._SUPPORTED_MODEL_TYPE
            if self.TASK in TasksManager._SUPPORTED_MODEL_TYPE[model_type].get("openvino", {})
        }
        supported_architectures = ov_architectures & transformers_architectures
        supported_architectures -= ONNX_SUPPORTED_ARCHITECTURES
        untested_architectures = supported_architectures - tested_architectures

        if len(untested_architectures - self.UNSUPPORTED_ARCHITECTURES) > 0:
            raise ValueError(
                f"For the task `{self.TASK}`, the OpenVINO exporter supports {untested_architectures} which are not tested"
            )


class OVModelForSeq2SeqLMIntegrationTest(OVSeq2SeqTestMixin):
    SUPPORTED_ARCHITECTURES = (
        "bart",
        "bigbird_pegasus",
        "blenderbot",
        "blenderbot-small",
        "longt5",
        "pegasus",
        "t5",
    )
    OVMODEL_CLASS = OVModelForSeq2SeqLM
    AUTOMODEL_CLASS = AutoModelForSeq2SeqLM
    TASK = "text2text-generation"
    GENERATION_LENGTH = 100
    SPEEDUP_CACHE = 1.1
    _is_model_supported = {
        # config loading failing coming from type mismatch coming from transformers v5.4
        "m2m_100": is_transformers_version("!=", "5.4"),
        "mbart": is_transformers_version("!=", "5.4"),
        # known issues with marian on OpenVINO 2025.3.x and 2025.4.x
        "marian": not (is_openvino_version(">=", "2025.3.0") and is_openvino_version("<", "2026.1"))
        and is_transformers_version("<", "5"),
        # TODO: add fix for v5 and update MAX_TRANSFORMERS_VERSION accordingly (mt5)
        "mt5": is_transformers_version("<", "5"),
    }
    SUPPORTED_ARCHITECTURES += tuple(arch for arch, supported in _is_model_supported.items() if supported)
    UNSUPPORTED_ARCHITECTURES = {arch for arch, supported in _is_model_supported.items() if not supported}

    SUPPORT_STATEFUL = (
        "t5",
        "mt5",
        "longt5",
        "bart",
        "blenderbot",
        "blenderbot-small",
        "m2m_100",
        "marian",
        "mbart",
        "pegasus",
        "bigbird_pegasus",
    )

    def test_find_untested_architectures(self):
        self._test_find_untested_architectures()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_compare_to_transformers(self, model_arch):
        model_id = MODEL_NAMES[model_arch]
        set_seed(SEED)
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        ov_stateless_model = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, use_cache=False, stateful=False, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        expected_stateful = model_arch in self.SUPPORT_STATEFUL
        self._check_openvino_model_attributes(ov_model, use_cache=True, stateful=expected_stateful)
        self._check_openvino_model_attributes(ov_stateless_model, use_cache=False, stateful=False)

        transformers_model = self.AUTOMODEL_CLASS.from_pretrained(model_id)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokens = tokenizer("This is a sample input", return_tensors="pt")
        decoder_start_token_id = transformers_model.config.decoder_start_token_id if model_arch != "mbart" else 2
        decoder_inputs = {"decoder_input_ids": torch.ones((1, 1), dtype=torch.long) * decoder_start_token_id}
        ov_outputs = ov_model(**tokens, **decoder_inputs)
        ov_stateless_outputs = ov_stateless_model(**tokens, **decoder_inputs)

        self.assertTrue("logits" in ov_outputs)
        self.assertIsInstance(ov_outputs.logits, torch.Tensor)

        with torch.no_grad():
            transformers_outputs = transformers_model(**tokens, **decoder_inputs)
        # Compare tensor outputs
        self.assertTrue(torch.allclose(ov_outputs.logits, transformers_outputs.logits, atol=5e-3))
        self.assertTrue(torch.allclose(ov_stateless_outputs.logits, transformers_outputs.logits, atol=5e-3))
        gen_config = GenerationConfig(
            max_new_tokens=10,
            min_new_tokens=10,
            num_beams=2,
            do_sample=False,
            eos_token_id=None,
        )

        set_seed(SEED)
        generated_tokens = transformers_model.generate(**tokens, generation_config=gen_config)
        set_seed(SEED)
        ov_generated_tokens = ov_model.generate(**tokens, generation_config=gen_config)
        set_seed(SEED)
        ov_stateless_generated_tokens = ov_stateless_model.generate(**tokens, generation_config=gen_config)

        self.assertTrue(torch.equal(generated_tokens, ov_generated_tokens))
        self.assertTrue(torch.equal(generated_tokens, ov_stateless_generated_tokens))

        del transformers_model
        del ov_model

        gc.collect()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @pytest.mark.run_slow
    @slow
    @pytest.mark.skipif(
        is_transformers_version(">=", "5"),
        reason="requires transformers < v5 since summarization/translation/text2text-generation pipelines are deprecated",
    )
    def test_pipeline(self, model_arch):
        set_seed(SEED)
        model_id = MODEL_NAMES[model_arch]
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        inputs = "This is a test"
        model = self.OVMODEL_CLASS.from_pretrained(
            model_id, compile=False, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        model.eval()
        model.half()
        model.to("cpu")
        model.compile()

        # Summarization
        pipe = pipeline("summarization", model=model, tokenizer=tokenizer)
        outputs = pipe(inputs)
        self.assertEqual(pipe.device, model.device)
        self.assertIsInstance(outputs[0]["summary_text"], str)

        # Translation
        pipe = pipeline("translation_en_to_fr", model=model, tokenizer=tokenizer)
        outputs = pipe(inputs)
        self.assertEqual(pipe.device, model.device)
        self.assertIsInstance(outputs[0]["translation_text"], str)

        # Text2Text generation
        pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer)
        outputs = pipe(inputs, max_new_tokens=20)
        self.assertEqual(pipe.device, model.device)
        self.assertIsInstance(outputs[0]["generated_text"], str)

        ov_pipe = optimum_pipeline(
            "text2text-generation", model_id, accelerator="openvino", model_kwargs={"ov_config": F32_CONFIG}
        )
        ov_outputs = ov_pipe(inputs, max_new_tokens=20)
        self.assertEqual(outputs[-1]["generated_text"], ov_outputs[-1]["generated_text"])
        del ov_pipe
        del pipe
        del model
        gc.collect()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @pytest.mark.run_slow
    @slow
    def test_generate_utils(self, model_arch):
        model_id = MODEL_NAMES[model_arch]
        model = self.OVMODEL_CLASS.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        text = "This is a sample input"
        tokens = tokenizer(text, return_tensors="pt")

        # General case
        outputs = model.generate(**tokens)
        outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        self.assertIsInstance(outputs[0], str)

        # With input ids
        outputs = model.generate(input_ids=tokens["input_ids"])
        outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        self.assertIsInstance(outputs[0], str)
        del model

        gc.collect()

    def test_compare_with_and_without_past_key_values(self):
        model_id = MODEL_NAMES["bart"]
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        text = "This is a sample input"
        tokens = tokenizer(text, return_tensors="pt")
        model_with_pkv = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, use_cache=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        _ = model_with_pkv.generate(**tokens)  # warmup
        with Timer() as with_pkv_timer:
            outputs_model_with_pkv = model_with_pkv.generate(
                **tokens, min_length=self.GENERATION_LENGTH, max_length=self.GENERATION_LENGTH, num_beams=1
            )
        model_without_pkv = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, use_cache=False, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        _ = model_without_pkv.generate(**tokens)  # warmup
        with Timer() as without_pkv_timer:
            outputs_model_without_pkv = model_without_pkv.generate(
                **tokens, min_length=self.GENERATION_LENGTH, max_length=self.GENERATION_LENGTH, num_beams=1
            )

        self.assertTrue(torch.equal(outputs_model_with_pkv, outputs_model_without_pkv))
        self.assertEqual(outputs_model_with_pkv.shape[1], self.GENERATION_LENGTH)
        self.assertEqual(outputs_model_without_pkv.shape[1], self.GENERATION_LENGTH)
        self.assertTrue(
            without_pkv_timer.elapsed / with_pkv_timer.elapsed > self.SPEEDUP_CACHE,
            f"With pkv latency: {with_pkv_timer.elapsed:.3f} ms, without pkv latency: {without_pkv_timer.elapsed:.3f} ms,"
            f" speedup: {without_pkv_timer.elapsed / with_pkv_timer.elapsed:.3f}",
        )
        del model_with_pkv
        del model_without_pkv
        gc.collect()


class OVModelForSpeechSeq2SeqIntegrationTest(OVSeq2SeqTestMixin):
    SUPPORTED_ARCHITECTURES = ("whisper",)
    OVMODEL_CLASS = OVModelForSpeechSeq2Seq
    AUTOMODEL_CLASS = AutoModelForSpeechSeq2Seq
    TASK = "automatic-speech-recognition"

    def _generate_random_audio_data(self):
        np.random.seed(10)
        t = np.linspace(0, 5.0, int(5.0 * 22050), endpoint=False)
        # generate pure sine wave at 220 Hz
        audio_data = 0.5 * np.sin(2 * np.pi * 220 * t)
        return audio_data

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_compare_to_transformers(self, model_arch):
        set_seed(SEED)
        model_id = MODEL_NAMES[model_arch]
        transformers_model = self.AUTOMODEL_CLASS.from_pretrained(model_id)
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        ov_model_stateless = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, ov_config=F32_CONFIG, stateful=False, device=OPENVINO_DEVICE
        )
        self._check_openvino_model_attributes(ov_model, use_cache=True, stateful=True)
        self._check_openvino_model_attributes(ov_model_stateless, use_cache=True, stateful=False)

        processor = AutoProcessor.from_pretrained(model_id)
        data = self._generate_random_audio_data()
        pt_features = processor.feature_extractor(data, return_tensors="pt")
        decoder_start_token_id = transformers_model.config.decoder_start_token_id
        decoder_inputs = {"decoder_input_ids": torch.ones((1, 1), dtype=torch.long) * decoder_start_token_id}

        with torch.no_grad():
            transformers_outputs = transformers_model(**pt_features, **decoder_inputs)

        for input_type in ["pt", "np"]:
            features = processor.feature_extractor(data, return_tensors=input_type)

            if input_type == "np":
                decoder_inputs = {"decoder_input_ids": np.ones((1, 1), dtype=np.int64) * decoder_start_token_id}

            ov_outputs = ov_model(**features, **decoder_inputs)
            ov_stateless_outputs = ov_model_stateless(**features, **decoder_inputs)
            self.assertIn("logits", ov_outputs)
            # Compare tensor outputs
            self.assertTrue(torch.allclose(torch.Tensor(ov_outputs.logits), transformers_outputs.logits, atol=1e-3))
            self.assertTrue(
                torch.allclose(torch.Tensor(ov_stateless_outputs.logits), transformers_outputs.logits, atol=1e-3)
            )

        generate_kwrgs = {}
        if is_transformers_version("<", "5"):
            generate_kwrgs = {"use_model_defaults": False}

        gen_config = GenerationConfig(
            max_new_tokens=10,
            min_new_tokens=10,
            num_beams=2,
            do_sample=False,
            eos_token_id=None,
        )

        set_seed(SEED)
        generated_tokens = transformers_model.generate(**pt_features, generation_config=gen_config, **generate_kwrgs)
        set_seed(SEED)
        ov_generated_tokens = ov_model.generate(**pt_features, generation_config=gen_config, **generate_kwrgs)
        set_seed(SEED)
        ov_stateless_generated_tokens = ov_model_stateless.generate(
            **pt_features, generation_config=gen_config, **generate_kwrgs
        )

        self.assertTrue(torch.equal(generated_tokens, ov_generated_tokens))
        self.assertTrue(torch.equal(generated_tokens, ov_stateless_generated_tokens))

        del transformers_model
        del ov_model
        gc.collect()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @pytest.mark.run_slow
    @slow
    @pytest.mark.skipif(
        is_transformers_version("==", "5.0"), reason="Issue with transformers v5.0 coming from num_frames"
    )
    def test_pipeline(self, model_arch):
        set_seed(SEED)
        model_id = MODEL_NAMES[model_arch]
        model = self.OVMODEL_CLASS.from_pretrained(model_id, device=OPENVINO_DEVICE, ov_config=F32_CONFIG)
        processor = AutoProcessor.from_pretrained(model_id)
        pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
        )
        inputs = self._generate_random_audio_data()
        outputs = pipe(inputs)
        self.assertIsInstance(outputs["text"], str)

        ov_pipe = optimum_pipeline(
            "automatic-speech-recognition", model_id, accelerator="openvino", model_kwargs={"ov_config": F32_CONFIG}
        )
        ov_outputs = ov_pipe(inputs)
        self.assertEqual(outputs["text"], ov_outputs["text"])
        del ov_pipe
        del pipe
        del model
        gc.collect()


class OVModelForImageTextToTextIntegrationTest(OVSeq2SeqTestMixin):
    SUPPORTED_ARCHITECTURES = ["vision-encoder-decoder", "trocr"]
    # GOT-OCR2 models shouldn't be exported using the task image-to-text (currently equivalent to exporting the model using image-text-to-text) and will be deprecated v1.29
    # TODO: move pix2struct tests from OVModelForPix2StructIntegrationTest

    # config loading failing coming from type mismatch coming from transformers v5.4
    _is_model_supported = {"donut": is_transformers_version("!=", "5.4")}
    SUPPORTED_ARCHITECTURES += [arch for arch, supported in _is_model_supported.items() if supported]
    UNSUPPORTED_ARCHITECTURES = {"got_ocr2", "pix2struct"} | {
        arch for arch, supported in _is_model_supported.items() if not supported
    }

    TASK = "image-to-text"
    OVMODEL_CLASS = OVModelForImageTextToText
    AUTOMODEL_CLASS = AutoModelForImageTextToText
    GENERATION_LENGTH = 100
    SPEEDUP_CACHE = 1.1

    def _get_sample_image(self):
        url = TEST_IMAGE_URL
        image = Image.open(requests.get(url, stream=True).raw)
        return image

    def _get_preprocessors(self, model_id):
        image_processor = AutoImageProcessor.from_pretrained(model_id)
        tokenizer = AutoTokenizer.from_pretrained(model_id)

        return image_processor, tokenizer

    def test_find_untested_architectures(self):
        self._test_find_untested_architectures()

    def test_load_vanilla_transformers_which_is_not_supported(self):
        with self.assertRaises(Exception) as context:
            _ = self.OVMODEL_CLASS.from_pretrained(MODEL_NAMES["bert"], export=True, device=OPENVINO_DEVICE)

        self.assertIn("only supports the tasks", str(context.exception))

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @pytest.mark.run_slow
    @slow
    def test_generate_utils(self, model_arch: str):
        model_id = MODEL_NAMES[model_arch]
        model = self.OVMODEL_CLASS.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        feature_extractor, tokenizer = self._get_preprocessors(model_id)

        data = self._get_sample_image()
        features = feature_extractor(data, return_tensors="pt")

        outputs = model.generate(inputs=features["pixel_values"])
        res = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        self.assertIsInstance(res[0], str)

        gc.collect()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_compare_to_transformers(self, model_arch: str):
        model_id = MODEL_NAMES[model_arch]
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        self._check_openvino_model_attributes(ov_model, use_cache=True, stateful=False)

        set_seed(SEED)
        transformers_model = self.AUTOMODEL_CLASS.from_pretrained(model_id)
        feature_extractor, tokenizer = self._get_preprocessors(model_id)

        data = self._get_sample_image()

        start_token = "<s>"
        decoder_start_token_id = tokenizer.encode(start_token)[0]
        features = feature_extractor(data, return_tensors="pt")
        decoder_inputs = {"decoder_input_ids": torch.ones((1, 1), dtype=torch.long) * decoder_start_token_id}

        with torch.no_grad():
            transformers_outputs = transformers_model(**features, **decoder_inputs, use_cache=True)

        ov_outputs = ov_model(**features, **decoder_inputs)
        self.assertTrue("logits" in ov_outputs)
        # Compare tensor outputs
        self.assertTrue(torch.allclose(torch.Tensor(ov_outputs.logits), transformers_outputs.logits, atol=1e-3))

        gc.collect()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @pytest.mark.run_slow
    @slow
    @pytest.mark.skipif(
        is_transformers_version(">=", "5"),
        reason="requires transformers < v5 since image-to-text pipelines is deprecated",
    )
    def test_pipeline(self, model_arch: str):
        set_seed(SEED)
        model_id = MODEL_NAMES[model_arch]
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            model_id, compile=False, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        feature_extractor, tokenizer = self._get_preprocessors(model_id)
        ov_model.reshape(1, -1)
        ov_model.compile()

        # Image caption generation
        pipe = pipeline(
            "image-to-text",
            model=ov_model,
            tokenizer=tokenizer,
            feature_extractor=feature_extractor,
        )
        inputs = self._get_sample_image()
        outputs = pipe(inputs, max_new_tokens=3)
        self.assertEqual(pipe.device, ov_model.device)
        self.assertIsInstance(outputs[0]["generated_text"], str)
        ov_pipe = optimum_pipeline(
            "image-to-text", model_id, accelerator="openvino", model_kwargs={"ov_config": F32_CONFIG}
        )
        ov_outputs = ov_pipe(inputs, max_new_tokens=3)
        self.assertEqual(outputs[-1]["generated_text"], ov_outputs[-1]["generated_text"])

        gc.collect()


class OVModelForVisualCausalLMIntegrationTest(OVSeq2SeqTestMixin):
    SUPPORTED_ARCHITECTURES = [
        "llava",
        "llava_next",
        "llava_next_mistral",
        "qwen2_vl",
        "maira2",
        "qwen2_5_vl",
        "gemma3",
        "qwen3_vl",
        "idefics3",
        "got_ocr2",
        "smolvlm",
        "llama4",
        "llava_next_video",
        "videochat_flash_qwen",
        "internvl_chat",
        "minicpmv",
        "minicpm_v4_5",
        "minicpmo",
        "llava-qwen2",
        "phi3_v",
        "phi4mm",
        "gemma4",
        "gemma4_moe",
        "gemma4_unified",
        "gemma4_unified-it",
        "gemma3n",
        "qwen3_5",
        "qwen3_5_mtp",
        "qwen3_5_moe",
        "qwen3_5_moe_mtp",
        "qwen4_exp",
        "qwen4",
        "qwen4_moe",
        "qwen3_5_moe_mtp_legacy_weights",
        "qwen3_omni_moe",
        "mistral3",
        "ministral3",
        "muse_glimmer",
        "deepseek_ocr2",
        "minicpmv4_6",
        "minicpmv4_7",
        "minicpm_ocr",
        "lfm3_vl",
        "lfm3_omni",
        "bagel",
    ]
    if is_openvino_version(">=", "2026.3") and is_compressed_tensors_available():
        SUPPORTED_ARCHITECTURES.append("qwen3_5_compressed_tensors")
    SUPPORT_VIDEO = [
        "llava_next_video",
        "qwen2_vl",
        "qwen2_5_vl",
        "qwen3_vl",
        "videochat_flash_qwen",
        "muse_glimmer",
        "minicpm_v4_5",
        "gemma4",
        "gemma4_moe",
        "gemma4_unified",
        "gemma4_unified-it",
        "minicpmv4_7",
        "minicpm_ocr",
        "lfm3_vl",
        "lfm3_omni",
    ]
    SUPPORT_AUDIO = ["gemma4", "gemma4_unified-it", "qwen3_omni_moe", "lfm3_omni"]
    # "llama" is registered for image-text-to-text
    # to support VLM Eagle3 draft models (tested separately in test_genai.py).
    UNSUPPORTED_ARCHITECTURES = {"phi4_multimodal", "llama"}
    SUPPORT_AUDIO_OUTPUT = ["qwen3_omni_moe"]
    OVMODEL_CLASS = OVModelForVisualCausalLM
    TASK = "image-text-to-text"

    # filter architectures depending on min/max transformers supported versions declared on their
    # OpenVINO export config
    UNSUPPORTED_ARCHITECTURES.update(
        arch
        for arch in SUPPORTED_ARCHITECTURES
        if TEST_NAME_TO_MODEL_TYPE.get(arch, arch) not in get_supported_model_for_library("transformers")
    )
    SUPPORTED_ARCHITECTURES = [
        arch
        for arch in SUPPORTED_ARCHITECTURES
        if TEST_NAME_TO_MODEL_TYPE.get(arch, arch) in get_supported_model_for_library("transformers")
    ]

    IMAGE = Image.open(
        requests.get(
            TEST_IMAGE_URL,
            stream=True,
        ).raw
    )

    def get_transformer_model_class(self, model_arch):
        if model_arch == "qwen3_omni_moe":
            from transformers import Qwen3OmniMoeForConditionalGeneration

            return Qwen3OmniMoeForConditionalGeneration
        if model_arch in [
            "llava",
            "llava_next",
            "llava_next_mistral",
            "mistral3",
            "ministral3",
            "qwen2_vl",
            "qwen2_5_vl",
            "got_ocr2",
            "gemma3",
            "idefics3",
            "smolvlm",
            "llama4",
            "qwen3_vl",
            "qwen3_5",
            "qwen3_5_compressed_tensors",
            "qwen3_5_mtp",
            "qwen3_5_moe",
            "qwen3_5_moe_mtp",
            "qwen4_exp",
            "qwen4",
            "qwen4_moe",
            "qwen3_5_moe_mtp_legacy_weights",
            "gemma4_unified",
            "gemma4_unified-it",
            "muse_glimmer",
            "minicpmv4_6",
            "minicpmv4_7",
            "minicpm_ocr",
            "lfm3_vl",
            "lfm3_omni",
            "bagel",
        ]:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText
        if model_arch == "llava_next_video":
            from transformers import LlavaNextVideoForConditionalGeneration

            return LlavaNextVideoForConditionalGeneration
        if model_arch == "llava":
            from transformers import LlavaForConditionalGeneration

            return LlavaForConditionalGeneration
        if model_arch.startswith("llava_next"):
            from transformers import LlavaNextForConditionalGeneration

            return LlavaNextForConditionalGeneration
        if model_arch == "qwen2_vl":
            from transformers import Qwen2VLForConditionalGeneration

            return Qwen2VLForConditionalGeneration
        if model_arch == "videochat_flash_qwen":
            from transformers import AutoModel

            return AutoModel
        if model_arch == "deepseek_ocr2":
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText
        return AutoModelForCausalLM

    def _check_device_and_request(self, ov_model, expected_device, has_request):
        request_check_fn = self.assertFalse if has_request else self.assertTrue
        self.assertEqual(ov_model._device, expected_device)
        for component_name, component in ov_model.components.items():
            if component_name == "language_model":
                request_check_fn(component.text_emb_request is None)
            self.assertEqual(component._device, getattr(component, "_device_override", None) or expected_device)
            request_check_fn(component.request is None)

    def _check_openvino_model_attributes(self, openvino_model, use_cache: bool = True, stateful: bool = True):
        self.assertIsInstance(openvino_model, self.OVMODEL_CLASS)
        self.assertIsInstance(openvino_model.config, PretrainedConfig)
        self.assertIsInstance(openvino_model.generation_config, GenerationConfig)
        self.assertIsInstance(openvino_model, MODEL_TYPE_TO_CLS_MAPPING[openvino_model.config.model_type])

        for component_name, component in openvino_model.components.items():
            self.assertIsInstance(component, MODEL_PARTS_CLS_MAPPING[component_name])
            self.assertIsInstance(component.model, openvino.Model)

        self.assertEqual(openvino_model.use_cache, use_cache)
        self.assertEqual(openvino_model.language_model.stateful, stateful)
        self.assertEqual(model_has_state(openvino_model.language_model.model), stateful)

    def test_find_untested_architectures(self):
        self._test_find_untested_architectures()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_compare_to_transformers(self, model_arch):
        if model_arch == "qwen3_omni_moe":
            # Qwen3OmniMoeForConditionalGeneration has a custom generate() interface incompatible with this flow
            self.skipTest("qwen3_omni_moe comparison tested via dedicated test methods")
        if model_arch == "lfm3_omni":
            # the remote generate() is a text / speech state machine that refuses min_new_tokens
            self.skipTest("lfm3_omni comparison tested in test_lfm3_omni_compare_to_transformers")
        if model_arch == "bagel":
            # the stateful understanding language model is compared in test_bagel_compare_to_transformers
            self.skipTest("bagel comparison tested in test_bagel_compare_to_transformers")

        if model_arch == "gemma4" and is_openvino_version("<", "2026.5"):
            self.skipTest("gemma4 is causing segfault CVS-193103")

        def compare_outputs(inputs, ov_model, transformers_model, generation_config):
            transformers_inputs = copy.deepcopy(inputs)
            if model_arch == "videochat_flash_qwen":
                transformers_inputs["inputs"] = transformers_inputs.pop("input_ids")
            ov_outputs = ov_model.generate(**inputs, generation_config=generation_config)
            # original minicpmv, internvl always skip input tokens in generation results, while transformers based approach provide them
            if model_arch in ["minicpmv", "minicpm_v4_5", "minicpmo", "internvl_chat", "videochat_flash_qwen"]:
                ov_outputs = ov_outputs[:, inputs["input_ids"].shape[1] :]
            with torch.no_grad():
                transformers_outputs = transformers_model.generate(
                    **transformers_inputs, generation_config=generation_config, **additional_inputs
                )
            self.assertTrue(
                torch.equal(ov_outputs, transformers_outputs),
                f"generation config : {generation_config}, transformers output {transformers_outputs}, ov_model output {ov_outputs}",
            )

        prompt = "What is shown in this image?"
        model_id = MODEL_NAMES[model_arch]
        set_seed(SEED)
        loading_kwargs = {}

        trust_remote_code = model_arch in REMOTE_CODE_MODELS
        if "llama4" in model_arch:
            loading_kwargs = {"_attn_implementation": "sdpa"}
        if model_arch == "muse_glimmer":
            # the tiny reference checkpoint is stored in bfloat16, force fp32 to match the OpenVINO model
            loading_kwargs = {"dtype": torch.float32}
        transformers_model = self.get_transformer_model_class(model_arch).from_pretrained(
            model_id, trust_remote_code=trust_remote_code, **loading_kwargs
        )

        transformers_model.eval()
        if "internvl_chat" in model_arch:
            tokenizer = AutoTokenizer.from_pretrained(model_id, trast_remote_code=trust_remote_code)
            img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
            transformers_model.img_context_token_id = img_context_token_id
        if "llava-qwen2" in model_arch:
            transformers_model.get_vision_tower().load_model()
        preprocessors = self.get_preprocessors(model_arch)
        set_seed(SEED)
        ov_config = F32_CONFIG
        if model_arch == "qwen3_5_compressed_tensors":
            # The reference dequantizes packed weights, whereas OpenVINO preserves them as int4.
            # Disable CPU dynamic activation quantization so both paths are compared at the same precision.
            ov_config = {**F32_CONFIG, "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0"}
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            model_id,
            export=True,
            trust_remote_code=trust_remote_code,
            compile=False,
            device=OPENVINO_DEVICE,
            ov_config=ov_config,
        )
        if model_arch == "gemma3n":
            self.assertIsNone(ov_model.audio_embeddings)
        self._check_openvino_model_attributes(ov_model, use_cache=True, stateful=True)

        image = self.IMAGE.resize((600, 600))
        if model_arch == "minicpmv4_6":
            # The Transformers reference vision merger cannot reshape unequal-sized crops.
            preprocessors["processor"].image_processor.max_slice_nums = 1
        inputs = ov_model.preprocess_inputs(**preprocessors, text=prompt, image=image)
        if model_arch == "minicpmv4_6":
            self.assertEqual(inputs["target_sizes"].shape[0], 1)
        if model_arch in ["gemma3", "gemma3n", "mistral3"]:
            # validate that preprocessed input ids contain exactly one bos token
            bos_token = preprocessors["processor"].tokenizer.bos_token_id
            input_ids = inputs["input_ids"]
            bos_token_counts = (input_ids == bos_token).sum(dim=1)
            self.assertTrue(
                torch.all(bos_token_counts == 1),
                f"Each batch of input_ids must contain exactly one BOS token, "
                f"but found counts: {bos_token_counts.tolist()}",
            )
            if model_arch in ["gemma3n"]:
                inputs.pop("token_type_ids")

        transformers_inputs = copy.deepcopy(inputs)
        # llama4 preprocessing force bf16 dtype for pixel_values, that does not work on CPU with fp32 model
        # if past key values are not initialized, llama4 creates HybridCache with bf16 precision
        if model_arch == "llama4":
            transformers_inputs["pixel_values"] = transformers_inputs["pixel_values"].to(torch.float32)
            transformers_model.generation_config.cache_implementation = None
            from transformers.cache_utils import DynamicCache

            transformers_inputs["past_key_values"] = DynamicCache()
        if model_arch == "videochat_flash_qwen":
            transformers_inputs["inputs"] = transformers_inputs.pop("input_ids")

        test_device = "AUTO"
        ov_model.to(test_device)
        self._check_device_and_request(ov_model, test_device, False)
        test_device = "CPU"
        ov_model.to(test_device)
        ov_model.compile()
        self._check_device_and_request(ov_model, test_device, True)
        ov_model.clear_requests()
        self._check_device_and_request(ov_model, test_device, False)

        # pytorch minicpmv and internvl_chat are not designed to be used via forward
        if model_arch not in ["minicpmv", "minicpm_v4_5", "minicpmo", "internvl_chat", "videochat_flash_qwen"]:
            set_seed(SEED)
            ov_outputs = ov_model(**inputs)
            set_seed(SEED)
            with torch.no_grad():
                transformers_outputs = transformers_model(**transformers_inputs)
            self.assertTrue(
                torch.allclose(ov_outputs.logits, transformers_outputs.logits, atol=4e-3),
                f"Max abs diff {(torch.abs(ov_outputs.logits - transformers_outputs.logits).max())}",
            )

        ov_model.generation_config.eos_token_id = None
        # For videochat_flash_qwen, generation_config is None in transformers model, so we need to check it before setting eos_token_id
        if transformers_model.generation_config is not None:
            transformers_model.generation_config.eos_token_id = None
            transformers_model.generation_config.do_sample = False
        ov_model.config.eos_token_id = None
        transformers_model.config.eos_token_id = None
        ov_model.generation_config.do_sample = False
        # minicpmo diverges after 20 tokens
        tokens_to_generate = 20 if model_arch == "minicpmo" else 30

        gen_config = GenerationConfig(
            max_new_tokens=tokens_to_generate,
            min_new_tokens=tokens_to_generate,
            do_sample=False,
            eos_token_id=None,
        )
        set_seed(SEED)
        ov_outputs = ov_model.generate(**inputs, generation_config=gen_config)
        set_seed(SEED)

        additional_inputs = {}
        if model_arch == "llama4":
            transformers_inputs["past_key_values"] = DynamicCache()

        with torch.no_grad():
            if model_arch in ["minicpmo", "minicpm_v4_5"]:
                # MiniCPM's custom generate method requires the tokenizer to resolve terminator IDs.
                tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=model_arch in REMOTE_CODE_MODELS)
                additional_inputs["tokenizer"] = tokenizer
            transformers_outputs = transformers_model.generate(
                **transformers_inputs, generation_config=gen_config, **additional_inputs
            )
            if model_arch in ["minicpmo"]:
                # retrieve decoded tokens for comparation
                transformers_outputs = transformers_outputs[1].sequences

        # original minicpmv, internvl always skip input tokens in generation results, while transformers based approach provide them
        if model_arch in ["minicpmv", "minicpm_v4_5", "minicpmo", "internvl_chat", "videochat_flash_qwen"]:
            ov_outputs = ov_outputs[:, inputs["input_ids"].shape[1] :]
        self.assertTrue(
            torch.equal(ov_outputs, transformers_outputs),
            f"generation config : {gen_config}, transformers output {transformers_outputs}, ov_model output {ov_outputs}",
        )

        if model_arch in self.SUPPORT_VIDEO:
            video_path = hf_hub_download(
                repo_id="raushan-testing-hf/videos-test",
                filename="sample_demo_1.mp4",
                repo_type="dataset",
                user_agent=http_user_agent(),
            )
            num_frames = 2
            # Gemma4 requires 32 frames for video input without providing video metadata
            if model_arch in ["gemma4", "gemma4_moe", "gemma4_unified", "gemma4_unified-it"]:
                num_frames = 32
            input_video, _ = load_video(video_path, num_frames=num_frames, backend="opencv")
            question = "Why is this video funny?"
            video_kwargs = {"video_temporal_ids": [[0, 100]]} if model_arch == "minicpm_v4_5" else {}
            inputs = ov_model.preprocess_inputs(**preprocessors, text=question, video=input_video, **video_kwargs)
            compare_outputs(inputs, ov_model, transformers_model, gen_config)

            # check video+image scenario
            inputs = ov_model.preprocess_inputs(
                **preprocessors, text=question, video=input_video, image=image, **video_kwargs
            )
            compare_outputs(inputs, ov_model, transformers_model, gen_config)

        if model_arch in self.SUPPORT_AUDIO:
            input_audio = self._generate_random_audio_data()
            question = "Translate this audio to French"
            inputs = ov_model.preprocess_inputs(**preprocessors, text=question, audio=input_audio)
            compare_outputs(inputs, ov_model, transformers_model, gen_config)

            question = "Describe this image and translate the audio"
            inputs = ov_model.preprocess_inputs(**preprocessors, text=question, image=image, audio=input_audio)
            compare_outputs(inputs, ov_model, transformers_model, gen_config)
        del transformers_model
        del ov_model

        gc.collect()

    def test_minicpm_v4_5_temporal_ids_generation(self):
        # MiniCPM-V-4.5's image processor returns temporal_ids for still images.
        # They must be accepted without changing the output.
        model_arch = "minicpm_v4_5"
        if "minicpmv" not in self.SUPPORTED_ARCHITECTURES:
            self.skipTest("minicpmv is not supported by the installed transformers version")
        model_id = MODEL_NAMES[model_arch]
        set_seed(SEED)
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            model_id,
            export=True,
            trust_remote_code=True,
            compile=False,
            device=OPENVINO_DEVICE,
            ov_config=F32_CONFIG,
        )
        preprocessors = self.get_preprocessors(model_arch)
        image = self.IMAGE.resize((600, 600))
        inputs = ov_model.preprocess_inputs(**preprocessors, text="What is shown in this image?", image=image)
        self.assertIn("temporal_ids", inputs)

        gen_config = GenerationConfig(max_new_tokens=10, min_new_tokens=10, do_sample=False, eos_token_id=None)
        set_seed(SEED)
        outputs_without_temporal_ids = ov_model.generate(
            **{key: value for key, value in inputs.items() if key != "temporal_ids"}, generation_config=gen_config
        )
        set_seed(SEED)
        outputs_with_temporal_ids = ov_model.generate(**inputs, generation_config=gen_config)
        self.assertTrue(torch.equal(outputs_with_temporal_ids, outputs_without_temporal_ids))

        del ov_model
        gc.collect()

    @parameterized.expand(["minicpmv", "minicpm_v4_5"])
    def test_minicpmv_resampler_padding_mask(self, model_arch):
        # image slices of different sizes are padded to the longest one before the resampler;
        # the padded positions must be ignored by the attention, as in the reference model
        if "minicpmv" not in self.SUPPORTED_ARCHITECTURES:
            self.skipTest("minicpmv is not supported by the installed transformers version")
        model_id = MODEL_NAMES[model_arch]
        transformers_model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True).eval()
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, trust_remote_code=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        tgt_sizes = torch.tensor([[8, 8], [6, 5], [4, 4]], dtype=torch.int32)
        set_seed(SEED)
        image_features = torch.randn(3, 64, transformers_model.config.vision_config.hidden_size)
        temporal_groups = [[0, 1], [100]] if model_arch == "minicpm_v4_5" else None
        with torch.no_grad():
            if temporal_groups is None:
                transformers_outputs = transformers_model.resampler(image_features, tgt_sizes)
            else:
                transformers_outputs = transformers_model.resampler(image_features, tgt_sizes, temporal_groups)
        ov_outputs = ov_model.resampling(image_features, tgt_sizes, temporal_groups)
        max_diff = torch.abs(ov_outputs - transformers_outputs).max()
        self.assertLess(max_diff, 1e-4, f"Max abs diff {max_diff}")

        del transformers_model, ov_model
        gc.collect()

    @parameterized.expand(
        ["llava", "llava_next", "llava_next_video", "llava_next_mistral"]
        if is_transformers_version("<", "5")
        else ["llava", "llava_next", "llava_next_mistral"]
    )
    def test_llava_with_new_preprocessing(self, model_arch):
        prompt = "<image>\n What is shown in this image?"
        model_id = MODEL_NAMES[model_arch]
        trust_remote_code = model_arch in REMOTE_CODE_MODELS
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        processor = AutoProcessor.from_pretrained(
            model_id,
            patch_size=config.vision_config.patch_size,
            vision_feature_select_strategy=config.vision_feature_select_strategy,
            trust_remote_code=model_arch in REMOTE_CODE_MODELS,
            num_additional_image_tokens=1,
        )
        transformers_model = self.get_transformer_model_class(model_arch).from_pretrained(model_id)
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, trust_remote_code=trust_remote_code, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        self.assertTrue(ov_model._support_new_processing)
        self.assertTrue(processor.patch_size is not None)
        self.assertTrue(processor.vision_feature_select_strategy is not None)
        inputs = processor(images=self.IMAGE, text=prompt, return_tensors="pt")
        self.assertGreaterEqual(
            (inputs.input_ids == ov_model.config.image_token_index).sum().max().item(),
            ov_model.config.image_seq_length,
        )
        set_seed(SEED)
        with torch.no_grad():
            transformers_outputs = transformers_model(**inputs)
        set_seed(SEED)
        ov_outputs = ov_model(**inputs)
        self.assertTrue(torch.allclose(ov_outputs.logits, transformers_outputs.logits, atol=1e-4))
        ov_model.generation_config.eos_token_id = None
        transformers_model.generation_config.eos_token_id = None
        ov_model.config.eos_token_id = None
        transformers_model.config.eos_token_id = None
        gen_config = GenerationConfig(
            max_new_tokens=30,
            min_new_tokens=30,
            num_beams=3,
            do_sample=False,
            eos_token_id=None,
        )
        set_seed(SEED)
        ov_outputs = ov_model.generate(**inputs, generation_config=gen_config)
        set_seed(SEED)
        with torch.no_grad():
            transformers_outputs = transformers_model.generate(**inputs, generation_config=gen_config)
        self.assertTrue(
            torch.equal(ov_outputs, transformers_outputs),
            f"generation config : {gen_config}, transformers output {transformers_outputs}, ov_model output {ov_outputs}",
        )

        del ov_model
        del transformers_model
        gc.collect()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_generate_utils(self, model_arch):
        if model_arch == "gemma4" and is_openvino_version("<", "2026.5"):
            self.skipTest("gemma4 is causing segfault CVS-193103")
        model_id = MODEL_NAMES[model_arch]
        trust_remote_code = model_arch in REMOTE_CODE_MODELS
        model = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, trust_remote_code=trust_remote_code, device=OPENVINO_DEVICE
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        question = "Describe image"
        preprocessors = self.get_preprocessors(model_arch)
        inputs = model.preprocess_inputs(**preprocessors, text=question, image=self.IMAGE.resize((600, 600)))
        # General case
        outputs = model.generate(**inputs, max_new_tokens=10)
        outputs = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        self.assertIsInstance(outputs[0], str)

        # GOT-OCR2 and DeepSeek-OCR-2 are OCR models that do not support text-only input
        if model_arch not in ("got_ocr2", "deepseek_ocr2"):
            # No input image case
            question = "Hi, how are you?"
            inputs = model.preprocess_inputs(**preprocessors, text=question, image=None)
            outputs = model.generate(**inputs, max_new_tokens=10)
            # filter out original prompt because it may contain out of tokenizer tokens e.g. in nanollava text separator = -200
            outputs = outputs[:, inputs["input_ids"].shape[1] :]
            outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            self.assertIsInstance(outputs[0], str)

            if model_arch in self.SUPPORT_VIDEO:
                video_path = hf_hub_download(
                    repo_id="raushan-testing-hf/videos-test",
                    filename="sample_demo_1.mp4",
                    repo_type="dataset",
                    user_agent=http_user_agent(),
                )
                num_frames = 2
                # Gemma4 requires 32 frames for video input without providing video metadata
                if model_arch in ["gemma4", "gemma4_moe", "gemma4_unified", "gemma4_unified-it"]:
                    num_frames = 32
                input_video, _ = load_video(video_path, num_frames=num_frames, backend="opencv")
                question = "Why is this video funny?"
                inputs = model.preprocess_inputs(**preprocessors, text=question, video=input_video)
                outputs = model.generate(**inputs, max_new_tokens=10)
                # filter out original prompt because it may contain out of tokenizer tokens e.g. in nanollava text separator = -200
                outputs = outputs[:, inputs["input_ids"].shape[1] :]
                outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                self.assertIsInstance(outputs[0], str)

        if model_arch in self.SUPPORT_AUDIO:
            input_audio = self._generate_random_audio_data()
            question = "Translate this audio to French"
            inputs = model.preprocess_inputs(**preprocessors, text=question, audio=input_audio)
            outputs = model.generate(**inputs, max_new_tokens=10)
            # filter out original prompt because it may contain out of tokenizer tokens e.g. in nanollava text separator = -200
            outputs = outputs[:, inputs["input_ids"].shape[1] :]
            outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            self.assertIsInstance(outputs[0], str)

        if model_arch in self.SUPPORT_AUDIO_OUTPUT and model.has_talker:
            question = "Say hello"
            inputs = model.preprocess_inputs(**preprocessors, text=question)
            text_result, audio_result = model.generate(
                **inputs, max_new_tokens=10, return_audio=True, talker_max_new_tokens=20
            )
            # Tiny random-weight models may fail to produce a valid chatml structure for the talker
            if audio_result is not None:
                self.assertEqual(audio_result.ndim, 3)
                self.assertEqual(audio_result.shape[0], 1)
                self.assertEqual(audio_result.shape[1], 1)
                self.assertGreater(audio_result.shape[2], 0)
            self.assertIsInstance(text_result, torch.Tensor)

            text_only = model.generate(**inputs, max_new_tokens=10, return_audio=False)
            self.assertIsInstance(text_only, torch.Tensor)

        if model_arch in self.SUPPORT_AUDIO_OUTPUT and model.has_talker and model_arch in self.SUPPORT_AUDIO:
            input_audio = self._generate_random_audio_data()
            question = "Repeat what you hear"
            inputs = model.preprocess_inputs(**preprocessors, text=question, audio=input_audio)
            text_result, audio_result = model.generate(
                **inputs, max_new_tokens=10, return_audio=True, talker_max_new_tokens=20
            )
            self.assertIsNotNone(text_result)

        del model

        gc.collect()

    def _generate_random_audio_data(self):
        np.random.seed(10)
        sampling_rate = 16000
        t = np.linspace(0, 5.0, int(5.0 * sampling_rate), endpoint=False)
        # generate pure sine wave at 220 Hz
        audio_data = 0.5 * np.sin(2 * np.pi * 220 * t)
        return (audio_data, sampling_rate)

    def test_lfm3_omni_compare_to_transformers(self):
        model_arch = "lfm3_omni"
        if model_arch not in self.SUPPORTED_ARCHITECTURES:
            self.skipTest("lfm3_omni is not supported by the installed transformers version")
        model_id = MODEL_NAMES[model_arch]
        transformers_model = AutoModelForImageTextToText.from_pretrained(
            model_id, trust_remote_code=True, dtype=torch.float32
        ).eval()
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, trust_remote_code=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        self._check_openvino_model_attributes(ov_model, use_cache=True, stateful=True)
        preprocessors = self.get_preprocessors(model_arch)
        image = self.IMAGE.resize((600, 600))
        audio = self._generate_random_audio_data()

        # text generation from image, audio and both
        gen_kwargs = {"max_new_tokens": 20, "do_sample": False, "return_dict_in_generate": True}
        for media in ({"image": image}, {"audio": audio}, {"image": image, "audio": audio}):
            inputs = ov_model.preprocess_inputs(**preprocessors, text="Describe the inputs", **media)
            ov_logits = ov_model(**inputs).logits
            with torch.no_grad():
                transformers_logits = transformers_model(**copy.deepcopy(inputs)).logits
            self.assertTrue(
                torch.allclose(ov_logits, transformers_logits, atol=4e-3),
                f"Max abs diff {(ov_logits - transformers_logits).abs().max()}",
            )
            ov_outputs = ov_model.generate(**inputs, **gen_kwargs)
            with torch.no_grad():
                transformers_outputs = transformers_model.generate(**copy.deepcopy(inputs), **gen_kwargs)
            self.assertTrue(torch.equal(ov_outputs.sequences, transformers_outputs.sequences))
            # the default return value is the sequences, as for the other visual language models
            self.assertTrue(torch.equal(ov_model.generate(**inputs, max_new_tokens=20), ov_outputs.sequences))

        # speech output: sampled speech frames from the depth decoder, decoded by the codec
        inputs = ov_model.preprocess_inputs(**preprocessors, text="Say hello")
        speech_kwargs = {
            "max_new_tokens": 8,
            "generation_mode": "audio",
            "audio_temperature": 0.4,
            "audio_repetition_penalty": 1.2,
            "return_dict_in_generate": True,
        }
        set_seed(SEED)
        ov_outputs = ov_model.generate(**inputs, **speech_kwargs)
        set_seed(SEED)
        with torch.no_grad():
            transformers_outputs = transformers_model.generate(**copy.deepcopy(inputs), **speech_kwargs)
        self.assertTrue(torch.equal(ov_outputs.sequences, transformers_outputs.sequences))
        self.assertTrue(torch.equal(ov_outputs.audio_codes, transformers_outputs.audio_codes))
        num_frames = int(ov_outputs.audio_lengths[0])
        self.assertGreater(num_frames, 0)
        codes = ov_outputs.audio_codes[:, :, :num_frames]
        with torch.no_grad():
            transformers_audio = preprocessors["processor"].audio_tokenizer.float().decode(codes).audio_values
        ov_audio = ov_model.decode_audio(codes)
        self.assertEqual(ov_audio.shape, transformers_audio.shape)
        self.assertTrue(
            torch.allclose(ov_audio, transformers_audio, atol=1e-4),
            f"Max abs diff {(ov_audio - transformers_audio).abs().max()}",
        )
        del transformers_model
        del ov_model
        gc.collect()

    def test_bagel_compare_to_transformers(self):
        model_arch = "bagel"
        if model_arch not in self.SUPPORTED_ARCHITECTURES:
            self.skipTest("bagel is not supported by the installed transformers version")
        model_id = MODEL_NAMES[model_arch]
        transformers_model = AutoModelForImageTextToText.from_pretrained(model_id).eval()
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        self.assertIsInstance(ov_model, MODEL_TYPE_TO_CLS_MAPPING["bagel"])
        # text generation runs the stateful understanding model, image denoising the stateless transformer
        self.assertTrue(model_has_state(ov_model.language_model.model))
        self.assertFalse(model_has_state(ov_model.transformer.model))
        preprocessors = self.get_preprocessors(model_arch)
        processor = preprocessors["processor"]
        image = self.IMAGE.resize((600, 600))

        # understanding: prompt logits and greedy generation, with one image, two images (two image blocks) and none
        gen_config = GenerationConfig(max_new_tokens=10, min_new_tokens=10, do_sample=False, eos_token_id=None)
        two_images = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Compare."}],
                }
            ],
            add_generation_prompt=True,
        )
        prompts = [
            ov_model.preprocess_inputs(**preprocessors, text="What is shown in this image?", image=image),
            processor(text=two_images, images=[image, self.IMAGE.resize((400, 300))], return_tensors="pt"),
            ov_model.preprocess_inputs(**preprocessors, text="What is shown in this image?"),
        ]
        for inputs in prompts:
            ov_logits = ov_model(**inputs).logits
            with torch.no_grad():
                transformers_logits = transformers_model(**copy.deepcopy(inputs)).logits
            self.assertTrue(
                torch.allclose(ov_logits, transformers_logits, atol=4e-3),
                f"Max abs diff {(ov_logits - transformers_logits).abs().max()}",
            )
            ov_outputs = ov_model.generate(**inputs, generation_config=gen_config)
            with torch.no_grad():
                transformers_outputs = transformers_model.generate(
                    **copy.deepcopy(inputs), generation_config=gen_config
                )
            self.assertTrue(torch.equal(ov_outputs, transformers_outputs), f"{ov_outputs} vs {transformers_outputs}")

        # generation: text-to-image and editing from the same initial noise
        image_kwargs = {"generation_mode": "image", "num_inference_steps": 4, "cfg_interval": (0.0, 1.0)}
        t2i_inputs = processor(text="A red bicycle", generation_mode="image", return_tensors="pt")
        edit_inputs = processor(text="Make it green", images=image, generation_mode="image", return_tensors="pt")
        num_latent_tokens = (32 // ov_model.latent_downsample) ** 2
        for inputs, size in ((t2i_inputs, {"height": 32, "width": 32}), (edit_inputs, {})):
            latents = torch.randn(
                num_latent_tokens, ov_model._patch_dim, generator=torch.Generator().manual_seed(SEED)
            )
            ov_image = ov_model.generate(**inputs, **image_kwargs, **size, latents=latents)
            # the exported VAE encoder returns the posterior mean
            vae = transformers_model.model.vae
            with patch.object(vae, "encode", functools.partial(vae.encode, sample=False)), torch.no_grad():
                transformers_image = transformers_model.generate(
                    **copy.deepcopy(inputs), **image_kwargs, **size, latents=latents
                )
            self.assertEqual(ov_image.shape, (1, 3, 32, 32))
            self.assertTrue(
                torch.allclose(ov_image, transformers_image, atol=1e-3),
                f"Max abs diff {(ov_image - transformers_image).abs().max()}",
            )

        # the VAE decoder has a dynamic batch: several generated frames decode in one call
        latent_size = 32 // ov_model.latent_downsample * transformers_model.config.latent_patch_size
        latents = torch.randn(3, transformers_model.config.vae_config.latent_channels, latent_size, latent_size)
        ov_images = torch.from_numpy(ov_model.vae_decoder({"latents": latents.numpy()})["image"])
        with torch.no_grad():
            transformers_images = transformers_model.model.vae.decode(latents)
        self.assertEqual(ov_images.shape, (3, 3, 32, 32))
        self.assertTrue(
            torch.allclose(ov_images, transformers_images, atol=1e-3),
            f"Max abs diff {(ov_images - transformers_images).abs().max()}",
        )
        del transformers_model
        del ov_model
        gc.collect()

    def test_bagel_generate_frames(self):
        model_arch = "bagel"
        if model_arch not in self.SUPPORTED_ARCHITECTURES:
            self.skipTest("bagel is not supported by the installed transformers version")
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], export=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        processor = self.get_preprocessors(model_arch)["processor"]
        image = self.IMAGE.resize((600, 600))
        frames = [image, image.rotate(90), image.transpose(Image.FLIP_LEFT_RIGHT)]
        prompt = "Generate the next frame"
        inputs = processor(text=prompt, images=frames, generation_mode="image", return_tensors="pt")
        per_frame = [processor(text=prompt, images=[f], generation_mode="image", return_tensors="pt") for f in frames]
        height, width = inputs["vae_pixel_values"].shape[-2:]
        num_frames, steps = 2, 3

        def reference(model, guidance_scale, image_guidance_scale):
            # editing of the last frame, with the window of VAE + ViT blocks in place of the edited image
            window = []
            for frame in per_frame:
                latent = model.vae_encoder({"pixel_values": frame["vae_pixel_values"].numpy()})["latent"]
                window.append((model._patchify(latent), frame))
            add_vit_image = model._add_vit_image

            def add_window(context, _):
                for tokens, frame in window:
                    model._latent_block(context, tokens, 0.0, model._latent_position_ids(height, width), True)
                    if frame is not None:
                        add_vit_image(context, frame["pixel_values"], frame["image_position_ids"])

            num_tokens = (height // model.latent_downsample) * (width // model.latent_downsample)
            generated = []
            with (
                patch.object(model, "_add_vae_image", add_window),
                patch.object(model, "_add_vit_image", lambda *args: None),
            ):
                for k in range(num_frames):
                    noise = np.random.RandomState(SEED + k).randn(num_tokens, model._patch_dim)
                    tokens = model.generate(
                        **per_frame[-1],
                        generation_mode="image",
                        num_inference_steps=steps,
                        guidance_scale=guidance_scale,
                        image_guidance_scale=image_guidance_scale,
                        cfg_interval=(0.0, 1.0),
                        latents=torch.from_numpy(noise.astype(np.float32)),
                        output_type="latent",
                    ).numpy()
                    generated.append(tokens)
                    window = window[1:] + [(tokens, None)]
            latents = np.concatenate([model._unpatchify(t, height, width) for t in generated], 0)
            return torch.from_numpy(model.vae_decoder({"latents": latents})["image"])

        outputs = {}
        # guidance off, text guidance only, text and image guidance
        for scales in ((1.0, 1.0), (4.0, 1.0), (4.0, 2.0)):
            ov_frames = ov_model.generate_frames(
                **inputs,
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=scales[0],
                image_guidance_scale=scales[1],
                seed=SEED,
            )
            expected = reference(ov_model, *scales)
            self.assertEqual(ov_frames.shape, (num_frames, 3, height, width))
            self.assertTrue(
                torch.allclose(ov_frames, expected, atol=1e-4),
                f"{scales}: max abs diff {(ov_frames - expected).abs().max()}",
            )
            outputs[scales] = ov_frames
        self.assertFalse(torch.equal(outputs[(1.0, 1.0)], outputs[(4.0, 1.0)]), "guidance_scale has no effect")
        self.assertFalse(torch.equal(outputs[(4.0, 1.0)], outputs[(4.0, 2.0)]), "image_guidance_scale has no effect")

        with self.assertRaises(ValueError):
            ov_model.generate_frames(**inputs, num_frames=0)

        # the frames mode of `generate`, and arguments that would otherwise be ignored silently
        via_generate = ov_model.generate(
            **inputs, generation_mode="frames", num_frames=1, num_inference_steps=steps, seed=SEED
        )
        self.assertEqual(via_generate.shape, (1, 3, height, width))
        with self.assertRaises(TypeError):
            ov_model.generate(**per_frame[-1], generation_mode="image", num_frames=3)
        with self.assertRaises(ValueError):
            ov_model.generate(**per_frame[-1], generation_mode="video")
        # one prompt at a time: a batch would be concatenated into a single prompt
        batched = {**per_frame[-1], "input_ids": torch.cat([per_frame[-1]["input_ids"]] * 2)}
        with self.assertRaises(ValueError):
            ov_model.generate(**batched, generation_mode="image")
        with self.assertRaises(ValueError):
            ov_model.generate_frames(**{**inputs, "input_ids": torch.cat([inputs["input_ids"]] * 2)})
        del ov_model
        gc.collect()

    def test_bagel_language_model_compiles_as_npuw_llm_on_npu(self):
        from optimum.intel.openvino.modeling_decoder import OVModelForCausalLM
        from optimum.intel.openvino.modeling_visual_language import OVBagelLanguageModel

        def make(device):
            model = object.__new__(OVBagelLanguageModel)
            model.__dict__.update(
                _device=device,
                _compile_only=False,
                ov_config={"NPUW_LLM_MAX_PROMPT_LEN": "4096"},
                request=None,
                text_emb_request=None,
                text_emb_model="text_embeddings",
                model_save_dir=None,
            )
            return model

        compiled = {}

        def compile_language_model(model):
            compiled["language"] = (model._device, dict(model.ov_config))
            model.request = object()

        def compile_text_embeddings(model, ov_model, device, ov_config, model_save_dir):
            compiled["text_embeddings"] = (device, dict(ov_config))
            return object()

        with (
            patch.object(OVModelForCausalLM, "compile", compile_language_model),
            patch.object(OVBagelLanguageModel, "_compile_model", compile_text_embeddings),
        ):
            npu_model = make("NPU")
            npu_model.compile()
            device, config = compiled["language"]
            self.assertEqual(device, "NPU")
            self.assertEqual(config["NPUW_LLM"], "YES")
            self.assertEqual(config["NPUW_LLM_MAX_PROMPT_LEN"], "4096")
            self.assertIn("Power", config["NPU_COMPILATION_MODE_PARAMS"])
            self.assertEqual(compiled["text_embeddings"], ("CPU", {}))
            # the keys do not outlive the compilation
            self.assertEqual(npu_model.ov_config, {"NPUW_LLM_MAX_PROMPT_LEN": "4096"})

            compiled.clear()
            make("CPU").compile()
            self.assertNotIn("NPUW_LLM", compiled["language"][1])
            self.assertEqual(compiled["text_embeddings"][0], "CPU")

    def test_bagel_frames_models_download_on_first_use(self):
        from huggingface_hub.utils import EntryNotFoundError

        model_cls = self.OVMODEL_CLASS._get_model_class(SimpleNamespace(model_type="bagel"))
        model = object.__new__(model_cls)
        # a model from a local directory has no Hub source
        self.assertIsNone(model._hub_frames_model_path("vae_decoder_3img"))

        with TemporaryDirectory() as tmp:
            downloads = []

            def hf_hub_download(filename, **kwargs):
                downloads.append((filename, kwargs["repo_id"]))
                if "missing" in filename:
                    raise EntryNotFoundError(filename)
                return os.path.join(tmp, filename)

            model._hub_source = {"repo_id": "repo", "token": None, "revision": None, "local_files_only": False}
            with patch("optimum.intel.openvino.modeling_visual_language.hf_hub_download", hf_hub_download):
                path = model._hub_frames_model_path("vae_decoder_3img")
                self.assertIsNone(model._hub_frames_model_path("missing_3img"))
            self.assertEqual(path, Path(tmp) / "openvino_vae_decoder_3img_model.xml")
            self.assertEqual(
                downloads[:2],
                [("openvino_vae_decoder_3img_model.xml", "repo"), ("openvino_vae_decoder_3img_model.bin", "repo")],
            )

    def test_bagel_vae_state_of_sharded_checkpoint(self):
        from safetensors.torch import save_file

        from optimum.exporters.openvino.model_patcher import _bagel_vae_state

        with TemporaryDirectory() as tmp:
            save_file({"model.vae.a": torch.ones(2, dtype=torch.bfloat16)}, os.path.join(tmp, "shard-1.safetensors"))
            save_file({"model.other": torch.zeros(2)}, os.path.join(tmp, "shard-2.safetensors"))
            weight_map = {"model.vae.a": "shard-1.safetensors", "model.other": "shard-2.safetensors"}
            with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": weight_map}, f)
            model = SimpleNamespace(name_or_path=tmp, config=SimpleNamespace(_commit_hash=None))
            state = _bagel_vae_state(model)
            self.assertEqual(list(state), ["a"])
            self.assertEqual(state["a"].dtype, torch.float32)

            os.remove(os.path.join(tmp, "model.safetensors.index.json"))
            with self.assertRaises(FileNotFoundError):
                _bagel_vae_state(model)

    def test_bagel_generate_frames_with_frames_models(self):
        model_arch = "bagel"
        if model_arch not in self.SUPPORTED_ARCHITECTURES:
            self.skipTest("bagel is not supported by the installed transformers version")

        processor = self.get_preprocessors(model_arch)["processor"]
        image = self.IMAGE.resize((600, 600))
        frames = [image, image.rotate(90), image.transpose(Image.FLIP_LEFT_RIGHT)]
        inputs = processor(text="Generate the next frame", images=frames, generation_mode="image", return_tensors="pt")
        kwargs = {"num_frames": 3, "num_inference_steps": 3, "guidance_scale": 4.0, "seed": SEED}
        with TemporaryDirectory() as export_dir, TemporaryDirectory() as tmpdir:
            main_export(MODEL_NAMES[model_arch], export_dir, task="image-text-to-text", model_kwargs={"num_frames": 3})
            # save_pretrained keeps the N-frame models, which are not model parts
            self.OVMODEL_CLASS.from_pretrained(export_dir, device=OPENVINO_DEVICE).save_pretrained(tmpdir)
            ov_model = self.OVMODEL_CLASS.from_pretrained(tmpdir, device=OPENVINO_DEVICE, ov_config=F32_CONFIG)
            single_frame_calls = []
            for part in (ov_model.vision_embeddings, ov_model.vae_encoder, ov_model.vae_decoder):
                part.forward = functools.partial(
                    lambda name, *args, **kw: single_frame_calls.append(name), part._model_name
                )
            frames_output = ov_model.generate_frames(**inputs, **kwargs)
            self.assertEqual(single_frame_calls, [])
            self.assertEqual(
                sorted(name for name, part in ov_model._frames_models.items() if part is not None),
                ["vae_decoder_3img", "vae_encoder_3img", "vision_embeddings_3img"],
            )
            del ov_model
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], export=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        expected = ov_model.generate_frames(**inputs, **kwargs)
        self.assertEqual(frames_output.shape, expected.shape)
        self.assertTrue(
            torch.allclose(frames_output, expected, atol=1e-4),
            f"max abs diff {(frames_output - expected).abs().max()}",
        )

        labels = [
            processor(text=f"Frame {i + 1}:", generation_mode="image", return_tensors="pt")["input_ids"]
            for i in range(3)
        ]
        labeled = ov_model.generate_frames(**inputs, **kwargs, frame_labels=labels)
        self.assertEqual(labeled.shape, expected.shape)
        self.assertFalse(torch.equal(labeled, expected), "frame_labels have no effect")
        with self.assertRaises(ValueError):
            ov_model.generate_frames(**inputs, **kwargs, frame_labels=labels[:2])
        del ov_model
        gc.collect()

    @pytest.mark.skipif(is_transformers_version("<", "5.0"), reason="qwen3_omni_moe requires transformers >= 5.0")
    def test_qwen3_omni_moe_video_not_supported(self):
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = self.OVMODEL_CLASS.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        preprocessors = self.get_preprocessors("qwen3_omni_moe")
        dummy_video = np.random.rand(2, 224, 224, 3).astype(np.uint8)
        with self.assertRaises(ValueError):
            model.preprocess_inputs(**preprocessors, text="Describe", video=dummy_video)
        del model
        gc.collect()

    @pytest.mark.skipif(is_transformers_version("<", "5.0"), reason="qwen3_omni_moe requires transformers >= 5.0")
    def test_qwen3_omni_moe_sequential_generation(self):
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = self.OVMODEL_CLASS.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG)
        preprocessors = self.get_preprocessors("qwen3_omni_moe")

        outputs = []
        for _ in range(3):
            inputs = model.preprocess_inputs(**preprocessors, text="Hello", image=self.IMAGE.resize((224, 224)))
            output = model.generate(**inputs, max_new_tokens=5, do_sample=False)
            self.assertIsInstance(output, torch.Tensor)
            self.assertGreater(output.shape[1], inputs["input_ids"].shape[1])
            outputs.append(output)

        for i in range(1, len(outputs)):
            torch.testing.assert_close(
                outputs[i], outputs[0], msg=f"Iteration {i} output differs from first iteration"
            )

        del model
        gc.collect()

    @parameterized.expand(["text-to-audio", "automatic-speech-recognition"])
    @pytest.mark.skipif(is_transformers_version("<", "5.0"), reason="qwen3_omni_moe requires transformers >= 5.0")
    def test_qwen3_omni_moe_any2any_task_registration(self, task):
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = self.OVMODEL_CLASS.from_pretrained(model_id, export=True, task=task, device=OPENVINO_DEVICE)
        self.assertIsNotNone(model.language_model)

        preprocessors = self.get_preprocessors("qwen3_omni_moe")
        inputs = model.preprocess_inputs(**preprocessors, text="Hello")
        output = model.generate(**inputs, max_new_tokens=5)
        self.assertIsInstance(output, torch.Tensor)
        self.assertGreater(output.shape[1], inputs["input_ids"].shape[1])
        del model
        gc.collect()

    @pytest.mark.skipif(is_transformers_version("<", "5.0"), reason="qwen3_omni_moe requires transformers >= 5.0")
    def test_qwen3_omni_moe_multi_turn_conversation(self):
        """Test multi-turn conversation with mixed modalities across turns."""
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = self.OVMODEL_CLASS.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        preprocessors = self.get_preprocessors("qwen3_omni_moe")

        inputs_turn1 = model.preprocess_inputs(
            **preprocessors, text="What do you see in this image?", image=self.IMAGE.resize((224, 224))
        )
        output_turn1 = model.generate(**inputs_turn1, max_new_tokens=20, do_sample=False)

        input_audio = self._generate_random_audio_data()
        inputs_turn2 = model.preprocess_inputs(
            **preprocessors, text="Now listen to this audio and describe it", audio=input_audio
        )
        output_turn2 = model.generate(**inputs_turn2, max_new_tokens=20, do_sample=False)

        self.assertIsInstance(output_turn1, torch.Tensor)
        self.assertIsInstance(output_turn2, torch.Tensor)
        self.assertGreater(output_turn1.shape[1], inputs_turn1["input_ids"].shape[1])
        self.assertGreater(output_turn2.shape[1], inputs_turn2["input_ids"].shape[1])

        del model
        gc.collect()

    def get_preprocessors(self, model_arch):
        model_id = MODEL_NAMES[model_arch]
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=model_arch in REMOTE_CODE_MODELS)

        if model_arch == "llava-qwen2":
            processor = AutoProcessor.from_pretrained(
                config.mm_vision_tower, trust_remote_code=model_arch in REMOTE_CODE_MODELS
            )
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=model_arch in REMOTE_CODE_MODELS)
            preprocessors = {"processor": processor, "tokenizer": tokenizer, "config": config}
        elif model_arch in ["internvl_chat", "videochat_flash_qwen"]:
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=model_arch in REMOTE_CODE_MODELS)
            preprocessors = {"processor": None, "tokenizer": tokenizer, "config": config}
        else:
            processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=model_arch in REMOTE_CODE_MODELS)
            preprocessors = {"processor": processor, "tokenizer": None, "config": config}

        return preprocessors

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_model_can_be_loaded_after_saving(self, model_arch):
        model_id = MODEL_NAMES[model_arch]
        with TemporaryDirectory() as save_dir:
            ov_model = self.OVMODEL_CLASS.from_pretrained(
                model_id,
                compile=False,
                trust_remote_code=model_arch in REMOTE_CODE_MODELS,
                device=OPENVINO_DEVICE,
            )
            ov_model.save_pretrained(save_dir)
            ov_restored_model = self.OVMODEL_CLASS.from_pretrained(
                save_dir,
                compile=False,
                trust_remote_code=model_arch in REMOTE_CODE_MODELS,
                device=OPENVINO_DEVICE,
            )
            self.assertIsInstance(ov_restored_model, type(ov_model))


class OVModelForVisualSequenceClassificationIntegrationTest(unittest.TestCase):
    TASK = "text-classification"
    # the version range is the one of the model type's text-classification export config
    SUPPORTED_ARCHITECTURES = [
        arch
        for arch in ["qwen3_5_seq_cls"]
        if is_model_type_transformers_compatible(TEST_NAME_TO_MODEL_TYPE.get(arch, arch), task="text-classification")
    ]
    # int8 weight nodes of the tiny model parts after `--weight-format int8`
    EXPECTED_INT8_NODES = {
        "qwen3_5_seq_cls": {
            "openvino_language_model": 70,
            "openvino_text_embeddings_model": 1,
            "openvino_vision_embeddings_model": 1,
            "openvino_vision_embeddings_merger_model": 10,
            "openvino_vision_embeddings_pos_model": 1,
        }
    }

    @staticmethod
    def _get_inputs(processor, padding_side="left"):
        image = Image.open(requests.get(TEST_IMAGE_URL, stream=True).raw).resize((320, 240))
        conversations = {
            "image": [
                [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "A cat?"}]}]
            ],
            "text": [[{"role": "user", "content": [{"type": "text", "text": "Is this a question?"}]}]],
            # rows of different lengths: the last non-pad token is found on either padding side
            "batch": [
                [{"role": "user", "content": [{"type": "text", "text": "Short."}]}],
                [
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": image}, {"type": "text", "text": "A longer prompt."}],
                    }
                ],
            ],
        }
        return {
            name: processor.apply_chat_template(
                conversation,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
                padding_side=padding_side,
            )
            for name, conversation in conversations.items()
        }

    def _compare(self, ov_model, transformers_model, processor):
        for padding_side in ("left", "right"):
            for name, inputs in self._get_inputs(processor, padding_side).items():
                with torch.no_grad():
                    expected = transformers_model(**inputs).logits
                logits = ov_model(**inputs).logits
                self.assertEqual(logits.shape, (inputs["input_ids"].shape[0], transformers_model.config.num_labels))
                self.assertTrue(
                    torch.allclose(logits, expected, atol=1e-4),
                    f"{name}, {padding_side} padding: max abs diff {(logits - expected).abs().max()}",
                )

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    def test_compare_to_transformers(self, model_arch):
        model_id = MODEL_NAMES[model_arch]
        processor = AutoProcessor.from_pretrained(model_id)
        transformers_model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
        ov_model = OVModelForVisualSequenceClassification.from_pretrained(
            model_id, export=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        self.assertIsInstance(ov_model, SEQUENCE_CLASSIFICATION_MODEL_TYPE_TO_CLS_MAPPING[ov_model.config.model_type])
        self.assertEqual(ov_model.config.id2label, transformers_model.config.id2label)
        self.assertEqual(ov_model.config.architectures, [type(transformers_model).__name__])
        self._compare(ov_model, transformers_model, processor)

        with TemporaryDirectory() as save_dir:
            ov_model.save_pretrained(save_dir)
            # a classifier does not draft tokens: the MTP head of the checkpoint is not exported
            self.assertFalse((Path(save_dir) / "openvino_mtp_model.xml").exists())
            restored_model = OVModelForVisualSequenceClassification.from_pretrained(
                save_dir, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
            )
            self.assertIsInstance(restored_model, type(ov_model))
            self._compare(restored_model, transformers_model, processor)
        del ov_model, restored_model
        gc.collect()

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    def test_exporters_cli_int8(self, model_arch):
        with TemporaryDirectory() as tmpdir:
            subprocess.run(
                f"optimum-cli export openvino --model {MODEL_NAMES[model_arch]} --task {self.TASK} "
                f"--weight-format int8 {tmpdir}",
                shell=True,
                check=True,
            )
            for part, expected in self.EXPECTED_INT8_NODES[model_arch].items():
                model = openvino.Core().read_model(Path(tmpdir) / f"{part}.xml")
                self.assertEqual(get_num_quantized_nodes(model)[1]["int8"], expected, part)
            ov_model = OVModelForVisualSequenceClassification.from_pretrained(tmpdir, device=OPENVINO_DEVICE)
            inputs = self._get_inputs(AutoProcessor.from_pretrained(tmpdir))["batch"]
            self.assertEqual(ov_model(**inputs).logits.shape, (2, ov_model.config.num_labels))
            del ov_model
            gc.collect()


@pytest.mark.skipif(is_transformers_version("<", "5.0"), reason="OVModelForMultimodalLM requires transformers >= 5.0")
class OVModelForMultimodalLMIntegrationTest(unittest.TestCase):
    def _generate_random_audio_data(self):
        np.random.seed(10)
        sampling_rate = 16000
        t = np.linspace(0, 5.0, int(5.0 * sampling_rate), endpoint=False)
        audio_data = 0.5 * np.sin(2 * np.pi * 220 * t)
        return (audio_data, sampling_rate)

    def _get_preprocessors(self, model_id):
        return {"processor": AutoProcessor.from_pretrained(model_id), "tokenizer": None, "config": None}

    def test_from_pretrained_export(self):
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = OVModelForMultimodalLM.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        self.assertIsInstance(model, OVModelForMultimodalLM)
        self.assertIsInstance(model._inner, _OVQwen3OmniMoeForCausalLM)
        self.assertIsNotNone(model.config)
        self.assertIsNotNone(model.language_model)
        del model
        gc.collect()

    @pytest.mark.skipif(
        not is_model_type_transformers_compatible("lfm3_omni"),
        reason="lfm3_omni is not supported by the installed transformers version",
    )
    def test_lfm3_omni_return_audio(self):
        # any-to-any call as for Qwen3-Omni: text + image + audio in, (sequences, waveform) out
        model_id = MODEL_NAMES["lfm3_omni"]
        model = OVModelForMultimodalLM.from_pretrained(
            model_id, export=True, trust_remote_code=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        self.assertIsInstance(model._inner, _OVLfm3OmniForCausalLM)
        self.assertTrue(model.has_talker)
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        image = Image.new("RGB", (64, 48), color=(120, 30, 200))
        inputs = model.preprocess_inputs(
            text="Describe the image and the sound",
            image=image,
            audio=self._generate_random_audio_data(),
            processor=processor,
        )
        self.assertIn("input_features", inputs)
        # speech only: the waveform decodes the sampled speech frames
        set_seed(SEED)
        sequences, waveform = model.generate(
            **inputs, max_new_tokens=6, do_sample=False, return_audio=True, generation_mode="audio"
        )
        set_seed(SEED)
        output = model.generate(
            **inputs,
            max_new_tokens=6,
            do_sample=False,
            generation_mode="audio",
            audio_temperature=0.4,
            audio_repetition_penalty=1.2,
            return_dict_in_generate=True,
        )
        self.assertTrue(torch.equal(sequences, output.sequences))
        num_frames = int(output.audio_lengths[0])
        self.assertGreater(num_frames, 0)
        self.assertEqual(waveform.shape[:2], (1, 1))
        expected_waveform = model._inner.decode_audio(output.audio_codes[:, :, :num_frames])
        self.assertTrue(torch.allclose(waveform[:, 0], expected_waveform))
        # default: interleaved text and speech
        sequences, waveform = model.generate(**inputs, max_new_tokens=6, do_sample=False, return_audio=True)
        self.assertIsInstance(sequences, torch.Tensor)
        self.assertTrue(waveform is None or waveform.shape[:2] == (1, 1))
        del model
        gc.collect()

    def test_save_and_reload(self):
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = OVModelForMultimodalLM.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        with TemporaryDirectory() as save_dir:
            model.save_pretrained(save_dir)
            restored = OVModelForMultimodalLM.from_pretrained(save_dir, device=OPENVINO_DEVICE)
            self.assertIsInstance(restored, OVModelForMultimodalLM)
            self.assertIsNotNone(restored.config)
            self.assertIsNotNone(restored.language_model)
            self.assertEqual(restored.config.model_type, "qwen3_omni_moe")
            del restored
        del model
        gc.collect()

    def test_text_only_generation(self):
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = OVModelForMultimodalLM.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        preprocessors = self._get_preprocessors(model_id)
        inputs = model.preprocess_inputs(text="Hello", **preprocessors)
        output = model.generate(**inputs, max_new_tokens=5)
        self.assertIsInstance(output, torch.Tensor)
        self.assertGreater(output.shape[1], inputs["input_ids"].shape[1])
        del model
        gc.collect()

    def test_audio_input_generation(self):
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = OVModelForMultimodalLM.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        preprocessors = self._get_preprocessors(model_id)
        audio_data = self._generate_random_audio_data()
        inputs = model.preprocess_inputs(text="Translate", audio=audio_data, **preprocessors)
        output = model.generate(**inputs, max_new_tokens=5)
        self.assertIsInstance(output, torch.Tensor)
        del model
        gc.collect()

    def test_audio_output_generation(self):
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = OVModelForMultimodalLM.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        preprocessors = self._get_preprocessors(model_id)
        inputs = model.preprocess_inputs(text="Say hello", **preprocessors)
        text_result, audio_result = model.generate(
            **inputs, max_new_tokens=10, return_audio=True, talker_max_new_tokens=20
        )
        self.assertIsInstance(text_result, torch.Tensor)
        # Tiny random-weight models may fail to produce a valid chatml structure for the talker
        if audio_result is not None:
            self.assertEqual(audio_result.ndim, 3)
            self.assertEqual(audio_result.shape[0], 1)
            self.assertEqual(audio_result.shape[1], 1)
            self.assertGreater(audio_result.shape[2], 0)
        del model
        gc.collect()

    def test_has_talker_property(self):
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = OVModelForMultimodalLM.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        self.assertIsInstance(model.has_talker, bool)
        self.assertEqual(model.has_talker, (model.talker is not None and model.code2wav is not None))
        del model
        gc.collect()

    def test_component_access(self):
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = OVModelForMultimodalLM.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        self.assertIsNotNone(model.language_model)
        self.assertIsNotNone(model.vision_embeddings)
        self.assertIsNotNone(model.audio_encoder)
        components = model.components
        self.assertIsInstance(components, dict)
        self.assertIn("language_model", components)
        self.assertIn("vision_embeddings", components)
        self.assertIn("audio_encoder", components)
        del model
        gc.collect()

    @parameterized.expand(["text-to-audio", "automatic-speech-recognition"])
    def test_task_alias_loading(self, task):
        model_id = MODEL_NAMES["qwen3_omni_moe"]
        model = OVModelForMultimodalLM.from_pretrained(model_id, export=True, task=task, device=OPENVINO_DEVICE)
        self.assertIsNotNone(model.language_model)
        preprocessors = self._get_preprocessors(model_id)
        inputs = model.preprocess_inputs(text="Hello", **preprocessors)
        output = model.generate(**inputs, max_new_tokens=5)
        self.assertIsInstance(output, torch.Tensor)
        self.assertGreater(output.shape[1], inputs["input_ids"].shape[1])
        del model
        gc.collect()

    def test_invalid_model_type_raises(self):
        model_id = MODEL_NAMES["llava"]
        with self.assertRaises(ValueError):
            OVModelForMultimodalLM.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)


class OVModelForPix2StructIntegrationTest(OVSeq2SeqTestMixin):
    SUPPORTED_ARCHITECTURES = ["pix2struct"]
    TASK = "image-to-text"  # is it fine as well with visual-question-answering?
    OVMODEL_CLASS = OVModelForImageTextToText
    AUTOMODEL_CLASS = AutoModelForImageTextToText
    GENERATION_LENGTH = 100
    SPEEDUP_CACHE = 1.1

    IMAGE = Image.open(
        requests.get(
            "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/ai2d-demo.jpg",
            stream=True,
        ).raw
    )

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_compare_to_transformers(self, model_arch):
        model_id = MODEL_NAMES[model_arch]
        set_seed(SEED)
        ov_model = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        self._check_openvino_model_attributes(ov_model, use_cache=True, stateful=False)

        question = "Who am I?"
        transformers_model = self.AUTOMODEL_CLASS.from_pretrained(model_id)
        preprocessor = AutoProcessor.from_pretrained(model_id)

        inputs = preprocessor(images=self.IMAGE, text=question, padding=True, return_tensors="pt")
        ov_outputs = ov_model(**inputs)

        self.assertTrue("logits" in ov_outputs)
        self.assertIsInstance(ov_outputs.logits, torch.Tensor)

        with torch.no_grad():
            transformers_outputs = transformers_model(**inputs)
        # Compare tensor outputs
        self.assertTrue(torch.allclose(ov_outputs.logits, transformers_outputs.logits, atol=1e-4))
        del transformers_model
        del ov_model

        gc.collect()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_generate_utils(self, model_arch):
        model_id = MODEL_NAMES[model_arch]
        model = self.OVMODEL_CLASS.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        preprocessor = AutoProcessor.from_pretrained(model_id)
        question = "Who am I?"
        inputs = preprocessor(images=self.IMAGE, text=question, return_tensors="pt")

        # General case
        outputs = model.generate(**inputs)
        outputs = preprocessor.batch_decode(outputs, skip_special_tokens=True)
        self.assertIsInstance(outputs[0], str)
        del model

        gc.collect()

    def test_compare_with_and_without_past_key_values(self):
        model_id = MODEL_NAMES["pix2struct"]
        preprocessor = AutoProcessor.from_pretrained(model_id)
        question = "Who am I?"
        inputs = preprocessor(images=self.IMAGE, text=question, return_tensors="pt")
        model_with_pkv = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, use_cache=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        _ = model_with_pkv.generate(**inputs)  # warmup
        with Timer() as with_pkv_timer:
            outputs_model_with_pkv = model_with_pkv.generate(
                **inputs, min_length=self.GENERATION_LENGTH, max_length=self.GENERATION_LENGTH, num_beams=1
            )
        model_without_pkv = self.OVMODEL_CLASS.from_pretrained(
            model_id, export=True, use_cache=False, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        _ = model_without_pkv.generate(**inputs)  # warmup
        with Timer() as without_pkv_timer:
            outputs_model_without_pkv = model_without_pkv.generate(
                **inputs, min_length=self.GENERATION_LENGTH, max_length=self.GENERATION_LENGTH, num_beams=1
            )

        self.assertTrue(torch.equal(outputs_model_with_pkv, outputs_model_without_pkv))
        self.assertEqual(outputs_model_with_pkv.shape[1], self.GENERATION_LENGTH)
        self.assertEqual(outputs_model_without_pkv.shape[1], self.GENERATION_LENGTH)
        self.assertTrue(
            without_pkv_timer.elapsed / with_pkv_timer.elapsed > self.SPEEDUP_CACHE,
            f"With pkv latency: {with_pkv_timer.elapsed:.3f} ms, without pkv latency: {without_pkv_timer.elapsed:.3f} ms,"
            f" speedup: {without_pkv_timer.elapsed / with_pkv_timer.elapsed:.3f}",
        )
        del model_with_pkv
        del model_without_pkv
        gc.collect()
