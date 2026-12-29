# Copyright 2024 The HuggingFace Team. All rights reserved.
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


import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import openvino as ov
import torch
from parameterized import parameterized
from sentence_transformers import SentenceTransformer, models
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from utils_tests import (
    F32_CONFIG,
    MODEL_NAMES,
    OPENVINO_DEVICE,
    REMOTE_CODE_MODELS,
    SDPA_ARCHS_ONNX_EXPORT_NOT_SUPPORTED,
    TEST_NAME_TO_MODEL_TYPE,
    get_supported_model_for_library,
)

from optimum.exporters.openvino import export_from_model, main_export
from optimum.exporters.openvino.model_configs import (
    BertOpenVINOConfig,
    LTX2TextEncoderOpenVINOConfig,
    LTXVaeDecoderOpenVINOConfig,
    LTXVaeEncoderOpenVINOConfig,
    Qwen3OmniMoeConfigBehavior,
)
from optimum.exporters.openvino.model_patcher import LTX2TextEncoderPatcher
from optimum.exporters.openvino.utils import LTX2_ROPE_INPUTS
from optimum.exporters.tasks import TasksManager
from optimum.intel import (
    OVFlux2KleinPipeline,
    OVFluxPipeline,
    OVLatentConsistencyModelPipeline,
    OVLTX2Pipeline,
    OVLTXPipeline,
    OVModelForAudioClassification,
    OVModelForCausalLM,
    OVModelForCustomTasks,
    OVModelForFeatureExtraction,
    OVModelForImageClassification,
    OVModelForMaskedLM,
    OVModelForMultimodalLM,
    OVModelForPix2Struct,
    OVModelForQuestionAnswering,
    OVModelForSeq2SeqLM,
    OVModelForSequenceClassification,
    OVModelForSpeechSeq2Seq,
    OVModelForTextToSpeechSeq2Seq,
    OVModelForTokenClassification,
    OVModelForVisualCausalLM,
    OVModelForZeroShotImageClassification,
    OVQwenImage21Pipeline,
    OVQwenImagePipeline,
    OVSamModel,
    OVStableDiffusion3Pipeline,
    OVStableDiffusionPipeline,
    OVStableDiffusionXLImg2ImgPipeline,
    OVStableDiffusionXLPipeline,
    OVZImagePipeline,
)
from optimum.intel.openvino.modeling_base import OVBaseModel
from optimum.intel.openvino.modeling_visual_language import MODEL_TYPE_TO_CLS_MAPPING
from optimum.intel.openvino.utils import TemporaryDirectory
from optimum.intel.utils.import_utils import (
    _transformers_version,
    is_diffusers_version,
    is_qwen_tts_available,
    is_transformers_version,
)
from optimum.utils import logging
from optimum.utils.save_utils import maybe_load_preprocessors
from optimum.utils.testing_utils import require_diffusers


logger = logging.get_logger()


class ExportModelTest(unittest.TestCase):
    SUPPORTED_ARCHITECTURES = {
        "bert": OVModelForMaskedLM,
        "pix2struct": OVModelForPix2Struct,
        "t5": OVModelForSeq2SeqLM,
        "bart": OVModelForSeq2SeqLM,
        "gpt2": OVModelForCausalLM,
        "distilbert": OVModelForQuestionAnswering,
        "albert": OVModelForSequenceClassification,
        "vit": OVModelForImageClassification,
        "roberta": OVModelForTokenClassification,
        "wav2vec2": OVModelForAudioClassification,
        "whisper": OVModelForSpeechSeq2Seq,
        "blenderbot": OVModelForFeatureExtraction,
        "stable-diffusion": OVStableDiffusionPipeline,
        "stable-diffusion-xl": OVStableDiffusionXLPipeline,
        "stable-diffusion-xl-refiner": OVStableDiffusionXLImg2ImgPipeline,
        "latent-consistency": OVLatentConsistencyModelPipeline,
        "llava": OVModelForVisualCausalLM,
        "sam": OVSamModel,
        "speecht5": OVModelForTextToSpeechSeq2Seq,
        "clip": OVModelForZeroShotImageClassification,
        "stable-diffusion-3": OVStableDiffusion3Pipeline,
        "flux": OVFluxPipeline,
        "qwenimage": OVQwenImagePipeline,
        "ltx-video": OVLTXPipeline,
        "ltx-video-0.9.5": OVLTXPipeline,
        "ltx2": OVLTX2Pipeline,
        "ltx2.3": OVLTX2Pipeline,
        "ltx2.5": OVLTX2Pipeline,
        "kokoro": OVModelForTextToSpeechSeq2Seq,
        "qwen3_tts": OVModelForTextToSpeechSeq2Seq,
        "cohere2": OVModelForCausalLM,
        "granitemoehybrid": OVModelForCausalLM,
        "nemotron_h": OVModelForCausalLM,
        "smollm3": OVModelForCausalLM,
        "hunyuan_v1_dense": OVModelForCausalLM,
        "qwen3": OVModelForFeatureExtraction,
        "zamba2": OVModelForCausalLM,
        "exaone4": OVModelForCausalLM,
        "ouro": OVModelForCausalLM,
        "lfm2": OVModelForCausalLM,
        "afmoe": OVModelForCausalLM,
        "qwen3_next": OVModelForCausalLM,
        "videochat_flash_qwen": OVModelForVisualCausalLM,
        "lfm2_moe": OVModelForCausalLM,
        "lfm3": OVModelForCausalLM,
        "lfm3_vl": OVModelForVisualCausalLM,
        "lfm3_omni": OVModelForVisualCausalLM,
        "minicpm5_moe": OVModelForCausalLM,
        "qwen3_asr": OVModelForSpeechSeq2Seq,
        "fun_asr": OVModelForSpeechSeq2Seq,
        "sense_voice": OVModelForSpeechSeq2Seq,
        "mamba": OVModelForCausalLM,
        "falcon_mamba": OVModelForCausalLM,
        "gemma4": OVModelForVisualCausalLM,
        "gemma4_moe": OVModelForVisualCausalLM,
        "qwen3_5": OVModelForVisualCausalLM,
        "qwen3_5_mtp": OVModelForVisualCausalLM,
        "qwen3_5_moe": OVModelForVisualCausalLM,
        "qwen3_5_moe_mtp": OVModelForVisualCausalLM,
        "qwen4_exp": OVModelForVisualCausalLM,
        "qwen4": OVModelForVisualCausalLM,
        "qwen4_moe": OVModelForVisualCausalLM,
        "qwen3_5_moe_mtp_legacy_weights": OVModelForVisualCausalLM,
        "gemma4_unified": OVModelForVisualCausalLM,
        "gemma3n": OVModelForVisualCausalLM,
        "mistral3": OVModelForVisualCausalLM,
        "ministral3": OVModelForVisualCausalLM,
        "flux.2-klein": OVFlux2KleinPipeline,
        "z-image": OVZImagePipeline,
        "qwen3_omni_moe": OVModelForMultimodalLM,
        "muse_glimmer": OVModelForVisualCausalLM,
        "deepseek_ocr2": OVModelForVisualCausalLM,
        "minicpmv4_6": OVModelForVisualCausalLM,
        "minicpmv4_7": OVModelForVisualCausalLM,
        "minicpm_ocr": OVModelForVisualCausalLM,
    }

    if is_diffusers_version(">=", "0.41.0.dev0"):
        SUPPORTED_ARCHITECTURES["qwenimage21"] = OVQwenImage21Pipeline

    # filter architectures depending on min/max transformers supported versions
    SUPPORTED_ARCHITECTURES = {
        model_type: model_cls
        for model_type, model_cls in SUPPORTED_ARCHITECTURES.items()
        if (
            TEST_NAME_TO_MODEL_TYPE.get(model_type, model_type)
            in (
                get_supported_model_for_library("transformers")
                | get_supported_model_for_library("diffusers")
                | get_supported_model_for_library("funasr")
            )
            # Qwen3-TTS is exported component by component through custom export configs rather than a
            # task registry entry, so the registry lookup above cannot see it; it needs `qwen_tts`.
            or (model_type == "qwen3_tts" and is_qwen_tts_available())
        )
        and (
            model_type != "ltx2.5"
            or (is_transformers_version(">=", "5.10.0") and is_diffusers_version(">=", "0.40.0"))
        )
    }

    EXPECTED_DIFFUSERS_SCALE_FACTORS = {
        "stable-diffusion-xl": {"vae_encoder": "128.0", "vae_decoder": "128.0"},
        "stable-diffusion-3": {"text_encoder_3": "8.0"},
        "flux": {"text_encoder_2": "8.0", "transformer": "8.0", "vae_encoder": "8.0", "vae_decoder": "8.0"},
        "flux.2-klein": {"transformer": "8.0", "vae_encoder": "8.0", "vae_decoder": "8.0"},
        # 8.0 lets the transformer feed-forward overflow fp16 on GPU at later denoising steps
        "z-image": {"text_encoder": "8.0", "transformer": "32.0", "vae_encoder": "8.0", "vae_decoder": "8.0"},
        "qwenimage21": {"text_encoder": "8.0", "transformer": "8.0", "vae_encoder": "8.0", "vae_decoder": "8.0"},
        "stable-diffusion-xl-refiner": {"vae_encoder": "128.0", "vae_decoder": "128.0"},
        "ltx-video": {"text_encoder": "8.0", "vae_encoder": "8.0", "vae_decoder": "8.0"},
        "ltx-video-0.9.5": {"text_encoder": "8.0", "vae_encoder": "8.0", "vae_decoder": "8.0"},
        "ltx2": {"text_encoder": "8.0", "vae_encoder": "8.0", "vae_decoder": "8.0"},
        "ltx2.3": {"text_encoder": "8.0", "vae_encoder": "8.0", "vae_decoder": "8.0"},
        "ltx2.5": {"text_encoder": "8.0", "vae_encoder": "8.0", "vae_decoder": "8.0"},
    }

    GENERATIVE_MODELS = ("pix2struct", "t5", "bart", "gpt2", "whisper", "llava", "speecht5")

    def _openvino_export(
        self,
        model_type: str,
        stateful: bool = True,
        patch_16bit_model: bool = False,
        model_kwargs: dict = None,
    ):
        auto_model = self.SUPPORTED_ARCHITECTURES[model_type]
        task = auto_model.export_feature
        model_name = MODEL_NAMES[model_type]
        if model_type in ("fun_asr", "sense_voice"):
            library_name = "funasr"
        else:
            library_name = TasksManager.infer_library_from_model(model_name)
        loading_kwargs = {"attn_implementation": "eager"} if model_type in SDPA_ARCHS_ONNX_EXPORT_NOT_SUPPORTED else {}

        if model_type in REMOTE_CODE_MODELS:
            loading_kwargs["trust_remote_code"] = True

        if model_type in ("muse_glimmer", "minicpm5_moe"):
            # the tiny checkpoint is stored in bfloat16, force fp32 so tracing does not mix dtypes
            loading_kwargs["dtype"] = torch.float32

        if library_name == "timm":
            model_class = TasksManager.get_model_class_for_task(task, library=library_name)
            model = model_class(f"hf_hub:{model_name}", pretrained=True, exportable=True)
            TasksManager.standardize_model_attributes(model_name, model, library_name=library_name)
        elif model_type in ["llava", "videochat_flash_qwen"]:
            model = MODEL_TYPE_TO_CLS_MAPPING[model_type].auto_model_class.from_pretrained(
                model_name, **loading_kwargs
            )
        elif model_type == "qwen3_asr":
            from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration

            model = Qwen3ASRForConditionalGeneration.from_pretrained(model_name, **loading_kwargs)
        elif model_type == "fun_asr":
            from optimum.intel.openvino.modeling_funasr import _FunASRForSpeechSeq2Seq

            model = _FunASRForSpeechSeq2Seq.from_pretrained(model_name, **loading_kwargs)
        elif model_type == "sense_voice":
            from optimum.intel.openvino.modeling_funasr import _SenseVoiceForCTC

            model = _SenseVoiceForCTC.from_pretrained(model_name)
        elif model_type == "kokoro":
            model = TasksManager.get_model_from_task(
                task=task,
                model_name_or_path=model_name,
                framework="pt",
                library_name="kokoro",
            )
        elif model_type == "qwen3_tts":
            from optimum.intel.utils.modeling_utils import _Qwen3TTSForTextToSpeech

            model = _Qwen3TTSForTextToSpeech.from_pretrained(model_name)
            # The checkpoint is bfloat16 and the loader keeps that precision, so tracing needs the
            # 16-bit patch that ``main_export`` would otherwise derive from the loaded model.
            patch_16bit_model = True
        elif model_type == "qwen3_omni_moe":
            from transformers import AutoConfig, Qwen3OmniMoeForConditionalGeneration

            from optimum.exporters.openvino.__main__ import _ensure_qwen3_omni_rope_scaling

            # Tiny test checkpoints omit rope_scaling, which transformers >= 4.57 requires to build the
            # rotary embedding. The CLI export backfills it; mirror that here for the direct model load.
            loading_kwargs["config"] = _ensure_qwen3_omni_rope_scaling(AutoConfig.from_pretrained(model_name))
            model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(model_name, **loading_kwargs)
        else:
            model = auto_model.auto_model_class.from_pretrained(model_name, **loading_kwargs)

        if getattr(model.config, "model_type", None) == "pix2struct":
            preprocessors = maybe_load_preprocessors(model_name)
        else:
            preprocessors = None

        supported_tasks = (task, task + "-with-past") if "text-generation" in task else (task,)
        for supported_task in supported_tasks:
            with TemporaryDirectory() as tmpdirname:
                export_from_model(
                    model=model,
                    output=Path(tmpdirname),
                    task=supported_task,
                    preprocessors=preprocessors,
                    stateful=stateful,
                    model_kwargs=model_kwargs,
                    patch_16bit_model=patch_16bit_model,
                )

                # Models with a Multi-Token Prediction head export it as a separate submodel;
                # make sure the openvino_mtp_model.xml file is actually produced.
                has_mtp = model_type in ("qwen3_5_mtp", "qwen3_5_moe_mtp", "qwen3_5_moe_mtp_legacy_weights") or (
                    model_type in ("qwen4_exp", "qwen4", "qwen4_moe")
                    and model.config.text_config.mtp_num_hidden_layers > 0
                )
                if has_mtp:
                    self.assertTrue(
                        (Path(tmpdirname) / "openvino_mtp_model.xml").is_file(),
                        "openvino_mtp_model.xml was not created during export",
                    )

                use_cache = supported_task.endswith("-with-past")
                ov_model = auto_model.from_pretrained(
                    tmpdirname, use_cache=use_cache, trust_remote_code=model_type in REMOTE_CODE_MODELS
                )
                self.assertIsInstance(ov_model, OVBaseModel)

                if "text-generation" in task:
                    self.assertEqual(ov_model.use_cache, use_cache)

                if task == "text-generation":
                    self.assertEqual(ov_model.stateful, stateful and use_cache)
                    self.assertEqual(
                        ov_model.model.get_rt_info()["optimum"]["transformers_version"], _transformers_version
                    )
                    self.assertTrue(ov_model.model.has_rt_info(["runtime_options", "ACTIVATIONS_SCALE_FACTOR"]))
                    expected_asf = "4.0" if model_type == "granitemoehybrid" else "8.0"
                    self.assertEqual(
                        ov_model.model.get_rt_info()["runtime_options"]["ACTIVATIONS_SCALE_FACTOR"].value,
                        expected_asf,
                    )
                    self.assertTrue(ov_model.model.has_rt_info(["runtime_options", "KV_CACHE_PRECISION"]))

                if task == "image-text-to-text":
                    self.assertTrue(
                        ov_model.language_model.model.has_rt_info(["runtime_options", "KV_CACHE_PRECISION"])
                    )
                    self.assertTrue(
                        ov_model.language_model.model.has_rt_info(["runtime_options", "ACTIVATIONS_SCALE_FACTOR"])
                    )
                    if model_type in ("qwen4_exp", "qwen4", "qwen4_moe") and has_mtp:
                        # the MTP head input is located through rt_info
                        self.assertTrue(ov_model.language_model.model.has_rt_info("mtp_hidden_states"))
                        self.assertNotIn("last_hidden_state", ov_model.language_model.output_names)
                    if model_type in {"gemma3n", "gemma4_unified"}:
                        vision_model = ov_model.vision_embeddings.model
                        self.assertTrue(vision_model.has_rt_info(["runtime_options", "ACTIVATIONS_SCALE_FACTOR"]))
                        self.assertEqual(
                            vision_model.get_rt_info()["runtime_options"]["ACTIVATIONS_SCALE_FACTOR"], "8.0"
                        )

                if library_name == "diffusers":
                    expected_scale_factors = self.EXPECTED_DIFFUSERS_SCALE_FACTORS.get(model_type, {})
                    components = [
                        "unet",
                        "transformer",
                        "text_encoder",
                        "text_encoder_2",
                        "text_encoder_3",
                        "vae_encoder",
                        "vae_decoder",
                    ]
                    for component in components:
                        component_model = getattr(ov_model, component, None)
                        if component_model is None:
                            continue
                        component_scale = expected_scale_factors.get(component)
                        if component_scale is not None:
                            self.assertTrue(
                                component_model.model.has_rt_info(["runtime_options", "ACTIVATIONS_SCALE_FACTOR"])
                            )
                            self.assertEqual(
                                component_model.model.get_rt_info()["runtime_options"]["ACTIVATIONS_SCALE_FACTOR"],
                                component_scale,
                            )
                        else:
                            self.assertFalse(
                                component_model.model.has_rt_info(["runtime_options", "ACTIVATIONS_SCALE_FACTOR"])
                            )

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_export(self, model_type: str):
        model_kwargs = None
        if model_type == "speecht5":
            model_kwargs = {"vocoder": "fxmarty/speecht5-hifigan-tiny"}
        self._openvino_export(model_type, model_kwargs=model_kwargs)

    @parameterized.expand(GENERATIVE_MODELS)
    def test_export_with_custom_gen_config(self, model_type):
        auto_model = self.SUPPORTED_ARCHITECTURES[model_type]
        task = auto_model.export_feature
        model_name = MODEL_NAMES[model_type]
        loading_kwargs = {"attn_implementation": "eager"} if model_type in SDPA_ARCHS_ONNX_EXPORT_NOT_SUPPORTED else {}
        if model_type == "llava":
            model = MODEL_TYPE_TO_CLS_MAPPING[model_type].auto_model_class.from_pretrained(
                model_name, **loading_kwargs
            )
        else:
            model = auto_model.auto_model_class.from_pretrained(model_name, **loading_kwargs)

        model.generation_config.top_k = 42
        model.generation_config.do_sample = True

        if getattr(model.config, "model_type", None) == "pix2struct":
            preprocessors = maybe_load_preprocessors(model_name)
        else:
            preprocessors = None

        supported_tasks = (task, task + "-with-past") if "text-generation" in task else (task,)
        for supported_task in supported_tasks:
            with TemporaryDirectory() as tmpdirname:
                model_kwargs = None
                if model_type == "speecht5":
                    model_kwargs = {"vocoder": "fxmarty/speecht5-hifigan-tiny"}
                export_from_model(
                    model=model,
                    output=Path(tmpdirname),
                    task=supported_task,
                    preprocessors=preprocessors,
                    model_kwargs=model_kwargs,
                )

                use_cache = supported_task.endswith("-with-past")
                ov_model = auto_model.from_pretrained(tmpdirname, use_cache=use_cache)
                self.assertIsInstance(ov_model, OVBaseModel)
                self.assertTrue(ov_model.can_generate())
                self.assertTrue(ov_model.generation_config is not None)
                self.assertIsInstance(ov_model.generation_config, GenerationConfig)
                self.assertTrue(ov_model.generation_config.top_k == 42)

                # check that generate config remains after repeated saving
                with TemporaryDirectory() as tmpdirname2:
                    ov_model.save_pretrained(tmpdirname2)
                    ov_model = auto_model.from_pretrained(tmpdirname2, use_cache=use_cache)
                    self.assertIsInstance(ov_model, OVBaseModel)
                    self.assertTrue(ov_model.can_generate())
                    self.assertTrue(ov_model.generation_config is not None)
                    self.assertIsInstance(ov_model.generation_config, GenerationConfig)
                    self.assertTrue(ov_model.generation_config.top_k == 42)

    def test_export_fp16_model(self):
        auto_model = self.SUPPORTED_ARCHITECTURES["gpt2"]
        task = auto_model.export_feature
        model_name = MODEL_NAMES["gpt2"]
        model = auto_model.auto_model_class.from_pretrained(model_name, torch_dtype=torch.float16)
        stateful = True

        for supported_task in [task, task + "with-past"]:
            with TemporaryDirectory() as tmpdirname:
                export_from_model(
                    model=model,
                    output=Path(tmpdirname),
                    task=task,
                    preprocessors=None,
                    patch_16bit_model=True,
                    stateful=stateful,
                )
                use_cache = supported_task.endswith("-with-past")
                ov_model = auto_model.from_pretrained(tmpdirname, use_cache=use_cache)
                self.assertIsInstance(ov_model, OVBaseModel)
                self.assertEqual(ov_model.use_cache, use_cache)
                self.assertEqual(ov_model.stateful, stateful and use_cache)
                self.assertEqual(
                    ov_model.model.get_rt_info()["optimum"]["transformers_version"], _transformers_version
                )

    @unittest.skipIf("muse_glimmer" not in SUPPORTED_ARCHITECTURES, "MuseGlimmer requires transformers 5.15")
    def test_export_muse_glimmer_fractional_q4(self):
        import numpy as np
        from PIL import Image
        from safetensors.torch import save_file
        from transformers import AutoModelForImageTextToText, AutoProcessor

        # a checkpoint in the layout of meta-models/Muse-Glimmer-1.5-30B-INT4 (group size 32 here):
        # fractional_q4 language model, int4 affine and int8 symmetric vision tower
        model_id = MODEL_NAMES["muse_glimmer"]
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float32)
        model.config.tie_word_embeddings = model.config.text_config.tie_word_embeddings = False
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.clone())
        quantized = {}
        for name, module in model.named_modules():
            in_scope = name.startswith(("model.vision_tower.layers.", "model.language_model.")) or name == "lm_head"
            if not in_scope or not isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
                continue
            weight = module.weight.detach().unflatten(-1, (-1, 32))
            low, high = weight.amin(-1, keepdim=True), weight.amax(-1, keepdim=True)
            if name.endswith(("v_proj", "fc2")) and "vision_tower" in name:
                scale = (weight.abs().amax(-1, keepdim=True) / 127).half().float()
                codes = (weight / scale).round().to(torch.int8)
                dequantized = codes * scale
                quantized[f"{name}.weight"] = codes.flatten(1)
            else:
                scale = ((high - low) / 15).half().float()
                if "vision_tower" in name:
                    zero = low.half().float()
                    codes = ((weight - zero) / scale).round().clamp(0, 15).to(torch.uint8)
                    dequantized = codes * scale + zero
                    quantized[f"{name}.weight_min"] = zero.squeeze(-1).half()
                else:
                    zero = (low / scale).half().float()
                    codes = (weight / scale - zero).round().clamp(0, 15).to(torch.uint8)
                    dequantized = (codes + zero) * scale
                    quantized[f"{name}.weight_offset"] = zero.squeeze(-1).half()
                codes = codes.flatten(1)
                quantized[f"{name}.weight_packed"] = codes[:, ::2] | codes[:, 1::2] << 4
            quantized[f"{name}.weight_scale"] = scale.squeeze(-1).half()
            module.weight.data = dequantized.flatten(1)
        num_fractional_q4 = sum(name.endswith(".weight_offset") for name in quantized)
        state_dict = {
            name: tensor
            for name, tensor in model.state_dict().items()
            if f"{name.removesuffix('.weight')}.weight_scale" not in quantized
        }

        processor = AutoProcessor.from_pretrained(model_id)
        image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8))
        with TemporaryDirectory() as checkpoint_dir:
            model.config.quantization_config = {"quant_method": "fractional_q4", "bits": 4, "group_size": 32}
            model.config.dtype = torch.bfloat16
            model.config.save_pretrained(checkpoint_dir)
            processor.save_pretrained(checkpoint_dir)
            save_file({**state_dict, **quantized}, Path(checkpoint_dir) / "model.safetensors", {"format": "pt"})
            ov_model = OVModelForVisualCausalLM.from_pretrained(
                checkpoint_dir,
                export=True,
                device=OPENVINO_DEVICE,
                ov_config={**F32_CONFIG, "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0"},
            )
        num_u4 = sum(
            op.get_type_name() == "Constant" and op.get_element_type() == ov.Type.u4
            for ov_submodel in ov_model.ov_models.values()
            for op in ov_submodel.get_ops()
        )
        self.assertEqual(num_u4, num_fractional_q4)
        vision_model = ov_model.vision_embeddings.model
        self.assertEqual(vision_model.get_rt_info()["runtime_options"]["ACTIVATIONS_SCALE_FACTOR"], "8.0")
        self.assertNotIn("FloorMod", {op.get_type_name() for op in vision_model.get_ops()})

        inputs = ov_model.preprocess_inputs(text="What is shown in this image?", image=image, processor=processor)
        with torch.no_grad():
            expected = model(**inputs).logits
        torch.testing.assert_close(ov_model(**inputs).logits, expected, rtol=1e-3, atol=1e-3)

    @parameterized.expand(["text-to-audio", "automatic-speech-recognition"])
    @unittest.skipUnless(is_transformers_version(">=", "5.0"), "qwen3_omni_moe requires transformers >= 5.0")
    def test_qwen3_omni_moe_export_task(self, task):
        model_name = MODEL_NAMES["qwen3_omni_moe"]
        from transformers import AutoConfig, Qwen3OmniMoeForConditionalGeneration

        from optimum.exporters.openvino.__main__ import _ensure_qwen3_omni_rope_scaling

        # Tiny test checkpoints omit rope_scaling, which transformers >= 4.57 requires to build the
        # rotary embedding. The CLI export backfills it; mirror that here for the direct model load.
        config = _ensure_qwen3_omni_rope_scaling(AutoConfig.from_pretrained(model_name))
        model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            model_name, config=config, attn_implementation="eager"
        )
        self.assertGreater(getattr(model.config.thinker_config.text_config, "num_experts", 0), 1)
        self.assertGreater(getattr(model.config.talker_config.text_config, "shared_expert_intermediate_size", 0), 0)
        with TemporaryDirectory() as tmpdir:
            export_from_model(model, tmpdir, task=task, stateful=True)
            for behavior in Qwen3OmniMoeConfigBehavior:
                model_path = Path(tmpdir) / f"openvino_{behavior.value}_model.xml"
                self.assertTrue(model_path.exists(), f"Missing {behavior.value}_model for task={task}")

    def test_compare_openvino_onnx_supported_architectures(self):
        onnx_architectures = set()
        openvino_architectures = set()
        supported_model_types = [
            "_SUPPORTED_MODEL_TYPE",
            "_DIFFUSERS_SUPPORTED_MODEL_TYPE",
            "_TIMM_SUPPORTED_MODEL_TYPE",
            "_SENTENCE_TRANSFORMERS_SUPPORTED_MODEL_TYPE",
        ]
        for supported_models_config in supported_model_types:
            supported_models = getattr(TasksManager, supported_models_config)
            for model_type, exporter_configs in supported_models.items():
                if "onnx" in exporter_configs:
                    onnx_architectures.add(model_type)
                if "openvino" in exporter_configs:
                    openvino_architectures.add(model_type)

            # ensure no breaking changes (all models supported before this PR are still supported), can be removed
            self.assertTrue(onnx_architectures.issubset(openvino_architectures))

            only_onnx = onnx_architectures - openvino_architectures
            if len(only_onnx) > 0:
                logger.warning(f"The following architectures export {only_onnx} is supported by ONNX but not OpenVINO")


class LTX2ExportContractTest(unittest.TestCase):
    """
    LTX-2 architectures export different graphs from the same set of components. Pin every contract,
    so a change meant for one architecture cannot silently alter another's IRs.
    """

    # Architectures whose transformer takes the extended-guidance inputs `cross_modality_gate` and
    # `stg_perturbation_mask`, and an f32 `encoder_attention_mask`. LTX-2.0 takes none of them.
    EXTENDED_GUIDANCE_ARCHITECTURES = {"ltx2.3", "ltx2.5"}

    # Architectures registering the optional `duration_head` and `prompt_enhancer` components.
    OPTIONAL_COMPONENT_ARCHITECTURES = {"ltx2.5"}

    SUPPORTED_ARCHITECTURES = []
    if is_diffusers_version(">=", "0.38.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2")
    if is_diffusers_version(">=", "0.40.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2.3")
    if is_transformers_version(">=", "5.10.0") and is_diffusers_version(">=", "0.40.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2.5")

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_version_specific_export_contract(self, model_arch: str):
        extended_guidance = model_arch in self.EXTENDED_GUIDANCE_ARCHITECTURES
        pipeline = OVLTX2Pipeline.from_pretrained(
            MODEL_NAMES[model_arch], export=True, compile=False, device=OPENVINO_DEVICE
        )

        # Both versions pack in the graph: the per-layer layout drops the text tower's final norm on
        # transformers >= 5, which corrupts the last of the stacked slots.
        text_encoder_outputs = {name for output in pipeline.text_encoder.model.outputs for name in output.names}
        self.assertEqual(text_encoder_outputs, {"prompt_embeds"})

        # Read the transformer back from disk rather than taking it off the pipeline, so what is
        # pinned is what the export writes rather than whatever loading made of it.
        transformer = ov.Core().read_model(pipeline.transformer.model_save_dir / "openvino_model.xml")
        transformer_inputs = {name: inp for inp in transformer.inputs for name in inp.names}
        self.assertEqual("cross_modality_gate" in transformer_inputs, extended_guidance)
        self.assertEqual(
            transformer_inputs["encoder_attention_mask"].get_element_type(),
            ov.Type.f32 if extended_guidance else ov.Type.i64,
        )

        # Both versions take RoPE as host-computed (cos, sin) rather than coordinates: fp16 cannot
        # resolve the rotary angles, so no Sin/Cos may be left on the RoPE path in the graph.
        rope_inputs = {name for names in LTX2_ROPE_INPUTS.values() for name in names}
        self.assertTrue(rope_inputs.issubset(transformer_inputs))
        # The positions enter only through cos/sin, so neither the coordinates nor the frame/size
        # arguments they are built from are graph inputs.
        unused_inputs = {"video_coords", "audio_coords", "num_frames", "height", "width", "fps", "audio_num_frames"}
        self.assertFalse(unused_inputs & set(transformer_inputs))
        for op in transformer.get_ops():
            if op.get_type_name() not in ("Sin", "Cos"):
                continue
            sources, stack, seen = set(), [op], set()
            while stack:
                node = stack.pop()
                if node.get_friendly_name() in seen:
                    continue
                seen.add(node.get_friendly_name())
                if node.get_type_name() == "Parameter":
                    sources.add(node.get_friendly_name())
                stack.extend(inp.get_source_output().get_node() for inp in node.inputs())
            self.assertTrue(sources.issubset({"timestep", "audio_timestep"}), f"{op.get_friendly_name()}: {sources}")

        # The connectors take their RoPE the same way, one (cos, sin) pair per connector, so their
        # graph has no Sin/Cos at all.
        connectors = ov.Core().read_model(pipeline.connectors.model_save_dir / "openvino_model.xml")
        connectors_inputs = {name for inp in connectors.inputs for name in inp.names}
        connectors_rope_inputs = {
            f"{connector}_rotary_{part}"
            for connector in ("video_connector", "audio_connector")
            for part in ("cos", "sin")
        }
        self.assertTrue(connectors_rope_inputs.issubset(connectors_inputs))
        self.assertFalse(any(op.get_type_name() in ("Sin", "Cos") for op in connectors.get_ops()))

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_optional_component_export_contract(self, model_arch: str):
        # `duration_head` and `prompt_enhancer` are exported only when the checkpoint registers them,
        # which is what keeps the LTX-2.0/2.3 exports byte-identical. Both directions are pinned here.
        optional_components = model_arch in self.OPTIONAL_COMPONENT_ARCHITECTURES
        pipeline = OVLTX2Pipeline.from_pretrained(
            MODEL_NAMES[model_arch], export=True, compile=False, device=OPENVINO_DEVICE
        )
        # An `export=True` pipeline holds its output as a live TemporaryDirectory, not a path.
        model_save_dir = pipeline.model_save_dir
        export_dir = Path(getattr(model_save_dir, "name", model_save_dir))

        self.assertEqual((export_dir / "duration_head" / "openvino_model.xml").is_file(), optional_components)
        self.assertEqual((export_dir / "prompt_enhancer").is_dir(), optional_components)
        if optional_components:
            duration_head = ov.Core().read_model(export_dir / "duration_head" / "openvino_model.xml")
            # Both connector streams are required: the pipeline always has both, and an IR cannot make
            # an input optional.
            self.assertEqual(
                {name for inp in duration_head.inputs for name in inp.names}, {"video_tokens", "audio_tokens"}
            )
            self.assertEqual({name for out in duration_head.outputs for name in out.names}, {"duration"})

            # The enhancer is a Gemma 4 VLM, so it exports as the several IRs that path already produces
            # rather than as one more single-IR pipeline component.
            self.assertTrue(sorted((export_dir / "prompt_enhancer").glob("openvino_*_model.xml")))

        model_index = json.loads((export_dir / "model_index.json").read_text())
        registered = {name for name, entry in model_index.items() if isinstance(entry, list) and entry[0]}

        # Checked first, because the dangling-reference sweep below only inspects registered entries:
        # a component wrongly nulled out would drop out of it unnoticed.
        expected = {"transformer", "vae", "text_encoder", "tokenizer", "scheduler", "connectors", "vocoder"}
        if optional_components:
            expected |= {"duration_head", "prompt_enhancer", "processor"}
        self.assertEqual(expected - registered, set(), "components missing from model_index.json")

        # Components registered by the torch pipeline but belonging to a sibling one -- LTX-2.5's
        # `diffusion_decoder` -- must not be left as dangling references, or the reload hunts for them.
        for name, entry in model_index.items():
            if name.startswith("_") or not (isinstance(entry, (list, tuple)) and len(entry) == 2 and entry[0]):
                continue
            with self.subTest(component=name):
                on_disk = (export_dir / name).is_dir() or any(
                    child.is_dir() and child.name.startswith(f"{name}_") for child in export_dir.iterdir()
                )
                self.assertTrue(on_disk, f"{name} is registered in model_index.json but was not exported")

    @parameterized.expand(sorted(OPTIONAL_COMPONENT_ARCHITECTURES), skip_on_empty=True)
    @require_diffusers
    def test_prompt_enhancer_exports_from_16bit_weights(self, model_arch: str):
        # The nested enhancer export has to make its own `patch_16bit_model` decision -- without it,
        # tracing 16-bit weights against fp32 dummy inputs fails with "expected m1 and m2 to have the
        # same dtype". The real checkpoint is bf16 while the fixture is fp32, so the dtype is forced
        # here rather than deduced; otherwise nothing covers that branch.
        if model_arch not in self.SUPPORTED_ARCHITECTURES:
            self.skipTest(f"{model_arch} is not supported by the installed diffusers")

        with TemporaryDirectory() as tmpdir:
            main_export(
                model_name_or_path=MODEL_NAMES[model_arch],
                output=tmpdir,
                task="text-to-video",
                model_loading_kwargs={"torch_dtype": "bfloat16"},
            )
            self.assertTrue(sorted((Path(tmpdir) / "prompt_enhancer").glob("openvino_*_model.xml")))

    def test_text_encoder_packs_hidden_states(self):
        # One contract for both LTX-2 versions: nothing in the text encoder config tells them apart,
        # and the per-layer layout the config used to offer loses the text tower's final norm on
        # transformers >= 5.
        from transformers import Gemma3Config

        export_config = LTX2TextEncoderOpenVINOConfig(Gemma3Config())
        self.assertEqual(set(export_config.outputs), {"prompt_embeds"})
        self.assertIs(export_config._MODEL_PATCHER, LTX2TextEncoderPatcher)


class LTXVideoExportContractTest(unittest.TestCase):
    def test_vae_dummy_inputs_for_both_versions(self):
        cases = [
            (
                SimpleNamespace(
                    down_block_types=["LTXVideoDownBlock3D"] * 4,
                    in_channels=3,
                    latent_channels=128,
                    patch_size=4,
                    spatio_temporal_scaling=[True, True, True, False],
                    timestep_conditioning=False,
                ),
                2,
            ),
            (
                SimpleNamespace(
                    down_block_types=["LTXVideo095DownBlock3D"] * 4,
                    in_channels=3,
                    latent_channels=128,
                    spatial_compression_ratio=32,
                    temporal_compression_ratio=8,
                    timestep_conditioning=True,
                ),
                9,
            ),
        ]
        for config, encoder_frames in cases:
            encoder_inputs = LTXVaeEncoderOpenVINOConfig(config).generate_dummy_inputs(framework="pt")
            decoder_config = LTXVaeDecoderOpenVINOConfig(config)
            decoder_inputs = decoder_config.generate_dummy_inputs(framework="pt")
            self.assertEqual(tuple(encoder_inputs["sample"].shape[2:]), (encoder_frames, 64, 64))
            self.assertEqual(tuple(decoder_inputs["latent_sample"].shape[2:]), (2, 8, 8))
            self.assertEqual("timestep" in decoder_inputs, config.timestep_conditioning)
            if config.timestep_conditioning:
                self.assertEqual(tuple(decoder_inputs["timestep"].shape), (2,))
                self.assertEqual(decoder_inputs["timestep"].dtype, torch.float32)
                self.assertEqual(decoder_config.inputs["timestep"], {0: "batch_size"})


class CustomExportModelTest(unittest.TestCase):
    def test_custom_export_config_model(self):
        class BertOpenVINOConfigWithPooler(BertOpenVINOConfig):
            @property
            def outputs(self):
                if self.task == "feature-extraction-with-pooler":
                    common_outputs = {}
                    common_outputs["last_hidden_state"] = {0: "batch_size", 1: "sequence_length"}
                    common_outputs["pooler_output"] = {0: "batch_size"}
                else:
                    common_outputs = super().outputs

                return common_outputs

        base_task = "feature-extraction"
        custom_task = f"{base_task}-with-pooler"
        model_id = "sentence-transformers/all-MiniLM-L6-v2"

        config = AutoConfig.from_pretrained(model_id)
        custom_export_configs = {"model": BertOpenVINOConfigWithPooler(config, task=custom_task)}

        with TemporaryDirectory() as tmpdirname:
            main_export(
                model_name_or_path=model_id,
                custom_export_configs=custom_export_configs,
                library_name="transformers",
                output=Path(tmpdirname),
                task=base_task,
            )

            ov_model = OVModelForCustomTasks.from_pretrained(tmpdirname, device=OPENVINO_DEVICE)

            self.assertIsInstance(ov_model, OVBaseModel)
            self.assertTrue(ov_model.output_names == {"last_hidden_state": 0, "pooler_output": 1})

    def test_export_custom_model(self):
        model_id = "hf-internal-testing/tiny-random-BertModel"
        word_embedding_model = models.Transformer(model_id, max_seq_length=256)
        pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension())
        dense_model = models.Dense(
            in_features=pooling_model.get_sentence_embedding_dimension(),
            out_features=256,
        )
        model = SentenceTransformer(modules=[word_embedding_model, pooling_model, dense_model])
        model.to(torch.device("cpu"))

        with TemporaryDirectory() as tmpdirname:
            export_from_model(model, output=tmpdirname, task="feature-extraction")
            ov_model = OVModelForCustomTasks.from_pretrained(tmpdirname, device=OPENVINO_DEVICE, ov_config=F32_CONFIG)

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokens = tokenizer("This is a sample input", return_tensors="pt")
        with torch.no_grad():
            model_outputs = model(tokens)

        ov_outputs = ov_model(**tokens)
        self.assertTrue(torch.allclose(ov_outputs.token_embeddings, model_outputs.token_embeddings, atol=1e-4))
        self.assertTrue(torch.allclose(ov_outputs.sentence_embedding, model_outputs.sentence_embedding, atol=1e-4))
