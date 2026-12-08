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

import dataclasses
import inspect
import json
import logging
import unittest
from pathlib import Path

import numpy as np
import torch
from diffusers import (
    AutoPipelineForImage2Image,
    AutoPipelineForInpainting,
    AutoPipelineForText2Image,
    DiffusionPipeline,
)
from diffusers.pipelines.stable_diffusion import StableDiffusionSafetyChecker
from diffusers.utils import load_image
from parameterized import parameterized
from PIL import Image
from utils_tests import F32_CONFIG, HUB_MODEL_NAMES, MODEL_NAMES, OPENVINO_DEVICE, SEED

from optimum.intel.openvino import (
    OVDiffusionPipeline,
    OVLTX2ConditionPipeline,
    OVPipelineForImage2Image,
    OVPipelineForImage2Video,
    OVPipelineForInpainting,
    OVPipelineForText2Image,
    OVPipelineForText2Video,
)
from optimum.intel.openvino.utils import TemporaryDirectory
from optimum.intel.utils.import_utils import is_diffusers_version, is_transformers_version
from optimum.utils.testing_utils import require_diffusers


def get_generator(framework, seed):
    if framework == "np":
        return np.random.RandomState(seed)
    elif framework == "pt":
        return torch.Generator().manual_seed(seed)
    else:
        raise ValueError(f"Unknown framework: {framework}")


def _generate_prompts(batch_size=1):
    inputs = {
        "prompt": ["sailing ship in storm by Leonardo da Vinci"] * batch_size,
        "num_inference_steps": 3,
        "guidance_scale": 7.5,
        "output_type": "np",
    }
    return inputs


def _generate_images(height=128, width=128, batch_size=1, channel=3, input_type="pil"):
    if input_type == "pil":
        image = load_image(
            "https://huggingface.co/datasets/hf-internal-testing/diffusers-images/resolve/main"
            "/in_paint/overture-creations-5sI6fQgYIuo.png"
        ).resize((width, height))
    elif input_type == "np":
        image = np.random.rand(height, width, channel)
    elif input_type == "pt":
        image = torch.rand((channel, height, width))

    return [image] * batch_size


def _ltx2_modality_isolation_off(model_arch):
    """Turn off modality isolation guidance, which LTX-2.0 exports cannot serve.

    The isolated pass runs the transformer with the cross-modality attentions switched off, which
    the traced graph expresses as a `cross_modality_gate` input. LTX-2.0 is exported without one so
    its published IRs stay reproducible, and diffusers>=0.40.0 asks for the pass by default, so
    every LTX-2.0 call has to opt out. Passing this to the reference pipeline too keeps the
    comparisons like for like. LTX-2.3 has the input and is left on its defaults.
    """
    if model_arch != "ltx2" or is_diffusers_version("<", "0.40.0"):
        return {}
    return {"modality_scale": 1.0, "audio_modality_scale": 1.0}


def _ltx2_cross_timestep(pipeline_class):
    """Ask the reference pipeline for `use_cross_timestep=True`, which the LTX-2 export always applies.

    It is the default from diffusers 0.41.0; diffusers 0.38.0 - 0.40.x default to False. The two only differ when the
    video timestep varies across tokens (image-to-video, conditions), where they modulate the audio<->video
    cross-attention by a different timestep.
    """
    if "use_cross_timestep" not in inspect.signature(pipeline_class.__call__).parameters:
        return {}
    return {"use_cross_timestep": True}


def _record_ltx2_timestep_shapes(pipeline):
    """Record the shape of every `timestep` the LTX-2 transformer request receives."""
    pipeline.transformer.compile()
    request = pipeline.transformer.request
    shapes = []

    def recording_request(inputs, *args, **kwargs):
        shapes.append(tuple(inputs["timestep"].shape))
        return request(inputs, *args, **kwargs)

    pipeline.transformer.request = recording_request
    return shapes


class OVPipelineForText2ImageTest(unittest.TestCase):
    SUPPORTED_ARCHITECTURES = [
        "stable-diffusion",
        "stable-diffusion-xl",
        "latent-consistency",
        "flux",
        "sana",
    ]
    NEGATIVE_PROMPT_SUPPORT_ARCHITECTURES = [
        "stable-diffusion",
        "stable-diffusion-xl",
        "stable-diffusion-3",
        "latent-consistency",
    ]

    if is_diffusers_version(">=", "0.37.0"):
        SUPPORTED_ARCHITECTURES.extend(["flux.2-klein", "z-image"])

    if is_diffusers_version(">=", "0.33.0"):
        SUPPORTED_ARCHITECTURES.extend(["sana-sprint"])

    if is_diffusers_version(">=", "0.35.0"):
        SUPPORTED_ARCHITECTURES.extend(["qwenimage"])

    if is_diffusers_version(">=", "0.41.0.dev0"):
        SUPPORTED_ARCHITECTURES.extend(["qwenimage21"])

    if is_transformers_version("<", "5") or is_diffusers_version(">=", "0.37"):
        SUPPORTED_ARCHITECTURES.append("stable-diffusion-3")

    CALLBACK_SUPPORT_ARCHITECTURES = ["stable-diffusion", "stable-diffusion-xl", "latent-consistency"]

    OVMODEL_CLASS = OVPipelineForText2Image
    AUTOMODEL_CLASS = AutoPipelineForText2Image

    TASK = "text-to-image"

    def generate_inputs(self, height=128, width=128, batch_size=1, model_type=None):
        inputs = _generate_prompts(batch_size=batch_size)

        inputs["height"] = height
        inputs["width"] = width

        if model_type == "sana-sprint":
            inputs["num_inference_steps"] = 2

        if model_type == "qwenimage21":
            # QwenImage21Pipeline has no guidance-distilled `guidance_scale` (it uses `true_cfg_scale`)
            inputs.pop("guidance_scale")

        return inputs

    @require_diffusers
    def test_load_vanilla_model_which_is_not_supported(self):
        with self.assertRaises(Exception) as context:
            _ = self.OVMODEL_CLASS.from_pretrained(HUB_MODEL_NAMES["bert"], export=True, device=OPENVINO_DEVICE)

        self.assertIn(f"does not appear to have a file named {self.OVMODEL_CLASS.config_name}", str(context.exception))

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_ov_pipeline_class_dispatch(self, model_arch: str):
        auto_cls = self.AUTOMODEL_CLASS if "sana" not in model_arch else DiffusionPipeline
        if model_arch == "qwenimage21":
            auto_cls = DiffusionPipeline
        auto_pipeline = auto_cls.from_pretrained(MODEL_NAMES[model_arch])
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertEqual(ov_pipeline.auto_model_class, auto_pipeline.__class__)

        auto_pipeline = DiffusionPipeline.from_pretrained(MODEL_NAMES[model_arch])
        ov_pipeline = OVDiffusionPipeline.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertEqual(ov_pipeline.auto_model_class, auto_pipeline.__class__)

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_num_images_per_prompt(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        # Qwen-Image-2.1's VAE decodes RGBA images
        image_channels = 4 if model_arch == "qwenimage21" else 3

        for batch_size in [1, 3]:
            for height in [64, 128]:
                for width in [64, 128]:
                    for num_images_per_prompt in [1, 3]:
                        inputs = self.generate_inputs(
                            height=height, width=width, batch_size=batch_size, model_type=model_arch
                        )
                        outputs = pipeline(**inputs, num_images_per_prompt=num_images_per_prompt).images
                        self.assertEqual(
                            outputs.shape, (batch_size * num_images_per_prompt, height, width, image_channels)
                        )

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_compare_to_diffusers_pipeline(self, model_arch: str):
        height, width, batch_size = 64, 64, 2
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        auto_cls = self.AUTOMODEL_CLASS if "sana" not in model_arch else DiffusionPipeline
        if model_arch == "qwenimage21":
            auto_cls = DiffusionPipeline
        model_kwargs = (
            {"torch_dtype": torch.float32}
            if is_transformers_version(">=", "5") and model_arch == "stable-diffusion-3"
            else {}
        )
        diffusers_pipeline = auto_cls.from_pretrained(MODEL_NAMES[model_arch], **model_kwargs)
        atol = 1.5e-2 if model_arch == "flux.2-klein" else 6e-3
        if model_arch == "qwenimage21":
            atol = 3e-2

        for output_type in ["latent", "np", "pt"]:
            inputs["output_type"] = output_type
            if "sana" in model_arch:
                # resolution binning will lead to resize output to standard resolution and back that can interpolate floating-point deviations
                inputs["use_resolution_binning"] = False

            ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).images
            diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).images
            np.testing.assert_allclose(ov_output, diffusers_output, atol=atol, rtol=1e-2)

        # test on inputs nondivisible on 64
        height, width, batch_size = 96, 96, 2

        for output_type in ["latent", "np", "pt"]:
            inputs["output_type"] = output_type
            if "sana" in model_arch:
                # resolution binning will lead to resize output to standard resolution and back that can interpolate floating-point deviations
                inputs["use_resolution_binning"] = False

            ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).images
            diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).images

            np.testing.assert_allclose(ov_output, diffusers_output, atol=atol, rtol=1e-2)

    @parameterized.expand(CALLBACK_SUPPORT_ARCHITECTURES)
    @require_diffusers
    def test_callback(self, model_arch: str):
        height, width, batch_size = 64, 128, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)

        class Callback:
            def __init__(self):
                self.has_been_called = False
                self.number_of_steps = 0

            def __call__(self, *args, **kwargs) -> None:
                self.has_been_called = True
                self.number_of_steps += 1

        ov_callback = Callback()
        auto_callback = Callback()

        ov_pipe = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        auto_cls = self.AUTOMODEL_CLASS if model_arch != "sana" else DiffusionPipeline
        auto_pipe = auto_cls.from_pretrained(MODEL_NAMES[model_arch])

        # callback_steps=1 to trigger callback every step
        ov_pipe(**inputs, callback=ov_callback, callback_steps=1)
        auto_pipe(**inputs, callback=auto_callback, callback_steps=1)

        self.assertTrue(ov_callback.has_been_called)
        self.assertTrue(auto_callback.has_been_called)
        self.assertEqual(auto_callback.number_of_steps, ov_callback.number_of_steps)

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_shape(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        height, width, batch_size = 128, 64, 1
        # Qwen-Image-2.1's VAE decodes RGBA images
        image_channels = 4 if model_arch == "qwenimage21" else 3
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)
        if "sana" in model_arch:
            inputs["use_resolution_binning"] = False

        for output_type in ["pil", "np", "pt", "latent"]:
            inputs["output_type"] = output_type
            outputs = pipeline(**inputs).images
            if output_type == "pil":
                self.assertEqual((len(outputs), outputs[0].height, outputs[0].width), (batch_size, height, width))
            elif output_type == "np":
                self.assertEqual(outputs.shape, (batch_size, height, width, image_channels))
            elif output_type == "pt":
                self.assertEqual(outputs.shape, (batch_size, image_channels, height, width))
            else:
                if model_arch in ["flux", "qwenimage"]:
                    packed_height = height // pipeline.vae_scale_factor // 2
                    packed_width = width // pipeline.vae_scale_factor // 2
                    channels = pipeline.transformer.config.in_channels
                    self.assertEqual(outputs.shape, (batch_size, packed_height * packed_width, channels))
                elif model_arch == "qwenimage21":
                    # Qwen-Image-2.1 consumes latents unpatched: one token per 16x16 pixel tile
                    packed_height = height // pipeline.vae_scale_factor
                    packed_width = width // pipeline.vae_scale_factor
                    channels = pipeline.transformer.config.in_channels
                    self.assertEqual(outputs.shape, (batch_size, packed_height * packed_width, channels))
                else:
                    # Some transformer configs (Z-Image) only declare in_channels and derive
                    # out_channels at runtime, so fall through to the VAE latent channels.
                    out_channels = (
                        pipeline.unet.config.out_channels
                        if pipeline.unet is not None
                        else getattr(pipeline.transformer.config, "out_channels", None)
                    )
                    if out_channels is None:
                        out_channels = pipeline.vae.config.latent_channels
                    self.assertEqual(
                        outputs.shape,
                        (
                            batch_size,
                            out_channels,
                            height // pipeline.vae_scale_factor,
                            width // pipeline.vae_scale_factor,
                        ),
                    )

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_image_reproducibility(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        height, width, batch_size = 64, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)
        if "sana" in model_arch:
            inputs["use_resolution_binning"] = False

        for generator_framework in ["np", "pt"]:
            ov_outputs_1 = pipeline(**inputs, generator=get_generator(generator_framework, SEED))
            ov_outputs_2 = pipeline(**inputs, generator=get_generator(generator_framework, SEED))
            ov_outputs_3 = pipeline(**inputs, generator=get_generator(generator_framework, SEED + 1))

            self.assertFalse(np.array_equal(ov_outputs_1.images[0], ov_outputs_3.images[0]))
            np.testing.assert_allclose(ov_outputs_1.images[0], ov_outputs_2.images[0], atol=1e-4, rtol=1e-2)

    @parameterized.expand(NEGATIVE_PROMPT_SUPPORT_ARCHITECTURES)
    def test_negative_prompt(self, model_arch: str):
        height, width, batch_size = 64, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)

        negative_prompt = ["This is a negative prompt"]
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        images_1 = pipeline(**inputs, negative_prompt=negative_prompt, generator=get_generator("pt", SEED)).images
        prompt = inputs.pop("prompt")

        if model_arch == "stable-diffusion-xl":
            (
                inputs["prompt_embeds"],
                inputs["negative_prompt_embeds"],
                inputs["pooled_prompt_embeds"],
                inputs["negative_pooled_prompt_embeds"],
            ) = pipeline.encode_prompt(
                prompt=prompt,
                num_images_per_prompt=1,
                device=torch.device("cpu"),
                do_classifier_free_guidance=True,
                negative_prompt=negative_prompt,
            )
        elif model_arch == "stable-diffusion-3":
            (
                inputs["prompt_embeds"],
                inputs["negative_prompt_embeds"],
                inputs["pooled_prompt_embeds"],
                inputs["negative_pooled_prompt_embeds"],
            ) = pipeline.encode_prompt(
                prompt=prompt,
                prompt_2=None,
                prompt_3=None,
                num_images_per_prompt=1,
                device=torch.device("cpu"),
                do_classifier_free_guidance=True,
                negative_prompt=negative_prompt,
            )

        else:
            inputs["prompt_embeds"], inputs["negative_prompt_embeds"] = pipeline.encode_prompt(
                prompt=prompt,
                num_images_per_prompt=1,
                device=torch.device("cpu"),
                do_classifier_free_guidance=True,
                negative_prompt=negative_prompt,
            )

        images_2 = pipeline(**inputs, generator=get_generator("pt", SEED)).images

        np.testing.assert_allclose(images_1, images_2, atol=1e-4, rtol=1e-2)

    @parameterized.expand(["stable-diffusion", "latent-consistency"])
    @require_diffusers
    def test_safety_checker(self, model_arch: str):
        safety_checker_id = MODEL_NAMES["stable-diffusion-with-safety-checker"]
        safety_checker = StableDiffusionSafetyChecker.from_pretrained(safety_checker_id, subfolder="safety_checker")

        pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch], safety_checker=safety_checker)
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], safety_checker=safety_checker, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertIsInstance(pipeline.safety_checker, StableDiffusionSafetyChecker)
        self.assertIsInstance(ov_pipeline.safety_checker, StableDiffusionSafetyChecker)

        height, width, batch_size = 32, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)

        ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED))
        diffusers_output = pipeline(**inputs, generator=get_generator("pt", SEED))

        ov_nsfw_content_detected = ov_output.nsfw_content_detected
        diffusers_nsfw_content_detected = diffusers_output.nsfw_content_detected

        self.assertTrue(ov_nsfw_content_detected is not None)
        self.assertTrue(diffusers_nsfw_content_detected is not None)
        self.assertEqual(ov_nsfw_content_detected, diffusers_nsfw_content_detected)

        ov_images = ov_output.images
        diffusers_images = diffusers_output.images

        np.testing.assert_allclose(ov_images, diffusers_images, atol=1e-4, rtol=1e-2)

    @require_diffusers
    def test_load_and_save_pipeline_with_safety_checker(self):
        model_id = MODEL_NAMES["stable-diffusion-with-safety-checker"]
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(model_id, ov_config=F32_CONFIG, device=OPENVINO_DEVICE)
        self.assertTrue(ov_pipeline.safety_checker is not None)
        self.assertIsInstance(ov_pipeline.safety_checker, StableDiffusionSafetyChecker)
        with TemporaryDirectory() as tmpdirname:
            ov_pipeline.save_pretrained(tmpdirname)
            for subdir in [
                "text_encoder",
                "tokenizer",
                "unet",
                "vae_encoder",
                "vae_decoder",
                "scheduler",
                "feature_extractor",
            ]:
                subdir_path = Path(tmpdirname) / subdir
                self.assertTrue(subdir_path.is_dir())
            # check that config contains original model classes
            pipeline_config = Path(tmpdirname) / "model_index.json"
            self.assertTrue(pipeline_config.exists())
            with pipeline_config.open("r") as f:
                config = json.load(f)
                for key in ["unet", "vae", "text_encoder"]:
                    model_lib, model_class = config[key]
                    self.assertTrue(model_lib in ["diffusers", "transformers"])
                    self.assertFalse(model_class.startswith("OV"))
            loaded_pipeline = self.OVMODEL_CLASS.from_pretrained(
                tmpdirname, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
            )
            for component in ["text_encoder", "unet", "vae_encoder", "vae_decoder"]:
                config = getattr(getattr(ov_pipeline, component), "config", None)
                if config is not None:
                    loaded_config = getattr(getattr(loaded_pipeline, component), "config")
                    self.assertDictEqual(
                        config, loaded_config, f"Expected config:\n{config}\nLoaded config:|n{loaded_config}"
                    )
            self.assertTrue(loaded_pipeline.safety_checker is not None)
            self.assertIsInstance(loaded_pipeline.safety_checker, StableDiffusionSafetyChecker)
            del loaded_pipeline
        del ov_pipeline

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_height_width_properties(self, model_arch: str):
        batch_size, height, width, num_images_per_prompt = 2, 128, 64, 4
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch],
            export=True,
            compile=False,
            dynamic_shapes=True,
            ov_config=F32_CONFIG,
            device=OPENVINO_DEVICE,
        )

        self.assertTrue(ov_pipeline.is_dynamic)
        self.assertEqual(ov_pipeline.batch_size, -1)
        self.assertEqual(ov_pipeline.height, -1)
        self.assertEqual(ov_pipeline.width, -1)

        ov_pipeline.reshape(
            batch_size=batch_size, height=height, width=width, num_images_per_prompt=num_images_per_prompt
        )

        self.assertFalse(ov_pipeline.is_dynamic)
        expected_batch = batch_size * num_images_per_prompt
        if (
            ov_pipeline.unet is not None
            and "timestep_cond" not in {inputs.get_any_name() for inputs in ov_pipeline.unet.model.inputs}
        ) or (
            ov_pipeline.transformer is not None
            # The txt_ids check targets Flux, which folds guidance into an embedding rather
            # than doubling the batch. Z-Image also exports txt_ids but does double the batch
            # for CFG, so it is excluded from that check.
            and (
                "txt_ids" not in {inputs.get_any_name() for inputs in ov_pipeline.transformer.model.inputs}
                or model_arch == "z-image"
            )
        ):
            if model_arch != "qwenimage":
                expected_batch *= 2
        if model_arch == "qwenimage21":
            # the Qwen-Image-2.1 transformer is kept dynamic on reshape, so its batch stays unset
            expected_batch = -1
        self.assertEqual(
            ov_pipeline.batch_size,
            expected_batch,
        )
        self.assertEqual(ov_pipeline.height, height)
        self.assertEqual(ov_pipeline.width, width)

    @require_diffusers
    def test_textual_inversion(self):
        model_id = MODEL_NAMES["stable-diffusion-with-safety-checker"]
        textual_inversion_id = MODEL_NAMES["stable-diffusion-with-textual-inversion"]

        inputs = self.generate_inputs()
        inputs["prompt"] = "A <cat-toy> backpack"

        diffusers_pipeline = self.AUTOMODEL_CLASS.from_pretrained(model_id, safety_checker=None)
        diffusers_pipeline.load_textual_inversion(textual_inversion_id)

        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            model_id, compile=False, safety_checker=None, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        ov_pipeline.load_textual_inversion(textual_inversion_id)

        diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).images
        ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).images

        np.testing.assert_allclose(ov_output, diffusers_output, atol=1e-4, rtol=1e-2)

    @require_diffusers
    def test_load_custom_weight_variant(self):
        model_id = MODEL_NAMES["stable-diffusion-with-custom-variant"]
        diffusers_pipeline = self.AUTOMODEL_CLASS.from_pretrained(model_id, variant="custom")
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            model_id, compile=False, variant="custom", ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        height, width, batch_size = 32, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size)

        ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED))
        diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED))
        ov_images = ov_output.images
        diffusers_images = diffusers_output.images

        np.testing.assert_allclose(ov_images, diffusers_images, atol=1e-4, rtol=1e-2)

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_static_shape_image_generation(self, model_arch):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], compile=False, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        pipeline.reshape(batch_size=1, height=32, width=32)
        pipeline.compile()
        # generation with incompatible size
        height, width, batch_size = 64, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)
        inputs["output_type"] = "pil"
        from optimum.intel.openvino.modeling_diffusion import logger as diffusers_logger

        with self.assertLogs(diffusers_logger, logging.WARN) as warning_log:
            image = pipeline(**inputs).images[0]
            self.assertTrue(
                any(
                    "Incompatible width argument provided" in log or "Incompatible height argument provided" in log
                    for log in warning_log.output
                )
            )
        self.assertTupleEqual(image.size, (32, 32))
        # generation without height / width provided
        inputs.pop("height")
        inputs.pop("width")
        image = pipeline(**inputs).images[0]
        self.assertTupleEqual(image.size, (32, 32))

    @require_diffusers
    @unittest.skipIf(is_diffusers_version("<", "0.37.0"), reason="FLUX.2 requires diffusers>=0.37.0")
    def test_flux2_klein_reshape_keeps_text_encoder_sequence_dynamic(self):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES["flux.2-klein"], compile=False, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        # Released FLUX.2-klein tokenizers report 131072; the tiny test model reports 512.
        pipeline.tokenizer.model_max_length = 131072
        pipeline.reshape(batch_size=1, height=32, width=32)
        for model_input in pipeline.text_encoder.model.inputs:
            self.assertTrue(model_input.get_partial_shape()[1].is_dynamic)

        pipeline.compile()
        inputs = self.generate_inputs(height=32, width=32, model_type="flux.2-klein")
        inputs["output_type"] = "pil"
        image = pipeline(**inputs).images[0]
        self.assertTupleEqual(image.size, (32, 32))

    @require_diffusers
    @unittest.skipIf(is_diffusers_version("<", "0.41.0"), reason="Qwen-Image-2.1 requires diffusers>=0.41.0")
    def test_qwenimage21_prefix_kv_cache(self):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES["qwenimage21"], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        transformer = pipeline.transformer
        self.assertTrue(transformer.has_prefix_cache)
        # one state variable per block and per key/value, which the graph fills with the prefix keys/values itself
        num_layers = transformer.config.num_layers
        self.assertEqual(len(transformer.model.get_variables()), 2 * num_layers)
        self.assertEqual(len(transformer.model.get_sinks()), 2 * num_layers)
        output_names = [name for output in transformer.model.outputs for name in output.names]
        self.assertEqual(output_names, ["out_hidden_states"])

        processed_tokens = []
        transformer_forward = transformer.forward

        def forward(*args, **kwargs):
            outputs = transformer_forward(*args, **kwargs)
            processed_tokens.append((kwargs["kv_cache_mode"], outputs[0].shape[1]))
            return outputs

        transformer.forward = forward
        inputs = self.generate_inputs(height=64, width=64, batch_size=2, model_type="qwenimage21")
        inputs.update(num_inference_steps=3, true_cfg_scale=4.0, negative_prompt=["blurry"] * 2, output_type="latent")
        cached = pipeline(**inputs, generator=get_generator("pt", SEED)).images
        # the first step runs the full joint sequence for both CFG passes, the later steps only the target tokens
        num_target = cached.shape[1]
        self.assertEqual([mode for mode, _ in processed_tokens], ["extract"] * 2 + ["cached"] * 4)
        self.assertTrue(all(tokens > num_target for _, tokens in processed_tokens[:2]))
        self.assertTrue(all(tokens == num_target for _, tokens in processed_tokens[2:]))

        # the next generation reuses the per-pass infer requests and refills their cache
        requests = dict(transformer._cache_requests)
        self.assertEqual(set(requests), {"cond", "uncond"})
        cached_again = pipeline(**inputs, generator=get_generator("pt", SEED)).images
        self.assertTrue(all(transformer._cache_requests[name] is request for name, request in requests.items()))
        np.testing.assert_array_equal(cached, cached_again)

        uncached = pipeline(**inputs, use_kv_cache=False, generator=get_generator("pt", SEED)).images
        np.testing.assert_allclose(cached, uncached, atol=1e-5)

        transformer.release_prefix_cache()
        self.assertEqual(transformer._cache_requests, {})


class OVPipelineForImage2ImageTest(unittest.TestCase):
    SUPPORTED_ARCHITECTURES = [
        "stable-diffusion",
        "stable-diffusion-xl",
        "latent-consistency",
        "flux",
    ]
    if is_transformers_version("<", "5") or is_diffusers_version(">=", "0.37"):
        SUPPORTED_ARCHITECTURES.append("stable-diffusion-3")

    AUTOMODEL_CLASS = AutoPipelineForImage2Image
    OVMODEL_CLASS = OVPipelineForImage2Image
    TASK = "image-to-image"

    def generate_inputs(self, height=128, width=128, batch_size=1, channel=3, input_type="pil", model_type=None):
        inputs = _generate_prompts(batch_size=batch_size)

        inputs["image"] = _generate_images(
            height=height, width=width, batch_size=batch_size, channel=channel, input_type=input_type
        )

        if model_type in ["flux", "stable-diffusion-3"]:
            inputs["height"] = height
            inputs["width"] = width

        inputs["strength"] = 0.75

        return inputs

    @require_diffusers
    def test_load_vanilla_model_which_is_not_supported(self):
        with self.assertRaises(Exception) as context:
            _ = self.OVMODEL_CLASS.from_pretrained(HUB_MODEL_NAMES["bert"], export=True, device=OPENVINO_DEVICE)

        self.assertIn(f"does not appear to have a file named {self.OVMODEL_CLASS.config_name}", str(context.exception))

    @parameterized.expand(list(SUPPORTED_ARCHITECTURES))
    @require_diffusers
    def test_ov_pipeline_class_dispatch(self, model_arch: str):
        auto_pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch])
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertEqual(ov_pipeline.auto_model_class, auto_pipeline.__class__)

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_num_images_per_prompt(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        for batch_size in [1, 3]:
            for height in [64, 128]:
                for width in [64, 128]:
                    for num_images_per_prompt in [1, 3]:
                        inputs = self.generate_inputs(
                            height=height, width=width, batch_size=batch_size, model_type=model_arch
                        )
                        outputs = pipeline(**inputs, num_images_per_prompt=num_images_per_prompt).images
                        self.assertEqual(outputs.shape, (batch_size * num_images_per_prompt, height, width, 3))

    @parameterized.expand(["stable-diffusion", "stable-diffusion-xl", "latent-consistency"])
    @require_diffusers
    def test_callback(self, model_arch: str):
        height, width, batch_size = 32, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)

        class Callback:
            def __init__(self):
                self.has_been_called = False
                self.number_of_steps = 0

            def __call__(self, *args, **kwargs) -> None:
                self.has_been_called = True
                self.number_of_steps += 1

        ov_pipe = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        auto_pipe = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch])

        ov_callback = Callback()
        auto_callback = Callback()
        # callback_steps=1 to trigger callback every step
        ov_pipe(**inputs, callback=ov_callback, callback_steps=1)
        auto_pipe(**inputs, callback=auto_callback, callback_steps=1)

        self.assertTrue(ov_callback.has_been_called)
        self.assertEqual(ov_callback.number_of_steps, auto_callback.number_of_steps)

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_shape(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        height, width, batch_size = 128, 64, 1

        for input_type in ["pil", "np", "pt"]:
            inputs = self.generate_inputs(
                height=height, width=width, batch_size=batch_size, input_type=input_type, model_type=model_arch
            )

            for output_type in ["pil", "np", "pt", "latent"]:
                inputs["output_type"] = output_type
                outputs = pipeline(**inputs).images
                if output_type == "pil":
                    self.assertEqual((len(outputs), outputs[0].height, outputs[0].width), (batch_size, height, width))
                elif output_type == "np":
                    self.assertEqual(outputs.shape, (batch_size, height, width, 3))
                elif output_type == "pt":
                    self.assertEqual(outputs.shape, (batch_size, 3, height, width))
                else:
                    if model_arch != "flux":
                        out_channels = (
                            pipeline.unet.config.out_channels
                            if pipeline.unet is not None
                            else pipeline.transformer.config.out_channels
                        )
                        self.assertEqual(
                            outputs.shape,
                            (
                                batch_size,
                                out_channels,
                                height // pipeline.vae_scale_factor,
                                width // pipeline.vae_scale_factor,
                            ),
                        )
                    else:
                        packed_height = height // pipeline.vae_scale_factor // 2
                        packed_width = width // pipeline.vae_scale_factor // 2
                        channels = pipeline.transformer.config.in_channels
                        self.assertEqual(outputs.shape, (batch_size, packed_height * packed_width, channels))

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_compare_to_diffusers_pipeline(self, model_arch: str):
        height, width, batch_size = 128, 128, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)

        model_kwargs = (
            {"torch_dtype": torch.float32}
            if is_transformers_version(">=", "5") and model_arch == "stable-diffusion-3"
            else {}
        )
        diffusers_pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch], **model_kwargs)
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        for output_type in ["latent", "np", "pt"]:
            print(output_type)
            inputs["output_type"] = output_type

            ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).images
            diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).images

            np.testing.assert_allclose(ov_output, diffusers_output, atol=6e-3, rtol=1e-2)

        # test generation when input resolution nondevisible on 64
        height, width, batch_size = 96, 96, 1

        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)

        for output_type in ["latent", "np", "pt"]:
            print(output_type)
            inputs["output_type"] = output_type

            ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).images
            diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).images

            np.testing.assert_allclose(ov_output, diffusers_output, atol=6e-3, rtol=1e-2)

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_image_reproducibility(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        height, width, batch_size = 64, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)

        for generator_framework in ["np", "pt"]:
            ov_outputs_1 = pipeline(**inputs, generator=get_generator(generator_framework, SEED))
            ov_outputs_2 = pipeline(**inputs, generator=get_generator(generator_framework, SEED))
            ov_outputs_3 = pipeline(**inputs, generator=get_generator(generator_framework, SEED + 1))

            self.assertFalse(np.array_equal(ov_outputs_1.images[0], ov_outputs_3.images[0]))
            np.testing.assert_allclose(ov_outputs_1.images[0], ov_outputs_2.images[0], atol=1e-4, rtol=1e-2)

    @parameterized.expand(["stable-diffusion", "latent-consistency"])
    @require_diffusers
    def test_safety_checker(self, model_arch: str):
        safety_checker_id = MODEL_NAMES["stable-diffusion-with-safety-checker"]
        safety_checker = StableDiffusionSafetyChecker.from_pretrained(safety_checker_id, subfolder="safety_checker")

        pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch], safety_checker=safety_checker)
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], safety_checker=safety_checker, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertIsInstance(pipeline.safety_checker, StableDiffusionSafetyChecker)
        self.assertIsInstance(ov_pipeline.safety_checker, StableDiffusionSafetyChecker)

        height, width, batch_size = 32, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_type=model_arch)

        ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED))
        diffusers_output = pipeline(**inputs, generator=get_generator("pt", SEED))

        ov_nsfw_content_detected = ov_output.nsfw_content_detected
        diffusers_nsfw_content_detected = diffusers_output.nsfw_content_detected

        self.assertTrue(ov_nsfw_content_detected is not None)
        self.assertTrue(diffusers_nsfw_content_detected is not None)
        self.assertEqual(ov_nsfw_content_detected, diffusers_nsfw_content_detected)

        ov_images = ov_output.images
        diffusers_images = diffusers_output.images

        np.testing.assert_allclose(ov_images, diffusers_images, atol=1e-4, rtol=1e-2)

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_height_width_properties(self, model_arch: str):
        batch_size, height, width, num_images_per_prompt = 2, 128, 64, 4
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch],
            export=True,
            compile=False,
            dynamic_shapes=True,
            ov_config=F32_CONFIG,
            device=OPENVINO_DEVICE,
        )

        self.assertTrue(ov_pipeline.is_dynamic)
        self.assertEqual(ov_pipeline.batch_size, -1)
        self.assertEqual(ov_pipeline.height, -1)
        self.assertEqual(ov_pipeline.width, -1)

        ov_pipeline.reshape(
            batch_size=batch_size, height=height, width=width, num_images_per_prompt=num_images_per_prompt
        )

        self.assertFalse(ov_pipeline.is_dynamic)
        expected_batch = batch_size * num_images_per_prompt
        if (
            ov_pipeline.unet is not None
            and "timestep_cond" not in {inputs.get_any_name() for inputs in ov_pipeline.unet.model.inputs}
        ) or (
            ov_pipeline.transformer is not None
            and "txt_ids" not in {inputs.get_any_name() for inputs in ov_pipeline.transformer.model.inputs}
        ):
            expected_batch *= 2
        self.assertEqual(ov_pipeline.batch_size, expected_batch)
        self.assertEqual(ov_pipeline.height, height)
        self.assertEqual(ov_pipeline.width, width)

    @require_diffusers
    def test_textual_inversion(self):
        model_id = MODEL_NAMES["stable-diffusion-with-safety-checker"]
        textual_inversion_id = MODEL_NAMES["stable-diffusion-with-textual-inversion"]

        inputs = self.generate_inputs(model_type="stable-diffusion")
        inputs["prompt"] = "A <cat-toy> backpack"

        diffusers_pipeline = self.AUTOMODEL_CLASS.from_pretrained(model_id, safety_checker=None)
        diffusers_pipeline.load_textual_inversion(textual_inversion_id)

        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            model_id, compile=False, safety_checker=None, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        ov_pipeline.load_textual_inversion(textual_inversion_id)

        diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).images
        ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).images

        np.testing.assert_allclose(ov_output, diffusers_output, atol=1e-4, rtol=1e-2)


class OVPipelineForInpaintingTest(unittest.TestCase):
    SUPPORTED_ARCHITECTURES = ["stable-diffusion", "stable-diffusion-xl", "flux", "flux-fill"]

    if is_transformers_version("<", "5") or is_diffusers_version(">=", "0.37"):
        SUPPORTED_ARCHITECTURES.append("stable-diffusion-3")

    AUTOMODEL_CLASS = AutoPipelineForInpainting
    OVMODEL_CLASS = OVPipelineForInpainting
    TASK = "inpainting"

    def generate_inputs(self, height=128, width=128, batch_size=1, channel=3, input_type="pil", model_arch=""):
        inputs = _generate_prompts(batch_size=batch_size)

        inputs["image"] = _generate_images(
            height=height, width=width, batch_size=batch_size, channel=channel, input_type=input_type
        )
        inputs["mask_image"] = _generate_images(
            height=height, width=width, batch_size=batch_size, channel=1, input_type=input_type
        )

        if model_arch != "flux-fill":
            inputs["strength"] = 0.75
        inputs["height"] = height
        inputs["width"] = width

        return inputs

    @require_diffusers
    def test_load_vanilla_model_which_is_not_supported(self):
        with self.assertRaises(Exception) as context:
            _ = self.OVMODEL_CLASS.from_pretrained(HUB_MODEL_NAMES["bert"], export=True, device=OPENVINO_DEVICE)

        self.assertIn(f"does not appear to have a file named {self.OVMODEL_CLASS.config_name}", str(context.exception))

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_ov_pipeline_class_dispatch(self, model_arch: str):
        if model_arch != "flux-fill":
            auto_pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch])
        else:
            from diffusers import FluxFillPipeline

            auto_pipeline = FluxFillPipeline.from_pretrained(MODEL_NAMES[model_arch])
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertEqual(ov_pipeline.auto_model_class, auto_pipeline.__class__)

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_num_images_per_prompt(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        for batch_size in [1, 3]:
            for height in [64, 128]:
                for width in [64, 128]:
                    for num_images_per_prompt in [1, 3]:
                        inputs = self.generate_inputs(
                            height=height, width=width, batch_size=batch_size, model_arch=model_arch
                        )
                        outputs = pipeline(**inputs, num_images_per_prompt=num_images_per_prompt).images
                        self.assertEqual(outputs.shape, (batch_size * num_images_per_prompt, height, width, 3))

    @parameterized.expand(["stable-diffusion", "stable-diffusion-xl"])
    @require_diffusers
    def test_callback(self, model_arch: str):
        height, width, batch_size = 32, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size)

        class Callback:
            def __init__(self):
                self.has_been_called = False
                self.number_of_steps = 0

            def __call__(self, *args, **kwargs) -> None:
                self.has_been_called = True
                self.number_of_steps += 1

        ov_pipe = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        auto_pipe = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch])

        ov_callback = Callback()
        auto_callback = Callback()
        # callback_steps=1 to trigger callback every step
        ov_pipe(**inputs, callback=ov_callback, callback_steps=1)
        auto_pipe(**inputs, callback=auto_callback, callback_steps=1)

        self.assertTrue(ov_callback.has_been_called)
        self.assertEqual(ov_callback.number_of_steps, auto_callback.number_of_steps)

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_shape(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        height, width, batch_size = 128, 64, 1

        for input_type in ["pil", "np", "pt"]:
            inputs = self.generate_inputs(
                height=height, width=width, batch_size=batch_size, input_type=input_type, model_arch=model_arch
            )

            for output_type in ["pil", "np", "pt", "latent"]:
                inputs["output_type"] = output_type
                outputs = pipeline(**inputs).images
                if output_type == "pil":
                    self.assertEqual((len(outputs), outputs[0].height, outputs[0].width), (batch_size, height, width))
                elif output_type == "np":
                    self.assertEqual(outputs.shape, (batch_size, height, width, 3))
                elif output_type == "pt":
                    self.assertEqual(outputs.shape, (batch_size, 3, height, width))
                else:
                    if not model_arch.startswith("flux"):
                        out_channels = (
                            pipeline.unet.config.out_channels
                            if pipeline.unet is not None
                            else pipeline.transformer.config.out_channels
                        )
                        self.assertEqual(
                            outputs.shape,
                            (
                                batch_size,
                                out_channels,
                                height // pipeline.vae_scale_factor,
                                width // pipeline.vae_scale_factor,
                            ),
                        )
                    else:
                        packed_height = height // pipeline.vae_scale_factor // 2
                        packed_width = width // pipeline.vae_scale_factor // 2
                        channels = (
                            pipeline.transformer.config.in_channels
                            if model_arch != "flux-fill"
                            else pipeline.transformer.out_channels
                        )
                        self.assertEqual(outputs.shape, (batch_size, packed_height * packed_width, channels))

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_compare_to_diffusers_pipeline(self, model_arch: str):
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        model_kwargs = (
            {"torch_dtype": torch.float32}
            if is_transformers_version(">=", "5") and model_arch == "stable-diffusion-3"
            else {}
        )

        if model_arch != "flux-fill":
            diffusers_pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch], **model_kwargs)
        else:
            from diffusers import FluxFillPipeline

            diffusers_pipeline = FluxFillPipeline.from_pretrained(MODEL_NAMES[model_arch], **model_kwargs)

        height, width, batch_size = 64, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_arch=model_arch)

        for output_type in ["latent", "np", "pt"]:
            inputs["output_type"] = output_type

            ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).images
            diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).images

            np.testing.assert_allclose(ov_output, diffusers_output, atol=6e-3, rtol=1e-2)

        # test generation when input resolution nondevisible on 64
        height, width, batch_size = 96, 96, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_arch=model_arch)

        for output_type in ["latent", "np", "pt"]:
            inputs["output_type"] = output_type

            ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).images
            diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).images

            np.testing.assert_allclose(ov_output, diffusers_output, atol=6e-3, rtol=1e-2)

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @require_diffusers
    def test_image_reproducibility(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        height, width, batch_size = 64, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_arch=model_arch)

        for generator_framework in ["np", "pt"]:
            ov_outputs_1 = pipeline(**inputs, generator=get_generator(generator_framework, SEED))
            ov_outputs_2 = pipeline(**inputs, generator=get_generator(generator_framework, SEED))
            ov_outputs_3 = pipeline(**inputs, generator=get_generator(generator_framework, SEED + 1))

            self.assertFalse(np.array_equal(ov_outputs_1.images[0], ov_outputs_3.images[0]))
            np.testing.assert_allclose(ov_outputs_1.images[0], ov_outputs_2.images[0], atol=1e-4, rtol=1e-2)

    @parameterized.expand(["stable-diffusion"])
    @require_diffusers
    def test_safety_checker(self, model_arch: str):
        safety_checker_id = MODEL_NAMES["stable-diffusion-with-safety-checker"]
        safety_checker = StableDiffusionSafetyChecker.from_pretrained(safety_checker_id, subfolder="safety_checker")

        pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch], safety_checker=safety_checker)
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], safety_checker=safety_checker, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertIsInstance(pipeline.safety_checker, StableDiffusionSafetyChecker)
        self.assertIsInstance(ov_pipeline.safety_checker, StableDiffusionSafetyChecker)

        height, width, batch_size = 32, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size)

        ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED))
        diffusers_output = pipeline(**inputs, generator=get_generator("pt", SEED))

        ov_nsfw_content_detected = ov_output.nsfw_content_detected
        diffusers_nsfw_content_detected = diffusers_output.nsfw_content_detected

        self.assertTrue(ov_nsfw_content_detected is not None)
        self.assertTrue(diffusers_nsfw_content_detected is not None)
        self.assertEqual(ov_nsfw_content_detected, diffusers_nsfw_content_detected)

        ov_images = ov_output.images
        diffusers_images = diffusers_output.images

        np.testing.assert_allclose(ov_images, diffusers_images, atol=1e-4, rtol=1e-2)

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_height_width_properties(self, model_arch: str):
        batch_size, height, width, num_images_per_prompt = 2, 128, 64, 4
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch],
            export=True,
            compile=False,
            dynamic_shapes=True,
            ov_config=F32_CONFIG,
            device=OPENVINO_DEVICE,
        )

        self.assertTrue(ov_pipeline.is_dynamic)
        self.assertEqual(ov_pipeline.batch_size, -1)
        self.assertEqual(ov_pipeline.height, -1)
        self.assertEqual(ov_pipeline.width, -1)

        ov_pipeline.reshape(
            batch_size=batch_size, height=height, width=width, num_images_per_prompt=num_images_per_prompt
        )

        self.assertFalse(ov_pipeline.is_dynamic)
        expected_batch = batch_size * num_images_per_prompt
        if (
            ov_pipeline.unet is not None
            and "timestep_cond" not in {inputs.get_any_name() for inputs in ov_pipeline.unet.model.inputs}
        ) or (
            ov_pipeline.transformer is not None
            and "txt_ids" not in {inputs.get_any_name() for inputs in ov_pipeline.transformer.model.inputs}
        ):
            expected_batch *= 2
        self.assertEqual(
            ov_pipeline.batch_size,
            expected_batch,
        )
        self.assertEqual(ov_pipeline.height, height)
        self.assertEqual(ov_pipeline.width, width)

    @require_diffusers
    def test_textual_inversion(self):
        model_id = MODEL_NAMES["stable-diffusion-with-safety-checker"]
        textual_inversion_id = MODEL_NAMES["stable-diffusion-with-textual-inversion"]

        inputs = self.generate_inputs()
        inputs["prompt"] = "A <cat-toy> backpack"

        diffusers_pipeline = self.AUTOMODEL_CLASS.from_pretrained(model_id, safety_checker=None)
        diffusers_pipeline.load_textual_inversion(textual_inversion_id)

        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            model_id, compile=False, safety_checker=None, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        ov_pipeline.load_textual_inversion(textual_inversion_id)

        diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).images
        ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).images

        np.testing.assert_allclose(ov_output, diffusers_output, atol=1e-4, rtol=1e-2)


class OVPipelineForText2VideoTest(unittest.TestCase):
    SUPPORTED_ARCHITECTURES = []
    if is_diffusers_version(">=", "0.28.2"):
        SUPPORTED_ARCHITECTURES.extend(["ltx-video"])
    if is_diffusers_version(">=", "0.33.0"):
        SUPPORTED_ARCHITECTURES.extend(["ltx-video-0.9.5"])
    if is_diffusers_version(">=", "0.38.0"):
        SUPPORTED_ARCHITECTURES.extend(["ltx2"])
    if is_diffusers_version(">=", "0.40.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2.3")
    if is_transformers_version(">=", "5.10.0") and is_diffusers_version(">=", "0.40.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2.5")
    if is_diffusers_version(">=", "0.35.0"):
        SUPPORTED_ARCHITECTURES.append("wan2.2")

    OVMODEL_CLASS = OVPipelineForText2Video
    AUTOMODEL_CLASS = DiffusionPipeline

    TASK = "text-to-video"

    @staticmethod
    def _num_output_frames(model_arch: str) -> int:
        # LTX floors the 4 requested frames to a single one; Wan is given two latent frames (1 + 4) so that the
        # temporal (de)compression of its VAE runs.
        return 5 if model_arch.startswith("wan") else 1

    def generate_inputs(self, height=128, width=128, batch_size=1, num_frames=None, model_arch=""):
        inputs = _generate_prompts(batch_size=batch_size)

        inputs["height"] = height
        inputs["width"] = width

        inputs["num_inference_steps"] = 2
        inputs["num_frames"] = num_frames or (5 if model_arch.startswith("wan") else 4)
        inputs.update(_ltx2_modality_isolation_off(model_arch))

        return inputs

    @require_diffusers
    def test_load_vanilla_model_which_is_not_supported(self):
        with self.assertRaises(Exception) as context:
            _ = self.OVMODEL_CLASS.from_pretrained(HUB_MODEL_NAMES["bert"], export=True, device=OPENVINO_DEVICE)

        self.assertIn(f"does not appear to have a file named {self.OVMODEL_CLASS.config_name}", str(context.exception))

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_ov_pipeline_class_dispatch(self, model_arch: str):
        auto_cls = self.AUTOMODEL_CLASS
        auto_pipeline = auto_cls.from_pretrained(MODEL_NAMES[model_arch])
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertEqual(ov_pipeline.auto_model_class, auto_pipeline.__class__)

        auto_pipeline = DiffusionPipeline.from_pretrained(MODEL_NAMES[model_arch])
        ov_pipeline = OVDiffusionPipeline.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertEqual(ov_pipeline.auto_model_class, auto_pipeline.__class__)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_num_videos_per_prompt(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        for batch_size in [1, 3]:
            for height in [64, 128]:
                for width in [64, 128]:
                    for num_videos_per_prompt in [1, 3]:
                        inputs = self.generate_inputs(
                            height=height, width=width, batch_size=batch_size, model_arch=model_arch
                        )
                        # Diffusers expands the scalar default by prompt batch, not the effective video batch.
                        if model_arch == "ltx-video-0.9.5":
                            inputs["decode_timestep"] = [0.0] * batch_size * num_videos_per_prompt
                        outputs = pipeline(**inputs, num_videos_per_prompt=num_videos_per_prompt).frames
                        self.assertEqual(
                            outputs.shape,
                            (
                                batch_size * num_videos_per_prompt,
                                self._num_output_frames(model_arch),
                                height,
                                width,
                                3,
                            ),
                        )

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_compare_to_diffusers_pipeline(self, model_arch: str):
        height, width, batch_size = 64, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_arch=model_arch)
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        auto_cls = self.AUTOMODEL_CLASS
        diffusers_pipeline = auto_cls.from_pretrained(MODEL_NAMES[model_arch])

        for output_type in ["np", "pt"]:
            inputs["output_type"] = output_type
            ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).frames
            diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).frames
            np.testing.assert_allclose(ov_output, diffusers_output, atol=6e-3, rtol=1e-2)

    @unittest.skipUnless(is_diffusers_version(">=", "0.33.0"), "LTX Video 0.9.5 requires diffusers >= 0.33")
    @require_diffusers
    def test_ltx_video_0_9_5_batched_vae_timestep(self):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES["ltx-video-0.9.5"], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        latents = torch.zeros((2, pipeline.vae.config.latent_channels, 1, 2, 2), dtype=pipeline.vae.dtype)
        self.assertEqual(len(pipeline.vae.decoder.model.input("timestep").partial_shape), 1)
        with self.assertRaises(RuntimeError):
            pipeline.vae.decode(latents, 0.5, return_dict=False)

        timesteps = torch.tensor([0.1, 0.9])
        batch_output = pipeline.vae.decode(latents, timesteps, return_dict=False)[0]
        individual_outputs = [
            pipeline.vae.decode(latents[index : index + 1], timesteps[index : index + 1], return_dict=False)[0]
            for index in range(2)
        ]
        self.assertFalse(torch.allclose(individual_outputs[0], individual_outputs[1]))
        torch.testing.assert_close(batch_output, torch.cat(individual_outputs))

        for batch_size, num_videos_per_prompt in ((2, 1), (1, 2)):
            inputs = self.generate_inputs(
                height=64, width=64, batch_size=batch_size, num_frames=9, model_arch="ltx-video-0.9.5"
            )
            inputs["decode_timestep"] = timesteps.tolist()
            outputs = pipeline(
                **inputs, num_videos_per_prompt=num_videos_per_prompt, generator=get_generator("pt", SEED)
            ).frames
            self.assertEqual(outputs.shape, (2, 9, 64, 64, 3))

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_ltx2_timestep_per_sample(self, model_arch: str):
        # Text-to-video denoises every token at the same noise level, so the transformer gets one timestep
        # per sample ([B, 1]), which its per-token input broadcasts. Expanding it to [B, S] would compute
        # the AdaLN modulation for every token, which costs ~9 GiB of GPU memory on LTX-2.3.
        if not model_arch.startswith("ltx2"):
            self.skipTest(f"{model_arch} takes a rank-1 timestep")

        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        timestep_shapes = _record_ltx2_timestep_shapes(pipeline)
        pipeline(**self.generate_inputs(height=64, width=64, batch_size=1, model_arch=model_arch))

        self.assertTrue(timestep_shapes)
        # One sample per pass: the classifier-free guidance halves run one after the other, as in GenAI.
        for shape in timestep_shapes:
            self.assertEqual(shape, (1, 1))

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_compare_spatio_temporal_guidance_to_diffusers_pipeline(self, model_arch: str):
        # STG perturbs the self-attention of selected transformer blocks, which the exported graph
        # cannot select by block index on its own, so check the traced mask reproduces it.
        if model_arch not in ["ltx2", "ltx2.3", "ltx2.5"] or is_diffusers_version("<", "0.40.0"):
            self.skipTest(f"{model_arch} does not expose spatio-temporal guidance")

        height, width = 64, 64
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        diffusers_pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch])

        # `stg_perturbation_mask` is per-block and carries no batch dimension, so batch_size > 1
        # checks that the perturbation still reaches every batch element.
        for batch_size in [1, 2]:
            inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_arch=model_arch)
            # The test checkpoints have a single transformer block, so that is the one to perturb.
            inputs["spatio_temporal_guidance_blocks"] = [0]

            ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).frames
            diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).frames
            np.testing.assert_allclose(ov_output, diffusers_output, atol=6e-3, rtol=1e-2)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_modality_isolation_unsupported_warns(self, model_arch: str):
        # An LTX-2.0 export has no `cross_modality_gate`, so the isolated pass diffusers>=0.40.0 asks
        # for by default is skipped, with one notice rather than one per step.
        if model_arch != "ltx2" or is_diffusers_version("<", "0.40.0"):
            self.skipTest(f"{model_arch} exports a cross_modality_gate")

        from optimum.intel.openvino.modeling_diffusion import OVModelTransformerLTX2
        from optimum.intel.openvino.modeling_diffusion import logger as diffusers_logger

        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        self.assertNotIn("cross_modality_gate", pipeline.transformer._ov_input_names)

        inputs = self.generate_inputs(height=64, width=64, model_arch=model_arch)
        self.assertEqual(pipeline(**inputs).frames.shape, (1, 1, 64, 64, 3))

        OVModelTransformerLTX2._warned_no_cross_modality_gate = False
        try:
            with self.assertLogs(diffusers_logger, logging.WARN) as warning_log:
                pipeline(**{**inputs, "modality_scale": 3.0})
            self.assertEqual(
                1, sum("Modality isolation guidance is not supported" in line for line in warning_log.output)
            )
        finally:
            OVModelTransformerLTX2._warned_no_cross_modality_gate = False

    @unittest.skipUnless(is_diffusers_version(">=", "0.35.0"), "Wan2.2 requires diffusers >= 0.35")
    @require_diffusers
    def test_wan_vae_compare_to_diffusers(self):
        # The exported Wan VAE runs over the whole video at once, diffusers frame chunk by frame chunk with a
        # feature cache for the causal convolutions and the temporal resampling.
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES["wan2.2"], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        diffusers_pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES["wan2.2"])
        torch.manual_seed(SEED)
        for num_latent_frames in [1, 3]:
            latents = torch.randn(1, diffusers_pipeline.vae.config.z_dim, num_latent_frames, 2, 4)
            ov_video = ov_pipeline.vae.decode(latents, return_dict=False)[0]
            with torch.no_grad():
                video = diffusers_pipeline.vae.decode(latents, return_dict=False)[0]
            self.assertEqual(ov_video.shape, (1, 3, 1 + 4 * (num_latent_frames - 1), 32, 64))
            np.testing.assert_allclose(ov_video, video, atol=1e-4, rtol=1e-3)

            ov_latents = ov_pipeline.vae.encode(ov_video).latent_dist.mean
            with torch.no_grad():
                latents = diffusers_pipeline.vae.encode(ov_video).latent_dist.mean
            self.assertEqual(ov_latents.shape, latents.shape)
            np.testing.assert_allclose(ov_latents, latents, atol=1e-4, rtol=1e-3)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_shape(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        height, width, batch_size = 128, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_arch=model_arch)

        for output_type in ["np", "pt"]:
            inputs["output_type"] = output_type
            outputs = pipeline(**inputs).frames
            num_frames = self._num_output_frames(model_arch)
            if output_type == "np":
                self.assertEqual(outputs.shape, (batch_size, num_frames, height, width, 3))
            elif output_type == "pt":
                self.assertEqual(outputs.shape, (batch_size, num_frames, 3, height, width))

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_image_reproducibility(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        height, width, batch_size = 64, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_arch=model_arch)

        for generator_framework in ["np", "pt"]:
            ov_outputs_1 = pipeline(**inputs, generator=get_generator(generator_framework, SEED))
            ov_outputs_2 = pipeline(**inputs, generator=get_generator(generator_framework, SEED))
            ov_outputs_3 = pipeline(**inputs, generator=get_generator(generator_framework, SEED + 1))

            self.assertFalse(np.array_equal(ov_outputs_1.frames[0], ov_outputs_3.frames[0]))
            np.testing.assert_allclose(ov_outputs_1.frames[0], ov_outputs_2.frames[0], atol=1e-4, rtol=1e-2)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    def test_height_width_properties(self, model_arch: str):
        batch_size, height, width, num_images_per_prompt = 2, 128, 64, 4
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch],
            export=True,
            compile=False,
            dynamic_shapes=True,
            ov_config=F32_CONFIG,
            device=OPENVINO_DEVICE,
        )

        self.assertTrue(ov_pipeline.is_dynamic)
        self.assertEqual(ov_pipeline.batch_size, -1)
        self.assertEqual(ov_pipeline.height, -1)
        self.assertEqual(ov_pipeline.width, -1)

        ov_pipeline.reshape(
            batch_size=batch_size, height=height, width=width, num_images_per_prompt=num_images_per_prompt
        )

        self.assertFalse(ov_pipeline.is_dynamic)
        expected_batch = batch_size * num_images_per_prompt
        # LTX-2 and Wan run the two classifier-free guidance halves in separate transformer passes, so their
        # transformer is sized for one half; LTX-Video runs them together.
        if not model_arch.startswith(("ltx2", "wan")):
            expected_batch *= 2
        self.assertEqual(
            ov_pipeline.batch_size,
            expected_batch,
        )
        self.assertEqual(ov_pipeline.height, height)
        self.assertEqual(ov_pipeline.width, width)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_static_shape_generation(self, model_arch):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], compile=False, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        pipeline.reshape(batch_size=1, height=32, width=32)
        pipeline.compile()
        # generation with incompatible size
        height, width, batch_size = 64, 64, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_arch=model_arch)
        from optimum.intel.openvino.modeling_diffusion import logger as diffusers_logger

        with self.assertLogs(diffusers_logger, logging.WARN) as warning_log:
            image = pipeline(**inputs).frames[0]
            self.assertTrue(
                any(
                    "Incompatible width argument provided" in log or "Incompatible height argument provided" in log
                    for log in warning_log.output
                )
            )
        self.assertTupleEqual(image.shape[-3:-1], (32, 32))
        # generation without height / width provided
        inputs.pop("height")
        inputs.pop("width")
        image = pipeline(**inputs).frames[0]
        self.assertTupleEqual(image.shape[-3:-1], (32, 32))


class OVPipelineForImage2VideoTest(unittest.TestCase):
    SUPPORTED_ARCHITECTURES = []
    if is_diffusers_version(">=", "0.32"):
        SUPPORTED_ARCHITECTURES.extend(["ltx-video"])
    if is_diffusers_version(">=", "0.33.0"):
        SUPPORTED_ARCHITECTURES.extend(["ltx-video-0.9.5"])
    if is_diffusers_version(">=", "0.38.0"):
        SUPPORTED_ARCHITECTURES.extend(["ltx2"])
    # See the note in OVPipelineForText2VideoTest: LTX-2.3 landed in diffusers 0.40.0.dev0.
    if is_diffusers_version(">=", "0.40.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2.3")
    if is_transformers_version(">=", "5.10.0") and is_diffusers_version(">=", "0.40.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2.5")

    OVMODEL_CLASS = OVPipelineForImage2Video
    AUTOMODEL_CLASS = DiffusionPipeline

    TASK = "image-to-video"

    def generate_inputs(self, height=128, width=128, batch_size=1, num_frames=4, model_arch=""):
        inputs = {
            "image": _generate_images(height=height, width=width, batch_size=batch_size),
            "prompt": ["a dog running in a field"] * batch_size,
            "negative_prompt": ["static, motionless"] * batch_size,
            "height": height,
            "width": width,
            "num_inference_steps": 2,
            "num_frames": num_frames,
            "guidance_scale": 4.5,
        }
        # diffusers 0.40.0 re-compresses the conditioning image with H.264, which only accepts a single PIL image.
        if model_arch in ["ltx2", "ltx2.3", "ltx2.5"] and is_diffusers_version(">=", "0.40.0"):
            inputs["image_crf"] = 0
        inputs.update(_ltx2_modality_isolation_off(model_arch))
        if model_arch in ["ltx2", "ltx2.3", "ltx2.5"]:
            from diffusers import LTX2ImageToVideoPipeline

            inputs.update(_ltx2_cross_timestep(LTX2ImageToVideoPipeline))

        return inputs

    @require_diffusers
    def test_load_vanilla_model_which_is_not_supported(self):
        with self.assertRaises(Exception) as context:
            _ = self.OVMODEL_CLASS.from_pretrained(HUB_MODEL_NAMES["bert"], export=True, device=OPENVINO_DEVICE)

        self.assertIn(f"does not appear to have a file named {self.OVMODEL_CLASS.config_name}", str(context.exception))

    @staticmethod
    def _auto_cls(model_arch: str):
        if model_arch in ["ltx2", "ltx2.3", "ltx2.5"]:
            from diffusers import LTX2ImageToVideoPipeline

            return LTX2ImageToVideoPipeline
        from diffusers import LTXImageToVideoPipeline

        return LTXImageToVideoPipeline

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_ltx2_timestep_per_token(self, model_arch: str):
        # Image-to-video keeps its conditioning frames at a lower noise level than the rest, so the
        # timestep must stay per token ([B, S]), unlike text-to-video's [B, 1].
        if not model_arch.startswith("ltx2"):
            self.skipTest(f"{model_arch} takes a rank-1 timestep")

        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        timestep_shapes = _record_ltx2_timestep_shapes(pipeline)
        inputs = self.generate_inputs(height=64, width=64, batch_size=1, num_frames=9, model_arch=model_arch)
        pipeline(**inputs)

        self.assertTrue(timestep_shapes)
        for shape in timestep_shapes:
            self.assertEqual(shape[0], 1)
            self.assertGreater(shape[1], 1)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_ov_pipeline_class_dispatch(self, model_arch: str):
        auto_cls = self._auto_cls(model_arch)
        auto_pipeline = auto_cls.from_pretrained(MODEL_NAMES[model_arch])
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertEqual(ov_pipeline.auto_model_class, auto_pipeline.__class__)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_num_videos_per_prompt(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        # batch_size > 1 combined with num_videos_per_prompt > 1 is not supported by
        # LTXImageToVideoPipeline itself, so those combinations are left out here.
        for batch_size, num_videos_per_prompt in [(1, 1), (1, 3), (3, 1)]:
            for height in [64, 96]:
                for width in [96, 128]:
                    inputs = self.generate_inputs(
                        height=height, width=width, batch_size=batch_size, model_arch=model_arch
                    )
                    outputs = pipeline(**inputs, num_videos_per_prompt=num_videos_per_prompt).frames
                    self.assertEqual(len(outputs), batch_size * num_videos_per_prompt)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_compare_to_diffusers_pipeline(self, model_arch: str):
        height, width, batch_size = 64, 96, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_arch=model_arch)
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        diffusers_pipeline = self._auto_cls(model_arch).from_pretrained(MODEL_NAMES[model_arch])

        for output_type in ["np", "pt"]:
            inputs["output_type"] = output_type
            ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED)).frames
            diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED)).frames
            np.testing.assert_allclose(ov_output, diffusers_output, atol=6e-3, rtol=1e-2)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_shape(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        height, width, batch_size = 96, 128, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_arch=model_arch)

        for output_type in ["np", "pt"]:
            inputs["output_type"] = output_type
            outputs = pipeline(**inputs).frames
            if output_type == "np":
                self.assertEqual(outputs.shape, (batch_size, 1, height, width, 3))
            elif output_type == "pt":
                self.assertEqual(outputs.shape, (batch_size, 1, 3, height, width))

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_image_reproducibility(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        height, width, batch_size = 64, 96, 1
        # I2V keeps the first latent frame as image conditioning, so use a generated frame too.
        num_frames = getattr(pipeline, "vae_temporal_compression_ratio", 1) + 1
        inputs = self.generate_inputs(
            height=height, width=width, batch_size=batch_size, num_frames=num_frames, model_arch=model_arch
        )

        for generator_framework in ["np", "pt"]:
            ov_outputs_1 = pipeline(**inputs, generator=get_generator(generator_framework, SEED))
            ov_outputs_2 = pipeline(**inputs, generator=get_generator(generator_framework, SEED))
            ov_outputs_3 = pipeline(**inputs, generator=get_generator(generator_framework, SEED + 1))

            self.assertFalse(np.array_equal(ov_outputs_1.frames[0], ov_outputs_3.frames[0]))
            np.testing.assert_allclose(ov_outputs_1.frames[0], ov_outputs_2.frames[0], atol=1e-4, rtol=1e-2)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    def test_height_width_properties(self, model_arch: str):
        batch_size, height, width, num_images_per_prompt = 2, 96, 128, 1
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch],
            export=True,
            compile=False,
            dynamic_shapes=True,
            ov_config=F32_CONFIG,
            device=OPENVINO_DEVICE,
        )

        self.assertTrue(ov_pipeline.is_dynamic)
        self.assertEqual(ov_pipeline.batch_size, -1)
        self.assertEqual(ov_pipeline.height, -1)
        self.assertEqual(ov_pipeline.width, -1)

        ov_pipeline.reshape(
            batch_size=batch_size, height=height, width=width, num_images_per_prompt=num_images_per_prompt
        )

        self.assertFalse(ov_pipeline.is_dynamic)
        expected_batch = batch_size * num_images_per_prompt
        # LTX-2 runs the two classifier-free guidance halves in separate transformer passes, so its
        # transformer is sized for one half; LTX-Video runs them together.
        if not model_arch.startswith("ltx2"):
            expected_batch *= 2
        self.assertEqual(
            ov_pipeline.batch_size,
            expected_batch,
        )
        self.assertEqual(ov_pipeline.height, height)
        self.assertEqual(ov_pipeline.width, width)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_static_shape_generation(self, model_arch):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], compile=False, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        pipeline.reshape(batch_size=1, height=64, width=96)
        pipeline.compile()
        # generation with incompatible size
        height, width, batch_size = 96, 128, 1
        inputs = self.generate_inputs(height=height, width=width, batch_size=batch_size, model_arch=model_arch)
        from optimum.intel.openvino.modeling_diffusion import logger as diffusers_logger

        with self.assertLogs(diffusers_logger, logging.WARN) as warning_log:
            image = np.array(pipeline(**inputs).frames[0])
            self.assertTrue(
                any(
                    "Incompatible width argument provided" in log or "Incompatible height argument provided" in log
                    for log in warning_log.output
                )
            )
        self.assertTupleEqual(image.shape[-3:-1], (64, 96))
        # generation without height / width provided
        inputs.pop("height")
        inputs.pop("width")
        image = np.array(pipeline(**inputs).frames[0])
        self.assertTupleEqual(image.shape[-3:-1], (64, 96))

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_image_resize_behavior(self, model_arch: str):
        from PIL import Image

        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        height, width = 64, 96
        inputs = self.generate_inputs(height=height, width=width, batch_size=1, model_arch=model_arch)
        # Replace with an image that has different dimensions than requested
        inputs["image"] = Image.new("RGB", (256, 256))

        outputs = pipeline(**inputs).frames
        output_frame = np.array(outputs[0])
        # Output resolution must match the requested height/width, not the input image size
        self.assertEqual(output_frame.shape[-3], height)
        self.assertEqual(output_frame.shape[-2], width)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_num_frames_validation(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        valid_inputs = self.generate_inputs(height=64, width=96, batch_size=1, num_frames=9, model_arch=model_arch)
        self.assertEqual(len(np.array(pipeline(**valid_inputs).frames[0])), 9)

        # num_frames is floored to the nearest latent frame count, not rejected
        invalid_inputs = self.generate_inputs(height=64, width=96, batch_size=1, num_frames=10, model_arch=model_arch)
        self.assertEqual(len(np.array(pipeline(**invalid_inputs).frames[0])), 9)


class OVLTX2ConditionPipelineTest(unittest.TestCase):
    """`OVLTX2ConditionPipeline`: LTX-2 generation conditioned on videos and images placed at given frames.

    Every condition is VAE-encoded on its own and the conditioned tokens get their own timestep, so this covers the
    multi-frame VAE encoder and the per-token audio-video cross-attention modulation that text-to-video never reaches.
    """

    SUPPORTED_ARCHITECTURES = []
    if is_diffusers_version(">=", "0.38.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2")
    if is_diffusers_version(">=", "0.40.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2.3")
    if is_transformers_version(">=", "5.10.0") and is_diffusers_version(">=", "0.40.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2.5")

    def generate_inputs(self, height=64, width=96, num_frames=9, model_arch=""):
        from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition

        rng = np.random.default_rng(SEED)
        video = [Image.fromarray(frame) for frame in rng.integers(0, 255, (num_frames, height, width, 3), np.uint8)]
        # Image conditions are H.264 re-compressed by default (diffusers>=0.40.0), which would tie the result to the codec.
        image_kwargs = {"crf": 0} if "crf" in {field.name for field in dataclasses.fields(LTX2VideoCondition)} else {}
        inputs = {
            "conditions": [
                # Video-to-video: the input video from the first frame, partly kept.
                LTX2VideoCondition(frames=video, index=0, strength=0.6),
                # A keyframe on the last frame, appended to the sequence. `index` counts latent frames (8 video
                # frames each), so the last frame is -1: a video frame number past the latent count is skipped.
                LTX2VideoCondition(frames=video[-1], index=-1, strength=1.0, **image_kwargs),
            ],
            "prompt": "a dog running in a field",
            "negative_prompt": "static, motionless",
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "num_inference_steps": 2,
            "guidance_scale": 4.5,
        }
        inputs.update(_ltx2_modality_isolation_off(model_arch))
        from diffusers import LTX2ConditionPipeline

        inputs.update(_ltx2_cross_timestep(LTX2ConditionPipeline))
        return inputs

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_compare_to_diffusers_pipeline(self, model_arch: str):
        from diffusers import LTX2ConditionPipeline

        ov_pipeline = OVLTX2ConditionPipeline.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        diffusers_pipeline = LTX2ConditionPipeline.from_pretrained(MODEL_NAMES[model_arch])
        inputs = self.generate_inputs(model_arch=model_arch)

        ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED), output_type="np").frames
        diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED), output_type="np").frames
        np.testing.assert_allclose(ov_output, diffusers_output, atol=6e-3, rtol=1e-2)


class OVLTX2AutoDurationTest(unittest.TestCase):
    """LTX-2.5's `duration_head`: `num_frames` may now be omitted and predicted from the prompt.

    The failure mode this guards is silent. `LTX2Pipeline.__call__` decides on
    `getattr(self, "duration_head", None)`, so a pipeline that simply does not carry the head falls back
    to the legacy fixed 121 frames -- same prompt, same seed, a different video length than torch.
    """

    # Only LTX-2.5 onwards registers a duration head; 2.0/2.3 must keep the fixed default.
    SUPPORTED_ARCHITECTURES = []
    LEGACY_ARCHITECTURES = []
    if is_diffusers_version(">=", "0.40.0"):
        LEGACY_ARCHITECTURES.extend(["ltx2", "ltx2.3"])
    if is_transformers_version(">=", "5.10.0") and is_diffusers_version(">=", "0.40.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2.5")

    OVMODEL_CLASS = OVPipelineForText2Video
    AUTOMODEL_CLASS = DiffusionPipeline

    @staticmethod
    def _connector_tokens(head, video_length=7, audio_length=5):
        """Stand-ins for the connector outputs, whose widths the head's config pins."""
        torch.manual_seed(SEED)
        return (
            torch.randn(1, video_length, head.config.video_cross_attention_dim),
            torch.randn(1, audio_length, head.config.audio_cross_attention_dim),
        )

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_compare_duration_head_to_diffusers(self, model_arch: str):
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        diffusers_pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch])

        video_tokens, audio_tokens = self._connector_tokens(diffusers_pipeline.duration_head)
        with torch.no_grad():
            diffusers_seconds = diffusers_pipeline.duration_head(video_tokens, audio_tokens)
        ov_seconds = ov_pipeline.duration_head(video_tokens, audio_tokens)

        # The `.exp()` off the log-duration regression is inside the graph, so both sides return seconds.
        np.testing.assert_allclose(ov_seconds.numpy(), diffusers_seconds.numpy(), atol=1e-2, rtol=1e-2)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_predict_num_frames_matches_diffusers(self, model_arch: str):
        # `predict_num_frames` is borrowed from `LTX2DurationHead` rather than reimplemented, so what is
        # under test is that the borrowed method still works on an OV part -- it needs `self(...)` to
        # return a one-element seconds tensor, and nothing else.
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        diffusers_pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch])

        video_tokens, audio_tokens = self._connector_tokens(diffusers_pipeline.duration_head)
        with torch.no_grad():
            raw_seconds = diffusers_pipeline.duration_head(video_tokens, audio_tokens).item()

        # Bounds are placed relative to the fixture's random prediction so each clamp branch is actually
        # taken: the head is untrained, so fixed bounds would exercise whichever branch happened to hit.
        regimes = [
            # (frame_rate, temporal_compression_ratio, min_seconds, max_seconds)
            (24.0, 8, 1.0, 20.0),  # unclamped
            (24.0, 8, raw_seconds + 2.0, raw_seconds + 10.0),  # below min_seconds
            (24.0, 8, 0.1, max(0.2, raw_seconds / 2)),  # above max_seconds
            (8.0, 8, 1.0, 2.0),  # a coarse grid, where snap-up is the only in-bounds choice
        ]
        for frame_rate, ratio, min_seconds, max_seconds in regimes:
            with self.subTest(frame_rate=frame_rate, min_seconds=min_seconds, max_seconds=max_seconds):
                kwargs = {
                    "frame_rate": frame_rate,
                    "temporal_compression_ratio": ratio,
                    "min_seconds": min_seconds,
                    "max_seconds": max_seconds,
                }
                diffusers_frames = diffusers_pipeline.duration_head.predict_num_frames(
                    video_tokens, audio_tokens, **kwargs
                )
                ov_frames = ov_pipeline.duration_head.predict_num_frames(video_tokens, audio_tokens, **kwargs)
                self.assertEqual(ov_frames, diffusers_frames)
                self.assertEqual((ov_frames - 1) % ratio, 0)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_predict_num_frames_warns_when_no_grid_point_fits(self, model_arch: str):
        # [1.0s, 1.02s] at 24 fps converts to exactly [24, 24] frames, and 24 is not 8k + 1. The bounds
        # cannot be honoured, so the nearest grid point is taken with a warning rather than an error.
        from diffusers.pipelines.ltx2 import LTX2DurationHead

        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        video_tokens, audio_tokens = self._connector_tokens(ov_pipeline.duration_head)

        duration_head_logger = logging.getLogger(LTX2DurationHead.__module__)
        with self.assertLogs(duration_head_logger, logging.WARN) as warning_log:
            num_frames = ov_pipeline.duration_head.predict_num_frames(
                video_tokens,
                audio_tokens,
                frame_rate=24.0,
                temporal_compression_ratio=8,
                min_seconds=1.0,
                max_seconds=1.02,
            )
        self.assertTrue(any("no frame count on the VAE's temporal grid" in line for line in warning_log.output))
        self.assertEqual((num_frames - 1) % 8, 0)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_compare_auto_duration_to_diffusers(self, model_arch: str):
        ov_pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        diffusers_pipeline = self.AUTOMODEL_CLASS.from_pretrained(MODEL_NAMES[model_arch])

        # `num_frames` deliberately omitted: that is what routes through the duration head.
        inputs = {
            "prompt": "a dog running in a field",
            "height": 32,
            "width": 32,
            "num_inference_steps": 2,
            "frame_rate": 24.0,
            "output_type": "pt",
        }
        ov_output = ov_pipeline(**inputs, generator=get_generator("pt", SEED))
        diffusers_output = diffusers_pipeline(**inputs, generator=get_generator("pt", SEED))

        self.assertEqual(ov_output.frames.shape, diffusers_output.frames.shape)
        np.testing.assert_allclose(ov_output.frames, diffusers_output.frames, atol=6e-3, rtol=1e-2)
        np.testing.assert_allclose(ov_output.audio, diffusers_output.audio, atol=6e-3, rtol=1e-2)

    @parameterized.expand(LEGACY_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_duration_head_absent_before_ltx2_5(self, model_arch: str):
        # The export and the runtime both gate on the component being registered, so the guard worth
        # pinning is that an LTX-2.0/2.3 export still carries no head and keeps the fixed default.
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertIsNone(pipeline.duration_head)
        self.assertNotIn("duration_head", pipeline.components)
        self.assertNotIn("duration_head", pipeline._ov_model_names)


class OVLTX2PromptEnhancerTest(unittest.TestCase):
    """LTX-2.5's `prompt_enhancer`: a Gemma 4 VLM rewriting the prompt before it is encoded.

    Opt-in (`enable_prompt_enhancement=False` by default), and exported as several IRs into its own
    subfolder rather than as a pipeline component, so it is loaded by `OVModelForVisualCausalLM`.
    """

    SUPPORTED_ARCHITECTURES = []
    if is_transformers_version(">=", "5.10.0") and is_diffusers_version(">=", "0.40.0"):
        SUPPORTED_ARCHITECTURES.append("ltx2.5")

    OVMODEL_CLASS = OVPipelineForText2Video

    SYSTEM_PROMPT = "Rewrite the prompt."
    MAX_NEW_TOKENS = 8

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_enhance_prompt(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        self.assertIsNotNone(pipeline.prompt_enhancer)
        # The processor has to be held whether or not the enhancer is used: `enhance_prompt` builds the
        # chat template through it, and `_save_pretrained` writes `processor/` off it.
        self.assertIsNotNone(pipeline.processor)

        # The tiny enhancer's text is meaningless, so what is checked is the contract: a cleaned,
        # non-empty rewrite, stable across calls. No comparison against torch -- the rewrite is an
        # autoregressive decode over random weights, so only its own determinism is meaningful.
        enhanced = pipeline.enhance_prompt(
            "a dog running in a field",
            system_prompt=self.SYSTEM_PROMPT,
            max_new_tokens=self.MAX_NEW_TOKENS,
            seed=SEED,
        )
        self.assertTrue(enhanced)

        again = pipeline.enhance_prompt(
            "a dog running in a field",
            system_prompt=self.SYSTEM_PROMPT,
            max_new_tokens=self.MAX_NEW_TOKENS,
            seed=SEED,
        )
        self.assertEqual(again, enhanced)

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_generation_with_prompt_enhancement(self, model_arch: str):
        # End to end, so the rewritten prompt is proven to reach `encode_prompt` rather than being
        # computed and dropped.
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        frames = pipeline(
            prompt="a dog running in a field",
            height=32,
            width=32,
            num_frames=9,
            num_inference_steps=2,
            frame_rate=24.0,
            enable_prompt_enhancement=True,
            prompt_max_new_tokens=self.MAX_NEW_TOKENS,
            prompt_enhancement_seed=SEED,
            generator=get_generator("pt", SEED),
            output_type="pt",
        ).frames
        self.assertEqual(frames.shape, (1, 9, 3, 32, 32))

    @parameterized.expand(SUPPORTED_ARCHITECTURES, skip_on_empty=True)
    @require_diffusers
    def test_save_load_round_trip(self, model_arch: str):
        pipeline = self.OVMODEL_CLASS.from_pretrained(
            MODEL_NAMES[model_arch], ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        enhance_kwargs = {
            "system_prompt": self.SYSTEM_PROMPT,
            "max_new_tokens": self.MAX_NEW_TOKENS,
            "seed": SEED,
        }
        enhanced = pipeline.enhance_prompt("a dog running in a field", **enhance_kwargs)

        with TemporaryDirectory() as save_directory:
            pipeline.save_pretrained(save_directory)
            # The enhancer saves itself into its own subfolder, and the processor alongside it -- if
            # either is dropped while `model_index.json` keeps naming it, the reload fails.
            self.assertTrue((Path(save_directory) / "prompt_enhancer").is_dir())
            self.assertTrue((Path(save_directory) / "processor").is_dir())
            self.assertTrue((Path(save_directory) / "duration_head" / "openvino_model.xml").is_file())

            loaded_pipeline = self.OVMODEL_CLASS.from_pretrained(
                save_directory, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
            )

        self.assertIsNotNone(loaded_pipeline.prompt_enhancer)
        self.assertIsNotNone(loaded_pipeline.duration_head)
        self.assertEqual(loaded_pipeline.enhance_prompt("a dog running in a field", **enhance_kwargs), enhanced)
