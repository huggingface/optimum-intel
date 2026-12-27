import copy
import gc
import os
import unittest
from pathlib import Path

import openvino as ov
import pytest
import torch
from parameterized import parameterized
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PretrainedConfig,
    pipeline,
    set_seed,
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
from transformers.testing_utils import slow
from utils_tests import (
    EAGLE3_MODELS,
    F32_CONFIG,
    MODEL_NAMES,
    OPENVINO_DEVICE,
    REMOTE_CODE_MODELS,
    SEED,
    get_num_sdpa,
    get_supported_model_for_library,
    mock_torch_cuda_is_available,
    patch_awq_for_inference,
    random_gemma4_assistant_inputs,
)

from optimum.exporters.openvino import main_export
from optimum.exporters.openvino.model_patcher import patch_update_causal_mask
from optimum.exporters.openvino.utils import ONNX_SUPPORTED_ARCHITECTURES
from optimum.exporters.tasks import TasksManager
from optimum.intel import OVAssistantForCausalLM, OVConfig, OVModelForCausalLM, OVModelForSequenceClassification
from optimum.intel.openvino.modeling_mtp_assistant import (
    ASSISTANT_INPUT_NAMES,
    ASSISTANT_OUTPUT_NAMES,
    OVGemma4AssistantForCausalLM,
    is_gemma4_assistant,
)
from optimum.intel.openvino.utils import TemporaryDirectory, _print_compiled_model_properties
from optimum.intel.pipelines import pipeline as optimum_pipeline
from optimum.intel.utils.import_utils import (
    is_compressed_tensors_available,
    is_openvino_version,
    is_transformers_version,
)


if is_transformers_version(">=", "4.55"):
    from transformers import Mxfp4Config


os.environ["TOKENIZERS_PARALLELISM"] = "false"


class OVModelForCausalLMIntegrationTest(unittest.TestCase):
    SUPPORTED_ARCHITECTURES = (
        "bart",
        "gpt_bigcode",
        "bigbird_pegasus",
        "blenderbot",
        "blenderbot-small",
        "bloom",
        "codegen",
        "gpt2",
        "gptj",
        "gpt_neo",
        "gpt_neox",
        "llama",
        "mistral",
        "mixtral",
        "mpt",
        "opt",
        "pegasus",
        "phi",
        "falcon",
        "falcon-40b",
        "persimmon",
        "biogpt",
        "gpt_neox_japanese",
        "xglm",
        "gemma",
        "stablelm",
        "starcoder2",
        "cohere",
        "qwen",
        "qwen2",
        "qwen2_moe",
        "phi3",
        "gemma2",
        "granite",
        "granitemoe",
        "glm",
        "mistral-nemo",
        "gemma3_text",
        "qwen3",
        "qwen3_moe",
        "glm4",
        "arcee",
        "gpt_oss",
        "gpt_oss_mxfp4",
        "afmoe",
        "hunyuan_v1_dense",
        "smollm3",
        "gemma3n_text",
        "chatglm",
        "minicpm",
        "minicpm3",
        "minicpm5_moe",
        "arctic",
        "deepseek",
        ## not supporter after v5
        "llama4",
        "bitnet",
        "exaone4",
        "dbrx",
        "marian",
        "phi3-longrope",
        # remote modeling incompatible with v5
        "codegen2",
        "exaone",
        "decilm",
        "internlm2",
        "orion",
        "aquila2",
        "jais",
        "baichuan2",
        "baichuan2-13b",
        "ouro",
        # remote modeling code failing with v5
        "aquila",
        "xverse",
        "internlm",
    )

    # config loading failing coming from type mismatch coming from transformers v5.4
    if is_transformers_version("!=", "5.4"):
        SUPPORTED_ARCHITECTURES += ("mbart", "olmo", "cohere2", "phimoe", "olmo2")

    SUPPORTED_SSM_ARCHITECTURES = (
        "granitemoehybrid",
        "mamba",
        "falcon_mamba",
        "zamba2",
        "lfm2",
        "lfm2_moe",
        "lfm3",
        "qwen3_next",
        "nemotron_h",
    )
    SUPPORTED_ARCHITECTURES += SUPPORTED_SSM_ARCHITECTURES
    # filter architectures depending on min/max transformers supported versions
    SUPPORTED_ARCHITECTURES = tuple(
        arch for arch in SUPPORTED_ARCHITECTURES if arch in get_supported_model_for_library("transformers")
    )

    # Pre-quantized compressed-tensors (pack-quantized) checkpoint. Its packed weights are turned
    # into int4 constants by the OpenVINO PyTorch frontend compressed-tensors patcher, which is
    # only available since OpenVINO 2026.3. The dependency is installed by the dedicated
    # preview-models validation job.
    if (
        is_openvino_version(">=", "2026.3")
        and is_transformers_version(">=", "4.57.6")
        and is_compressed_tensors_available()
    ):
        SUPPORTED_ARCHITECTURES += ("llama_compressed_tensors",)

    GENERATION_LENGTH = 100

    EXPECTED_NUM_SDPA = {
        "afmoe": 4,
        "bart": 2,
        "baichuan2": 2,
        "baichuan2-13b": 2,
        "bigbird_pegasus": 2,
        "gpt_bigcode": 5,
        "blenderbot": 2,
        "blenderbot-small": 2,
        "bloom": 5,
        "chatglm": 2,
        "codegen": 5,
        "codegen2": 2,
        "gpt2": 5,
        "gptj": 5,
        "gpt_neo": 4,
        "gpt_neox": 5,
        "lfm2": 1,
        "lfm2_moe": 2,
        "lfm3": 3,
        "llama": 2,
        "llama4": 5,
        "marian": 2,
        "mbart": 2,
        "minicpm": 4,
        "mistral": 2,
        "mixtral": 2,
        "mpt": 5,
        "nemotron": 2,
        "olmo2": 2,
        "opt": 5,
        "pegasus": 2,
        "qwen": 2,
        "phi": 2,
        "phi3-longrope": 4,
        "internlm2": 4,
        "falcon": 2,
        "falcon-40b": 2,
        "persimmon": 2,
        "biogpt": 5,
        "aquila": 2,
        "aquila2": 2,
        "xverse": 2,
        "internlm": 2,
        "jais": 2,
        "chatglm4": 6,
        "decilm": 4,
        "gemma": 1,
        "olmo": 2,
        "stablelm": 2,
        "starcoder2": 2,
        "dbrx": 2,
        "cohere": 2,
        "cohere2": 2,
        "qwen2": 2,
        "qwen2_moe": 4,
        "arctic": 4,
        "phi3": 2,
        "gemma2": 4,
        "exaone": 8,
        "exaone4": 1,
        "granite": 6,
        "granitemoe": 6,
        "granitemoehybrid": 1,
        "nemotron_h": 2,
        "glm": 28,
        "mistral-nemo": 8,
        "minicpm3": 6,
        "minicpm5_moe": 3,
        "phimoe": 2,
        "deepseek": 2,
        "opt_gptq": 12,
        "mixtral_awq": 2,
        "llama_compressed_tensors": 2,
        "gemma3_text": 2,
        "gemma3n_text": 2,
        "glm4": 2,
        "qwen3": 2,
        "qwen3_moe": 2,
        "mamba": 0,
        "falcon_mamba": 0,
        "arcee": 2,
        "smollm3": 2,
        "ouro": 8,
        "gpt_oss": 2,
        "gpt_oss_mxfp4": 2,
        "zamba2": 1,
        "bitnet": 6,
        "hunyuan_v1_dense": 2,
        "qwen3_next": 1,
    }
    TASK = "text-generation"

    def mock_torch_compile(self, model_arch):
        if model_arch == "bitnet":
            # mock torch.compile to avoid compilation errors in tests
            original_torch_compile = torch.compile
            torch.compile = lambda func: func
            # ensure restoration happens even if test fails
            self.addCleanup(lambda: setattr(torch, "compile", original_torch_compile))

    def get_tokenizer(self, model_arch: str):
        model_id = MODEL_NAMES[model_arch]
        trust_remote_code = model_arch in REMOTE_CODE_MODELS
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            elif tokenizer.bos_token is not None:
                tokenizer.pad_token = tokenizer.bos_token
            else:
                raise ValueError(
                    f"Tokenizer for model {model_id} does not have a defined `pad_token`, `eos_token`, or `bos_token`."
                )
        tokenizer.padding_side = "left"
        return tokenizer

    def test_find_untested_architectures(self):
        if len(self.SUPPORTED_ARCHITECTURES) != len(set(self.SUPPORTED_ARCHITECTURES)):
            raise ValueError(
                f"For the task `{self.TASK}`, some architectures are duplicated in the list of tested architectures: "
                f"{self.SUPPORTED_ARCHITECTURES}.\n"
            )

        tested_architectures = set(self.SUPPORTED_ARCHITECTURES)
        transformers_architectures = set(CONFIG_MAPPING_NAMES.keys())
        ov_model_types = TasksManager._LIBRARY_TO_SUPPORTED_MODEL_TYPES.get("transformers", {})
        ov_architectures = {
            model_type for model_type, tasks in ov_model_types.items() if self.TASK in tasks.get("openvino", {})
        }
        supported_architectures = ov_architectures & transformers_architectures

        to_remove = set()
        for arch in supported_architectures:
            export_config = next(iter(ov_model_types[arch]["openvino"].values())).func
            min_v = getattr(export_config, "MIN_TRANSFORMERS_VERSION", None)
            max_v = getattr(export_config, "MAX_TRANSFORMERS_VERSION", None)

            if (min_v and is_transformers_version("<", str(min_v))) or (
                max_v and is_transformers_version(">", str(max_v))
            ):
                to_remove.add(arch)

        supported_architectures -= to_remove
        # llama4_text is the text sub-model of llama4 (VLM), tested in the VLM group
        supported_architectures.discard("llama4_text")
        # ministral3 is the text sub-model of the Mistral3 VLM, tested in the seq2seq group
        supported_architectures.discard("ministral3")
        # *_text variants below are sub-models of VLM architectures tested in the seq2seq group
        supported_architectures -= {
            "qwen3_vl_text",
            "qwen3_5_text",
            "qwen3_5_moe_text",
            "qwen4_exp_text",
            "gemma4_text",
            "gemma4_unified_text",
            "qwen3_omni_moe_text",
            "qwen3_omni_moe_talker_text",
            "muse_glimmer_text",
        }
        # muse_glimmer_assistant is a DFlash drafter without an lm_head, tested in test_dflash.py and test_genai.py
        supported_architectures.discard("muse_glimmer_assistant")
        # gemma4 text config is the language model of the Gemma4 VLM, tested in the seq2seq group
        supported_architectures.discard("gemma4")
        # gemma4_assistant is a stateless MTP draft model, tested in OVGemma4AssistantIntegrationTest
        supported_architectures.discard("gemma4_assistant")

        supported_architectures -= ONNX_SUPPORTED_ARCHITECTURES
        untested_architectures = supported_architectures - tested_architectures

        if len(untested_architectures) > 0:
            raise ValueError(
                f"For the task `{self.TASK}`, the OpenVINO exporter supports {untested_architectures} which are not tested"
            )

    # TODO: remove gptq/awq from here
    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    def test_compare_to_transformers(self, model_arch):
        self.mock_torch_compile(model_arch)
        model_id = MODEL_NAMES[model_arch]

        not_stateful = []
        set_seed(SEED)

        model_kwargs = {}
        if model_arch in REMOTE_CODE_MODELS:
            model_kwargs = {"trust_remote_code": True}

        # starting from transformers 4.45.0 gemma2 uses eager attention by default, while ov - sdpa
        if model_arch == "gemma2":
            model_kwargs["attn_implementation"] = "sdpa"

        ov_config = F32_CONFIG
        # For an already 4-bit checkpoint the reference dequantizes the weights to fp32, while OV
        # keeps int4 constants. CPU dynamic quantization of the activations then makes the logits
        # differ by ~1%, so disable it to compare both paths at the same precision.
        if model_arch == "llama_compressed_tensors":
            ov_config = {**F32_CONFIG, "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0"}

        ov_model = OVModelForCausalLM.from_pretrained(
            model_id, export=True, ov_config=ov_config, device=OPENVINO_DEVICE, **model_kwargs
        )
        self.assertIsInstance(ov_model.config, PretrainedConfig)
        self.assertTrue(ov_model.use_cache)
        tokenizer = self.get_tokenizer(model_arch)
        tokens = tokenizer("This is a sample output", return_tensors="pt")

        ov_outputs = ov_model(**tokens)
        self.assertTrue("logits" in ov_outputs)
        self.assertIsInstance(ov_outputs.logits, torch.Tensor)
        if model_arch in self.SUPPORTED_SSM_ARCHITECTURES:
            from optimum.intel.openvino.modeling_decoder import OVCacheWithMambaStates

            self.assertTrue("cache_params" in ov_outputs)
            self.assertIsInstance(ov_outputs.cache_params, OVCacheWithMambaStates)
            is_stateful = ov_model.config.model_type not in not_stateful
            self.assertEqual(ov_model.stateful, is_stateful)
            if is_stateful:
                self.assertIsInstance(ov_outputs.cache_params.conv_states, list)
                self.assertIsInstance(ov_outputs.cache_params.ssm_states, list)
                self.assertTrue(len(ov_outputs.cache_params.conv_states) > 0)
                if model_arch not in ["lfm2", "lfm2_moe", "lfm3"]:
                    self.assertTrue(len(ov_outputs.cache_params.ssm_states) > 0)
        else:
            self.assertTrue("past_key_values" in ov_outputs)
            self.assertIsInstance(ov_outputs.past_key_values, tuple)
            is_stateful = ov_model.config.model_type not in not_stateful
            self.assertEqual(ov_model.stateful, is_stateful)
            if is_stateful:
                self.assertTrue(len(ov_outputs.past_key_values) == 1 and len(ov_outputs.past_key_values[0]) == 0)

        expected_num_sdpa = self.EXPECTED_NUM_SDPA.get(model_arch, 0)
        num_sdpa = get_num_sdpa(ov_model.model)
        self.assertEqual(
            expected_num_sdpa,
            num_sdpa,
            f"Expected number of SDPA {expected_num_sdpa}, while model contains {num_sdpa}",
        )

        if "awq" in model_arch or "gptq" in model_arch:
            model_kwargs["torch_dtype"] = torch.float32

        # the mxfp4 model will be dequantized to bf16 by the Mxfp4HfQuantizer, we later cast it to fp32
        if "mxfp4" in model_arch:
            model_kwargs["quantization_config"] = Mxfp4Config(dequantize=True)

        set_seed(SEED)
        with mock_torch_cuda_is_available("awq" in model_arch or "gptq" in model_arch):
            transformers_model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        if model_arch in [
            "qwen",
            "arctic",
            "chatglm4",
            "gpt_oss_mxfp4",
            "llama",
            # This is the separately loaded Transformers reference model. The
            # OpenVINO export above has already completed, so casting it cannot
            # unpack or otherwise affect the packed compressed-tensors source.
            "llama_compressed_tensors",
            "lfm2",
            "gemma3_text",
            "llama4",
            "exaone4",
            "phimoe",
            "minicpm5_moe",
        ]:
            transformers_model.to(torch.float32)

        # fixed in https://github.com/huggingface/transformers/pull/43445, still needed for v5.0
        if model_arch == "phimoe" and is_transformers_version("==", "5.0"):
            transformers_model.model.rotary_emb.short_mscale = transformers_model.config.rope_parameters[
                "short_mscale"
            ]
            transformers_model.model.rotary_emb.long_mscale = transformers_model.config.rope_parameters["long_mscale"]

        with torch.no_grad():
            with patch_awq_for_inference("awq" in model_arch):
                transformers_outputs = transformers_model(**tokens)

        # Compare tensor outputs
        atol = 3e-3 if model_arch in ["minicpm", "qwen2-moe", "gemma3n_text"] else 1e-4
        # quantized models have different logits value range
        if "awq" not in model_arch and "gptq" not in model_arch:
            self.assertTrue(torch.allclose(ov_outputs.logits, transformers_outputs.logits, equal_nan=True, atol=atol))

        # Qwen tokenizer does not support padding
        if model_arch in ["qwen"]:
            return

        inputs = "Today is a nice day and" if model_arch == "decilm" else "The quick brown fox jumps over the"
        tokens = tokenizer([inputs, "This is me"], return_tensors="pt", padding=True)
        ov_model.generation_config.eos_token_id = None
        transformers_model.generation_config.eos_token_id = None
        ov_model.config.eos_token_id = None
        transformers_model.config.eos_token_id = None
        gen_config = GenerationConfig(
            max_new_tokens=30,
            min_new_tokens=30,
            # LFM2 fails with beam search, issue link: https://github.com/huggingface/transformers/issues/42257
            # CVS-177964 GraniteMoeHybrid, Qwen3-Next fail due to lack of support for beam search for hybrid models in OpenVINO
            # For this support, we expect changes in IRs to have connected beam_idx with Mamba/Linear attention states
            num_beams=1
            if model_arch in ["chatglm4", "lfm2", "lfm3", "granitemoehybrid", "qwen3_next", "nemotron_h"]
            else 2,
            do_sample=False,
        )

        ov_outputs = ov_model.generate(**tokens, generation_config=gen_config)

        # TODO: add back once https://huggingface.co/katuni4ka/tiny-random-minicpm3/discussions/1 merged (for all models) as current modeling incompatible with transformers >= v4.49
        if model_arch in {"deepseek"}:
            self.skipTest("Incompatible modeling code")

        additional_inputs = {}
        # gemma2 does not support dynamic cache, it is unfair to compare dynamic cache result vs hybrid cache,
        # align cache representation in torch model
        if model_arch in {"gemma2", "gemma3_text"}:
            patch_update_causal_mask(transformers_model, "4.43.0")
            transformers_model._supports_cache_class = True
            transformers_model.generation_config.cache_implementation = None
            from transformers.cache_utils import DynamicCache

            additional_inputs = {"past_key_values": DynamicCache()}

        elif model_arch in {
            "aquila",
            "aquila2",
            "baichuan2",
            "baichuan2-13b",
            "decilm",
            "internlm",
            "internlm2",
            "jais",
            "orion",
            "ouro",
            "xverse",
        }:
            additional_inputs = {"use_cache": False}
        set_seed(SEED)
        with patch_awq_for_inference("awq" in model_arch):
            transformers_outputs = transformers_model.generate(
                **tokens, generation_config=gen_config, **additional_inputs
            )

        self.assertTrue(
            torch.allclose(ov_outputs, transformers_outputs),
            f"OV output {ov_outputs}\nTransformers output  {transformers_outputs}",
        )

        del transformers_model
        del ov_model
        gc.collect()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @pytest.mark.run_slow
    @slow
    def test_pipeline(self, model_arch):
        self.mock_torch_compile(model_arch)
        set_seed(SEED)
        model_kwargs = {}
        model_id = MODEL_NAMES[model_arch]
        if model_arch in REMOTE_CODE_MODELS:
            model_kwargs = {"trust_remote_code": True}
        tokenizer = self.get_tokenizer(model_arch)

        if model_arch == "qwen":
            tokenizer._convert_tokens_to_ids = lambda x: 0

        additional_args = {}
        if is_transformers_version("<", "5"):
            additional_args["use_model_defaults"] = False

        set_seed(SEED)
        model = OVModelForCausalLM.from_pretrained(
            model_id, use_cache=True, compile=False, ov_config=F32_CONFIG, device=OPENVINO_DEVICE, **model_kwargs
        )
        model.eval()
        if is_transformers_version(">=", "5.20"):
            model.generation_config.encoder_no_repeat_ngram_size = 0
        else:
            model.config.encoder_no_repeat_ngram_size = 0
        model.to("cpu")
        model.half()
        model.compile()
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
        inputs = "My name is Arthur and I live in"
        set_seed(SEED)
        outputs = pipe(inputs, min_new_tokens=5, max_new_tokens=5, **additional_args, do_sample=False)
        self.assertEqual(pipe.device, model.device)
        self.assertTrue(all(inputs in item["generated_text"] for item in outputs))
        ov_pipe = optimum_pipeline(
            "text-generation",
            model_id,
            accelerator="openvino",
            trust_remote_code=model_arch in REMOTE_CODE_MODELS,
            tokenizer=None,
            model_kwargs={"ov_config": F32_CONFIG},
        )
        set_seed(SEED)
        ov_outputs = ov_pipe(inputs, min_new_tokens=5, max_new_tokens=5, **additional_args, do_sample=False)
        self.assertEqual(outputs[-1]["generated_text"], ov_outputs[-1]["generated_text"])
        del ov_pipe
        del pipe
        del model
        gc.collect()

    def test_model_and_decoder_same_device(self):
        model_id = MODEL_NAMES["gpt2"]
        model = OVModelForCausalLM.from_pretrained(model_id, export=True, device=OPENVINO_DEVICE)
        model.to("TEST")
        self.assertEqual(model._device, "TEST")
        # Verify that request is being reset
        self.assertEqual(model.request, None)
        del model
        gc.collect()

    def test_compare_with_and_without_past_key_values(self):
        model_id = MODEL_NAMES["gpt2"]
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokens = tokenizer("This is a sample input", return_tensors="pt")

        model_with_pkv = OVModelForCausalLM.from_pretrained(
            model_id, export=True, use_cache=True, stateful=False, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        outputs_model_with_pkv = model_with_pkv.generate(
            **tokens, min_length=self.GENERATION_LENGTH, max_length=self.GENERATION_LENGTH, num_beams=1
        )
        del model_with_pkv

        model_without_pkv = OVModelForCausalLM.from_pretrained(
            model_id, export=True, use_cache=False, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        outputs_model_without_pkv = model_without_pkv.generate(
            **tokens, min_length=self.GENERATION_LENGTH, max_length=self.GENERATION_LENGTH, num_beams=1
        )
        del model_without_pkv

        self.assertTrue(torch.equal(outputs_model_with_pkv, outputs_model_without_pkv))
        self.assertEqual(outputs_model_with_pkv.shape[1], self.GENERATION_LENGTH)
        self.assertEqual(outputs_model_without_pkv.shape[1], self.GENERATION_LENGTH)

        model_stateful = OVModelForCausalLM.from_pretrained(
            model_id, export=True, use_cache=True, stateful=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        outputs_model_stateful = model_stateful.generate(
            **tokens, min_length=self.GENERATION_LENGTH, max_length=self.GENERATION_LENGTH, num_beams=1
        )
        self.assertTrue(torch.equal(outputs_model_without_pkv, outputs_model_stateful))

        logits = model_stateful(**tokens).logits
        copy_logits = copy.deepcopy(logits)
        tokens = tokenizer("Input sample", return_tensors="pt")
        model_stateful(**tokens).logits
        self.assertTrue(torch.equal(copy_logits, logits))
        del model_stateful
        gc.collect()

    def test_print_model_properties(self):
        # test setting OPENVINO_LOG_LEVEL to 3, which calls _print_compiled_model_properties
        openvino_log_level = os.environ.get("OPENVINO_LOG_LEVEL", None)
        os.environ["OPENVINO_LOG_LEVEL"] = "3"
        model = OVModelForSequenceClassification.from_pretrained(
            MODEL_NAMES["bert"], export=True, device=OPENVINO_DEVICE
        )
        if openvino_log_level is not None:
            os.environ["OPENVINO_LOG_LEVEL"] = openvino_log_level
        # test calling function directly
        _print_compiled_model_properties(model.request)

    def test_auto_device_loading(self):
        model_id = MODEL_NAMES["distilbert-ov"]
        for device in ("AUTO", "AUTO:CPU"):
            model = OVModelForSequenceClassification.from_pretrained(model_id, device=device)
            model.half()
            self.assertEqual(model._device, device)
            if device == "AUTO:CPU":
                model = OVModelForSequenceClassification.from_pretrained(model_id, device=device)
                message = "Model should not be loaded from cache without explicitly setting CACHE_DIR"
                self.assertFalse(model.request.get_property("LOADED_FROM_CACHE"), message)
            del model
            gc.collect()

    def test_default_filling_attention_mask(self):
        model_id = MODEL_NAMES["gpt2"]
        model_with_cache = OVModelForCausalLM.from_pretrained(
            model_id, stateful=False, use_cache=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.pad_token = tokenizer.eos_token
        texts = ["this is a simple input"]
        tokens = tokenizer(texts, return_tensors="pt")
        self.assertTrue("attention_mask" in model_with_cache.input_names)
        outs = model_with_cache(**tokens)
        attention_mask = tokens.pop("attention_mask")
        outs_without_attn_mask = model_with_cache(**tokens)
        self.assertTrue(torch.allclose(outs.logits, outs_without_attn_mask.logits))
        input_ids = torch.argmax(outs.logits[:, -1:, :], dim=2)
        past_key_values = outs.past_key_values
        attention_mask = torch.ones((input_ids.shape[0], tokens.input_ids.shape[1] + 1), dtype=torch.long)
        outs_step2 = model_with_cache(
            input_ids=input_ids, attention_mask=attention_mask, past_key_values=past_key_values
        )
        outs_without_attn_mask_step2 = model_with_cache(input_ids=input_ids, past_key_values=past_key_values)
        self.assertTrue(torch.allclose(outs_step2.logits, outs_without_attn_mask_step2.logits))
        del model_with_cache
        gc.collect()

    def test_default_filling_attention_mask_and_position_ids(self):
        model_id = MODEL_NAMES["llama"]
        model_with_cache = OVModelForCausalLM.from_pretrained(
            model_id, stateful=False, use_cache=True, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.pad_token = tokenizer.eos_token
        texts = ["this is a simple input"]
        tokens = tokenizer(texts, return_tensors="pt")
        self.assertTrue("position_ids" in model_with_cache.input_names)
        outs = model_with_cache(**tokens)
        attention_mask = tokens.pop("attention_mask")
        outs_without_attn_mask = model_with_cache(**tokens)
        self.assertTrue(torch.allclose(outs.logits, outs_without_attn_mask.logits))
        input_ids = torch.argmax(outs.logits[:, -1:, :], dim=2)
        past_key_values = outs.past_key_values
        attention_mask = torch.ones((input_ids.shape[0], tokens.input_ids.shape[1] + 1), dtype=torch.long)
        outs_step2 = model_with_cache(
            input_ids=input_ids, attention_mask=attention_mask, past_key_values=past_key_values
        )
        outs_without_attn_mask_step2 = model_with_cache(input_ids=input_ids, past_key_values=past_key_values)
        self.assertTrue(torch.allclose(outs_step2.logits, outs_without_attn_mask_step2.logits))
        del model_with_cache
        gc.collect()

    @parameterized.expand(SUPPORTED_ARCHITECTURES)
    @pytest.mark.run_slow
    @slow
    def test_beam_search(self, model_arch):
        self.mock_torch_compile(model_arch)
        model_kwargs = {}
        model_id = MODEL_NAMES[model_arch]
        if model_arch in REMOTE_CODE_MODELS:
            model_kwargs = {"trust_remote_code": True}

        # starting from transformers 4.45.0 gemma2 uses eager attention by default, while ov - sdpa
        if model_arch == "gemma2":
            model_kwargs["attn_implementation"] = "sdpa"

        # Qwen tokenizer does not support padding, chatglm, glm4 testing models produce nan that incompatible with beam search
        if model_arch in ["qwen", "chatglm", "chatglm4"]:
            return

        # LFM2, LFM2-MoE and GraniteMoeHybrid generate wrong output with beam search, ticket: CVS-185664
        # Hybrid recurrent/attention models lack beam search support in OpenVINO (beam_idx not connected
        # to the Mamba/recurrent states), see CVS-177964.
        if model_arch in ["lfm2", "lfm2_moe", "lfm3", "granitemoehybrid", "qwen3_next", "nemotron_h"]:
            return

        # TODO: add back once https://huggingface.co/katuni4ka/tiny-random-minicpm3/discussions/1 merged (for all models) as current modeling incompatible with transformers >= v4.49
        if model_arch in {"deepseek"}:
            self.skipTest("Incompatible modeling code")

        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=model_arch in REMOTE_CODE_MODELS)
        if model_arch == "persimmon":
            tokenizer.pad_token_id = tokenizer.bos_token_id
            tokenizer.eos_token_id = tokenizer.bos_token_id

        beam_search_gen_config = GenerationConfig(
            max_new_tokens=10,
            min_new_tokens=10,
            num_beams=4,
            do_sample=False,
            eos_token_id=None,
        )

        beam_sample_gen_config = GenerationConfig(
            max_new_tokens=10,
            min_new_tokens=10,
            num_beams=4,
            do_sample=True,
            eos_token_id=None,
        )

        if model_arch in ["minicpm", "internlm2", "gpt_oss", "gpt_oss_mxfp4"]:
            beam_sample_gen_config.top_k = 1

        group_beam_search_gen_config = GenerationConfig(
            max_new_tokens=10,
            min_new_tokens=10,
            num_beams=4,
            do_sample=False,
            eos_token_id=None,
            num_beam_groups=2,
            diversity_penalty=0.0000001,
        )
        force_word = "cat"
        force_words_ids = [tokenizer([force_word], add_special_tokens=False).input_ids]
        constrained_beam_search_gen_config = GenerationConfig(
            max_new_tokens=10,
            min_new_tokens=10,
            num_beams=4,
            do_sample=False,
            eos_token_id=None,
            force_words_ids=force_words_ids,
        )

        gen_configs = [
            beam_search_gen_config,
            beam_sample_gen_config,
            # group_beam_search_gen_config,
            # constrained_beam_search_gen_config,
        ]

        if is_transformers_version("<", "4.57.0"):
            # currently broken in transformers == 4.57.*
            gen_configs.extend([group_beam_search_gen_config, constrained_beam_search_gen_config])

        ov_kwargs = {"ov_config": F32_CONFIG}
        # For an already 4-bit checkpoint the reference dequantizes the weights to fp32, while OV
        # keeps int4 constants. CPU dynamic quantization of the activations then perturbs the logits
        # enough to pick different tokens, so disable it to compare both paths at the same precision.
        if model_arch == "llama_compressed_tensors":
            ov_kwargs["ov_config"] = {**F32_CONFIG, "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0"}

        set_seed(SEED)
        ov_model_stateful = OVModelForCausalLM.from_pretrained(
            model_id, export=True, use_cache=True, stateful=True, device=OPENVINO_DEVICE, **ov_kwargs, **model_kwargs
        )
        set_seed(SEED)
        ov_model_stateless = OVModelForCausalLM.from_pretrained(
            model_id, export=True, use_cache=True, stateful=False, device=OPENVINO_DEVICE, **ov_kwargs, **model_kwargs
        )
        if "awq" in model_arch or "gptq" in model_arch:
            # infer in FP32
            model_kwargs["torch_dtype"] = torch.float32

        # the mxfp4 model will be dequantized to bf16 by the Mxfp4HfQuantizer, we later cast it to fp32
        if "mxfp4" in model_arch:
            model_kwargs["quantization_config"] = Mxfp4Config(dequantize=True)

        set_seed(SEED)
        with mock_torch_cuda_is_available("awq" in model_arch or "gptq" in model_arch):
            transformers_model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        if model_arch in ["arctic", "gemma3_text", "phimoe", "llama", "minicpm5_moe"] or "mxfp4" in model_arch:
            transformers_model.to(torch.float32)

        # fixed in https://github.com/huggingface/transformers/pull/43445, still needed for v5.0
        if model_arch == "phimoe" and is_transformers_version("==", "5.0"):
            transformers_model.model.rotary_emb.short_mscale = transformers_model.config.rope_parameters[
                "short_mscale"
            ]
            transformers_model.model.rotary_emb.long_mscale = transformers_model.config.rope_parameters["long_mscale"]

        additional_inputs = {}
        tokenizer.pad_token_id = tokenizer.eos_token_id

        tokenization_args = {}
        if model_arch == "gpt_neo":
            tokenization_args["padding_side"] = "left"
        tokens = tokenizer(
            ["Today is a nice day and I am longer", "This is me"],
            return_tensors="pt",
            padding=True,
            **tokenization_args,
        )
        ov_model_stateful.generation_config.eos_token_id = None
        ov_model_stateful.generation_config.forced_eos_token_id = None
        ov_model_stateful.generation_config.encoder_no_repeat_ngram_size = None
        ov_model_stateful.generation_config.do_sample = False
        ov_model_stateless.generation_config.eos_token_id = None
        ov_model_stateless.generation_config.forced_eos_token_id = None
        ov_model_stateless.generation_config.encoder_no_repeat_ngram_size = None
        ov_model_stateless.generation_config.do_sample = False
        transformers_model.generation_config.eos_token_id = None
        transformers_model.generation_config.forced_eos_token_id = None
        transformers_model.generation_config.encoder_no_repeat_ngram_size = None
        transformers_model.generation_config.do_sample = False
        ov_model_stateful.config.eos_token_id = None
        ov_model_stateless.config.eos_token_id = None
        transformers_model.config.eos_token_id = None

        if is_transformers_version("<", "5"):
            additional_inputs["use_model_defaults"] = False

        for gen_config in gen_configs:
            if gen_config.do_sample and model_arch in ["baichuan2-13b", "olmo", "zamba2"]:
                continue
            if gen_config.num_beams > 1 and model_arch in ["mixtral_awq"]:
                continue
            set_seed(SEED)

            if model_arch in {"gemma2", "gemma3_text"}:
                from transformers.cache_utils import DynamicCache

                additional_inputs["past_key_values"] = DynamicCache()

            elif model_arch in {
                "aquila",
                "aquila2",
                "baichuan2",
                "baichuan2-13b",
                "decilm",
                "internlm",
                "internlm2",
                "jais",
                "orion",
                "ouro",
                "xverse",
            }:
                additional_inputs["use_cache"] = False

            with patch_awq_for_inference("awq" in model_arch):
                transformers_outputs = transformers_model.generate(
                    **tokens, generation_config=gen_config, **additional_inputs
                )
            set_seed(SEED)
            ov_stateful_outputs = ov_model_stateful.generate(**tokens, generation_config=gen_config)
            self.assertTrue(
                torch.equal(ov_stateful_outputs, transformers_outputs),
                f"generation config : {gen_config}, transformers output {transformers_outputs}, ov_model_stateful output {ov_stateful_outputs}",
            )

            set_seed(SEED)
            ov_stateless_outputs = ov_model_stateless.generate(**tokens, generation_config=gen_config)
            self.assertTrue(
                torch.equal(ov_stateless_outputs, transformers_outputs),
                f"generation config : {gen_config}, transformers output {transformers_outputs}, ov_model_stateless output {ov_stateless_outputs}",
            )

    def test_load_with_different_dtype(self):
        set_seed(SEED)
        model_id = MODEL_NAMES["mistral"]
        pt_model = AutoModelForCausalLM.from_pretrained(
            model_id,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id)

        texts = ["this is a simple input"]
        test_input = tokenizer(texts, return_tensors="pt")

        ref_logits = pt_model(**test_input).logits
        torch_dtypes = [None, "auto", "float32", torch.float16, "bfloat16"]

        for dtype in torch_dtypes:
            ov_model = OVModelForCausalLM.from_pretrained(
                model_id=model_id, export=True, torch_dtype=dtype, device=OPENVINO_DEVICE, ov_config=F32_CONFIG
            )
            ov_logits = ov_model(**test_input).logits
            self.assertTrue(
                torch.allclose(torch.Tensor(ov_logits), ref_logits, atol=5e-3),
                f"values are not close for {dtype if dtype is not None else 'None'}, max diff = {torch.abs(ov_logits - ref_logits).max()}",
            )

    @parameterized.expand(EAGLE3_MODELS.items())
    def test_load_and_infer_with_eagle3_model(self, model_arch, model_pair):
        draft_model_name, target_model_name = model_pair
        draft_model_id, target_model_id = MODEL_NAMES[draft_model_name], MODEL_NAMES[target_model_name]

        ov_model = OVModelForCausalLM.from_pretrained(draft_model_id, export=True, trust_remote_code=True)
        self.assertIsInstance(ov_model.config, PretrainedConfig)
        self.assertTrue(ov_model.use_cache)

        tokenizer = AutoTokenizer.from_pretrained(target_model_id)
        tokens = tokenizer("This is a sample output", return_tensors="pt")

        ov_outputs = ov_model(**tokens)
        self.assertTrue("logits" in ov_outputs)
        self.assertIsInstance(ov_outputs.logits, torch.Tensor)

        self.assertTrue("past_key_values" in ov_outputs)
        self.assertIsInstance(ov_outputs.past_key_values, tuple)
        self.assertEqual(ov_model.stateful, True)
        self.assertTrue(len(ov_outputs.past_key_values) == 1 and len(ov_outputs.past_key_values[0]) == 0)

        del ov_model
        gc.collect()

    # not including zamba2 - the Mamba mixer's torch_forward crashes on the second chunk
    HYBRID_ARCHITECTURES = ["granitemoehybrid", "lfm2", "lfm3", "qwen3_next", "nemotron_h"]

    # filter architectures depending on min/max transformers supported versions
    HYBRID_ARCHITECTURES = [
        arch for arch in HYBRID_ARCHITECTURES if arch in get_supported_model_for_library("transformers")
    ]

    @parameterized.expand(HYBRID_ARCHITECTURES, skip_on_empty=True)
    @pytest.mark.run_slow
    @slow
    def test_hybrid_model_multi_step_generation(self, model_arch):
        """
        Validates that hybrid models with mixed recurrent/attention layers produce correct results
        over multiple sequential generation calls with cache.
        """
        model_id = MODEL_NAMES[model_arch]
        tokenizer = self.get_tokenizer(model_arch)
        trust_remote_code = model_arch in REMOTE_CODE_MODELS

        ov_model = OVModelForCausalLM.from_pretrained(
            model_id, export=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE, trust_remote_code=trust_remote_code
        )
        self.assertTrue(ov_model.stateful, "Hybrid model should be exported as stateful")

        set_seed(SEED)
        transformers_model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=trust_remote_code)

        ov_model.generation_config.eos_token_id = None
        transformers_model.generation_config.eos_token_id = None
        ov_model.config.eos_token_id = None
        transformers_model.config.eos_token_id = None

        full_text = "Today is a nice day and I am happy"
        full_tokens = tokenizer(full_text, return_tensors="pt")
        full_input_ids = full_tokens["input_ids"]
        num_tokens = full_input_ids.shape[1]

        chunk_size = max(num_tokens // 3, 1)
        chunks = [full_input_ids[:, i : i + chunk_size] for i in range(0, num_tokens, chunk_size)]

        # OV chunked prefill
        ov_cache = None
        ov_past_len = 0
        for chunk_ids in chunks:
            cur_len = chunk_ids.shape[1]
            attn_mask = torch.ones((1, ov_past_len + cur_len), dtype=torch.int64)
            ov_out = ov_model(input_ids=chunk_ids, attention_mask=attn_mask, cache_params=ov_cache)
            ov_cache = ov_out.cache_params
            ov_past_len += cur_len
        # Transformers chunked prefill with the model-specific hybrid cache
        cache = None
        if model_arch == "granitemoehybrid":
            try:
                from transformers.models.granitemoehybrid.modeling_granitemoehybrid import (
                    HybridMambaAttentionDynamicCache,
                )

                cache = HybridMambaAttentionDynamicCache(config=transformers_model.config, batch_size=1)
            except ImportError:
                # transformers>=5.5 dropped the model-specific `HybridMambaAttentionDynamicCache`.
                # Its generic `DynamicCache` replacement does not support multi-token chunked
                # continuation for the mamba mixer (the recurrent/conv state is only carried over
                # when `seq_len == 1`), so a chunked reference would be incorrect. Fall back to a
                # single full-sequence forward as the ground truth instead; OpenVINO chunked
                # prefill is validated to match full prefill.
                cache = None
        elif model_arch == "lfm2":
            from transformers.models.lfm2.modeling_lfm2 import Lfm2HybridConvCache

            cache = Lfm2HybridConvCache(config=transformers_model.config, max_batch_size=1)
        elif model_arch == "qwen3_next":
            from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextDynamicCache

            cache = Qwen3NextDynamicCache(config=transformers_model.config)

        if cache is None:
            # Full-sequence forward as the reference ground truth.
            with torch.no_grad():
                tf_out = transformers_model(input_ids=full_input_ids, attention_mask=torch.ones_like(full_input_ids))
        else:
            past_len = 0
            for chunk_ids in chunks:
                cur_len = chunk_ids.shape[1]
                attn_mask = torch.ones((1, past_len + cur_len), dtype=torch.int64)
                with torch.no_grad():
                    tf_out = transformers_model(
                        input_ids=chunk_ids, attention_mask=attn_mask, past_key_values=cache, use_cache=True
                    )
                cache = tf_out.past_key_values
                past_len += cur_len

        # The last OV chunk only returns logits for its own tokens; compare the last
        # (next-token) position.
        ov_logits = ov_out.logits[:, -1]
        tf_logits = tf_out.logits[:, -1]

        self.assertTrue(
            torch.allclose(
                ov_logits,
                tf_logits,
                atol=5e-2,  # qwen3-next max diff is 0.04301672801375389
            ),
            f"Chunked prefill OV vs transformers mismatch:\n"
            f"  max diff: {(ov_logits - tf_logits).abs().max().item()}",
        )

        del transformers_model
        del ov_model
        gc.collect()

    MAMBA2_HYBRID_ARCHITECTURES = [
        arch for arch in ["granitemoehybrid", "nemotron_h"] if arch in get_supported_model_for_library("transformers")
    ]

    @parameterized.expand(MAMBA2_HYBRID_ARCHITECTURES, skip_on_empty=True)
    def test_mamba2_hybrid_padded_batch_without_cache(self, model_arch):
        """
        Without cache inputs, the Mamba2 mixers of hybrid models must still zero the hidden states of padding tokens,
        so that a left-padded prompt gives the same logits as in transformers.
        """
        model_id = MODEL_NAMES[model_arch]
        tokenizer = self.get_tokenizer(model_arch)
        tokens = tokenizer(["The quick brown fox jumps over the", "This is me"], return_tensors="pt", padding=True)
        self.assertFalse(bool(tokens["attention_mask"].all()), "The batch is expected to contain padding")

        ov_model = OVModelForCausalLM.from_pretrained(
            model_id, export=True, use_cache=False, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )
        transformers_model = AutoModelForCausalLM.from_pretrained(model_id)
        with torch.no_grad():
            transformers_logits = transformers_model(**tokens).logits
        ov_logits = ov_model(**tokens).logits

        not_padding = tokens["attention_mask"].bool()
        self.assertTrue(
            torch.allclose(ov_logits[not_padding], transformers_logits[not_padding], atol=1e-4),
            f"Max diff: {(ov_logits[not_padding] - transformers_logits[not_padding]).abs().max().item()}",
        )

        del transformers_model
        del ov_model
        gc.collect()

    def test_phi3_longrope_support(self):
        """Test LongRoPE support for Phi3 with inputs > 4096 tokens."""
        if is_transformers_version("<", "4.49"):
            self.skipTest("Incompatible transformers version: Phi3 longrope requires transformers>=4.49")
        if is_transformers_version(">=", "5"):
            self.skipTest(
                "Transformers v4 and v5 output different (reference) results for Phi3 longrope. Currently, OpenVINO matches v4 output in both cases."
            )

        set_seed(SEED)
        model_id = MODEL_NAMES["phi3-longrope"]

        transformers_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)

        # Doublecheck that model has LongRoPE support
        original_max_pos = getattr(transformers_model.config, "original_max_position_embeddings", None)
        self.assertIsNotNone(
            original_max_pos,
            f"Model {model_id} does not have original_max_position_embeddings attribute required for LongRoPE",
        )

        set_seed(SEED)
        ov_model = OVModelForCausalLM.from_pretrained(
            model_id, export=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
        )

        # Test 1: input tokens exceed original_max_pos
        # Creating model inputs with more than original max position embeddings and enough variation for varied output tokens
        tokens = torch.randint(high=transformers_model.config.vocab_size, size=(1, original_max_pos + 50))
        with torch.no_grad():
            transformers_outputs = transformers_model.generate(tokens, max_new_tokens=20)
            ov_outputs = ov_model.generate(tokens, max_new_tokens=20)

        self.assertTrue(
            torch.equal(transformers_outputs, ov_outputs),
            f"OpenVINO and PyTorch outputs do not match for LongRoPE test with inputs > original_max_pos.\n"
            f"ov_outputs: {ov_outputs}\ntransformers_outputs: {transformers_outputs}",
        )

        # Test 2: generation tokens exceed original_max_pos
        # Creating model inputs with slightly less than original max position embeddings
        tokens = torch.randint(high=transformers_model.config.vocab_size, size=(1, original_max_pos - 50))
        with torch.no_grad():
            transformers_outputs = transformers_model.generate(tokens, max_new_tokens=100)
            ov_outputs = ov_model.generate(tokens, max_new_tokens=100)

        self.assertTrue(
            torch.equal(transformers_outputs, ov_outputs),
            f"OpenVINO and PyTorch outputs do not match for LongRoPE test with cumulative context > max_pos.\n"
            f"ov_outputs: {ov_outputs}\ntransformers_outputs: {transformers_outputs}",
        )

        del transformers_model
        del ov_model
        gc.collect()

    @parameterized.expand(("mamba", "falcon_mamba"))
    @unittest.skipUnless(
        is_transformers_version(">=", "4.57") and is_transformers_version("<", "5.4"),
        "Mamba and FalconMamba are exported with transformers>=4.57,<=5.3.0",
    )
    def test_mamba_long_prompt(self, model_arch):
        """The selective scan must stay accurate when the state decays to zero along the prompt."""
        config = AutoConfig.for_model(
            model_arch,
            vocab_size=99,
            hidden_size=32,
            num_hidden_layers=2,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        set_seed(SEED)
        transformers_model = AutoModelForCausalLM.from_config(config).eval()
        # with random weights the selective scan has little effect on the logits, make it visible
        with torch.no_grad():
            for layer in transformers_model.backbone.layers:
                layer.mixer.x_proj.weight.mul_(10)

        with TemporaryDirectory() as tmp_dir:
            transformers_model.save_pretrained(tmp_dir)
            ov_model = OVModelForCausalLM.from_pretrained(
                tmp_dir, export=True, ov_config=F32_CONFIG, device=OPENVINO_DEVICE
            )

            tokens = torch.randint(3, config.vocab_size, size=(2, 200))
            generation_kwargs = {
                "attention_mask": torch.ones_like(tokens),
                "max_new_tokens": 5,
                "min_new_tokens": 5,
                "do_sample": False,
                "output_logits": True,
                "return_dict_in_generate": True,
            }
            transformers_outputs = transformers_model.generate(tokens, **generation_kwargs)
            ov_outputs = ov_model.generate(tokens, **generation_kwargs)

        self.assertTrue(torch.equal(transformers_outputs.sequences, ov_outputs.sequences))
        for transformers_logits, ov_logits in zip(transformers_outputs.logits, ov_outputs.logits):
            torch.testing.assert_close(ov_logits, transformers_logits, rtol=0, atol=1e-4)

        del transformers_model
        del ov_model
        gc.collect()


# `global_head_dim` / `num_global_key_value_heads` are read from the text config, which transformers >= 5.9 no longer exposes
@unittest.skipUnless(
    is_transformers_version(">=", "5.8") and is_transformers_version("<", "5.9"),
    "Gemma4 assistant tests are only run with transformers 5.8",
)
class OVGemma4AssistantIntegrationTest(unittest.TestCase):
    """The stateless Gemma4 MTP assistant: export, the exported contract, inference against transformers."""

    @classmethod
    def setUpClass(cls):
        cls.model_id = MODEL_NAMES["gemma4_assistant"]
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
            inputs = random_gemma4_assistant_inputs(self.config, batch_size=1, kv_length=6)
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
            inputs = random_gemma4_assistant_inputs(self.config, batch_size=1, kv_length=6)
            self.assertTrue(torch.equal(model(**inputs).logits, reloaded(**inputs).logits))

    def test_rejects_a_model_that_is_not_an_assistant(self):
        with TemporaryDirectory() as tmpdir:
            OVModelForCausalLM.from_pretrained(MODEL_NAMES["gpt2"], export=True).save_pretrained(tmpdir)
            self.assertFalse(is_gemma4_assistant(tmpdir))
            with self.assertRaisesRegex(ValueError, "not a Gemma4 assistant"):
                OVGemma4AssistantForCausalLM.from_pretrained(tmpdir)

    def test_inference_matches_transformers(self):
        # one exported model serves different batch sizes and cache lengths
        with TemporaryDirectory() as tmpdir:
            model = OVGemma4AssistantForCausalLM.from_pretrained(self._export(tmpdir), ov_config=F32_CONFIG)
            for batch_size, kv_length in (
                (1, 6),
                (2, 17),  # batch with left padding
                (1, 64),
                (3, 11),
                (1, 6),  # back to the first shapes
                (1, 600),  # the sliding-attention cache of the target is shorter than the sequence
            ):
                with self.subTest(batch_size=batch_size, kv_length=kv_length):
                    # the assistant drafts from a single position
                    inputs = random_gemma4_assistant_inputs(self.config, batch_size, kv_length, query_length=1)
                    with torch.no_grad():
                        expected = self.reference(**inputs)
                    result = model(**inputs)

                    self.assertEqual(result.logits.shape, expected.logits.shape)
                    self.assertEqual(result.last_hidden_state.shape, expected.last_hidden_state.shape)
                    self.assertTrue(
                        torch.allclose(result.last_hidden_state, expected.last_hidden_state, atol=1e-4, rtol=1e-3),
                        f"max |diff| of last_hidden_state: "
                        f"{(result.last_hidden_state - expected.last_hidden_state).abs().max()}",
                    )
                    self.assertTrue(
                        torch.allclose(result.logits, expected.logits, atol=1e-4, rtol=1e-3),
                        f"max |diff| of logits: {(result.logits - expected.logits).abs().max()}",
                    )
                    # the same tokens are drafted
                    self.assertTrue(torch.equal(result.logits.argmax(-1), expected.logits.argmax(-1)))

    def test_attention_mask_is_optional(self):
        inputs = random_gemma4_assistant_inputs(self.config, batch_size=1, kv_length=8)
        with TemporaryDirectory() as tmpdir:
            model = OVGemma4AssistantForCausalLM.from_pretrained(self._export(tmpdir), ov_config=F32_CONFIG)
            with_mask = model(**inputs)
            inputs.pop("attention_mask")
            without_mask = model(**inputs)
        self.assertTrue(torch.equal(with_mask.logits, without_mask.logits))
