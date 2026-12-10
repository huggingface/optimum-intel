#  Copyright 2022 The HuggingFace Team. All rights reserved.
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
import dataclasses
import inspect
import json
import logging
from dataclasses import dataclass
from enum import Enum
from functools import reduce
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

import torch
from transformers.utils.quantization_config import QuantizationConfigMixin

from optimum.configuration_utils import BaseConfig

from ..utils.import_utils import (
    is_nncf_available,
    is_nncf_version,
)
from .utils import (
    PREDEFINED_CAUSAL_LANGUAGE_DATASETS,
    PREDEFINED_LANGUAGE_DATASETS,
    PREDEFINED_SAM_DATASETS,
    PREDEFINED_SD_DATASETS,
    PREDEFINED_SPEECH_TO_TEXT_DATASETS,
    PREDEFINED_VISUAL_LM_DATASETS,
)


if is_nncf_available():
    import nncf

logger = logging.getLogger(__name__)


class OVQuantizationMethod(str, Enum):
    DEFAULT = "default"
    HYBRID = "hybrid"
    AWQ = "awq"


# The parts of the LTX-2.5 configs below. They are tuned for the video quality with scoped configs: a scoped config
# gives the layers it matches its own precision, and when several match a layer, the last one wins.
_LTX2_5_BLOCK = r"__module\.model\.transformer_blocks\.\d+\."
_LTX2_5_INT8 = {"bits": 8, "sym": False, "group_size": -1}
# The small layers of the transformer that every block depends on, 1.3% of its weights: the timestep and prompt
# modulation, the audio-video cross-attention conditioning, the input and output projections and the attention gates
_LTX2_5_SMALL_LAYERS = [
    r"__module\.model\.(audio_)?(time_embed|prompt_adaln)\.",
    r"__module\.model\.av_cross_attn_",
    r"__module\.model\.(audio_)?proj_(in|out)/",
    r".*to_gate_logits/",
]

# The transformer, connectors and text encoder at int4_asym with group size 128, except for the layers that cost the
# most video quality at it: 18.37 GiB instead of 17.00 GiB, and a wwb similarity of 0.891 instead of 0.831 for the plain
# int4_asym config (0.857 for int4_sym with group size 32, at 17.89 GiB). NNCF keeps the embeddings and the last layer
# of each submodel at int8.
_LTX2_5_INT4_CONFIGS = {
    "transformer": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "weight_only": True,
        "scoped_configs": [
            # The video self-attention, the most sensitive layers per weight at int4 (at half the size of the video
            # feed-forward, nearly as much error): the query and key at group size 32, the value and output at int8
            {"patterns": [_LTX2_5_BLOCK + r"attn1\.to_(q|k)/"], "bits": 4, "sym": False, "group_size": 32},
            {"patterns": [_LTX2_5_BLOCK + r"attn1\.to_(v|out\.0)/"], **_LTX2_5_INT8},
            # The video feed-forward at group size 32
            {"patterns": [_LTX2_5_BLOCK + r"ff\.net\.(0\.proj|2)/"], "bits": 4, "sym": False, "group_size": 32},
            # The small layers at int8
            {"patterns": _LTX2_5_SMALL_LAYERS, **_LTX2_5_INT8},
        ],
    },
    "connectors": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "weight_only": True,
        "scoped_configs": [{"patterns": [r".*to_gate_logits/"], **_LTX2_5_INT8}],
    },
    "text_encoder": {"bits": 4, "sym": False, "group_size": 128, "ratio": 1.0, "weight_only": True},
}

# The transformer, connectors and text encoder at int8_asym with group size 128. At int8 the group size matters more
# than the precision: per-channel int8 has 2.5 times the error of group size 128 in the transformer, and 10 times in the
# text encoder. 33.25 GiB instead of 34.42 GiB for the previous config (int8_sym with group size 32, with the small
# layers and the text input projection of the connectors in BF16), and videos closer to the uncompressed model's: a
# wwb SSIM of 0.916 instead of 0.890 against the videos of the OpenVINO BF16 model.
_LTX2_5_INT8_CONFIGS = {
    "transformer": {
        "bits": 8,
        "sym": False,
        "group_size": 128,
        "weight_only": True,
        "scoped_configs": [
            # The video self-attention and feed-forward, the layers that cost the most quality at int4 too, at group
            # size 32
            {
                "patterns": [_LTX2_5_BLOCK + r"attn1\.to_(q|k|v|out\.0)/", _LTX2_5_BLOCK + r"ff\.net\.(0\.proj|2)/"],
                "bits": 8,
                "sym": True,
                "group_size": 32,
            },
        ],
        # The small layers keep their original precision
        "ignored_scope": {"patterns": _LTX2_5_SMALL_LAYERS},
    },
    "connectors": {"bits": 8, "sym": False, "group_size": 128, "weight_only": True},
    "text_encoder": {"bits": 8, "sym": False, "group_size": 128, "weight_only": True},
}

# The prompt enhancer of LTX-2.5, used only with `enable_prompt_enhancement=True`: a Gemma 4 E2B model whose OpenVINO
# models are keyed by their names in `OVModelForVisualCausalLM`. Its language model loses accuracy even at per-channel
# int8, so its MLPs and lm_head are int8 with group size 32, and its attention and per-layer input projections and
# gates keep their original precision. The embedding tables, 12 GB of its 17 GB, are lossless at per-channel int8. The
# enhancer takes 5.9 GB instead of 17.3 GB, and its enhanced prompts stay close to the original model's.
_LTX2_5_PROMPT_ENHANCER_CONFIG = {
    "quantization_configs": {
        "lm_model": {
            **_LTX2_5_INT8,
            "weight_only": True,
            "scoped_configs": [
                {
                    "patterns": [
                        r"__module\.model\.language_model\.layers\.\d+\.mlp\.(gate|up|down)_proj/",
                        r"__module\.lm_head/",
                    ],
                    "bits": 8,
                    "sym": False,
                    "group_size": 32,
                }
            ],
            "ignored_scope": {
                "patterns": [
                    r"__module\.model\.language_model\.layers\.\d+\.per_layer_(input_gate|projection)/",
                    r"__module\.model\.language_model\.per_layer_model_projection/",
                    r"__module\.model\.language_model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj/",
                ],
            },
        },
        "text_embeddings_model": {**_LTX2_5_INT8, "weight_only": True},
        "text_embeddings_per_layer_model": {**_LTX2_5_INT8, "weight_only": True},
        # Used only to enhance the prompts of image-to-video generation
        "vision_embeddings_model": {"bits": 8, "sym": False, "group_size": 128, "weight_only": True},
        # Not used by the pipeline
        "audio_embeddings_model": {"bits": 4, "sym": False, "group_size": 64, "weight_only": True},
    },
}

# Default configs for {2,3,4}-bit weight quantization
_DEFAULT_2BIT_WQ_CONFIGS = {}

_DEFAULT_3BIT_WQ_CONFIGS = {}

_DEFAULT_4BIT_WQ_CONFIGS = {
    "databricks/dolly-v2-3b": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "dataset": "wikitext2",
        "scale_estimation": True,
    },
    "EleutherAI/gpt-j-6b": {"bits": 4, "sym": False, "group_size": 64},
    "facebook/opt-6.7b": {"bits": 4, "sym": False, "group_size": 64, "ratio": 0.8},
    "togethercomputer/RedPajama-INCITE-7B-Instruct": {"bits": 4, "sym": False, "group_size": 128},
    "HuggingFaceH4/zephyr-7b-beta": {
        "bits": 4,
        "sym": True,
        "group_size": 128,
        "ratio": 0.8,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "meta-llama/Llama-2-7b-hf": {"bits": 4, "sym": True, "group_size": 128, "ratio": 0.6},
    "meta-llama/Llama-2-7b-chat-hf": {
        "bits": 4,
        "sym": True,
        "group_size": 128,
        "ratio": 1.0,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "meta-llama/Llama-2-13b-chat-hf": {"bits": 4, "sym": True, "group_size": 64, "ratio": 0.8},
    "stabilityai/stablelm-3b-4e1t": {
        "bits": 4,
        "sym": True,
        "group_size": 64,
        "ratio": 0.8,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "stabilityai/stablelm-zephyr-3b": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 0.9,
        "dataset": "wikitext2",
        "scale_estimation": True,
    },
    "stabilityai/stable-code-3b": {"bits": 4, "sym": True, "group_size": 64, "ratio": 0.8},
    "pansophic/rocket-3B": {"bits": 4, "sym": True, "group_size": 128, "ratio": 0.8},
    "THUDM/chatglm2-6b": {"bits": 4, "sym": True, "group_size": 128, "ratio": 0.72},
    "Qwen/Qwen-7B-Chat": {"bits": 4, "sym": True, "group_size": 128, "ratio": 0.6},
    "Qwen/Qwen2.5-1.5B-Instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 0.9,
        "dataset": "wikitext2",
        "quant_method": OVQuantizationMethod.AWQ,
        "scale_estimation": True,
    },
    "Qwen/Qwen2.5-7B-Instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "Qwen/Qwen2.5-Coder-3B-Instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "dataset": "wikitext2",
        "scale_estimation": True,
        "dq_group_size": 128,
    },
    "Qwen/Qwen3-1.7B": {
        "bits": 4,
        "sym": True,
        "group_size": 64,
        "ratio": 1.0,
        "dataset": "wikitext2",
        "quant_method": OVQuantizationMethod.AWQ,
        "scale_estimation": True,
    },
    "Qwen/Qwen3-4B": {
        "bits": 4,
        "sym": True,
        "group_size": 128,
        "ratio": 1.0,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "Qwen/Qwen3-8B": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "dataset": "wikitext2",
        "scale_estimation": True,
    },
    "Qwen/Qwen3-VL-2B-Instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "Qwen/Qwen3-VL-4B-Instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "dataset": "textvqa",
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "Qwen/Qwen3-VL-8B-Instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "openlm-research/open_llama_3b": {"bits": 4, "sym": False, "group_size": 64, "all_layers": True},
    "openlm-research/open_llama_3b_v2": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "dataset": "wikitext2",
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "tiiuae/falcon-7b-instruct": {"bits": 4, "sym": False, "group_size": 64},
    "psmathur/orca_mini_3b": {
        "bits": 4,
        "sym": True,
        "group_size": 64,
        "all_layers": True,
    },
    "bigscience/bloomz-560m": {
        "bits": 4,
        "sym": True,
        "group_size": 64,
        "ratio": 0.8,
        "dataset": "wikitext2",
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "mistralai/Mixtral-8x7B-v0.1": {"bits": 4, "sym": True, "group_size": 128, "ratio": 0.8},
    "facebook/opt-2.7b": {"bits": 4, "sym": True, "group_size": 128, "ratio": 0.7},
    "togethercomputer/RedPajama-INCITE-Chat-3B-v1": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "dataset": "wikitext2",
        "scale_estimation": True,
    },
    "lmsys/vicuna-7b-v1.5": {"bits": 4, "sym": False, "group_size": 128, "ratio": 1.0},
    "stabilityai/stablelm-tuned-alpha-3b": {"bits": 4, "sym": False, "group_size": 128, "ratio": 0.8},
    "mistralai/Mistral-7B-v0.1": {"bits": 4, "sym": True, "group_size": 128, "ratio": 0.9},
    "baichuan-inc/Baichuan2-7B-Chat": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 0.8,
    },
    "baichuan-inc/Baichuan2-13B-Chat": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "lmsys/longchat-7b-16k": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "dataset": "wikitext2",
        "quant_method": OVQuantizationMethod.AWQ,
        "scale_estimation": True,
    },
    "bigcode/starcoder2-3b": {"bits": 4, "sym": False, "group_size": 128, "ratio": 0.9},
    "bigcode/starcoder2-15b": {"bits": 4, "sym": False, "group_size": 64, "ratio": 1.0},
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "microsoft/phi-2": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "dataset": "wikitext2",
        "quant_method": OVQuantizationMethod.AWQ,
        "scale_estimation": True,
    },
    "stabilityai/stablelm-tuned-alpha-7b": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "dataset": "wikitext2",
        "scale_estimation": True,
    },
    "meta-llama/Meta-Llama-3.1-8B-Instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 0.8,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "meta-llama/Llama-3.2-1B-Instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "meta-llama/Meta-Llama-3.1-8B": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 0.8,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "microsoft/Phi-3-mini-4k-instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "dataset": "wikitext2",
        "scale_estimation": True,
    },
    "microsoft/Phi-3.5-mini-instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "microsoft/Phi-4-mini-instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "microsoft/Phi-4-reasoning": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
    },
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B": {
        "bits": 4,
        "sym": False,
        "group_size": 32,
        "ratio": 0.7,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 0.8,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "microsoft/Phi-4-multimodal-instruct": {
        "quantization_configs": {
            "lm_model": {
                "bits": 4,
                "sym": False,
                "group_size": 64,
                "dataset": "textvqa",
                "quant_method": OVQuantizationMethod.AWQ,
                "scale_estimation": True,
                "ignored_scope": {
                    "patterns": [
                        "__module\\.model\\.layers\\.\\d+\\.(mlp\\.(gate_up_proj|down_proj)|self_attn\\.(qkv_proj|o_proj))\\.lora_B\\.speech/ov_ext::linear/MatMul",
                    ]
                },
            },
            "text_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
            "audio_encoder_model": {"bits": 8, "sym": True, "weight_only": True},
            "vision_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
        },
    },
    "openai/gpt-oss-20b": {
        "quantization_config1": {
            "bits": 4,
            "sym": True,
            "group_size": 32,
            # With ignored scope below we keep some weights in their original precision during the first quantization
            # run and then quantize them to int8 in the second run.
            "ignored_scope": {"patterns": [".*self_attn.*", ".*router.*"]},
        },
        "quantization_config2": {
            "bits": 8,
            "sym": False,
            "weight_only": True,
        },
    },
    "openai/gpt-oss-120b": {
        "quantization_config1": {
            "bits": 4,
            "sym": True,
            "group_size": 32,
            # With ignored scope below we keep some weights in their original precision during the first quantization
            # run and then quantize them to int8 in the second run.
            "ignored_scope": {"patterns": [".*self_attn.*", ".*router.*"]},
        },
        "quantization_config2": {
            "bits": 8,
            "sym": False,
            "weight_only": True,
        },
    },
    "Qwen/Qwen3-30B-A3B": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "dataset": "gsm8k",
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "inceptionai/jais-13b": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "group_size_fallback": "adjust",
    },
    "HuggingFaceTB/SmolVLM2-256M-Video-Instruct": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "group_size_fallback": "adjust",
    },
    "arcee-ai/Trinity-Nano-Preview": {
        "quantization_config1": {
            "bits": 4,
            "sym": False,
            "group_size": 64,
            # With ignored scope below we keep some weights in their original precision during the first quantization
            # run and then quantize them to int8 in the second run.
            "ignored_scope": {"patterns": [".*self_attn.*", ".*router.*"]},
        },
        "quantization_config2": {
            "bits": 8,
            "sym": False,
            "weight_only": True,
        },
    },
    "arcee-ai/Trinity-Mini": {
        "quantization_config1": {
            "bits": 4,
            "sym": False,
            "group_size": 64,
            # With ignored scope below we keep some weights in their original precision during the first quantization
            # run and then quantize them to int8 in the second run.
            "ignored_scope": {"patterns": [".*self_attn.*", ".*router.*"]},
        },
        "quantization_config2": {
            "bits": 8,
            "sym": False,
            "weight_only": True,
        },
    },
    "OpenGVLab/VideoChat-Flash-Qwen2_5-7B_InternVideo2-1B": {
        "quantization_configs": {
            "lm_model": {
                "bits": 4,
                "sym": False,
                "group_size": 128,
                "ratio": 1.0,
            },
            "text_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
            "vision_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
        },
    },
    "qnguyen3/nanoLLaVA": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "dataset": "textvqa",
        "scale_estimation": True,
    },
    "google/gemma-4-12B-it": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "quant_method": OVQuantizationMethod.AWQ,
    },
    "google/gemma-4-26B-A4B-it": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "quant_method": OVQuantizationMethod.AWQ,
        "group_size_fallback": "adjust",
        "dq_group_size": 64,
    },
    "google/gemma-4-26B-A4B": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "quant_method": OVQuantizationMethod.AWQ,
        "group_size_fallback": "adjust",
    },
    "google/gemma-4-31B-it": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "ratio": 1.0,
        "dq_group_size": 128,
    },
    "google/gemma-4-E4B-it": {
        "quantization_configs": {
            "lm_model": {
                "bits": 4,
                "sym": False,
                "group_size": 64,
                "dataset": "textvqa",
                "quant_method": OVQuantizationMethod.AWQ,
                "scale_estimation": True,
            },
            "audio_embeddings_model": {
                "bits": 4,
                "sym": False,
                "group_size": 64,
            },
        },
        "default_config": {"bits": 8, "sym": True, "weight_only": True},
    },
    "google/gemma-4-E2B-it": {
        "quantization_configs": {
            "lm_model": {
                "bits": 4,
                "sym": False,
                "group_size": 64,
                "dataset": "textvqa",
                "quant_method": OVQuantizationMethod.AWQ,
                "scale_estimation": True,
            },
            "audio_embeddings_model": {
                "bits": 4,
                "sym": False,
                "group_size": 64,
            },
        },
        "default_config": {"bits": 8, "sym": True, "weight_only": True},
    },
    "Qwen/Qwen3.5-35B-A3B": {
        "quantization_configs": {
            "lm_model": {
                "bits": 4,
                "sym": False,
                "backup_precision": "int8_sym",
                "group_size": 64,
            },
            # The MTP (Multi-Token Prediction) head is a full MoE decoder layer, as
            # large as a main-model layer, so it is compressed like `lm_model`.
            "mtp_model": {
                "bits": 4,
                "sym": False,
                "backup_precision": "int8_sym",
                "group_size": 64,
            },
            "text_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
            "vision_embeddings_merger_model": {"bits": 8, "sym": True, "weight_only": True},
        },
    },
    "Qwen/Qwen3.6-35B-A3B": {
        "quantization_configs": {
            "lm_model": {
                "bits": 4,
                "sym": False,
                "backup_precision": "int8_sym",
                "group_size": 64,
            },
            # The MTP (Multi-Token Prediction) head is a full MoE decoder layer, as
            # large as a main-model layer, so it is compressed like `lm_model`.
            "mtp_model": {
                "bits": 4,
                "sym": False,
                "backup_precision": "int8_sym",
                "group_size": 64,
            },
            "text_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
            "vision_embeddings_merger_model": {"bits": 8, "sym": True, "weight_only": True},
        },
    },
    "hexgrad/Kokoro-82M": {
        "bits": 4,
        "sym": False,
        "group_size": 128,
        "group_size_fallback": "adjust",
    },
    "meta-models/Muse-Glimmer-30B": {
        "quantization_configs": {
            "lm_model": {
                "bits": 4,
                "sym": False,
                "group_size": 64,
            },
            "text_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
            "vision_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
        },
    },
    "openbmb/MiniCPM-V-4.7-1B": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "dataset": "gsm8k",
        "scale_estimation": True,
    },
    # Teacher-forced top-1 agreement with the bf16 model on text-only / image / video answers: 93.8% vs 93.0% with the
    # generic int4 config (group size 128); int8 reaches 97.8%.
    "openbmb/MiniCPM-V-4.7-35B-A3B": {
        "quantization_configs": {
            "lm_model": {
                "bits": 4,
                "sym": False,
                "backup_precision": "int8_sym",
                "group_size": 64,
            },
            "text_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
            "vision_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
        },
    },
    "openbmb/MiniCPM-OCR-1.0": {
        "quantization_configs": {
            # Two-stage int4 + int8 compression, see `_MiniCPMOCRQuantizationConfig`
            "lm_model": {"config_class": "minicpm_ocr"},
            "text_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
            "vision_embeddings_model": {"bits": 8, "sym": True, "weight_only": True},
        },
    },
    "Qwen/Qwen4-35B-A3B": {
        "quantization_configs": {
            "lm_model": {
                "config_class": "qwen4",
                "first_stage": {
                    "bits": 8,
                    "sym": False,
                    "weight_only": True,
                    "ignored_scope": {"patterns": [".*mlp\\.experts.*"]},
                },
                "second_stage": {"bits": 4, "sym": False, "group_size": 64, "ratio": 1.0, "all_layers": True},
            },
            "mtp_model": {
                "config_class": "qwen4",
                "first_stage": {
                    "bits": 8,
                    "sym": False,
                    "weight_only": True,
                    "ignored_scope": {"patterns": [".*mlp\\.experts.*"]},
                },
                "second_stage": {"bits": 4, "sym": True, "group_size": 128, "ratio": 1.0, "all_layers": True},
            },
            "ngram_embeddings_model": {"bits": 4, "sym": True, "group_size": -1, "ratio": 1.0, "all_layers": True},
        },
        "default_config": {"bits": 8, "sym": False, "weight_only": True},
    },
    "openbmb/MiniCPM5-2B": {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "dataset": "gsm8k",
        "scale_estimation": True,
    },
    "openbmb/MiniCPM5-15B-A2.5B": {
        "quantization_configs": {
            "model": {
                "config_class": "minicpm_ocr",
                # int8: all but routed experts, embeddings, router and rotary
                "first_stage": {
                    "bits": 8,
                    "sym": False,
                    "weight_only": True,
                    "ignored_scope": {
                        "patterns": [
                            ".*\\.mlp\\.experts/.*",
                            ".*embed_tokens.*",
                            ".*\\.mlp\\.gate/.*",
                            ".*rotary_emb.*",
                        ]
                    },
                },
                # int4: routed experts, embeddings; router and rotary stay uncompressed
                "second_stage": {
                    "bits": 4,
                    "sym": False,
                    "group_size": 128,
                    "ratio": 1.0,
                    "all_layers": True,
                    "ignored_scope": {"patterns": [".*\\.mlp\\.gate/.*", ".*rotary_emb.*"]},
                },
            },
        },
    },
    "LiquidAI/LFM3-Omni-2B": {"bits": 4, "sym": False, "group_size": 64},
    "LiquidAI/LFM3-1.7B": {"bits": 4, "sym": False, "group_size": 64},
    "LiquidAI/LFM3-VL-2B": {"bits": 4, "sym": False, "group_size": 64},
    "BAAI/bge-reranker-v2-m3": {
        "bits": 4,
        "sym": False,
        "group_size": 32,
        "ratio": 0.9,
    },
    # The intermediate size of the experts, 1856, is not a multiple of 128: with the default group size, the down
    # projections of the experts would keep their original precision
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": {"bits": 4, "sym": False, "group_size": 64},
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": {"bits": 4, "sym": False, "group_size": 64},
    # The hidden size, 3136, is not a multiple of 128: with the default group size, about half of the weights would
    # keep their original precision
    "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16": {"bits": 4, "sym": False, "group_size": 64},
    "diffusers/LTX-2.3-Diffusers": {
        "quantization_configs": {
            "transformer": {"bits": 4, "sym": True, "group_size": 32, "weight_only": True},
            "connectors": {"bits": 4, "sym": True, "group_size": 32, "weight_only": True},
            "text_encoder": {"bits": 4, "sym": False, "weight_only": True},
        },
    },
    "Lightricks/LTX-2.5-Diffusers": {
        "quantization_configs": {**_LTX2_5_INT4_CONFIGS, "prompt_enhancer": _LTX2_5_PROMPT_ENHANCER_CONFIG},
    },
}

# The int4 configs used instead of the ones above that need a newer NNCF version than the installed one
_DEFAULT_4BIT_WQ_CONFIGS_FOR_OLDER_NNCF = {
    "Lightricks/LTX-2.5-Diffusers": {
        "quantization_configs": {
            "transformer": {"bits": 4, "sym": True, "group_size": 32, "weight_only": True},
            "connectors": {"bits": 4, "sym": True, "group_size": 32, "weight_only": True},
            "text_encoder": {"bits": 4, "sym": False, "weight_only": True},
        },
    },
}

_DEFAULT_8BIT_WQ_CONFIGS = {
    "Qwen/Qwen2.5-Coder-3B-Instruct": {"bits": 8, "sym": False, "dq_group_size": 128},
    "diffusers/LTX-2.3-Diffusers": {
        "quantization_configs": {
            "transformer": {
                "bits": 8,
                "sym": True,
                "group_size": 32,
                "weight_only": True,
                "ignored_scope": {
                    "patterns": [
                        r".*proj_in.*",  # patchify_proj, audio_patchify_proj
                        r".*proj_out.*",  # proj_out, audio_proj_out
                        r".*time_embed.*",  # adaln_single, audio_adaln_single
                        r".*av_cross_attn_.*",  # av_ca_*_adaln_single
                        r".*prompt_adaln.*",  # prompt_adaln_single, audio_prompt_adaln_single
                    ],
                },
            },
            "connectors": {
                "bits": 8,
                "sym": True,
                "group_size": 32,
                "weight_only": True,
                "ignored_scope": {"patterns": [r".*text_proj_in"]},
            },
            "text_encoder": {"bits": 8, "sym": False, "weight_only": True},
        },
    },
    "Lightricks/LTX-2.5-Diffusers": {
        "quantization_configs": {**_LTX2_5_INT8_CONFIGS, "prompt_enhancer": _LTX2_5_PROMPT_ENHANCER_CONFIG},
    },
}

# The int8 configs used instead of the ones above that need a newer NNCF version than the installed one
_DEFAULT_8BIT_WQ_CONFIGS_FOR_OLDER_NNCF = {
    "diffusers/LTX-2.3-Diffusers": {
        "quantization_configs": {
            "transformer": {"bits": 8, "sym": False, "weight_only": True},
            "text_encoder": {"bits": 8, "sym": False, "weight_only": True},
        },
    },
    "Lightricks/LTX-2.5-Diffusers": {
        "quantization_configs": {
            "transformer": {"bits": 8, "sym": False, "weight_only": True},
            "text_encoder": {"bits": 8, "sym": False, "weight_only": True},
        },
    },
}

# Add configs for model id aliases
# The list below contains pairs of model ids: config for the second model id will be copied from the first model id.
model_id_aliases = [
    ("meta-llama/Meta-Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"),
    ("meta-llama/Meta-Llama-3.1-8B", "meta-llama/Llama-3.1-8B"),
]
for m_id_1, m_id_2 in model_id_aliases:
    _DEFAULT_4BIT_WQ_CONFIGS[m_id_2] = _DEFAULT_4BIT_WQ_CONFIGS[m_id_1]


_DEFAULT_2BIT_WQ_CONFIG = {
    "bits": 2,
    "ratio": 1.0,
    "sym": True,  # only sym is supported
    "group_size": 64,
    "all_layers": None,
    "group_size_fallback": "ignore",
}


_DEFAULT_3BIT_WQ_CONFIG = {
    "bits": 3,
    "ratio": 1.0,
    "sym": True,  # only sym is supported
    "group_size": 64,
    "all_layers": None,
    "group_size_fallback": "ignore",
}


_DEFAULT_4BIT_WQ_CONFIG = {
    "bits": 4,
    "ratio": 1.0,
    "sym": False,
    "group_size": 128,
    "all_layers": None,
    "group_size_fallback": "ignore",
}


# Default configs for int8 full quantization
_DEFAULT_INT8_FQ_CONFIGS = {
    "facebook/sam-vit-base": {
        "quantization_configs": {
            "vision_encoder": {
                "dtype": "int8",
                "dataset": "coco",
                "num_samples": 128,
                "weight_only": False,
            },
        }
    },
    "facebook/sam-vit-large": {
        "quantization_configs": {
            "vision_encoder": {
                "dtype": "int8",
                "dataset": "coco",
                "num_samples": 128,
                "weight_only": False,
            },
        }
    },
    "facebook/sam-vit-huge": {
        "quantization_configs": {
            "vision_encoder": {
                "dtype": "int8",
                "dataset": "coco",
                "num_samples": 128,
                "weight_only": False,
            },
        }
    },
    "google-t5/t5-small": {
        "dtype": "int8",
        "dataset": "wikitext2",
        "num_samples": 300,
        "smooth_quant_alpha": -1,
    },
    "google-t5/t5-large": {
        "dtype": "int8",
        "dataset": "wikitext2",
        "num_samples": 300,
        "smooth_quant_alpha": -1,
    },
    "google-t5/t5-3b": {
        "dtype": "int8",
        "dataset": "wikitext2",
        "num_samples": 300,
        "smooth_quant_alpha": -1,
    },
    "FacebookAI/roberta-large": {
        "dtype": "int8",
        "dataset": "wikitext2",
        "num_samples": 128,
        "smooth_quant_alpha": 0.5,
    },
    "google-bert/bert-base-multilingual-uncased": {
        "dtype": "int8",
        "dataset": "wikitext2",
        "num_samples": 300,
    },
    "openai/clip-vit-base-patch16": {
        "dtype": "int8",
        "dataset": "conceptual_captions",
        "num_samples": 300,
        "smooth_quant_alpha": 0.6,
    },
    "openai/clip-vit-base-patch32": {
        "dtype": "int8",
        "dataset": "conceptual_captions",
        "num_samples": 300,
        "smooth_quant_alpha": 0.6,
    },
    "openai/clip-vit-large-patch14": {
        "dtype": "int8",
        "dataset": "conceptual_captions",
        "num_samples": 300,
        "smooth_quant_alpha": 0.6,
    },
    "hf-tiny-model-private/tiny-random-CLIPModel": {  # For test purposes
        "dtype": "int8",
        "dataset": "conceptual_captions",
        "num_samples": 1,
        "smooth_quant_alpha": 0.9,
    },
}

# Default quantization ignored scope configs. For each model id it is a dict of `{ov_model_name: ignored_scope}`.
# For possible values of `ov_model_name` please take a look at `_ov_model_names` property of corresponding OVModel class.
_DEFAULT_IGNORED_SCOPE_CONFIGS = {
    "Qwen/Qwen3-Embedding-0.6B": {
        "model": {
            "names": [
                "__module.layers.27.mlp.up_proj/aten::linear/MatMul",
                "__module.layers.27.mlp.gate_proj/aten::linear/MatMul",
            ],
            "validate": False,
        },
    },
    "microsoft/speecht5_tts": {
        "decoder": {
            "patterns": [
                "__module.speech_decoder_postnet",
                "__module.speecht5.decoder.prenet",
            ],
        },
    },
    "google/gemma-4-26B-A4B-it": {
        "lm_model": {
            "patterns": [".*router.*"],
        },
    },
    "google/gemma-4-26B-A4B": {
        "lm_model": {
            "patterns": [".*router.*"],
        },
    },
}


def _get_model_id_candidates(model_id_or_path: str) -> List[str]:
    """
    Get possible model id candidates from the given model id or path.
    Returns a list containing `model_id_or_path` itself and possibly the model id extracted from config.json file.
    """
    candidates = [model_id_or_path]

    # Try to extract model_id from config.json
    model_path = Path(model_id_or_path)
    config_path = model_path / "config.json"
    if config_path.exists():
        with config_path.open("r") as config_f:
            config = json.load(config_f)
            original_model_name = config.get("_name_or_path", "")
        if original_model_name:
            candidates.append(original_model_name)

    return candidates


def get_default_quantization_config(
    model_id_or_path: str, weight_format: Optional[str] = None, quant_mode: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Args:
        model_id_or_path (`str`):
            id of the model or path to it.
        weight_format (`str`, *optional*):
            The format of the weights. Currently only "int4" and "int8" values are supported.
        quant_mode (`str`, *optional*):
            The quantization mode. Currently only "int8" value is supported.
    Returns:
        Default quantization config for the given model if found and `None` otherwise. If the installed NNCF version
        does not support the default config, the one registered for older NNCF versions is returned instead, if any.
    """

    if weight_format is None and quant_mode is None:
        raise ValueError("Either `weight_format` or `quant_mode` must be provided.")

    configs_for_older_nncf = {}
    if weight_format == "int2":
        default_configs_dict = _DEFAULT_2BIT_WQ_CONFIGS
    elif weight_format == "int3":
        default_configs_dict = _DEFAULT_3BIT_WQ_CONFIGS
    elif weight_format == "int4":
        default_configs_dict = _DEFAULT_4BIT_WQ_CONFIGS
        configs_for_older_nncf = _DEFAULT_4BIT_WQ_CONFIGS_FOR_OLDER_NNCF
    elif weight_format == "int8":
        default_configs_dict = _DEFAULT_8BIT_WQ_CONFIGS
        configs_for_older_nncf = _DEFAULT_8BIT_WQ_CONFIGS_FOR_OLDER_NNCF
    elif quant_mode == "int8":
        default_configs_dict = _DEFAULT_INT8_FQ_CONFIGS
    else:
        return None

    config = _find_model_config(model_id_or_path, default_configs_dict)
    missing_nncf_version = _get_missing_nncf_version(config)
    if missing_nncf_version is not None:
        logger.warning(
            f"The default {weight_format or quant_mode} config of {model_id_or_path} needs "
            f"nncf>={missing_nncf_version}, so it is replaced with one that the installed nncf version supports, "
            "which may keep less of the model quality. Please install the latest nncf version, e.g. with "
            "`pip install -U nncf`."
        )
        config = _find_model_config(model_id_or_path, configs_for_older_nncf)
    return config


def _find_model_config(model_id_or_path: str, default_configs_dict: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Returns the config of the given model in `default_configs_dict` if found and `None` otherwise.
    """
    # Check if the model_id_or_path is in the default configs
    model_id_candidates = _get_model_id_candidates(model_id_or_path)
    for model_id in model_id_candidates:
        if model_id in default_configs_dict:
            return default_configs_dict[model_id]

    # Try to match by folder name
    model_path = Path(model_id_or_path)
    for model_id, config in default_configs_dict.items():
        short_id = model_id.split("/")[-1]
        if model_path.name == short_id:
            return config

    return None


def _get_missing_nncf_version(quantization_config: Optional[Dict[str, Any]]) -> Optional[str]:
    """
    Returns the NNCF version that the given quantization config needs if the installed NNCF version is older, and
    `None` otherwise. So far, only group-wise int8 weight compression and scoped configs need a newer NNCF version:
    NNCF supports both since 3.5.0.
    """
    if quantization_config is None:
        return None

    if "quantization_configs" in quantization_config:  # a config per submodel
        # A submodel can hold several OpenVINO models with a config each, e.g. the prompt enhancer of LTX-2.5
        configs = list(quantization_config["quantization_configs"].values())
        if quantization_config.get("default_config") is not None:
            configs.append(quantization_config["default_config"])
        return next(filter(None, map(_get_missing_nncf_version, configs)), None)

    # The data type of the weights is given either by `dtype` or by `bits`, which is 8 by default
    is_int8 = (quantization_config.get("dtype") or f"int{quantization_config.get('bits', 8)}") == "int8"
    is_group_wise_int8 = is_int8 and quantization_config.get("group_size") not in (None, -1)
    # Only the release counts: a development build of NNCF 3.5.0 (3.5.0.dev0+<commit>) supports these only if it
    # includes the commits that added them, which its version does not tell
    if (is_group_wise_int8 or quantization_config.get("scoped_configs")) and not is_nncf_version(">=", "3.5.0"):
        return "3.5.0"
    return None


def _merge_ignored_scopes(
    ignored_scope_1: Union[Dict[str, List[str]], None], ignored_scope_2: Union[Dict[str, List[str]], None]
) -> Dict[str, List[str]]:
    """
    Merges two ignored scopes represented as dictionaries. If a key exists in both dictionaries, the corresponding lists
    are merged and duplicates are removed.
    Args:
        ignored_scope_1 (`dict` or `None`):
            The first ignored scope dictionary.
        ignored_scope_2 (`dict` or `None`):
            The second ignored scope dictionary.
    Returns:
        Merged ignored scope dictionary.
    """
    if ignored_scope_1 is None:
        return copy.deepcopy(ignored_scope_2) if ignored_scope_2 is not None else None
    if ignored_scope_2 is None:
        return copy.deepcopy(ignored_scope_1)
    merged_ignored_scope = {}
    for key in set(ignored_scope_1) | set(ignored_scope_2):
        merged_ignored_scope[key] = list(set(ignored_scope_1.get(key, []) + ignored_scope_2.get(key, [])))
    return merged_ignored_scope


def _apply_default_ignored_scope_config(
    model_id_or_path: str, quantization_config: "OVPipelineQuantizationConfig"
) -> "OVPipelineQuantizationConfig":
    """
    Applies default ignored scope configuration to the given quantization configuration based on the model ID or path.
    Args:
        model_id_or_path (`str`):
            id of the model or path to it.
        quantization_config (`OVPipelineQuantizationConfig`):
            The quantization configuration to which the default ignored scope will be applied.
    Returns:
        Updated quantization configuration with the default ignored scope applied.
    """
    if not isinstance(quantization_config, OVPipelineQuantizationConfig):
        raise ValueError(
            "`_apply_default_ignored_scope_config` function expects `OVPipelineQuantizationConfig` instance as "
            f"`quantization_config` argument, but got: {type(quantization_config)}"
        )
    quantization_config_copy = None
    model_id_candidates = _get_model_id_candidates(model_id_or_path)
    for model_id in model_id_candidates:
        default_ignored_scopes_per_model = _DEFAULT_IGNORED_SCOPE_CONFIGS.get(model_id)
        if not default_ignored_scopes_per_model:
            continue
        quantization_config_copy = quantization_config.clone()
        for ov_model_name, default_ignored_scope in default_ignored_scopes_per_model.items():
            q_config = quantization_config_copy.quantization_configs.get(
                ov_model_name, quantization_config_copy.default_config
            )
            if not q_config:
                raise RuntimeError(
                    "Can't apply default quantization config because corresponding model quantization config is missing."
                )
            if ov_model_name not in quantization_config_copy.quantization_configs:
                # If submodel quantization config is not explicitly defined, clone and modify the default one
                q_config = q_config.clone()
                quantization_config_copy.quantization_configs[ov_model_name] = q_config

            merged_ignored_scope = _merge_ignored_scopes(q_config.ignored_scope, default_ignored_scope)
            q_config.ignored_scope = merged_ignored_scope
    return quantization_config_copy or quantization_config


def _get_compression_mode(
    sym: bool, bits: Optional[int] = None, dtype: Optional[str] = None
) -> "nncf.CompressWeightsMode":
    """
    Converts weight compression parameters to `nncf.CompressWeightsMode`.
    """
    if dtype is None and bits is None:
        raise ValueError("Either `dtype` or `bits` must be provided to determine the weight compression mode.")
    mode = dtype or f"int{bits}"
    if mode.startswith("int"):
        mode += "_sym" if sym else "_asym"
    # Codebook is not supported by scopedconfig.
    if mode == "cb4" and is_nncf_version("<=", "2.19"):
        mode = "cb4_f8e4m3"
    if mode == "mxfp8":
        mode = "mxfp8_e4m3"
    return nncf.CompressWeightsMode(mode)


def _get_scoped_config_instances(scoped_configs: Optional[List[dict]]) -> Optional[List["nncf.ScopedConfig"]]:
    """
    Converts scoped configs to `nncf.ScopedConfig` instances for `nncf.compress_weights()` call.
    """
    if scoped_configs is None:
        return None
    instances = []
    for scoped_config in scoped_configs:
        scoped_config = dict(scoped_config)
        bits = scoped_config.pop("bits", 8)
        sym = scoped_config.pop("sym", False)
        mode = _get_compression_mode(sym, bits=bits)
        instances.append(nncf.ScopedConfig(**scoped_config, mode=mode))
    return instances


def _validate_scoped_configs(scoped_configs: Optional[List[dict]]):
    if scoped_configs is None:
        return
    if not hasattr(nncf, "ScopedConfig"):
        raise ImportError(
            "The `scoped_configs` parameter requires a newer NNCF version with `nncf.ScopedConfig` support. "
            "Please update NNCF."
        )
    if not isinstance(scoped_configs, list) or not all(isinstance(config, dict) for config in scoped_configs):
        raise ValueError(f"`scoped_configs` is expected to be a list of dicts, but found: {scoped_configs}")
    for scoped_config in scoped_configs:
        bits = scoped_config.get("bits", 8)
        if bits not in [2, 3, 4, 8]:
            raise ValueError(f"Only support quantization to [2,3,4,8] bits but found {bits}")
        group_size = scoped_config.get("group_size")
        if group_size is not None and group_size != -1 and group_size <= 0:
            raise ValueError(f"`group_size` must be greater than 0 or equal to -1, but found {group_size}")
    try:
        _get_scoped_config_instances(scoped_configs)
    except Exception as e:
        raise ValueError(
            f"Can't create `nncf.ScopedConfig` objects from the provided scoped configs: {scoped_configs}.\n{e}"
        )


@dataclass
class OVQuantizationConfigBase(QuantizationConfigMixin):
    """
    Base configuration class for quantization parameters
    """

    quant_method = OVQuantizationMethod.DEFAULT

    def __init__(
        self,
        ignored_scope: Optional[Union[dict, "nncf.IgnoredScope"]] = None,
        num_samples: Optional[int] = None,
        dataset: Optional[Union[str, List[str]]] = None,
        tokenizer: Optional[str] = None,
        processor: Optional[str] = None,
        **kwargs,
    ):
        """
        Args:
            ignored_scope (`dict` or `nncf.IgnoredScope`, *optional*):
                An ignored scope that defines the list of model nodes to be ignored during quantization. Dictionary
                entries provided via this argument are used to create an instance of `nncf.IgnoredScope` class.
            num_samples (`int`, *optional*):
                The maximum number of samples composing the calibration dataset.
            dataset (`str or List[str]`, *optional*):
                The dataset used for data-aware optimization with NNCF. Can be a dataset name (e.g., 'wikitext2')
                or a string with options (e.g., 'wikitext2:seq_len=128'). The only currently supported option is `seq_len`
                which represents a length of an input sample sequence (sentence).
            tokenizer (`str`, *optional*):
                The tokenizer used to process the dataset.
            processor (`str`, *optional*):
                A transformers processor used to process the dataset inputs.
        """
        self.num_samples = num_samples

        # Handle dataset_kwargs from deserialization
        self._dataset_kwargs = kwargs.pop("_dataset_kwargs", {})

        if not self._dataset_kwargs and isinstance(dataset, str) and ":" in dataset:
            # Parse dataset with options: "dataset_name:key1=value1,key2=value2"
            parts = dataset.split(":", 1)
            self.dataset = parts[0]
            options_str = parts[1]

            for option in options_str.split(","):
                option = option.strip()
                if not option:
                    continue
                if "=" not in option:
                    raise ValueError(
                        f"Malformed dataset option '{option}' in dataset spec '{dataset}'. "
                        f"Expected format: 'key=value'."
                    )
                key, value = option.split("=", 1)
                key = key.strip()
                value = value.strip()

                # Validate and parse known options
                if key == "seq_len":
                    try:
                        self._dataset_kwargs[key] = int(value)
                    except ValueError:
                        raise ValueError(
                            f"Invalid value '{value}' for seq_len in dataset spec '{dataset}'. "
                            f"Expected an integer."
                        )
                else:
                    raise ValueError(
                        f"Unsupported dataset option '{key}' in dataset spec '{dataset}'. "
                        f"Only 'seq_len' is supported."
                    )
        else:
            # No options or list-of-str dataset
            self.dataset = dataset

        self.tokenizer = tokenizer
        self.processor = processor
        if isinstance(ignored_scope, nncf.IgnoredScope):
            ignored_scope = ignored_scope.__dict__
        self.ignored_scope = ignored_scope
        self.kwargs = kwargs

    def post_init(self):
        try:
            self.get_ignored_scope_instance()
        except Exception as e:
            raise ValueError(
                f"Can't create an `IgnoredScope` object from the provided ignored scope dict: {self.ignored_scope}.\n{e}"
            )
        if not (self.num_samples is None or isinstance(self.num_samples, int) and self.num_samples > 0):
            raise ValueError(f"`num_samples` is expected to be a positive integer, but found: {self.num_samples}")

    def get_ignored_scope_instance(self) -> "nncf.IgnoredScope":
        if self.ignored_scope is None:
            return nncf.IgnoredScope()
        return nncf.IgnoredScope(**copy.deepcopy(self.ignored_scope))

    def clone(self):
        return copy.deepcopy(self)

    def to_dict(self) -> Dict[str, Any]:
        # Unpack kwargs dict
        result = super().to_dict()
        result = result | result.pop("kwargs", {})
        self._dataclasses_to_dict(result)
        return result

    @staticmethod
    def _dataclasses_to_dict(d: dict):
        """
        Search for dataclasses in the dict and convert them to dicts.
        """
        for k in d:
            v = d[k]
            if isinstance(v, dict):
                OVQuantizationConfigBase._dataclasses_to_dict(v)
            elif dataclasses.is_dataclass(v):
                d[k] = dataclasses.asdict(v)


@dataclass
class OVWeightQuantizationConfig(OVQuantizationConfigBase):
    """
    This is a wrapper class about all possible attributes and features that you can play with a model that has been
    loaded using `optimum-intel` api for weight-only quantization with NNCF. For full model quantization please see
    OVQuantizationConfig.
    Args:
        bits (`int`, defaults to 8):
            The number of bits to quantize to.
        sym (`bool`, defaults to `False`):
            Whether to use symmetric quantization on the weights. Does not affect backup precision symmetricity.
        group_size (`int`, *optional*):
            The group size to use for quantization. Recommended value is 128 and -1 uses per-column quantization.
            8-bit quantization is per-column by default.
        tokenizer (`str`, *optional*):
            The tokenizer used to process the dataset. You can pass either:
                - A string, the *model id* of a predefined tokenizer hosted inside a model repo on huggingface.co.
                    Valid model ids can be located at the root-level, like `bert-base-uncased`, or namespaced under a
                    user or organization name, like `dbmdz/bert-base-german-cased`.
                - A path to a *directory* containing vocabulary files required by the tokenizer, for instance saved
                    using the [`~PreTrainedTokenizer.save_pretrained`] method, e.g., `./my_model_directory/`.
        dataset (`str or List[str]`, *optional*):
            The dataset used for data-aware compression with NNCF. Can be a dataset name (e.g., 'wikitext2'),
            a string with options (e.g., 'wikitext2:seq_len=128') or a list of string-typed dataset elements.
            The only currently supported option is `seq_len` which represents a length of an input sample sequence (sentence).
            - For language models you can provide your own dataset in a list of strings or just use one from the list
                ['auto', 'wikitext2','c4','c4-new']. With 'auto' the dataset will be collected from model's generations.
            - For diffusion models the dataset must be one of ['conceptual_captions',
                'laion/220k-GPT4Vision-captions-from-LIVIS', 'laion/filtered-wit'].
            - For visual language models the dataset must be set to 'textvqa' ('contextual' is deprecated).
            Alternatively, you can provide data objects via `calibration_dataset` argument of `OVQuantizer.quantize()`
            method.
        ratio (`float`, defaults to 1.0):
            The ratio between baseline and backup precisions (e.g. 0.9 means 90% of layers quantized to INT4_ASYM
            and the rest to INT8_ASYM).
            Note: If dataset is provided, and the ratio is less than 1.0, then data-aware mixed precision assignment
            will be applied.
        all_layers (`bool`, *optional*):
            Defines how many layers are compressed to 4-bits while the rest are kept in 8-bit precision.
        sensitivity_metric (`str`, *optional*):
            The sensitivity metric for assigning quantization precision to layers. In order to
            preserve the accuracy of the model, the more sensitive layers receives a higher precision.
        ignored_scope (`dict` or `nncf.IgnoredScope`, *optional*):
            An ignored scope that defines the list of model nodes to be ignored during quantization. Dictionary
            entries provided via this argument are used to create an instance of `nncf.IgnoredScope` class.
        num_samples (`int`, *optional*):
            The maximum number of samples composing the calibration dataset.
        quant_method (`str or OVQuantizationMethod`, defaults of OVQuantizationMethod.DEFAULT):
            Weight compression method to apply. Possible options:
                - "default": default weight quantization will be applied.
                - "awq": compressed weights will be computed according to the Activation-Aware-Quantization (AWQ)
                  method. AWQ improves generation quality of INT4-compressed LLMs. If dataset is provided, a data-aware
                  activation-based version of the algorithm will be executed, which requires additional time. Otherwise,
                  data-free AWQ will be applied which relies on per-column magnitudes of weights instead of activations.
                  Note: it's possible that there will be no matching patterns in the model to apply AWQ, in such case it
                  will be skipped.
                - "hybrid": The hybrid mode involves the quantization of weights in MatMul and Embedding layers, and
                  activations of other layers, facilitating accuracy preservation post-optimization while reducing
                  the model size. Hybrid mode performs well when applied to a UNet model in diffusion pipelines.
        scale_estimation (`bool`, *optional*):
            Indicates whether to apply a scale estimation algorithm that minimizes the L2 error between the original and
            compressed layers. Providing a dataset is required to run scale estimation.
        dtype (`str`, *optional*):
            Data type weights are compressed to. Possible values: ['int2', 'int3', 'int4', 'int8', 'mxfp4', 'nf4', 'cb4', 'mxfp8'].
            Option 'cb4' represents a codebook with 16 fixed fp8 values in E4M3 format. Option 'mxfp8' uses the MX-compliant FP8 format,
            where E4M3 values share an E8M0 scale within groups of 32 elements.
        qptq (`bool`, *optional*):
            Whether to apply GPTQ algorithm. GPTQ optimizes compressed weights in a layer-wise fashion to minimize the
            difference between activations of a compressed and original layer. Dataset is required to run GPTQ.
        processor (`str`, *optional*):
            A transformers processor used to process inputs for multi-modal models. You can pass either:
                - A string, the *model id* of a predefined processor hosted inside a model repo on huggingface.co.
                - A path to a *directory* containing files required by the processor, for instance saved
                    using the [`~AutoProcessor.save_pretrained`] method, e.g., `./my_model_directory/`.
        lora_correction (`bool`, *optional*):
            If True, apply LoRA Correction algorithm. When enabled, this algorithm introduces low-rank adaptation
            layers in the model that can recover accuracy after weight compression at some cost of inference latency.
            It calculates low-rank matrices via singular value decomposition (SVD) on the difference between the
            original and quantized weights. These matrices are iteratively refined by solving a system of linear
            equations to improve accuracy.
        backup_precision (`str`, defaults to None):
            Defines a backup precision for mixed-precision weight compression.
            - "none" stands for original floating-point precision of the model weights, in this case weights are
                retained in their original precision without any quantization.
            - "int8_sym" stands for 8-bit integer symmetric quantization without zero point.
            - "int8_asym" stands for 8-bit integer asymmetric quantization with zero points per each quantization group.
        statistics_path (`str`, *optional*):
            Directory path to dump/load data-aware statistics. This is useful when running data-aware quantization
            multiple times on the same model and dataset to avoid recomputing statistics.
            Please note that the statistics depend on the dataset, so if you change the dataset, you should also change
            the statistics path to avoid confusion.
        group_size_fallback (`str`, *optional*):
            Defines the behavior when the specified group size is not compatible with the weight shape. Possible values:
            - "error": raises an error if the group size is not compatible with the weight shape;
            - "ignore": skips quantization for the layers where the group size is not compatible with the weight shape (default);
            - "adjust": automatically adjusts the group size to the maximum compatible value for each weight tensor,
                if there is no valid value greater than or equal to 32, then the node is quantized to the backup precision
                which is int8_asym by default.
        dq_group_size (`int`, *optional*):
            Group size to be used for dynamic quantization of activations. Applied by setting
            "DYNAMIC_QUANTIZATION_GROUP_SIZE" runtime info value in the OpenVINO model IR. If not explicitly set,
            dynamic quantization of activations may still be applied by OpenVINO runtime. Value 0 disables dynamic
            quantization of activations.
        scoped_configs (`List[dict]`, *optional*):
            A list of weight compression configurations, each applied to a portion of the model. Every entry is a
            dict with the following keys:
            - "names", "patterns", "types", "subgraphs", "validate": define the nodes the configuration is applied
                to, same as the keys of an `ignored_scope` dict.
            - "bits" (`int`, defaults to 8): the number of bits to quantize to.
            - "sym" (`bool`, defaults to `False`): whether to use symmetric quantization.
            - "group_size" (`int`, *optional*): the group size to use for quantization, -1 uses per-column
                quantization. If not set, the default group size for the given bits is used.
            A scoped configuration overrides the precision assigned to the matched layers by `ratio`,
            `ignored_scope`, `all_layers` and `backup_precision`. If several scoped configurations match the same
            layer, the last one in the list is applied. Requires NNCF with `nncf.ScopedConfig` support.
            Example: `[{"patterns": [".*self_attn.*"], "bits": 8, "sym": False, "group_size": -1}]`.
        kwargs: Additional parameters for nncf.compress_weights() call.
    """

    def __init__(
        self,
        bits: int = 8,
        sym: bool = False,
        group_size: Optional[int] = None,
        tokenizer: Optional[str] = None,
        dataset: Optional[Union[str, List[str]]] = None,
        ratio: float = 1.0,
        all_layers: Optional[bool] = None,
        sensitivity_metric: Optional[str] = None,
        ignored_scope: Optional[Union[dict, "nncf.IgnoredScope"]] = None,
        num_samples: Optional[int] = None,
        quant_method: Union[str, OVQuantizationMethod] = OVQuantizationMethod.DEFAULT,
        scale_estimation: bool = None,
        dtype: Optional[str] = None,
        gptq: bool = None,
        processor: Optional[str] = None,
        lora_correction: bool = None,
        backup_precision: Optional[str] = None,
        statistics_path: Optional[str] = None,
        group_size_fallback: Optional[str] = "ignore",
        dq_group_size: Optional[int] = None,
        scoped_configs: Optional[List[dict]] = None,
        **kwargs,
    ):
        weight_format = kwargs.pop("weight_format", None)
        if weight_format is not None:
            logger.warning(
                "The `weight_format` parameter is deprecated and will be removed in optimum-intel v1.24.0. "
                "Please use `dtype` instead."
            )
            dtype = weight_format
        super().__init__(
            ignored_scope=ignored_scope,
            num_samples=num_samples,
            dataset=dataset,
            tokenizer=tokenizer,
            processor=processor,
            **kwargs,
        )
        self.bits = bits
        self.sym = sym
        self.group_size = group_size
        self.ratio = ratio
        self.all_layers = all_layers
        self.sensitivity_metric = sensitivity_metric
        self.quant_method = OVQuantizationMethod(quant_method) if isinstance(quant_method, str) else quant_method
        self.scale_estimation = scale_estimation
        self.gptq = gptq
        self.lora_correction = lora_correction
        self.backup_precision = backup_precision
        self.dtype = dtype
        self.statistics_path = statistics_path
        self.group_size_fallback = group_size_fallback
        self.dq_group_size = dq_group_size
        self.scoped_configs = scoped_configs
        self.post_init()

    def post_init(self):
        r"""
        Safety checker that arguments are correct
        """
        super().post_init()
        _validate_scoped_configs(self.scoped_configs)
        if not (0 <= self.ratio <= 1):
            raise ValueError("`ratio` must between 0 and 1.")
        if self.group_size is not None and self.group_size != -1 and self.group_size <= 0:
            raise ValueError("`group_size` must be greater than 0 or equal to -1")
        if self.dq_group_size is not None and self.dq_group_size < 0:
            raise ValueError(f"`dq_group_size` must not be less than 0, but found {self.dq_group_size}")
        if not (self.dataset is None or isinstance(self.dataset, (str, list))):
            raise ValueError(
                f"Dataset must be a instance of either string or list of strings, but found {type(self.dataset)}. "
                f"If you wish to provide a custom dataset, please use the `OVQuantizer` instead."
            )
        if self.dataset is not None and isinstance(self.dataset, str):
            visual_lm_datasets = set(PREDEFINED_VISUAL_LM_DATASETS.keys())
            stable_diffusion_datasets = set(PREDEFINED_SD_DATASETS.keys())
            language_datasets = set(PREDEFINED_LANGUAGE_DATASETS.keys())
            sam_datasets = set(PREDEFINED_SAM_DATASETS.keys())
            if (
                self.dataset
                not in PREDEFINED_CAUSAL_LANGUAGE_DATASETS
                | language_datasets
                | visual_lm_datasets
                | stable_diffusion_datasets
                | sam_datasets
            ):
                raise ValueError(
                    "You have entered a string value for dataset. You can only choose between "
                    f"{language_datasets} for text feature extraction models, "
                    f"{sam_datasets} for SegmentAnything models, "
                    f"{PREDEFINED_CAUSAL_LANGUAGE_DATASETS} for LLMs, {visual_lm_datasets} for visual LLMs or "
                    f"{stable_diffusion_datasets} for diffusion models, but we found {self.dataset}."
                )

        if self.dataset is not None and not (
            self.quant_method in [OVQuantizationMethod.AWQ, OVQuantizationMethod.HYBRID]
            or self.scale_estimation
            or self.gptq
            or self.lora_correction
            or (self.ratio < 1.0 and self.sensitivity_metric != nncf.SensitivityMetric.WEIGHT_QUANTIZATION_ERROR)
        ):
            logger.warning(
                "The provided dataset won't have any effect on the resulting compressed model because no data-aware "
                "quantization algorithm is selected and compression ratio is 1.0."
            )

        if self.dtype in ["int2", "int3", "int4", "int8"]:
            bits = {"int2": 2, "int3": 3, "int4": 4, "int8": 8}[self.dtype]

            if self.bits is not None and self.bits != bits:
                logger.warning(
                    f"Overriding `bits` parameter to the value `bits`={bits} to match the given {self.dtype} `dtype`."
                )
            self.bits = bits

        if self.bits not in [2, 3, 4, 8]:
            raise ValueError(f"Only support quantization to [2,3,4,8] bits but found {self.bits}")

        if self.bits == 8 and self.dtype:
            if self.ratio != 1:
                raise ValueError(
                    f"For 8-bit quantization, `ratio` is expected to be set to 1.0, but was set to {self.ratio}"
                )
            if self.all_layers:
                raise ValueError("The `all_layers` parameter is not supported for 8-bit quantization")
            if self.sensitivity_metric:
                raise ValueError("The `sensitivity_metric` parameter is not supported for 8-bit quantization")
            if self.quant_method == OVQuantizationMethod.AWQ:
                raise ValueError(
                    "The AWQ algorithm is not supported for 8-bit quantization and got `quant_method='awq'`, please update accordingly"
                )
            if self.scale_estimation:
                raise ValueError(
                    "The Scale Estimation algorithm is not supported for 8-bit quantization and got `scale_estimation=True`, please set `scale_estimation=False`"
                )
            if self.gptq:
                raise ValueError(
                    "The GPTQ algorithm is not supported for 8-bit quantization and got `gptq=True`, please set `gptq=False`"
                )
            if self.lora_correction:
                raise ValueError(
                    "The LoRA Correction algorithm is not supported for 8-bit quantization and got `lora_correction=True`, please set `lora_correction=False`"
                )
            if self.backup_precision is not None:
                raise ValueError(
                    f"The `backup_precision` parameter is not supported for 8-bit quantization and got "
                    f"`backup_precision={self.backup_precision}`, please set `backup_precision=None`"
                )

        if self.backup_precision is not None and self.backup_precision not in ["none", "int8_sym", "int8_asym"]:
            raise ValueError(
                f"`backup_precision` parameter must be on of the following: ['none', 'int8_sym', 'int8_asym'], but found{self.backup_precision}"
            )

        if self.tokenizer is not None and not isinstance(self.tokenizer, str):
            raise ValueError(f"Tokenizer is expected to be a string, but found {self.tokenizer}")

        if self.processor is not None and not isinstance(self.processor, str):
            raise ValueError(f"Processor is expected to be a string, but found {self.processor}")

        if self.dtype is None:
            self.dtype = {2: "int2", 3: "int3", 4: "int4", 8: "int8"}[self.bits]

        if self.dtype not in ["int2", "int3", "int4", "int8", "mxfp4", "nf4", "cb4", "mxfp8"]:
            raise ValueError(
                "Weights quantization data type must be one of the following: "
                f"['int2', 'int3', 'int4', 'int8', 'mxfp4', 'nf4', 'cb4', 'mxfp8'], but found: {self.dtype}."
            )

        if self.dtype == "mxfp8" and self.bits != 8:
            raise ValueError(
                f"When applying weight compression with '{self.dtype}' data type, the `bits` parameter must be set to 8, but found {self.bits}"
            )

        if self.dtype in ["mxfp4", "nf4", "cb4"]:
            if self.bits != 4:
                raise ValueError(
                    f"When applying weight compression with '{self.dtype}' data type, the `bits` parameter must be set to 4, but found {self.bits}"
                )
            if self.dtype == "mxfp4":
                if self.quant_method == OVQuantizationMethod.AWQ:
                    raise ValueError("The AWQ algorithm is not supported for 'mxpf4' data type")
                if self.scale_estimation:
                    raise ValueError("The Scale Estimation algorithm is not supported for 'mxpf4' data type")
                if self.gptq:
                    raise ValueError("The GPTQ algorithm is not supported for 'mxfp4' data type")
                if self.lora_correction:
                    raise ValueError("The LoRA Correction algorithm is not supported for 'mxfp4' data type")
        if self.gptq and self.lora_correction:
            raise ValueError("The GPTQ and LoRA Correction algorithms can't be applied simultaneously")

        valid_group_size_fallback_values = [e.value for e in nncf.GroupSizeFallbackMode]
        if self.group_size_fallback not in valid_group_size_fallback_values + [None]:
            raise ValueError(
                f"`group_size_fallback` must be one of the following: {valid_group_size_fallback_values}, "
                f"but found: {self.group_size_fallback}"
            )

    def to_nncf_dict(self) -> Dict[str, Any]:
        """
        Returns a dictionary with the variables that are ready to use for nncf.quantize() call.
        """

        mode = _get_compression_mode(self.sym, bits=self.bits, dtype=self.dtype)

        awq = True if self.quant_method == OVQuantizationMethod.AWQ else None
        sensitivity_metric = nncf.SensitivityMetric(self.sensitivity_metric) if self.sensitivity_metric else None
        backup_mode = nncf.BackupMode(self.backup_precision) if self.backup_precision else None
        kwargs = self.kwargs.copy()
        if self.statistics_path or self.group_size_fallback:
            advanced_parameters = kwargs.get("advanced_parameters", nncf.AdvancedCompressionParameters())
            if self.statistics_path:
                advanced_parameters = dataclasses.replace(advanced_parameters, statistics_path=self.statistics_path)
            if self.group_size_fallback:
                advanced_parameters = dataclasses.replace(
                    advanced_parameters, group_size_fallback_mode=nncf.GroupSizeFallbackMode(self.group_size_fallback)
                )
            kwargs["advanced_parameters"] = advanced_parameters
        if self.scoped_configs is not None:
            kwargs["scoped_configs"] = _get_scoped_config_instances(self.scoped_configs)
        result = {
            "mode": mode,
            "ratio": self.ratio,
            "group_size": self.group_size,
            "ignored_scope": self.get_ignored_scope_instance(),
            "all_layers": self.all_layers,
            "sensitivity_metric": sensitivity_metric,
            "subset_size": self.num_samples or 128,
            "awq": awq,
            "scale_estimation": self.scale_estimation,
            "gptq": self.gptq,
            "lora_correction": self.lora_correction,
            "backup_mode": backup_mode,
            **kwargs,
        }
        return result


@dataclass
class OVQuantizationConfig(OVQuantizationConfigBase):
    def __init__(
        self,
        bits: int = 8,
        sym: bool = False,
        ignored_scope: Optional[Union[dict, "nncf.IgnoredScope"]] = None,
        num_samples: Optional[int] = None,
        model_type: str = "transformer",
        fast_bias_correction: bool = True,
        overflow_fix: str = "disable",
        dataset: Optional[str] = None,
        tokenizer: Optional[str] = None,
        processor: Optional[str] = None,
        smooth_quant_alpha: Optional[float] = None,
        dtype: Optional[str] = "int8",
        **kwargs,
    ):
        """
        Configuration class containing parameters related to model quantization with NNCF. Compared to weight
        compression, during quantization both weights and activations are converted to lower precision.
        For weight-only model quantization please see OVWeightQuantizationConfig.
        Args:
            bits (`int`, defaults to 8):
                The number of bits to quantize to.
            sym (`bool`, defaults to `False`):
                Whether to use symmetric quantization on the activations. Symmetric quantization will be applied on the weights in any case.
            ignored_scope (`dict` or `nncf.IgnoredScope`, *optional*):
                An ignored scope that defines the list of model nodes to be ignored during quantization. Dictionary
                entries provided via this argument are used to create an instance of `nncf.IgnoredScope` class.
            num_samples (`int`, *optional*):
                The maximum number of samples composing the calibration dataset.
            model_type (`str`, defaults to "transformer"):
                Model type is needed to specify additional patterns in the model. Supported only `transformer` now.
            fast_bias_correction (`bool`, defaults to True):
                Whether to apply fast or full bias correction algorithm.
            overflow_fix (`str`, default to "disable"):
                Parameter for controlling overflow fix setting.
            dataset (`str`, *optional*):
                The dataset used for quantization. Can be a dataset name (e.g., 'wikitext2') or a string with options
                (e.g., 'wikitext2:seq_len=128'). The only currently supported option is `seq_len` which represents a
                length of an input sample sequence (sentence). For language models the allowed
                values are ['auto', 'wikitext2','c4','c4-new']. For text-to-speech model quantization the allowed value
                is 'librispeech'.
            tokenizer (`str`, *optional*):
                The tokenizer used to process the dataset. You can pass either:
                    - A string, the *model id* of a predefined tokenizer hosted inside a model repo on huggingface.co.
                        Valid model ids can be located at the root-level, like `bert-base-uncased`, or namespaced under a
                        user or organization name, like `dbmdz/bert-base-german-cased`.
                    - A path to a *directory* containing vocabulary files required by the tokenizer, for instance saved
                        using the [`~PreTrainedTokenizer.save_pretrained`] method, e.g., `./my_model_directory/`.
            processor (`str`, *optional*):
                A transformers processor used to process inputs for multi-modal models. You can pass either:
                    - A string, the *model id* of a predefined processor hosted inside a model repo on huggingface.co.
                    - A path to a *directory* containing files required by the processor, for instance saved
                        using the [`~AutoProcessor.save_pretrained`] method, e.g., `./my_model_directory/`.
            smooth_quant_alpha (`float`, *optional*):
                SmoothQuant alpha parameter that improves the distribution of activations before MatMul layers and
                reduces quantization error.
            dtype (`str`, defaults to "int8"):
                Data type activations are compressed to. Possible values: ['int8', 'f8e4m3', 'f8e5m2'].
            kwargs: Additional parameters for nncf.quantize() call.
        """
        activation_format = kwargs.pop("activation_format", None)
        if activation_format is not None:
            logger.warning(
                "The `activation_format` parameter is deprecated and will be removed in optimum-intel v1.24.0. "
                "Please use `dtype` instead."
            )
            dtype = activation_format
        if kwargs.pop("scoped_configs", None) is not None:
            raise ValueError(
                "`scoped_configs` is a weight compression parameter and is not supported for full quantization. "
                "Please use `OVWeightQuantizationConfig` or `OVMixedQuantizationConfig` instead."
            )
        super().__init__(
            ignored_scope=ignored_scope,
            num_samples=num_samples,
            dataset=dataset,
            tokenizer=tokenizer,
            processor=processor,
            **kwargs,
        )
        self.bits = bits
        self.sym = sym
        self.model_type = model_type
        self.fast_bias_correction = fast_bias_correction
        self.overflow_fix = overflow_fix
        self.smooth_quant_alpha = smooth_quant_alpha
        self.dtype = dtype

        f8_dtypes = ["f8e4m3", "f8e5m2"]
        if self.dtype in f8_dtypes:
            self.sym = True
        self.post_init()

    def post_init(self):
        r"""
        Safety checker that arguments are correct
        """
        super().post_init()

        if self.dataset is not None and isinstance(self.dataset, str):
            speech_to_text_datasets = set(PREDEFINED_SPEECH_TO_TEXT_DATASETS.keys())
            visual_lm_datasets = set(PREDEFINED_VISUAL_LM_DATASETS.keys())
            stable_diffusion_datasets = set(PREDEFINED_SD_DATASETS.keys())
            language_datasets = set(PREDEFINED_LANGUAGE_DATASETS.keys())
            sam_datasets = set(PREDEFINED_SAM_DATASETS.keys())
            if (
                self.dataset
                not in PREDEFINED_CAUSAL_LANGUAGE_DATASETS
                | language_datasets
                | speech_to_text_datasets
                | stable_diffusion_datasets
                | visual_lm_datasets
                | sam_datasets
            ):
                raise ValueError(
                    "You can only choose between the following datasets:"
                    f"{language_datasets} for text feature extraction models, "
                    f"{PREDEFINED_CAUSAL_LANGUAGE_DATASETS} for LLMs, "
                    f"{speech_to_text_datasets} for speech-to-text models, "
                    f"{sam_datasets} for SegmentAnything models, "
                    f"{visual_lm_datasets} for visual LLMs or "
                    f"{stable_diffusion_datasets} for diffusion models, but we found {self.dataset}."
                )

        if self.bits != 8:
            raise ValueError(f"Only support 8-bit for static quantization but found {self.bits}")

        if self.smooth_quant_alpha is not None and (
            self.smooth_quant_alpha != -1 and not (0 <= self.smooth_quant_alpha <= 1)
        ):
            raise ValueError(
                f"SmoothQuant alpha parameter can equal -1 or be in range [0, 1], but found {self.smooth_quant_alpha}"
            )

    def to_nncf_dict(self) -> Dict[str, Any]:
        """
        Returns a dictionary with the variables that are ready to use for nncf.compress_weights() call.
        """

        # Merge advanced parameters from kwargs if they were provided
        kwargs_copy = copy.deepcopy(self.kwargs)
        advanced_parameters = kwargs_copy.pop("advanced_parameters", nncf.AdvancedQuantizationParameters())
        advanced_parameters.overflow_fix = nncf.OverflowFix(self.overflow_fix)
        if self.smooth_quant_alpha:
            advanced_parameters.smooth_quant_alphas.matmul = self.smooth_quant_alpha

        mode_map = {"f8e4m3": "fp8_e4m3", "f8e5m2": "fp8_e5m2"}
        mode = mode_map.get(self.dtype)

        preset = "performance" if self.sym else "mixed"
        preset = nncf.QuantizationPreset(preset)
        model_type = nncf.ModelType(self.model_type)

        return {
            "mode": mode,
            "preset": preset,
            "subset_size": self.num_samples or 128,
            "fast_bias_correction": self.fast_bias_correction,
            "model_type": model_type,
            "ignored_scope": self.get_ignored_scope_instance(),
            "advanced_parameters": advanced_parameters,
            **kwargs_copy,
        }


class OVConfig(BaseConfig):
    CONFIG_NAME = "openvino_config.json"
    FULL_CONFIGURATION_FILE = "openvino_config.json"

    def __init__(
        self,
        input_info: Optional[List] = None,
        save_onnx_model: bool = False,
        quantization_config: Optional[Union[dict, OVQuantizationConfigBase]] = None,
        dtype: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        self.input_info = input_info
        self.save_onnx_model = save_onnx_model
        self.optimum_version = kwargs.pop("optimum_version", None)
        if isinstance(quantization_config, dict):
            quantization_config = _quantization_config_from_dict(quantization_config)
        self.quantization_config = quantization_config
        if self.quantization_config is not None:
            self.dtype = self._get_dtype(self.quantization_config)
        else:
            self.dtype = dtype

    def add_input_info(self, model_inputs: Dict, force_batch_one: bool = False):
        self.input_info = [
            {
                "sample_size": [1] + list(value.shape[1:]) if force_batch_one else list(value.shape),
                "type": "long" if value.dtype is torch.int64 else "float",
                "keyword": name,
            }
            for name, value in model_inputs.items()
        ]

    def _to_dict_safe(self, to_diff_dict: bool = False) -> Dict[str, Any]:
        class ConfigStub:
            def to_dict(self):
                return None

            def to_diff_dict(self):
                return None

        if self.quantization_config is None:
            # Parent to_dict() implementation does not support quantization_config being None
            self_copy = copy.deepcopy(self)
            self_copy.quantization_config = ConfigStub()
            result = self_copy.to_diff_dict() if to_diff_dict else self_copy.to_dict()
        else:
            result = super().to_diff_dict() if to_diff_dict else super().to_dict()
        return result

    @staticmethod
    def _get_dtype(quantization_config):
        if isinstance(quantization_config, (OVWeightQuantizationConfig, OVQuantizationConfig)):
            dtype = quantization_config.dtype
        elif isinstance(quantization_config, OVMixedQuantizationConfig):
            wc_dtype = quantization_config.weight_quantization_config.dtype
            q_dtype = quantization_config.full_quantization_config.dtype
            dtype = f"{wc_dtype}_{q_dtype}"
        elif isinstance(quantization_config, OVPipelineQuantizationConfig):
            dtypes = [OVConfig._get_dtype(config) for config in quantization_config.quantization_configs.values()]
            dtype = "_".join(dtypes)
        elif isinstance(quantization_config, _GPTOSSQuantizationConfig):
            dtype = "int4"
        elif isinstance(quantization_config, _TwoStageQuantizationConfig):
            dtype = quantization_config.first_stage.dtype
        else:
            raise ValueError(f"Unsupported type of quantization config: {type(quantization_config)}")
        return dtype

    def to_dict(self) -> Dict[str, Any]:
        return self._to_dict_safe(to_diff_dict=False)

    def to_diff_dict(self) -> Dict[str, Any]:
        return self._to_dict_safe(to_diff_dict=True)


class OVMixedQuantizationConfig(OVQuantizationConfigBase):
    def __init__(
        self,
        weight_quantization_config: Union[OVWeightQuantizationConfig, dict],
        full_quantization_config: Union[OVQuantizationConfig, dict],
        ignored_scope: Optional[Union[dict, "nncf.IgnoredScope"]] = None,
        num_samples: Optional[int] = None,
        dataset: Optional[Union[str, List[str]]] = None,
        tokenizer: Optional[str] = None,
        processor: Optional[str] = None,
        **kwargs,
    ):
        """
        Configuration class for mixed quantization where we separately quantize:
            (1) weights of weighted layers to the precision given in the `weight_quantization_config`, and
            (2) weights and activations of other possible layers; precision is given in the `full_quantization_config`.

        By default, weights of all weighted layers are quantized in the first step. In the second step activations of
        weighted and non-weighted layers are quantized. If some layers are instructed to be ignored in the first step
        with `weight_quantization_config.ignored_scope` parameter, both weights and activations of these layers are
        quantized to the precision given in the `full_quantization_config`.

        Args:
            weight_quantization_config (`OVWeightQuantizationConfig` or `dict`):
                Configuration related to weight quantization.
            full_quantization_config (`OVQuantizationConfig` or `dict`):
                Configuration related to full quantization.
            ignored_scope (`dict` or `nncf.IgnoredScope`, *optional*):
                An ignored scope that defines the list of model nodes to be ignored during quantization. Dictionary
                entries provided via this argument are used to create an instance of `nncf.IgnoredScope` class.
                Ignored scope provided here will be used for both weight and full quantization steps.
            num_samples (`int`, *optional*):
                The maximum number of samples composing the calibration dataset.
            dataset (`str or List[str]`, *optional*):
                The dataset used for data-aware optimization with NNCF. Can be a dataset name (e.g., 'wikitext2')
                or a string with options (e.g., 'wikitext2:seq_len=128'). The only currently supported option is `seq_len`
                which represents a length of an input sample sequence (sentence).
            tokenizer (`str`, *optional*):
                The tokenizer used to process the dataset.
            processor (`str`, *optional*):
                A transformers processor used to process the dataset inputs.
            **kwargs:
        """
        self.weight_quantization_config = self._initialize_quantization_config(
            weight_quantization_config, OVWeightQuantizationConfig
        )
        wqc = self.weight_quantization_config

        self.full_quantization_config = self._initialize_quantization_config(
            full_quantization_config, OVQuantizationConfig
        )
        fqc = self.full_quantization_config

        if fqc.dtype in ["f8e4m3", "f8e5m2"] and wqc.backup_precision is None:
            # Here we simulate FP8 backup weight compression precision through full quantization: during weight
            # compression step some weighted layers are kept in original precision and later are compressed to FP8
            # during full precision quantization step.
            # The issue with current approach is that if one provides an ignored scope for the full quantization step,
            # then the weights of the layers under this ignored scope won't be compressed to FP8.
            # TODO: remove once there is support for FP8 weight compression in NNCF
            wqc.backup_precision = "none"

        # Pull dataset-related parameters from child configs
        num_samples = max((num_samples or 0, wqc.num_samples or 0, fqc.num_samples or 0)) or None
        dataset = dataset or wqc.dataset or fqc.dataset
        tokenizer = tokenizer or wqc.tokenizer or fqc.tokenizer
        processor = processor or wqc.processor or fqc.processor
        dataset_kwargs = kwargs.get("_dataset_kwargs", {}) or wqc._dataset_kwargs or fqc._dataset_kwargs
        if dataset_kwargs:
            kwargs["_dataset_kwargs"] = dataset_kwargs
        if kwargs.pop("scoped_configs", None) is not None:
            raise ValueError(
                "`scoped_configs` is a weight compression parameter and is not supported for mixed quantization "
                "config. Please provide it in `weight_quantization_config` instead."
            )
        super().__init__(
            ignored_scope=ignored_scope,
            num_samples=num_samples,
            dataset=dataset,
            tokenizer=tokenizer,
            processor=processor,
            **kwargs,
        )

        self.post_init()

    def post_init(self):
        super().post_init()

    @staticmethod
    def _initialize_quantization_config(
        config: Union[dict, OVWeightQuantizationConfig, OVQuantizationConfig],
        config_type: Type[Union[OVWeightQuantizationConfig, OVQuantizationConfig]],
    ):
        if isinstance(config, dict):
            return config_type.from_dict(config)
        elif isinstance(config, config_type):
            return config.clone()
        else:
            raise ValueError(
                f"Unsupported type of quantization config. Expected either a dictionary or an instance of "
                f"{config_type}, but found: {type(config)}."
            )

    def to_dict(self):
        result = super().to_dict()
        result["weight_quantization_config"] = self.weight_quantization_config.to_dict()
        result["full_quantization_config"] = self.full_quantization_config.to_dict()
        return result


class OVPipelineQuantizationConfig(OVQuantizationConfigBase):
    def __init__(
        self,
        quantization_configs: Dict[str, Union[Dict, OVQuantizationConfigBase]],
        default_config: Optional[Union[Dict, OVQuantizationConfigBase]] = None,
        num_samples: Optional[int] = None,
        dataset: Optional[Union[str, List[str]]] = None,
        tokenizer: Optional[str] = None,
        processor: Optional[str] = None,
        **kwargs,
    ):
        """
        Configuration class for quantization of multimodel pipelines.
        For each OpenVINO model in the pipeline, a separate quantization config can be provided. If the config is not
        provided for a model, it won't be quantized.

        Args:
            quantization_configs (Dict[str, Union[Dict, OVQuantizationConfigBase]]):
                A dictionary where keys are OpenVINO model names and values are either dictionaries or instances of
                `OVQuantizationConfigBase` containing quantization configurations for each OV model in the pipeline.
            default_config (Optional[Union[Dict, OVQuantizationConfigBase]]):
                A default quantization configuration that will be applied to all OV models that do not have a
                specific configuration provided in `quantization_configs`.
            num_samples (Optional[int]):
                The maximum number of samples composing the calibration dataset. Defaults to None.
            dataset (Optional[Union[str, List[str]]]):
                The dataset used for data-aware optimization with NNCF. Can be a dataset name (e.g., 'wikitext2'),
                a string with options (e.g., 'wikitext2:seq_len=128'), or a list of strings. The only currently supported
                option is `seq_len` which represents a length of an input sample sequence (sentence). Defaults to None.
            tokenizer (Optional[str]):
                The tokenizer used to process the dataset. Can be a model ID or a path to a directory containing
                tokenizer files. Defaults to None.
            processor (Optional[str]):
                A transformers processor used to process the dataset inputs. Can be a model ID or a path to a
                directory containing processor files. Defaults to None.
            **kwargs:
                Additional parameters for the configuration.
        """

        def or_op(a, b):
            return a or b

        if kwargs.pop("ignored_scope", None) is not None:
            logger.warning(
                "`ignored_scope` parameter is not supported for pipeline quantization. It will be ignored. "
                "Please use `ignored_scope` parameter in the model configs instead."
            )
        if kwargs.pop("scoped_configs", None) is not None:
            logger.warning(
                "`scoped_configs` parameter is not supported for pipeline quantization. It will be ignored. "
                "Please use `scoped_configs` parameter in the model configs instead."
            )

        quantization_configs = copy.deepcopy(quantization_configs)
        for ov_model_name, ov_model_config in quantization_configs.items():
            if isinstance(ov_model_config, dict):
                quantization_configs[ov_model_name] = _quantization_config_from_dict(ov_model_config)
        if default_config is not None and isinstance(default_config, dict):
            default_config = _quantization_config_from_dict(default_config)

        # Pull dataset-related parameters from child configs
        configs = quantization_configs.values()
        if default_config is not None:
            configs = tuple(configs) + (default_config,)
        num_samples = max((num_samples or 0, *(config.num_samples or 0 for config in configs))) or None
        dataset = reduce(or_op, (dataset, *(config.dataset for config in configs)))
        tokenizer = reduce(or_op, (tokenizer, *(config.tokenizer for config in configs)))
        processor = reduce(or_op, (processor, *(config.processor for config in configs)))
        dataset_kwargs = reduce(
            or_op, (kwargs.get("_dataset_kwargs", {}), *(config._dataset_kwargs for config in configs))
        )
        if dataset_kwargs:
            kwargs["_dataset_kwargs"] = dataset_kwargs

        super().__init__(
            ignored_scope=None,
            num_samples=num_samples,
            dataset=dataset,
            tokenizer=tokenizer,
            processor=processor,
            **kwargs,
        )
        self.quantization_configs = quantization_configs
        self.default_config = default_config
        self.post_init()

    def to_dict(self) -> Dict[str, Any]:
        result = super().to_dict()
        result["quantization_configs"] = {name: config.to_dict() for name, config in self.quantization_configs.items()}
        return result

    def post_init(self):
        super().post_init()
        for ov_model_config in self.quantization_configs.values():
            ov_model_config.post_init()


class _GPTOSSQuantizationConfig(QuantizationConfigMixin):
    def __init__(
        self,
        quantization_config1: Union[Dict, OVWeightQuantizationConfig],
        quantization_config2: Union[Dict, OVWeightQuantizationConfig],
        **kwargs,
    ):
        """
        Configuration class for GPT-OSS quantization.

        # TODO (nikita.savelyevv): Introduce OVSequentialQuantizationConfig to support this.
        """

        if isinstance(quantization_config1, dict):
            quantization_config1 = OVWeightQuantizationConfig.from_dict(quantization_config1)
        self.quantization_config1 = quantization_config1
        self.quantization_config1.post_init()

        if isinstance(quantization_config2, dict):
            quantization_config2 = OVWeightQuantizationConfig.from_dict(quantization_config2)
        self.quantization_config2 = quantization_config2
        self.quantization_config2.post_init()

    def to_dict(self) -> Dict[str, Any]:
        result = super().to_dict()
        result["quantization_config1"] = self.quantization_config1.to_dict()
        result["quantization_config2"] = self.quantization_config2.to_dict()
        return result


class _TwoStageQuantizationConfig(OVQuantizationConfigBase):
    CONFIG_CLASS = None
    DEFAULT_FIRST_STAGE = None
    DEFAULT_SECOND_STAGE = {"bits": 8, "sym": False, "weight_only": True}

    def __init__(
        self,
        first_stage: Optional[Union[Dict, OVWeightQuantizationConfig]] = None,
        second_stage: Optional[Union[Dict, OVWeightQuantizationConfig]] = None,
        **kwargs,
    ):
        kwargs.pop("config_class", None)
        first_stage = self.DEFAULT_FIRST_STAGE if first_stage is None else first_stage
        second_stage = self.DEFAULT_SECOND_STAGE if second_stage is None else second_stage
        if isinstance(first_stage, dict):
            first_stage = OVWeightQuantizationConfig.from_dict(copy.deepcopy(first_stage))
        if isinstance(second_stage, dict):
            second_stage = OVWeightQuantizationConfig.from_dict(copy.deepcopy(second_stage))
        self.first_stage, self.second_stage = first_stage, second_stage
        # Calibration data related parameters are taken from the first stage
        for field in ("dataset", "num_samples", "tokenizer", "processor", "_dataset_kwargs"):
            kwargs.setdefault(field, getattr(self.first_stage, field))
        super().__init__(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        result = super().to_dict()
        result["config_class"] = self.CONFIG_CLASS
        result["first_stage"] = self.first_stage.to_dict()
        result["second_stage"] = self.second_stage.to_dict()
        return result


class _MiniCPMOCRQuantizationConfig(_TwoStageQuantizationConfig):
    CONFIG_CLASS = "minicpm_ocr"

    # Settings of the two compression passes for the language model of openbmb/MiniCPM-OCR-1.0
    DEFAULT_FIRST_STAGE = {
        "bits": 4,
        "sym": False,
        "group_size": 64,
        "ratio": 1.0,
        "dataset": "textvqa",
        "num_samples": 32,
        "quant_method": OVQuantizationMethod.AWQ,
        "scale_estimation": True,
        # MLP weights are kept in original precision at the first stage and quantized to int8 at the second
        "ignored_scope": {"patterns": [".*mlp\\.(gate_proj|up_proj|down_proj)/.*"]},
    }


class _Qwen4QuantizationConfig(_TwoStageQuantizationConfig):
    CONFIG_CLASS = "qwen4"


def _quantization_config_from_dict(config_dict: Dict[str, Any]) -> OVQuantizationConfigBase:
    """
    Helper function to create a quantization config from a dictionary.
    """

    # Check for OVMixedQuantizationConfig
    if "weight_quantization_config" in config_dict and "full_quantization_config" in config_dict:
        return OVMixedQuantizationConfig.from_dict(config_dict)

    # Check for OVPipelineQuantizationConfig
    if "quantization_configs" in config_dict:
        return OVPipelineQuantizationConfig.from_dict(config_dict)

    for config_cls in _TwoStageQuantizationConfig.__subclasses__():
        if config_dict.get("config_class") == config_cls.CONFIG_CLASS:
            return config_cls.from_dict(config_dict)

    # Check for GPT-OSS quantization config
    if "quantization_config1" in config_dict and "quantization_config2" in config_dict:
        return _GPTOSSQuantizationConfig.from_dict(config_dict)

    # Either OVWeightQuantizationConfig or OVQuantizationConfig
    # Try to detect the type of config based on the keys present in the dictionary
    wq_args = set(inspect.getfullargspec(OVWeightQuantizationConfig.__init__).args)
    fq_args = set(inspect.getfullargspec(OVQuantizationConfig.__init__).args)
    common_args = wq_args & fq_args
    wq_only_args = wq_args - common_args
    fq_only_args = fq_args - common_args
    if any(arg in wq_only_args for arg in config_dict):
        return OVWeightQuantizationConfig.from_dict(config_dict)
    if any(arg in fq_only_args for arg in config_dict):
        return OVQuantizationConfig.from_dict(config_dict)

    # Try to create instances of both configs and check which one is valid
    try:
        wq_config = OVWeightQuantizationConfig.from_dict(config_dict)
    except ValueError as wc_exception:  # noqa: F841
        wq_config = None
    try:
        fq_config = OVQuantizationConfig.from_dict(config_dict)
    except ValueError as fq_exception:  # noqa: F841
        fq_config = None
    if (wq_config is None) != (fq_config is None):
        return wq_config or fq_config
    if wq_config is None and fq_config is None:
        raise ValueError(
            "The provided configuration dictionary does not match the expected structure for either "
            "OVWeightQuantizationConfig or OVQuantizationConfig. "
            f"Exceptions encountered: {wc_exception} \n {fq_exception}"  # noqa: F821
        )

    # Try to determine the type of config based on the `weight_only` parameter
    weight_only = config_dict.get("weight_only", None)
    if weight_only:
        return wq_config
    if weight_only is False:
        return fq_config

    # If everything else fails, default to OVWeightQuantizationConfig
    logger.warning(
        "Can't determine type of OV quantization config. Please specify explicitly whether you intend to "
        "run weight-only quantization or not with `weight_only` parameter. Creating an instance of "
        "OVWeightQuantizationConfig."
    )
    return wq_config
