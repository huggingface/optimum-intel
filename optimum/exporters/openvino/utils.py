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

import inspect
import logging
import os
import re
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from packaging.version import Version
from transformers import AutoImageProcessor, PretrainedConfig, ProcessorMixin
from transformers.utils import is_torch_available

from openvino import Dimension, PartialShape, Symbol
from openvino.utils.types import get_element_type
from optimum.exporters.openvino.base import OpenVINOConfig
from optimum.exporters.tasks import TasksManager
from optimum.intel.utils.import_utils import (
    _transformers_version,
    is_diffusers_available,
    is_safetensors_available,
    is_transformers_version,
)
from optimum.utils.save_utils import maybe_load_preprocessors, maybe_save_preprocessors


if is_torch_available():
    import torch
    import torch.nn as nn
    from transformers.modeling_utils import PreTrainedModel

if is_diffusers_available():
    from diffusers import ModelMixin


logger = logging.getLogger(__name__)


InputInfo = namedtuple("InputInfo", ["name", "shape", "type", "example"])


OV_XML_FILE_NAME = "openvino_model.xml"
_MAX_UNCOMPRESSED_SIZE = 1e9

# Parameter names that LTX-2 stores in fp32 in an otherwise bf16 checkpoint: the AdaLN modulation
# tables, which are the only F32 tensors upstream ships (194 of 3510 in LTX-2.0, 290 of 4186 in
# LTX-2.3) and the source of ~96% of the exported transformer's error against fp32 PyTorch. Used by
# `keep_mixed_precision_parameters` to populate `_keep_in_fp32_modules`, which diffusers matches
# against each dotted component of a parameter name, so these are leaf names rather than prefixes.
# LTX-2.0 has only the first four; a name that is absent simply never matches.
LTX2_FP32_PARAMETERS = (
    "scale_shift_table",
    "audio_scale_shift_table",
    "video_a2v_cross_attn_scale_shift_table",
    "audio_a2v_cross_attn_scale_shift_table",
    "prompt_scale_shift_table",
    "audio_prompt_scale_shift_table",
)


def check_transformers_version_compatibility(config: Union["OpenVINOConfig", type]):
    """
    Raise `ValueError` if the installed transformers version does not satisfy the
    `MIN_TRANSFORMERS_VERSION`/`MAX_TRANSFORMERS_VERSION` bounds declared in the models `OpenVINOConfig`
    """
    config = getattr(config, "func", config)
    min_version = getattr(config, "MIN_TRANSFORMERS_VERSION", None)
    max_version = getattr(config, "MAX_TRANSFORMERS_VERSION", None)
    if min_version is None and max_version is None:
        return

    if isinstance(min_version, Version):
        min_version = min_version.base_version
    if isinstance(max_version, Version):
        max_version = max_version.base_version

    min_ok = min_version is None or not is_transformers_version("<", min_version)
    max_ok = max_version is None or not is_transformers_version(">", max_version)
    if min_ok and max_ok:
        return

    max_version = max_version.replace("99", "*") if max_version is not None else None
    if min_version is not None and max_version is not None:
        requirement = (
            f"transformers=={min_version}"
            if min_version == max_version
            else f"transformers>={min_version},<={max_version}"
        )
    elif min_version is not None:
        requirement = f"transformers>={min_version}"
    else:
        requirement = f"transformers<={max_version}"

    model_type = getattr(config, "model_type", None)
    model_desc = f"the `{model_type}` model" if model_type else "this model"

    raise ValueError(
        f"Exporting {model_desc} to OpenVINO requires `{requirement}`, but transformers=={_transformers_version} is "
        f'currently installed. Please run `pip install "{requirement}"` and try again.'
    )


def is_auto_compression_disabled(model: Any) -> bool:
    """
    Whether `model` is excluded from the automatic, size-based int8 weight compression that
    `main_export` applies when no weight format is requested and nncf is installed.

    LTX-2 is the only such family so far: its transformer and text encoder are both far above
    `_MAX_UNCOMPRESSED_SIZE`, so they would always be compressed, and int8 weights cost too much
    video quality for a silent default (measured on LTX-2.0: wwb similarity 0.80 for int8 against the
    fp32 reference). Compression is still applied when asked for explicitly via `--weight-format` /
    `--quant-mode`, and to the submodels that have an entry in the int8 config registered for the
    model in `_DEFAULT_8BIT_WQ_CONFIGS` (e.g. LTX-2.3, LTX-2.5), which is tuned to keep the quality,
    if the installed NNCF version supports it.

    Every LTX-2 pipeline this exporter registers (see `_DIFFUSERS_TASKS_TO_MODEL_MAPPINGS` in
    `model_configs.py`) is listed explicitly: `LTX2ImageToVideoPipeline` and `LTX2ConditionPipeline`
    do not subclass `LTX2Pipeline`.
    """
    if not is_diffusers_available():
        return False

    try:
        from diffusers import LTX2ConditionPipeline, LTX2ImageToVideoPipeline, LTX2Pipeline
    except ImportError:
        # LTX-2 was added in diffusers 0.38.0.
        return False

    return isinstance(model, (LTX2Pipeline, LTX2ImageToVideoPipeline, LTX2ConditionPipeline))


def has_ltx2_extended_guidance_inputs(config: Any) -> bool:
    """
    Whether an LTX-2 transformer config takes the extended-guidance inputs (`cross_modality_gate` and
    `stg_perturbation_mask`), keyed on the two config values LTX-2.3 introduced. Absent means LTX-2.0,
    via the diffusers defaults.

    True for LTX-2.3 *and* LTX-2.5: 2.5 sets `perturbed_attn: true` and `use_prompt_embeddings: false`,
    so it satisfies both clauses and reuses the same graph. Named for the feature rather than a version
    because it is not a version test -- a later checkpoint carrying these flags gets the same treatment
    without touching this function.

    Used to keep the IRs LTX-2.0 already exports byte-identical, not to gate a capability: every
    architecture supports modality isolation. STG is the one real capability gate and checks
    `perturbed_attn` on its own.
    """
    return getattr(config, "perturbed_attn", False) or not getattr(config, "use_prompt_embeddings", True)


# The LTX-2 transformer takes its rotary embeddings as precomputed (cos, sin) inputs, one pair per
# rotary module of `LTX2VideoTransformer3DModel`, instead of computing them from `video_coords` and
# `audio_coords` in the graph. The angles reach ~1.6e4 rad, where fp16 cannot resolve them (its
# spacing there is 8 rad), so in-graph RoPE breaks under an f16 inference precision (the GPU
# default). Computed on the host, the angles stay in fp32/fp64 and only cos/sin, bounded by 1, enter
# the graph.
LTX2_ROPE_INPUTS = {
    "rope": ("video_rotary_cos", "video_rotary_sin"),
    "audio_rope": ("audio_rotary_cos", "audio_rotary_sin"),
    "cross_attn_rope": ("video_cross_attn_rotary_cos", "video_cross_attn_rotary_sin"),
    "cross_attn_audio_rope": ("audio_cross_attn_rotary_cos", "audio_cross_attn_rotary_sin"),
}


def build_ltx2_rope_modules(config: Any) -> Dict[str, "nn.Module"]:
    """
    Build the weight-free rotary modules of `LTX2VideoTransformer3DModel` from its config, with the
    same arguments (and defaults) as diffusers, keyed like `LTX2_ROPE_INPUTS`.

    Original (`LTX2VideoTransformer3DModel.__init__`, "4. Rotary Positional Embeddings"):
    https://github.com/huggingface/diffusers/blob/v0.40.0/src/diffusers/models/transformers/transformer_ltx2.py#L1261-L1323
    """
    from diffusers.models.transformers.transformer_ltx2 import (
        LTX2AudioVideoRotaryPosEmbed,
        LTX2VideoTransformer3DModel,
    )

    defaults = {
        name: param.default
        for name, param in inspect.signature(LTX2VideoTransformer3DModel.__init__).parameters.items()
        if param.default is not inspect.Parameter.empty
    }
    cfg = {**defaults, **{name: value for name, value in dict(config).items() if name in defaults}}

    common = {
        "theta": cfg["rope_theta"],
        "causal_offset": cfg["causal_offset"],
        "double_precision": cfg["rope_double_precision"],
        "rope_type": cfg["rope_type"],
    }
    cross_attn_pos_embed_max_pos = max(cfg["pos_embed_max_pos"], cfg["audio_pos_embed_max_pos"])
    return {
        "rope": LTX2AudioVideoRotaryPosEmbed(
            dim=cfg["num_attention_heads"] * cfg["attention_head_dim"],
            patch_size=cfg["patch_size"],
            patch_size_t=cfg["patch_size_t"],
            base_num_frames=cfg["pos_embed_max_pos"],
            base_height=cfg["base_height"],
            base_width=cfg["base_width"],
            scale_factors=tuple(cfg["vae_scale_factors"]),
            modality="video",
            num_attention_heads=cfg["num_attention_heads"],
            **common,
        ),
        "audio_rope": LTX2AudioVideoRotaryPosEmbed(
            dim=cfg["audio_num_attention_heads"] * cfg["audio_attention_head_dim"],
            patch_size=cfg["audio_patch_size"],
            patch_size_t=cfg["audio_patch_size_t"],
            base_num_frames=cfg["audio_pos_embed_max_pos"],
            sampling_rate=cfg["audio_sampling_rate"],
            hop_length=cfg["audio_hop_length"],
            scale_factors=[cfg["audio_scale_factor"]],
            modality="audio",
            num_attention_heads=cfg["audio_num_attention_heads"],
            **common,
        ),
        "cross_attn_rope": LTX2AudioVideoRotaryPosEmbed(
            dim=cfg["audio_cross_attention_dim"],
            patch_size=cfg["patch_size"],
            patch_size_t=cfg["patch_size_t"],
            base_num_frames=cross_attn_pos_embed_max_pos,
            base_height=cfg["base_height"],
            base_width=cfg["base_width"],
            modality="video",
            num_attention_heads=cfg["num_attention_heads"],
            **common,
        ),
        "cross_attn_audio_rope": LTX2AudioVideoRotaryPosEmbed(
            dim=cfg["audio_cross_attention_dim"],
            patch_size=cfg["audio_patch_size"],
            patch_size_t=cfg["audio_patch_size_t"],
            base_num_frames=cross_attn_pos_embed_max_pos,
            sampling_rate=cfg["audio_sampling_rate"],
            hop_length=cfg["audio_hop_length"],
            modality="audio",
            num_attention_heads=cfg["audio_num_attention_heads"],
            **common,
        ),
    }


def compute_ltx2_rope_inputs(
    rope_modules: Dict[str, "nn.Module"], video_coords: "torch.Tensor", audio_coords: "torch.Tensor"
) -> Dict[str, "torch.Tensor"]:
    """
    Compute the (cos, sin) transformer inputs named in `LTX2_ROPE_INPUTS` from the RoPE coordinates,
    exactly as `LTX2VideoTransformer3DModel.forward` does before its transformer blocks.

    Original (`LTX2VideoTransformer3DModel.forward`, "1. Prepare RoPE positional embeddings"):
    https://github.com/huggingface/diffusers/blob/v0.40.0/src/diffusers/models/transformers/transformer_ltx2.py#L1500-L1506
    """
    coords = {
        "rope": video_coords,
        "audio_rope": audio_coords,
        "cross_attn_rope": video_coords[:, 0:1, :],
        "cross_attn_audio_rope": audio_coords[:, 0:1, :],
    }
    inputs = {}
    for module_name, (cos_name, sin_name) in LTX2_ROPE_INPUTS.items():
        cos, sin = rope_modules[module_name](coords[module_name].float())
        inputs[cos_name] = cos.float().contiguous()
        inputs[sin_name] = sin.float().contiguous()
    return inputs


def is_torch_model(model: Union["PreTrainedModel", "ModelMixin"]):
    """
    Checks whether the model is a torch model.

    Args:
        model (Union[PretrainedModel, ModelMixin]): The model to check.

    Returns:
        bool: True if the model is a torch model.
    """
    if not is_torch_available():
        return False
    return isinstance(model, nn.Module)


def flattenize_inputs(inputs: List[Any]):
    """
    Flatten the inputs into a list.

    Args:
        inputs (List[Any]): The inputs to flatten.

    Returns:
        List[Any]:  The flattened inputs.
    """
    flatten_inputs = []
    for input_data in inputs:
        if input_data is None:
            continue
        if isinstance(input_data, (list, tuple)):
            flatten_inputs.extend(flattenize_inputs(input_data))
        else:
            flatten_inputs.append(input_data)
    return flatten_inputs


def _get_input_info(
    model: Union["PreTrainedModel", "ModelMixin"], config: OpenVINOConfig, dummy_inputs: Dict[str, Any]
) -> List[InputInfo]:
    sig = inspect.signature(model.forward) if hasattr(model, "forward") else inspect.signature(model.call)
    inputs = config.ordered_inputs(model)
    ordered_dummy_inputs = {param: dummy_inputs[param] for param in sig.parameters if param in dummy_inputs}
    if not ordered_dummy_inputs:
        ordered_dummy_inputs = dummy_inputs
    ordered_input_names = list(inputs)
    flatten_inputs = flattenize_inputs(ordered_dummy_inputs.values())
    input_info = []

    name_to_symbol = {}

    for i in range(len(ordered_input_names)):
        name = ordered_input_names[i]
        example = flatten_inputs[i]
        type = get_element_type(example.cpu().numpy().dtype)
        shape = PartialShape(example.shape)
        if name in inputs:
            named_dims = inputs[name]
            for idx, dim_name in named_dims.items():
                orig_dim_name = dim_name
                if isinstance(orig_dim_name, tuple):
                    dim_name, min_value, max_value = dim_name
                if dim_name in name_to_symbol:
                    symbol = name_to_symbol[dim_name]
                else:
                    symbol = Symbol()
                    name_to_symbol[dim_name] = symbol
                dim = Dimension(-1)
                if isinstance(orig_dim_name, tuple):
                    dim = Dimension(min_value, max_value)
                else:
                    dim = Dimension(-1)
                dim.set_symbol(symbol)
                shape[idx] = dim
        info = InputInfo(name=name, shape=shape, type=type, example=example)
        input_info.append(info)
    return input_info


def _get_dynamic_shapes_info(
    model: Union["PreTrainedModel", "ModelMixin"], config: OpenVINOConfig, dummy_inputs: Dict[str, Any]
) -> List[InputInfo]:
    import torch

    sig = inspect.signature(model.forward) if hasattr(model, "forward") else inspect.signature(model.call)
    inputs = config.ordered_inputs(model)
    input_info = {}
    signature = set(sig.parameters)

    name_to_symbol = {}

    for name, named_dims in inputs.items():
        info = {}
        for idx, dim_name in named_dims.items():
            if dim_name in name_to_symbol:
                symbol = name_to_symbol[dim_name]
            else:
                symbol = torch.export.Dim.DYNAMIC
                name_to_symbol[dim_name] = symbol
            info[idx] = symbol
        if name in signature:
            input_info[name] = info
        else:
            pattern = r"^([a-zA-Z_]+)\.(\d+)\.(key|value)$"
            match = re.match(pattern, name)

            if match:
                prefix, number, key_or_value = match.groups()
                number = int(number)
                assert prefix in signature
                if prefix not in input_info:
                    input_info[prefix] = []
                if key_or_value == "key":
                    assert len(input_info[prefix]) == number
                    input_info[prefix].append((info,))
                else:
                    input_info[prefix][number] += (info,)
    return input_info


def _normalize_element(elem: Any, dtype: Any) -> Any:
    import torch

    if isinstance(elem, torch.Tensor):
        return elem.to(dtype) if elem.dtype.is_floating_point else elem
    if isinstance(elem, (list, tuple)):
        return type(elem)(_normalize_element(e, dtype) for e in elem)
    if isinstance(elem, dict):
        return {k: _normalize_element(v, dtype) for k, v in elem.items()}
    return elem


def _normalize_dummy_inputs(dummy_inputs: Dict[str, Any], dtype: Any) -> Dict[str, Any]:
    new_dummy = {}
    for name, value in dummy_inputs.items():
        new_dummy[name] = _normalize_element(value, dtype)
    return new_dummy


def _get_model_dtype(model):
    for param in model.parameters():
        return param.dtype
    return getattr(model, "dtype", torch.float32)


def remove_none_from_dummy_inputs(dummy_inputs: Dict[str, Any]):
    """
    Removes None values from the dictionary.

    Args:
        dummy_inputs (Dict[str, Any]): Dictionary with None values.
    Returns:
        upd_dummy (Dict[str, Any]): updated dictionary with removed None values
        dict_dummy (List[Tuple[str, List[str]]]): list of inputs represented as dictionary provided as pair name and list of nested keys
    """

    def remove_none_from_list_tuple(item: Union[List[Any], Tuple[Any]]):
        """
        Removes None values from a list or tuple.

        Args:
            item (list or tuple): The list or tuple to remove None values from.

        Returns:
            list or tuple: The list or tuple with None values removed.
        """
        new_item = [i for i in item if i is not None]
        return type(item)(new_item)

    upd_dummy = {}
    dict_dummy = []
    for k, v in dummy_inputs.items():
        if v is None:
            continue
        if isinstance(v, dict):
            dict_dummy.append((k, list(v.keys())))
            upd_dummy[k] = remove_none_from_list_tuple(tuple(v.values()))
            continue
        if isinstance(v, (tuple, list)):
            upd_dummy[k] = remove_none_from_list_tuple(v)
            continue
        upd_dummy[k] = v
    return upd_dummy, dict_dummy


def clear_class_registry():
    """
    Removes Torchscript cached modules
    """
    torch._C._jit_clear_class_registry()
    torch.jit._recursive.concrete_type_store = torch.jit._recursive.ConcreteTypeStore()
    torch.jit._state._clear_class_state()


def _get_open_clip_submodels_fn_and_export_configs(
    model,
    library_name: str = "open_clip",
    task: Optional[str] = None,
    preprocessors: List = None,
    custom_export_configs: Dict[str, "OpenVINOConfig"] = None,
    fn_get_submodels: Callable = None,
):
    custom_export = {}
    if not custom_export_configs or "model_vision" in custom_export_configs:
        visual_model = model.visual
        setattr(visual_model, "config", model.config.vision_config)
        export_config_constructor = TasksManager.get_exporter_config_constructor(
            model=model.visual, exporter="openvino", task="feature-extraction", library_name=library_name
        )
        vision_cfg = export_config_constructor(
            model.config.vision_config,
            int_dtype="int64",
            float_dtype="fp32",
            preprocessors=preprocessors,
        )
        custom_export["model_vision"] = vision_cfg

    if not custom_export_configs or "model_text" in custom_export_configs:
        text_model = model.text
        setattr(text_model, "config", model.config.text_config)
        export_config_constructor = TasksManager.get_exporter_config_constructor(
            model=model.text, exporter="openvino", task="feature-extraction", library_name=library_name
        )
        text_cfg = export_config_constructor(
            model.config.text_config,
            int_dtype="int64",
            float_dtype="fp32",
            preprocessors=preprocessors,
        )
        custom_export["model_text"] = text_cfg

    if fn_get_submodels is None:

        def get_submodels(model):
            return {"model_text": model.text, "model_vision": model.visual}

        fn_get_submodels = get_submodels

    return custom_export, fn_get_submodels


def _get_kokoro_submodels_fn_and_export_configs(
    model,
    library_name: str = "kokoro",
    task: Optional[str] = None,
    preprocessors: List = None,
    custom_export_configs: Dict[str, "OpenVINOConfig"] = None,
    fn_get_submodels: Callable = None,
):
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=model, exporter="openvino", task=task, library_name="kokoro"
    )
    kokoro_export_config = export_config_constructor(model.config, task=task)
    custom_export_configs = {"model": kokoro_export_config}

    def _get_kokoro_submodels(model):
        return {"model": model}

    fn_get_submodels = _get_kokoro_submodels

    return custom_export_configs, fn_get_submodels


def _get_qwen3_tts_submodels_fn_and_export_configs(
    model,
    library_name: str = "qwen3_tts",
    task: Optional[str] = None,
    preprocessors: List = None,
    custom_export_configs: Dict[str, "OpenVINOConfig"] = None,
    fn_get_submodels: Callable = None,
):
    # Qwen3-TTS is split into the fewest graphs its call structure allows, so that the export
    # carries no PyTorch weights at all. The generation orchestration (sampling, m-RoPE index
    # math, chunking, ICL prompt assembly) stays in PyTorch and drives these graphs:
    #
    #   talker_model          28-layer decoder + codec_head, one call per 12.5 Hz frame
    #   code_predictor_model   5-layer decoder + per-depth lm_head, num_code_groups-1 per frame
    #   text_embeddings        text token ids -> talker hidden states (projection baked in)
    #   talker_embeddings      first-codebook ids -> talker hidden states
    #   code_predictor_embeddings  per-depth residual tables, stacked and picked by step
    #   speaker_encoder        ECAPA-TDNN, once per reference audio (voice clone)
    #   codec_encoder          reference waveform -> residual codes (ICL)
    #   codec_decoder          generated codes -> 24 kHz waveform
    #
    # Each output head is folded into the stack it follows, because it is applied to that
    # stack's hidden states on the same call path. The embedding tables cannot be folded the
    # same way - they are looked up all over prompt assembly, far from any stack call, and one
    # OpenVINO graph computes all of its outputs on every call - so each kind of table gets its
    # own graph, with the code predictor's per-depth tables stacked into one.
    from optimum.exporters.openvino.model_configs import (
        Qwen3TTSCodecDecoderOpenVINOConfig,
        Qwen3TTSCodecEncoderOpenVINOConfig,
        Qwen3TTSDecoderStackOpenVINOConfig,
        Qwen3TTSEmbeddingOpenVINOConfig,
        Qwen3TTSSpeakerEncoderOpenVINOConfig,
        Qwen3TTSSteppedDecoderStackOpenVINOConfig,
        Qwen3TTSSteppedEmbeddingOpenVINOConfig,
        Qwen3TTSTextEmbeddingOpenVINOConfig,
    )

    talker = model.talker
    code_predictor = talker.code_predictor
    codec_model = model.speech_tokenizer.model
    talker_config = talker.model.config
    code_predictor_config = code_predictor.model.config

    custom_export_configs = {
        "talker_model": Qwen3TTSDecoderStackOpenVINOConfig(talker_config, task="feature-extraction"),
        "code_predictor_model": Qwen3TTSSteppedDecoderStackOpenVINOConfig(
            code_predictor_config, task="feature-extraction"
        ),
        "text_embeddings": Qwen3TTSTextEmbeddingOpenVINOConfig(talker_config, task="feature-extraction"),
        "talker_embeddings": Qwen3TTSEmbeddingOpenVINOConfig(talker_config, task="feature-extraction"),
        "code_predictor_embeddings": Qwen3TTSSteppedEmbeddingOpenVINOConfig(
            code_predictor_config, task="feature-extraction"
        ),
        "codec_encoder": Qwen3TTSCodecEncoderOpenVINOConfig(codec_model.config, task="feature-extraction"),
        "codec_decoder": Qwen3TTSCodecDecoderOpenVINOConfig(
            codec_model.config.decoder_config, task="feature-extraction"
        ),
    }

    def _get_qwen3_tts_submodels(model):
        # Each graph is traced from the ``qwen_tts`` module that owns it; its patcher replaces the
        # module's forward for the duration of the export.
        talker = model.talker
        codec_model = model.speech_tokenizer.model
        submodels = {
            "talker_model": talker,
            "code_predictor_model": talker.code_predictor,
            "text_embeddings": talker,
            "talker_embeddings": talker.model,
            "code_predictor_embeddings": talker.code_predictor.model,
            "codec_encoder": codec_model,
            "codec_decoder": codec_model.decoder,
        }
        if model.speaker_encoder is not None:
            submodels["speaker_encoder"] = model.speaker_encoder
        return submodels

    # The code predictor is fed embeddings in the talker's width and narrows them itself, so
    # its graph input is sized by the talker rather than by its own hidden size.
    custom_export_configs["code_predictor_model"].input_hidden_size = talker_config.hidden_size

    # The speaker encoder only exists on the voice-clone (``base``) variants.
    if model.speaker_encoder is not None:
        custom_export_configs["speaker_encoder"] = Qwen3TTSSpeakerEncoderOpenVINOConfig(
            model.config.speaker_encoder_config, task="feature-extraction"
        )

    fn_get_submodels = _get_qwen3_tts_submodels

    return custom_export_configs, fn_get_submodels


MULTI_MODAL_TEXT_GENERATION_MODELS = [
    "llava",
    "llava_next",
    "llava_next_video",
    "llava-qwen2",
    "mistral3",
    "internvl_chat",
    "maira2",
    "minicpmv",
    "minicpmv4_6",
    "minicpmv4_7",
    "minicpm_ocr",
    "phi3_v",
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3_vl",
    "qwen3_5",
    "qwen3_5_moe",
    "got_ocr2",
    "gemma3",
    "gemma3n",
    "gemma4",
    "gemma4_unified",
    "idefics3",
    "smolvlm",
    "phi4mm",
    "phi4_multimodal",
    "llama4",
    "minicpmo",
    "videochat_flash_qwen",
    "deepseek_ocr2",
    "qwen3_omni_moe",
    "qwen3_asr",
    "muse_glimmer",
    "qwen4_exp",
    "qwen4_moe",
    "qwen4",
    "lfm3_vl",
    "lfm3_omni",
]


SSM_MODELS = [
    "mamba",
    "falcon_mamba",
    "zamba2",
    "lfm2",
    "lfm2_moe",
    "lfm3",
    "granitemoehybrid",
    "nemotron_h",
    "qwen3_next",
    "qwen3_5_text",
    "qwen3_5_moe_text",
    "qwen4_exp_text",
    "qwen4_moe_text",
    "qwen4_text",
    "qwen4_exp_mtp",
]


@dataclass(frozen=True)
class TokenClassificationHead:
    """A single per-token classification head of a multi-head token-classification model.

    Args:
        name (`str`):
            Name of the head output, used as-is as the OpenVINO output tensor name.
        label_map_attr (`str`):
            Name of the `PretrainedConfig` attribute holding the `{index: label}` mapping of this head.
    """

    name: str
    label_map_attr: str


@dataclass(frozen=True)
class MultiHeadTokenClassificationSpec:
    """Describes a token-classification architecture that exposes several classification heads.

    Args:
        heads (`Tuple[TokenClassificationHead, ...]`):
            The heads, in the order in which the model returns them.
        loading_task (`str`):
            Task used to resolve the auto class the checkpoint has to be loaded with. Remote-code
            checkpoints commonly register a single `AutoModel` entry in `auto_map`, in which case
            `AutoModelForTokenClassification` cannot resolve the custom architecture.
    """

    heads: Tuple[TokenClassificationHead, ...]
    loading_task: str = "feature-extraction"

    @property
    def head_names(self) -> Tuple[str, ...]:
        return tuple(head.name for head in self.heads)


MULTI_HEAD_TOKEN_CLASSIFICATION_ARCHITECTURES: Dict[str, MultiHeadTokenClassificationSpec] = {
    "Qwen3ForGuardModel": MultiHeadTokenClassificationSpec(
        heads=(
            TokenClassificationHead("risk_level_logits", "response_risk_level_map"),
            TokenClassificationHead("category_logits", "response_category_map"),
            TokenClassificationHead("query_risk_level_logits", "query_risk_level_map"),
            TokenClassificationHead("query_category_logits", "query_category_map"),
        ),
    ),
}


def get_multi_head_token_classification_spec(
    config: Optional[PretrainedConfig],
) -> Optional[MultiHeadTokenClassificationSpec]:
    """Returns the multi-head token-classification spec of `config`, or `None` for regular architectures."""
    for architecture in getattr(config, "architectures", None) or []:
        spec = MULTI_HEAD_TOKEN_CLASSIFICATION_ARCHITECTURES.get(architecture)
        if spec is not None:
            return spec
    return None


# GraniteMoeHybrid's `config.layer_types` used "mamba"/"attention" for transformers < 5.13 and later
# renamed to "linear_attention"/"full_attention" in v5.13 https://github.com/huggingface/transformers/pull/46738
if is_transformers_version(">=", "5.13"):
    GRANITEMOEHYBRID_MAMBA_LAYER_TYPE = "linear_attention"
    GRANITEMOEHYBRID_ATTENTION_LAYER_TYPE = "full_attention"
else:
    GRANITEMOEHYBRID_MAMBA_LAYER_TYPE = "mamba"
    GRANITEMOEHYBRID_ATTENTION_LAYER_TYPE = "attention"

# All transformers, diffusers, timm and sentence transformers models that were supported via optimum-onnx OnnxConfigs for which support is now removed
ONNX_SUPPORTED_ARCHITECTURES = {
    "big_bird",
    "chinese_clip",
    "colpali",
    "convnextv2",
    "cvt",
    "d_fine",
    "decision_transformer",
    "default-timm-config",
    "detr",
    "dinov2",
    "dpt",
    "efficientnet",
    "encoder-decoder",
    "glpn",
    "groupvit",
    "helium",
    "hiera",
    "imagegpt",
    "layoutlm",
    "layoutlmv3",
    "lilt",
    "longformer",
    "markuplm",
    "maskformer",
    "mctct",
    "megatron-bert",
    "metaclip_2",
    "mgp-str",
    "modernbert",
    "moonshine",
    "musicgen",
    "nemotron",
    "owlv2",
    "owlvit",
    "patchtsmixer",
    "patchtst",
    "pvt",
    "regnet",
    "rt_detr",
    "rt_detr_v2",
    "siglip_vision_model",
    "speech_to_text",
    "splinter",
    "swin2sr",
    "swinv2",
    "table-transformer",
    "visual_bert",
    "vit_mae",
    "vit_msn",
    "vitpose",
    "vits",
    "yolos",
}


def save_config(config, save_dir):
    try:
        config.save_pretrained(save_dir)
    except Exception as exp:
        logger.warning(
            f"Attempt to save config using standard API has failed with {exp}. There may be an issue with model config, please check its correctness before usage."
        )
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
        output_config_file = Path(save_dir / "config.json")
        config.to_json_file(output_config_file, use_diff=True)


def keep_mixed_precision_parameters():
    """
    Keep the fp32 parameters of a mixed-precision diffusers checkpoint out of the 16-bit load cast.

    `deduce_diffusers_dtype` reads one dtype off the transformer weights and `from_pretrained`
    applies it to every floating tensor of every submodel, so the fp32 tensors of a checkpoint that
    is otherwise 16-bit get rounded. At export time `__make_16bit_traceable` casts everything that
    is not an `nn.Linear` / `nn.Embedding` / `Conv1D` parameter back to fp32, so those tensors end up
    as fp32 constants holding needlessly rounded values.

    `_keep_in_fp32_modules` is the diffusers hook for this: it is honoured while the state dict is
    loaded, before the cast, and by `ModelMixin.to()` afterwards. Setting it leaves the IR layout and
    size untouched; only the constant values become accurate.

    Only LTX-2 is handled: `LTX2VideoTransformer3DModel` is the transformer of both LTX-2.0 and
    LTX-2.3, so the class attribute is inert for every other model and no pipeline-level check is
    needed.
    """
    try:
        from diffusers import LTX2VideoTransformer3DModel
    except ImportError:
        return

    if LTX2VideoTransformer3DModel._keep_in_fp32_modules is None:
        LTX2VideoTransformer3DModel._keep_in_fp32_modules = list(LTX2_FP32_PARAMETERS)


def deduce_diffusers_dtype(model_name_or_path, **loading_kwargs):
    dtype = None
    if is_safetensors_available():
        if Path(model_name_or_path).is_dir():
            path = Path(model_name_or_path)
        else:
            from diffusers import DiffusionPipeline

            path = Path(DiffusionPipeline.download(model_name_or_path, **loading_kwargs))
        model_part_name = None
        if (path / "transformer").is_dir():
            model_part_name = "transformer"
        elif (path / "unet").is_dir():
            model_part_name = "unet"
        if model_part_name:
            directory = path / model_part_name

            pattern = "*.safetensors"
            if "variant" in loading_kwargs:
                variant = loading_kwargs["variant"]
                pattern = f"*.{variant}.safetensors"
                safetensors_files = list(directory.glob(pattern))
            else:
                # filter out variant files
                safetensors_files = [filename for filename in directory.glob(pattern) if len(filename.suffixes) == 1]
            safetensors_file = None
            if len(safetensors_files) > 0:
                safetensors_file = safetensors_files.pop(0)
            if safetensors_file:
                from safetensors import safe_open

                with safe_open(safetensors_file, framework="pt", device="cpu") as f:
                    if len(f.keys()) > 0:
                        for key in f.keys():
                            tensor = f.get_tensor(key)
                            if tensor.dtype.is_floating_point:
                                dtype = tensor.dtype
                                break
    return dtype


def save_preprocessors(
    preprocessors: List, config: PretrainedConfig, output: Union[str, Path], trust_remote_code: bool
):
    model_name_or_path = config._name_or_path
    if hasattr(config, "export_model_type"):
        model_type = config.export_model_type
    else:
        model_type = config.model_type
    if preprocessors is not None:
        # phi3-vision processor does not have chat_template attribute that breaks Processor saving on disk
        if model_type == "phi3_v" and len(preprocessors) > 1:
            if not hasattr(preprocessors[1], "chat_template"):
                preprocessors[1].chat_template = getattr(preprocessors[0], "chat_template", None)
        if model_type in ["llava", "llava_next", "llava_next_video"] and preprocessors is not None:
            if len(preprocessors) > 1 and getattr(preprocessors[1], "patch_size", None) is None:
                preprocessors[1].patch_size = config.vision_config.patch_size
                preprocessors[1].vision_feature_select_strategy = config.vision_feature_select_strategy
        for processor in preprocessors:
            try:
                processor.save_pretrained(output)
            except Exception as ex:
                logger.error(f"Saving {type(processor)} failed with {ex}")

        # phi4mm does not allow loading chat template in processor, it uses chat_template from tokenizer
        if model_type == "phi4mm" and (Path(output) / "chat_template.json").exists():
            (Path(output) / "chat_template.json").unlink()
    else:
        maybe_save_preprocessors(model_name_or_path, output, trust_remote_code=trust_remote_code)


COMPLEX_CHAT_TEMPLATES = {
    # minicpm3
    "{%- macro json_to_python_type(param_name, json_spec) %}\n{%- set basic_type_map = {\n  'string': 'str',\n  'number': 'float',\n  'integer': 'int',\n  'boolean': 'bool',\n  'null': 'None'\n} %}\n\n{%- if json_spec.enum %}\n  {{- param_name|title }}\n{%- elif basic_type_map[json_spec.type] is defined %}\n  {{- basic_type_map[json_spec.type] }}\n{%- elif json_spec.type == 'array' %}\n  {{- 'List[' +  json_to_python_type(param_name, json_spec['items']) + ']' }}\n{%- elif json_spec.type == 'object' %}\n  {{- 'Dict[str, ' + json_to_python_type(param_name, json_spec.additionalProperties if json_spec.additionalProperties else 'Any') + ']' if not json_spec.properties else param_name|title }}\n{%- elif json_spec.type is iterable %}\n  {{- 'Union[' }}\n  {%- for t in json_spec.type %}\n    {{- json_to_python_type(param_name, {'type': t}) }}\n    {{- ', ' if not loop.last }}\n  {%- endfor %}\n  {{- ']' }}\n{%- else %}\n  {{- 'Any' }}\n{%- endif %}\n{%- endmacro %}\n\n{%- macro object_to_fields(json_spec, field_indent) %}\n  {%- set o_ns = namespace(f = caller()) %}\n  {%- for param_name, param_fields in json_spec.properties|items %}\n    {%- if param_fields.enum %}\n      {{- '\\n\\nclass ' + param_name|title + '(Enum):\\n' }}\n      {%- for enum_option in param_fields.enum %}\n        {{- '    enum_' + loop.index0|string + ' = ' + enum_option|tojson + '\\n' }}\n      {%- endfor %}\n    {%- elif param_fields.type == 'object' and param_fields.properties %}\n      {%- call object_to_fields(param_fields, '    ') %}\n        {{- '\\n\\nclass ' + param_name|title + '(BaseModel):\\n' }}\n      {%- endcall %}\n    {%- elif param_fields.type == 'array' and param_fields['items'] and param_fields['items'].type == 'object' and param_fields['items'].properties %}\n      {%- call object_to_fields(param_fields['items'], '    ') %}\n        {{- '\\n\\nclass ' + param_name|title + '(BaseModel):\\n' }}\n      {%- endcall %}\n    {%- endif %}\n    {%- set param_default = param_fields.default|tojson if param_fields.default is string else param_fields.default|string if param_fields.default is defined else 'None' %}\n    {%- set o_ns.f = o_ns.f + field_indent + param_name + ': ' %}\n    {%- set o_ns.f = o_ns.f + ('Optional[' + json_to_python_type(param_name, param_fields) + ']' if param_name not in json_spec.required else json_to_python_type(param_name, param_fields)) %}\n    {%- if not param_fields.title and not param_fields.description and not param_fields.pattern %}\n      {%- set o_ns.f = o_ns.f + (' = ' + param_default if param_name not in json_spec.required else '') %}\n    {%- else %}\n      {%- set o_ns.f = o_ns.f + (' = Field(...' if param_name in json_spec.required else ' = Field(' + param_default) %}\n      {%- set o_ns.f = o_ns.f + (', description=' + param_fields.description|tojson if param_fields.description else '') %}\n      {%- set o_ns.f = o_ns.f + (', regex=' + param_fields.pattern|tojson if param_fields.pattern else '') %}\n      {%- set o_ns.f = o_ns.f + (', title=' + param_fields.title|tojson if param_fields.title else '') %}\n      {%- set o_ns.f = o_ns.f + ')' %}\n    {%- endif %}\n    {%- set o_ns.f = o_ns.f + '\\n' %}\n  {%- endfor %}\n  {{- o_ns.f }}\n{%- endmacro %}\n\n{%- macro tool_parser(tools) %}\n{%- for tool in tools %}\n  {%- if tool.type is not defined or tool.type == 'function' %}\n    {%- if tool.function is defined %}\n      {%- set tool = tool.function %}\n    {%- endif %}\n    {%- set tool_params = tool.parameters if tool.parameters is defined else none %}\n    {%- call object_to_fields(tool_params, '        ') %}\n      {{- '\\n\\ndef ' + tool.name + '(' }}\n      {%- if tool_params %}\n        {%- for param_name, param_fields in tool_params.properties|items %}\n          {%- set param_default = param_fields.default|tojson if param_fields.default is string else param_fields.default|string if param_fields.default is defined else 'None' %}\n          {{- ', ' if loop.index0 != 0 }}\n          {{- param_name }}\n          {{- '=' + param_default if param_name not in tool_params.required }}\n        {%- endfor %}\n      {%- endif %}\n      {{- '):\\n    \"\"\"' }}\n      {{- tool.description }}\n      {{- '\\n\\n    Args:\\n' if tool_params else '\\n' }}\n    {%- endcall %}\n    {{- '    \"\"\"\\n' }}\n  {%- endif %}\n{%- endfor %}\n{%- endmacro %}\n\n{%- if messages[0]['role'] == 'system' %}\n  {%- set loop_messages = messages[1:] %}\n  {%- set system_message = messages[0]['content'] %}\n{%- else %}\n  {%- set loop_messages = messages %}\n  {%- set system_message = '' %}\n{%- endif %}\n{{- '<|im_start|>system\\n' + system_message if system_message or tools }}\n{%- if tools %}\n  {{- '\\n# Functions\\nHere is a list of functions that you can invoke:\\n```python\\nfrom enum import Enum\\nfrom typing import List, Dict, Optional\\nfrom pydantic import BaseModel, Field\\n\\n' }}\n  {{- tool_parser(tools) }}\n  {{- \"\\n```\\n\\n# Function Call Rule and Output Format\\n- If the user's question can be answered without calling any function, please answer the user's question directly. In this situation, you should return your thought and answer the user's question directly.\\n- If the user cannot be answered without calling any function, and the user does not provide enough information to call functions, please ask the user for more information. In this situation, you should return your thought and ask the user for more information.\\n- If the user's question cannot be answered without calling any function, and the user has provided enough information to call functions to solve it, you should call the functions. In this situation, the assistant should return your thought and call the functions.\\n- Use default parameters unless the user has specified otherwise.\\n- You should answer in the following format:\\n\\n<|thought_start|>\\n{explain why the user's question can be answered without calling a function or why you should ask the user for more information or why you should call one or more functions and your plan to solve the user's question.}\\n<|thought_end|>\\n<|tool_call_start|>\\n```python\\nfunc1(params_name=params_value, params_name2=params_value2...)\\nfunc2(params)\\n```\\n<|tool_call_end|>\\n{answer the user's question directly or ask the user for more information}\" }}\n{%- endif %}\n{{- '<|im_end|>\\n' if system_message or tools }}\n{%- for message in loop_messages %}\n  {%- set content = message.content %}\n  {%- if message.role == 'assistant' and message.tool_calls %}\n    {{- '<|im_start|>' + message.role + '\\n' }}\n    {{- '<|thought_start|>\\n' + message.thought + '\\n<|thought_end|>\\n' if message.thought }}\n    {{- '<|tool_call_start|>\\n```python\\n' }}\n    {%- for tool_call in message.tool_calls %}\n      {%- if tool_call.function is defined %}\n        {%- set tool_call = tool_call.function %}\n      {%- endif %}\n      {{- tool_call.name + '(' }}\n      {%- if tool_call.arguments is defined and tool_call.arguments|length > 0 %}\n        {%- for param_name, param_value in tool_call.arguments|items %}\n          {{- param_name + '=' + param_value|tojson }}\n          {{- ',' if not loop.last }}\n        {%- endfor %}\n      {%- endif %}\n      {{- ')\\n' }}\n    {%- endfor %}\n    {{- '```\\n<|tool_call_end|>\\n' }}\n    {{- content if content and not content.startswith('<|tool_call_start|>') }}\n    {{- '<|im_end|>\\n' }}\n  {%- elif message.role == 'assistant' and message.thought %}\n    {{- '<|im_start|>' + message.role + '\\n' + '<|thought_start|>\\n' + message.thought + '\\n<|thought_end|>\\n' + content + '<|im_end|>\\n' }}\n  {%- else %}\n    {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>\\n' }}\n  {%- endif %}\n{%- endfor %}\n\n{%- if add_generation_prompt %}\n  {{- '<|im_start|>assistant\\n' }}\n{%- endif %}": "{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|im_start|>system\\n' + message['content'] + '<|im_end|>\\n' }}{% elif message['role'] == 'user' %}{{  '<|im_start|>user\\n' + message['content'] + '<|im_end|>\\n' }}{% elif message['role'] == 'assistant' %}{{ '<|im_start|>assistant\\n ' + message['content'] + '<|im_end|>\\n' }}{% endif %}{% if loop.last and add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}{% endfor %}",
    # deepseek-r1 old
    "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='') %}{%- for message in messages %}{%- if message['role'] == 'system' %}{% set ns.system_prompt = message['content'] %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_prompt}}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is none %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_calls']%}{%- if not ns.is_first %}{{'<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{%- set ns.is_first = true -%}{%- else %}{{'\\n' + '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}{%- endif %}{%- endfor %}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not none %}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}{%- set ns.is_tool = false -%}{%- else %}{% set content = message['content'] %}{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}{{'<｜Assistant｜>' + content + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_tool = true -%}{%- if ns.is_output_first %}{{'<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- set ns.is_output_first = false %}{%- else %}{{'\\n<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- endif %}{%- endif %}{%- endfor -%}{% if ns.is_tool %}{{'<｜tool▁outputs▁end｜>'}}{% endif %}{% if add_generation_prompt and not ns.is_tool %}{{'<｜Assistant｜>'}}{% endif %}": "{% for message in messages %}{% if loop.first %}{{ '<｜begin▁of▁sentence｜>' }}{% endif %}{% if message['role'] == 'system' and message['content'] %}{{ message['content'] }}{% elif message['role'] == 'user' %}{{  '<｜User｜>' +  message['content'] }}{% elif message['role'] == 'assistant' %}{{ '<｜Assistant｜>' +  message['content'] + '<｜end▁of▁sentence｜>' }}{% endif %}{% if loop.last and add_generation_prompt %}{{ '<｜Assistant｜>' }}{% endif %}{% endfor %}",
    # deepseek-r1
    "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='', is_first_sp=true) %}{%- for message in messages %}{%- if message['role'] == 'system' %}{%- if ns.is_first_sp %}{% set ns.system_prompt = ns.system_prompt + message['content'] %}{% set ns.is_first_sp = false %}{%- else %}{% set ns.system_prompt = ns.system_prompt + '\\n\\n' + message['content'] %}{%- endif %}{%- endif %}{%- endfor %}{{ bos_token }}{{ ns.system_prompt }}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and 'tool_calls' in message %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_calls'] %}{%- if not ns.is_first %}{%- if message['content'] is none %}{{'<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{%- else %}{{'<｜Assistant｜>' + message['content'] + '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{%- endif %}{%- set ns.is_first = true -%}{%- else %}{{'\\n' + '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{%- endif %}{%- endfor %}{{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}{%- endif %}{%- if message['role'] == 'assistant' and 'tool_calls' not in message %}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}{%- set ns.is_tool = false -%}{%- else %}{% set content = message['content'] %}{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}{{'<｜Assistant｜>' + content + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_tool = true -%}{%- if ns.is_output_first %}{{'<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- set ns.is_output_first = false %}{%- else %}{{'<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- endif %}{%- endif %}{%- endfor -%}{% if ns.is_tool %}{{'<｜tool▁outputs▁end｜>'}}{% endif %}{% if add_generation_prompt and not ns.is_tool %}{{'<｜Assistant｜><think>\\n'}}{% endif %}": "{% for message in messages %}{% if loop.first %}{{ '<｜begin▁of▁sentence｜>' }}{% endif %}{% if message['role'] == 'system' and message['content'] %}{{ message['content'] }}{% elif message['role'] == 'user' %}{{  '<｜User｜>' +  message['content'] }}{% elif message['role'] == 'assistant' %}{{ '<｜Assistant｜>' +  message['content'] + '<｜end▁of▁sentence｜>' }}{% endif %}{% if loop.last and add_generation_prompt %}{{ '<｜Assistant｜>' }}{% endif %}{% endfor %}",
    # deepseek-r1-distilled-llama
    "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='') %}{%- for message in messages %}{%- if message['role'] == 'system' %}{% set ns.system_prompt = message['content'] %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_prompt}}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is none %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_calls']%}{%- if not ns.is_first %}{{'<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{%- set ns.is_first = true -%}{%- else %}{{'\\n' + '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\\n' + '```json' + '\\n' + tool['function']['arguments'] + '\\n' + '```' + '<｜tool▁call▁end｜>'}}{{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}{%- endif %}{%- endfor %}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not none %}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}{%- set ns.is_tool = false -%}{%- else %}{% set content = message['content'] %}{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}{{'<｜Assistant｜>' + content + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_tool = true -%}{%- if ns.is_output_first %}{{'<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- set ns.is_output_first = false %}{%- else %}{{'\\n<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- endif %}{%- endif %}{%- endfor -%}{% if ns.is_tool %}{{'<｜tool▁outputs▁end｜>'}}{% endif %}{% if add_generation_prompt and not ns.is_tool %}{{'<｜Assistant｜><think>\\n'}}{% endif %}": "{% for message in messages %}{% if loop.first %}{{ '<｜begin▁of▁sentence｜>' }}{% endif %}{% if message['role'] == 'system' and message['content'] %}{{ message['content'] }}{% elif message['role'] == 'user' %}{{  '<｜User｜>' +  message['content'] }}{% elif message['role'] == 'assistant' %}{{ '<｜Assistant｜>' +  message['content'] + '<｜end▁of▁sentence｜>' }}{% endif %}{% if loop.last and add_generation_prompt %}{{ '<｜Assistant｜>' }}{% endif %}{% endfor %}",
    # llava-1.5
    "{% for message in messages %}{% if message['role'] != 'system' %}{{ message['role'].upper() + ': '}}{% endif %}{# Render all images first #}{% for content in message['content'] | selectattr('type', 'equalto', 'image') %}{{ '<image>\n' }}{% endfor %}{# Render all text next #}{% if message['role'] != 'assistant' %}{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}{{ content['text'] + ' '}}{% endfor %}{% else %}{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}{% generation %}{{ content['text'] + ' '}}{% endgeneration %}{% endfor %}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}": "{% for message in messages %}{% if message['role'] != 'system' %}{{ message['role'] | upper + ': ' }}{% endif %}{{ message['content'] + ' ' }}{% endfor %}{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}",
    # llava-next old
    "{% for message in messages %}{% if message['role'] == 'system' %}{{ '<<SYS>>\n' + message['content'][0]['text'] + '\n<</SYS>>\n\n' }}{% elif message['role'] == 'user' %}{{ '[INST] ' }}{# Render all images first #}{% for content in message['content'] | selectattr('type', 'equalto', 'image') %}{{ '<image>\n' }}{% endfor %}{# Render all text next #}{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}{{ content['text'] }}{% endfor %}{{' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' ' + message['content'][0]['text'] + '<\\s> '}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}": "{% for message in messages %}{% if message['role'] == 'system' %}{{ '<<SYS>>\n' + message['content'] + '\n<</SYS>>\n\n' }}{% elif message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' ' + message['content'] + '<\\s> ' }}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}",
    # llava-next
    "{% for message in messages %}{% if message['role'] == 'system' %}{{ '<<SYS>>\n' + message['content'][0]['text'] + '\n<</SYS>>\n\n' }}{% elif message['role'] == 'user' %}{{ '[INST] ' }}{# Render all images first #}{% for content in message['content'] | selectattr('type', 'equalto', 'image') %}{{ '<image>\n' }}{% endfor %}{# Render all text next #}{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}{{ content['text'] }}{% endfor %}{{' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' ' + message['content'][0]['text'] + '</s> '}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}": "{% for message in messages %}{% if message['role'] == 'system' %}{{ '<<SYS>>\n' + message['content'] + '\n<</SYS>>\n\n' }}{% elif message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' ' + message['content'] + '</s> ' }}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}",
    # qwen2-vl-instruct
    "{% set image_count = namespace(value=0) %}{% set video_count = namespace(value=0) %}{% for message in messages %}{% if loop.first and message['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}<|im_start|>{{ message['role'] }}\n{% if message['content'] is string %}{{ message['content'] }}<|im_end|>\n{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}{% set image_count.value = image_count.value + 1 %}{% if add_vision_id %}Picture {{ image_count.value }}: {% endif %}<|vision_start|><|image_pad|><|vision_end|>{% elif content['type'] == 'video' or 'video' in content %}{% set video_count.value = video_count.value + 1 %}{% if add_vision_id %}Video {{ video_count.value }}: {% endif %}<|vision_start|><|video_pad|><|vision_end|>{% elif 'text' in content %}{{ content['text'] }}{% endif %}{% endfor %}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}": "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}{% endif %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}",
    # qwen2-vl
    "{% if messages is string %}{{ messages }}{% else %}{% for content in messages %}{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}<|vision_start|><|image_pad|><|vision_end|>{% elif content['type'] == 'video' or 'video' in content %}<|vision_start|><|video_pad|><|vision_end|>{% elif 'text' in content %}{{ content['text'] }}{% endif %}{% endfor %}{% endif %}": "{% for message in messages %}{{ message['content'] }}{% endfor %}",
    # falcon3-7b-instruct
    "{%- if tools %}\n{{- '<|system|>\\n' }}\n{%- if messages[0]['role'] == 'system' %}\n{{- messages[0]['content'] }}\n{%- set remaining_messages = messages[1:] %}\n{%- else %}\n{%- set remaining_messages = messages %}\n{%- endif %}\n{{- 'You are a Falcon assistant skilled in function calling. You are helpful, respectful, and concise.\\n\\n# Tools\\n\\nYou have access to the following functions. You MUST use them to answer questions when needed. For each function call, you MUST return a JSON object inside <tool_call></tool_call> tags.\\n\\n<tools>' + tools|tojson(indent=2) + '</tools>\\n\\n# Output Format\\n\\nYour response MUST follow this format when making function calls:\\n<tool_call>\\n[\\n  {\"name\": \"function_name\", \"arguments\": {\"arg1\": \"value1\", \"arg2\": \"value2\"}},\\n  {\"name\": \"another_function\", \"arguments\": {\"arg\": \"value\"}}\\n]\\n</tool_call>\\nIf no function calls are needed, respond normally without the tool_call tags.\\n' }}\n{%- for message in remaining_messages %}\n{%- if message['role'] == 'user' %}\n{{- '<|user|>\\n' + message['content'] + '\\n' }}\n{%- elif message['role'] == 'assistant' %}\n{%- if message.content %}\n{{- '<|assistant|>\\n' + message['content'] }}\n{%- endif %}\n{%- if message.tool_calls %}\n{{- '\\n<tool_call>\\n' }}\n{{- message.tool_calls|tojson(indent=2) }}\n{{- '\\n</tool_call>' }}\n{%- endif %}\n{{- eos_token + '\\n' }}\n{%- elif message['role'] == 'tool' %}\n{{- '<|assistant|>\\n<tool_response>\\n' + message['content'] + '\\n</tool_response>\\n' }}\n{%- endif %}\n{%- endfor %}\n{{- '<|assistant|>\\n' if add_generation_prompt }}\n{%- else %}\n{%- for message in messages %}\n{%- if message['role'] == 'system' %}\n{{- '<|system|>\\n' + message['content'] + '\\n' }}\n{%- elif message['role'] == 'user' %}\n{{- '<|user|>\\n' + message['content'] + '\\n' }}\n{%- elif message['role'] == 'assistant' %}\n{%- if not loop.last %}\n{{- '<|assistant|>\\n' + message['content'] + eos_token + '\\n' }}\n{%- else %}\n{{- '<|assistant|>\\n' + message['content'] + eos_token }}\n{%- endif %}\n{%- endif %}\n{%- if loop.last and add_generation_prompt %}\n{{- '<|assistant|>\\n' }}\n{%- endif %}\n{%- endfor %}\n{%- endif %}": "{%- for message in messages %}\n{%- if message['role'] == 'system' %}\n{{- '<|system|>\\n' + message['content'] + '\\n' }}\n{%- elif message['role'] == 'user' %}\n{{- '<|user|>\\n' + message['content'] + '\\n' }}\n{%- elif message['role'] == 'assistant' %}\n{%- if not loop.last %}\n{{- '<|assistant|>\\n' + message['content'] + eos_token + '\\n' }}\n{%- else %}\n{{- '<|assistant|>\\n' + message['content'] + eos_token }}\n{%- endif %}\n{%- endif %}\n{%- if loop.last and add_generation_prompt %}\n{{- '<|assistant|>\\n' }}\n{%- endif %}\n{%- endfor %}",
    # Mistral-7B-Instruct-v0.3
    '{%- if messages[0]["role"] == "system" %}\n    {%- set system_message = messages[0]["content"] %}\n    {%- set loop_messages = messages[1:] %}\n{%- else %}\n    {%- set loop_messages = messages %}\n{%- endif %}\n{%- if not tools is defined %}\n    {%- set tools = none %}\n{%- endif %}\n{%- set user_messages = loop_messages | selectattr("role", "equalto", "user") | list %}\n\n{#- This block checks for alternating user/assistant messages, skipping tool calling messages #}\n{%- set ns = namespace() %}\n{%- set ns.index = 0 %}\n{%- for message in loop_messages %}\n    {%- if not (message.role == "tool" or message.role == "tool_results" or (message.tool_calls is defined and message.tool_calls is not none)) %}\n        {%- if (message["role"] == "user") != (ns.index % 2 == 0) %}\n            {{- raise_exception("After the optional system message, conversation roles must alternate user/assistant/user/assistant/...") }}\n        {%- endif %}\n        {%- set ns.index = ns.index + 1 %}\n    {%- endif %}\n{%- endfor %}\n\n{{- bos_token }}\n{%- for message in loop_messages %}\n    {%- if message["role"] == "user" %}\n        {%- if tools is not none and (message == user_messages[-1]) %}\n            {{- "[AVAILABLE_TOOLS] [" }}\n            {%- for tool in tools %}\n                {%- set tool = tool.function %}\n                {{- \'{"type": "function", "function": {\' }}\n                {%- for key, val in tool.items() if key != "return" %}\n                    {%- if val is string %}\n                        {{- \'"\' + key + \'": "\' + val + \'"\' }}\n                    {%- else %}\n                        {{- \'"\' + key + \'": \' + val|tojson }}\n                    {%- endif %}\n                    {%- if not loop.last %}\n                        {{- ", " }}\n                    {%- endif %}\n                {%- endfor %}\n                {{- "}}" }}\n                {%- if not loop.last %}\n                    {{- ", " }}\n                {%- else %}\n                    {{- "]" }}\n                {%- endif %}\n            {%- endfor %}\n            {{- "[/AVAILABLE_TOOLS]" }}\n            {%- endif %}\n        {%- if loop.last and system_message is defined %}\n            {{- "[INST] " + system_message + "\\n\\n" + message["content"] + "[/INST]" }}\n        {%- else %}\n            {{- "[INST] " + message["content"] + "[/INST]" }}\n        {%- endif %}\n    {%- elif message.tool_calls is defined and message.tool_calls is not none %}\n        {{- "[TOOL_CALLS] [" }}\n        {%- for tool_call in message.tool_calls %}\n            {%- set out = tool_call.function|tojson %}\n            {{- out[:-1] }}\n            {%- if not tool_call.id is defined or tool_call.id|length != 9 %}\n                {{- raise_exception("Tool call IDs should be alphanumeric strings with length 9!") }}\n            {%- endif %}\n            {{- \', "id": "\' + tool_call.id + \'"}\' }}\n            {%- if not loop.last %}\n                {{- ", " }}\n            {%- else %}\n                {{- "]" + eos_token }}\n            {%- endif %}\n        {%- endfor %}\n    {%- elif message["role"] == "assistant" %}\n        {{- " " + message["content"]|trim + eos_token}}\n    {%- elif message["role"] == "tool_results" or message["role"] == "tool" %}\n        {%- if message.content is defined and message.content.content is defined %}\n            {%- set content = message.content.content %}\n        {%- else %}\n            {%- set content = message.content %}\n        {%- endif %}\n        {{- \'[TOOL_RESULTS] {"content": \' + content|string + ", " }}\n        {%- if not message.tool_call_id is defined or message.tool_call_id|length != 9 %}\n            {{- raise_exception("Tool call IDs should be alphanumeric strings with length 9!") }}\n        {%- endif %}\n        {{- \'"call_id": "\' + message.tool_call_id + \'"}[/TOOL_RESULTS]\' }}\n    {%- else %}\n        {{- raise_exception("Only user and assistant roles are supported, with the exception of an initial optional system message!") }}\n    {%- endif %}\n{%- endfor %}\n': "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{% if (messages[0]['role'] == 'system' and messages|length == 2) %}{{ message['content'] + '[/INST]' }}{% else %}{{ '[INST] ' + message['content'] + '[/INST]' }}{% endif %}{% elif message['role'] == 'assistant' %}{{ ' ' + message['content'] + eos_token }}{% elif (message['role'] == 'system' and messages|length == 2) %}{{ '[INST] ' + message['content'] + ' \n\n' }}{% else %}{{ raise_exception('Only system, user and assistant roles are supported!') }}{% endif %}{% endfor %}",
    # Qwen3
    "{%- if tools %}\n    {{- '<|im_start|>system\\n' }}\n    {%- if messages[0].role == 'system' %}\n        {{- messages[0].content + '\\n\\n' }}\n    {%- endif %}\n    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n{%- for message in messages[::-1] %}\n    {%- set index = (messages|length - 1) - loop.index0 %}\n    {%- if ns.multi_step_tool and message.role == \"user\" and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\n        {%- set ns.multi_step_tool = false %}\n        {%- set ns.last_query_index = index %}\n    {%- endif %}\n{%- endfor %}\n{%- for message in messages %}\n    {%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}\n        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {%- set content = message.content %}\n        {%- set reasoning_content = '' %}\n        {%- if message.reasoning_content is defined and message.reasoning_content is not none %}\n            {%- set reasoning_content = message.reasoning_content %}\n        {%- else %}\n            {%- if '</think>' in message.content %}\n                {%- set content = message.content.split('</think>')[-1].lstrip('\\n') %}\n                {%- set reasoning_content = message.content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n            {%- endif %}\n        {%- endif %}\n        {%- if loop.index0 > ns.last_query_index %}\n            {%- if loop.last or (not loop.last and reasoning_content) %}\n                {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}\n            {%- else %}\n                {{- '<|im_start|>' + message.role + '\\n' + content }}\n            {%- endif %}\n        {%- else %}\n            {{- '<|im_start|>' + message.role + '\\n' + content }}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and content) or (not loop.first) %}\n                    {{- '\\n' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- '<tool_call>\\n{\"name\": \"' }}\n                {{- tool_call.name }}\n                {{- '\", \"arguments\": ' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- '}\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {{- message.content }}\n        {{- '\\n</tool_response>' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if enable_thinking is defined and enable_thinking is false %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}": "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}",
}


def set_simplified_chat_template(ov_tokenizer_model, processor_chat_template=None):
    tokenizer_chat_template = None
    if processor_chat_template is not None:
        ov_tokenizer_model.set_rt_info(processor_chat_template, "chat_template")
    if ov_tokenizer_model.has_rt_info("chat_template"):
        tokenizer_chat_template = ov_tokenizer_model.get_rt_info("chat_template")
    if tokenizer_chat_template is not None:
        tokenizer_chat_template_v = tokenizer_chat_template.value
        if not isinstance(tokenizer_chat_template_v, dict):
            tokenizer_chat_template_v = {"default": tokenizer_chat_template_v}
        for chat_template in tokenizer_chat_template_v.values():
            simplified_chat_template = COMPLEX_CHAT_TEMPLATES.get(chat_template)
            if simplified_chat_template is not None:
                ov_tokenizer_model.set_rt_info(simplified_chat_template, "simplified_chat_template")
                break
    return ov_tokenizer_model


SKIP_CHECK_TRACE_MODELS = (
    "deepseek",
    "deepseek-v2",
    "deepseek_v3",
    "esm",
    "levit",
    "llama4",
)


def allow_skip_tracing_check(library_name, model_type):
    if library_name in ["diffusers", "sentence_transformers"]:
        return True
    return model_type in SKIP_CHECK_TRACE_MODELS


# TO DO: load_preprocessors should be removed once this is included in https://github.com/huggingface/optimum/blob/fa87c66967595b8af4de529500868840a3443611/optimum/utils/save_utils.py#L27 (
def load_preprocessors(
    src_name_or_path: Union[str, Path], subfolder: str = "", trust_remote_code: bool = False, model_type: str = None
):
    preprocessors = maybe_load_preprocessors(
        src_name_or_path, subfolder=subfolder, trust_remote_code=trust_remote_code
    )
    if model_type == "fun_asr":
        # FunASR has no root tokenizer; it lives in the bundled Qwen3 LLM subfolder. Load it so that
        # the OpenVINO tokenizer/detokenizer IR gets exported alongside the model.
        from transformers import AutoTokenizer, PreTrainedTokenizerBase

        # Drop any spurious tokenizer picked up from the root (e.g. a default empty BertTokenizer),
        # otherwise maybe_convert_tokenizers would export that broken tokenizer instead of the Qwen3 one.
        preprocessors = [p for p in preprocessors if not isinstance(p, PreTrainedTokenizerBase)]
        try:
            preprocessors.append(
                AutoTokenizer.from_pretrained(
                    src_name_or_path, subfolder="Qwen3-0.6B", trust_remote_code=trust_remote_code
                )
            )
        except Exception as e:
            raise RuntimeError(
                "Failed to load FunASR Qwen3 tokenizer from subfolder 'Qwen3-0.6B'. "
                "This tokenizer is required to export OpenVINO tokenizer/detokenizer IR for FunASR."
            ) from e
    if model_type == "mistral3" and not preprocessors and not subfolder:
        # Checkpoints published in Mistral's own format (e.g. Mistral-Small-3.2-24B-Instruct-2506) ship only
        # tekken.json, which transformers resolves to MistralCommonTokenizer. That class rejects the `subfolder`
        # argument maybe_load_preprocessors always passes, and the resulting error is swallowed there, so without
        # this retry the model would be exported without any tokenizer.
        from transformers import AutoTokenizer

        try:
            preprocessors.append(AutoTokenizer.from_pretrained(src_name_or_path, trust_remote_code=trust_remote_code))
        except Exception as ex:
            logger.warning(f"Tokenizer could not be loaded from {src_name_or_path}, saving failed with {ex}")
    if model_type == "phi4mm":
        # audio feature extractor config overrides image processor config during saving, need to save it explicitly
        try:
            preprocessors.append(
                AutoImageProcessor.from_pretrained(
                    src_name_or_path, subfolder=subfolder, trust_remote_code=trust_remote_code
                )
            )
        except Exception:
            pass
    if model_type == "minicpmv4_7":
        # The checkpoint processor configs point at remote code and transformers has no AutoProcessor mapping for
        # minicpmv4_7, so the processor is not saved otherwise. Assemble it from the native classes (MiniCPM-V 4.7
        # reuses the 4.6 image and video processors), so the exported model can be loaded with AutoProcessor.
        try:
            preprocessors.append(load_minicpmv4_7_processor(src_name_or_path, subfolder=subfolder))
        except Exception as ex:
            logger.warning(f"MiniCPM-V 4.7 processor could not be loaded from {src_name_or_path}: {ex}")
    if model_type == "qwen4_moe" and not any(isinstance(p, ProcessorMixin) for p in preprocessors):
        # the root tokenizer and processor need remote code
        try:
            tokenizer, processor = load_qwen4_moe_processor(src_name_or_path, subfolder=subfolder)
            # the root tokenizer has no chat template
            preprocessors = [tokenizer, processor, processor.image_processor, processor.video_processor]
        except Exception as ex:
            logger.warning(f"Qwen4-MoE processor could not be loaded from {src_name_or_path}: {ex}")
    return preprocessors


def load_qwen4_moe_processor(model_name_or_path: Union[str, Path], subfolder: str = ""):
    from transformers import AutoTokenizer, Qwen3VLProcessor

    # Why: the configs in the root refer to remote code, and the tokenizer there (tiktoken) has no chat template.
    # `tokenizer-compat` of the checkpoint has the tokenizer and the chat template for transformers.
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, subfolder=os.path.join(subfolder, "tokenizer-compat"), trust_remote_code=False
    )
    processor = Qwen3VLProcessor.from_pretrained(model_name_or_path, subfolder=subfolder, tokenizer=tokenizer)
    processor.chat_template = tokenizer.chat_template
    for component in (tokenizer, processor, processor.image_processor, processor.video_processor):
        # do not save references to remote code
        if hasattr(component, "auto_map"):
            del component.auto_map
    return tokenizer, processor


# TODO: remove load_minicpmv4_7_processor once official 4.7 checkpoints are published
def load_minicpmv4_7_processor(model_name_or_path: Union[str, Path], subfolder: str = ""):
    from transformers import (
        AutoTokenizer,
        MiniCPMV4_6ImageProcessor,
        MiniCPMV4_6VideoProcessor,
        MiniCPMV4_7Processor,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, subfolder=subfolder)
    return MiniCPMV4_7Processor(
        image_processor=MiniCPMV4_6ImageProcessor.from_pretrained(model_name_or_path, subfolder=subfolder),
        video_processor=MiniCPMV4_6VideoProcessor.from_pretrained(model_name_or_path, subfolder=subfolder),
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
    )


def patch_qwenvl_configs():
    from transformers import Qwen2_5_VLConfig, Qwen2VLConfig

    original_getattribute_2 = Qwen2VLConfig.__getattribute__

    def model_type_preserving_getattribute_2(self, name):
        if name == "model_type":
            return "qwen2_vl"
        else:
            return original_getattribute_2(self, name)

    Qwen2VLConfig.__getattribute__ = model_type_preserving_getattribute_2

    original_getattribute_25 = Qwen2_5_VLConfig.__getattribute__

    def model_type_preserving_getattribute_25(self, name):
        if name == "model_type":
            return "qwen2_5_vl"
        else:
            return original_getattribute_25(self, name)

    Qwen2_5_VLConfig.__getattribute__ = model_type_preserving_getattribute_25
