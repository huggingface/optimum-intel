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
import functools
import gc
import inspect
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

from huggingface_hub import snapshot_download
from transformers.generation import GenerationMixin
from transformers.models.speecht5.modeling_speecht5 import SpeechT5HifiGan
from transformers.utils import is_torch_available

from openvino import Model, save_model
from openvino.exceptions import OVTypeError
from openvino.tools.ovc import convert_model
from optimum.exporters.openvino.dflash_utils import (
    DFLASH2_GPU_MIN_ACTIVATIONS_SCALE_FACTOR,
    DFLASH2_OPTIONAL_CONFIG_FIELDS,
    DFLASH_ARCHITECTURES,
    MarkovHeadSpec,
    config_architecture,
    parse_and_validate_dflash_config,
)
from optimum.exporters.openvino.utils import (
    MULTI_MODAL_TEXT_GENERATION_MODELS,
    ONNX_SUPPORTED_ARCHITECTURES,
    OV_XML_FILE_NAME,
    _get_dynamic_shapes_info,
    _get_input_info,
    _get_kokoro_submodels_fn_and_export_configs,
    _get_model_dtype,
    _get_open_clip_submodels_fn_and_export_configs,
    _get_qwen3_tts_submodels_fn_and_export_configs,
    _normalize_dummy_inputs,
    allow_skip_tracing_check,
    check_transformers_version_compatibility,
    clear_class_registry,
    remove_none_from_dummy_inputs,
    save_config,
    save_preprocessors,
    set_simplified_chat_template,
)
from optimum.exporters.tasks import TasksManager
from optimum.exporters.utils import (
    DECODER_NAME,
    ENCODER_NAME,
    _get_submodels_for_export_encoder_decoder,
    get_diffusion_models_for_export,
)
from optimum.exporters.utils import (
    _get_submodels_and_export_configs as _default_get_submodels_and_export_configs,
)
from optimum.intel.utils.import_utils import (
    _diffusers_version,
    _kokoro_version,
    _nncf_version,
    _open_clip_version,
    _optimum_intel_version,
    _optimum_version,
    _timm_version,
    _torch_version,
    _transformers_version,
    compare_versions,
    is_diffusers_available,
    is_nncf_available,
    is_transformers_version,
)
from optimum.utils import DEFAULT_DUMMY_SHAPES

from ...intel.utils.modeling_utils import _infer_library_from_model_or_model_class
from .stateful import (
    ensure_export_task_support_stateful,
    ensure_model_type_support_stateful,
    ensure_stateful_is_available,
    patch_stateful,
)
from .utils_annotations import add_hidden_states_rt_info, add_mtp_hidden_states_rt_info


logger = logging.getLogger(__name__)

if is_torch_available():
    import torch.nn as nn
    from transformers.modeling_utils import PreTrainedModel

if is_diffusers_available():
    from diffusers import DiffusionPipeline, ModelMixin


if TYPE_CHECKING:
    from transformers.configuration_utils import PretrainedConfig

    from optimum.exporters.openvino.base import OpenVINOConfig
    from optimum.intel.openvino.configuration import OVConfig


def _set_runtime_options(
    models_and_export_configs: Dict[
        str,
        Tuple[Union["PreTrainedModel", "ModelMixin", "DiffusionPipeline"], "OpenVINOConfig"],
    ],
    task: str,
    library_name: str,
    quantized_model: bool,
):
    for model_name in models_and_export_configs.keys():
        _, sub_export_config = models_and_export_configs[model_name]
        if not hasattr(sub_export_config, "runtime_options"):
            sub_export_config.runtime_options = {}
        # A Markov head is not a decoder; the plugins apply these options when they compile a model.
        if getattr(sub_export_config, "markov_head_model", False):
            continue
        uses_decoder_runtime_options = (
            "text-generation" in task
            or ("image-text-to-text" in task and model_name == "language_model")
            or getattr(sub_export_config, "stateful", False)
        )
        if uses_decoder_runtime_options and not getattr(sub_export_config, "dflash2", False):
            sub_export_config.runtime_options["ACTIVATIONS_SCALE_FACTOR"] = "8.0"
        if not quantized_model and uses_decoder_runtime_options:
            sub_export_config.runtime_options["KV_CACHE_PRECISION"] = "f16"
        # Gemma vision embedders produce activations large enough to overflow in
        # fp16, so scale them down at runtime the same way the language model does.
        if model_name == "vision_embeddings_model" and getattr(
            getattr(sub_export_config, "_orig_config", None), "model_type", None
        ) in {"gemma3n", "gemma4_unified"}:
            sub_export_config.runtime_options["ACTIVATIONS_SCALE_FACTOR"] = "8.0"
        # Qwen3-TTS decoder stacks are stateful, but that is decided per model in
        # `_get_submodels_and_export_configs` rather than on the export config, so the check above
        # misses them. Without the scale the code predictor logits overflow fp16 on GPU.
        if library_name == "qwen3_tts" and model_name in ("talker_model", "code_predictor_model"):
            sub_export_config.runtime_options["ACTIVATIONS_SCALE_FACTOR"] = "8.0"
        # The Fun-ASR-Nano decoder overflows fp16 on GPU and only emits token 0 without activation
        # scaling. The GPU plugin ignores the default 8.0 written above for LLM-like (KV-cache) models,
        # so use a non-default value that the plugin applies (openvinotoolkit/openvino#39233).
        if (
            library_name == "funasr"
            and model_name == DECODER_NAME
            and getattr(getattr(sub_export_config, "_config", None), "export_model_type", None) == "fun_asr"
        ):
            sub_export_config.runtime_options["ACTIVATIONS_SCALE_FACTOR"] = "4.0"
        # SenseVoiceSmall overflows fp16 on GPU (NaN logits); avoid the 8.0 exporter default, as for Fun-ASR-Nano.
        if (
            library_name == "funasr"
            and getattr(getattr(sub_export_config, "_config", None), "export_model_type", None) == "sense_voice"
        ):
            sub_export_config.runtime_options["ACTIVATIONS_SCALE_FACTOR"] = "4.0"
        # GraniteMoeHybrid (Granite-4.0) overflows fp16 on GPU and emits only token 0 ("!") without
        # activation scaling. Because the GPU plugin ignores the default 8.0 for LLMs
        # (openvinotoolkit/openvino#39233), set a non-default scale factor that the plugin applies.
        if getattr(getattr(sub_export_config, "_config", None), "model_type", None) == "granitemoehybrid":
            sub_export_config.runtime_options["ACTIVATIONS_SCALE_FACTOR"] = "4.0"


def _save_model(
    model,
    path: str,
    ov_config: Optional["OVConfig"] = None,
    library_name: Optional[str] = None,
    config: "OpenVINOConfig" = None,
    source_model=None,
):
    compress_to_fp16 = ov_config is not None and ov_config.dtype == "fp16"
    model = _add_version_info_to_model(model, library_name)

    runtime_options = config.runtime_options if hasattr(config, "runtime_options") else {}
    model = _add_runtime_options_to_rt_info(model, runtime_options)

    if getattr(config, "eagle3", False):
        model = _add_eagle3_mode_to_rt_info(model)
    is_dflash = getattr(config, "dflash", False)
    if is_dflash:
        model = _add_dflash_mode_to_rt_info(
            model,
            config._config,
            candidate_position_offset=getattr(config, "candidate_position_offset", 1),
            markov_head=getattr(config, "markov_head", None),
            markov_head_model=getattr(config, "markov_head_model", False),
        )
    if (
        source_model is not None
        and not is_dflash
        and getattr(getattr(source_model, "config", None), "model_type", None)
        in {
            "qwen3",
            "qwen3_moe",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen3_5_text",
            "qwen3_5_moe_text",
            "gemma4",
            "muse_glimmer",
            "muse_glimmer_text",
            "minicpmv4_7",
            "minicpm5_moe",
        }
    ):
        add_hidden_states_rt_info(source_model, model, config)
    if getattr(getattr(config, "_config", None), "model_type", None) in {
        "qwen4_exp_text",
        "qwen4_moe_text",
        "qwen4_text",
    }:
        add_mtp_hidden_states_rt_info(model, config)

    save_model(model, path, compress_to_fp16)
    del model
    gc.collect()


def export(
    model: Union["PreTrainedModel", "ModelMixin", "DiffusionPipeline"],
    config: "OpenVINOConfig",
    output: Path,
    device: str = "cpu",
    input_shapes: Optional[Dict] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
    ov_config: Optional["OVConfig"] = None,
    stateful: bool = True,
    patch_16bit_model: bool = False,
    library_name: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """
    Exports a Pytorch model to an OpenVINO Intermediate Representation.

    Args:
        model ([`PreTrainedModel`]):
            The model to export.
        config ([`~exporters.openvino.config.OpenVINOConfig`]):
            The OpenVINO configuration associated with the exported model.
        output (`Path`):
            Directory to store the exported model.
        device (`str`, *optional*, defaults to `cpu`):
            The device on which the model will be exported. Either `cpu` or `cuda`. Only PyTorch is supported for
            export on CUDA devices.
        ov_config (`OVConfig`, *optional*):
            The configuration containing the parameters related to quantization.
        input_shapes (`Optional[Dict]`, defaults to `None`):
            If specified, allows to use specific shapes for the example input provided to the exporter.
        stateful (`bool`, defaults to `True`):
            Produce stateful model where all kv-cache inputs and outputs are hidden in the model and are not exposed as model inputs and outputs. Applicable only for decoder models.

    Returns:
        `Tuple[List[str], List[str]]`: A tuple with an ordered list of the model's inputs, and the named inputs from
        the OpenVINO configuration.
    """
    if not is_torch_available():
        raise ImportError(
            "Cannot convert because torch is not installed. "
            "Please install torch with `pip install torch` and try again."
        )

    if "diffusers" in str(model.__class__) and not is_diffusers_available():
        raise ImportError("The package `diffusers` is required to export diffusion models to OpenVINO.")

    check_transformers_version_compatibility(config)

    if stateful:
        # This will be checked anyway after the model conversion, but checking it earlier will save time for a user if not suitable version is used
        stateful = ensure_stateful_is_available()

    if is_torch_available() and isinstance(model, nn.Module):
        return export_pytorch(
            model,
            config,
            output,
            device=device,
            input_shapes=input_shapes,
            ov_config=ov_config,
            model_kwargs=model_kwargs,
            stateful=stateful,
            patch_16bit_model=patch_16bit_model,
            library_name=library_name,
        )
    else:
        raise RuntimeError("You either provided a non-PyTorch model or the PyTorch library is not installed.")


def export_pytorch(
    model: Union["PreTrainedModel", "ModelMixin"],
    config: "OpenVINOConfig",
    output: Path,
    device: str = "cpu",
    input_shapes: Optional[Dict] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
    ov_config: Optional["OVConfig"] = None,
    stateful: bool = False,
    patch_16bit_model: bool = False,
    library_name: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """
    Exports a PyTorch model to an OpenVINO Intermediate Representation.

    Args:
        model ([`PreTrainedModel`]):
            The model to export.
        config ([`~exporters.openvino.config.OpenVINOConfig`]):
            The configuration associated with the exported model.
        output (`Path`):
            Directory to store the exported model.
        device (`str`, defaults to `"cpu"`):
            The device on which the model will be exported. Either `cpu` or `cuda`. Only PyTorch is supported for
            export on CUDA devices.
        input_shapes (`optional[Dict]`, defaults to `None`):
            If specified, allows to use specific shapes for the example input provided to the exporter.
        model_kwargs (optional[Dict[str, Any]], defaults to `None`):
            Additional kwargs for model export
        ov_config (`OVConfig`, *optional*):
            The configuration containing the parameters related to quantization.
        stateful (`bool`, defaults to `False`):
            Produce stateful model where all kv-cache inputs and outputs are hidden in the model and are not exposed as model inputs and outputs. Applicable only for decoder models.

    Returns:
        `Tuple[List[str], List[str], bool]`: A tuple with an ordered list of the model's inputs, and the named inputs from
        the OpenVINO configuration and boolean flag - was legacy OpenVINO path were applied to model or not.
    """
    import torch
    from torch.utils._pytree import tree_map

    from openvino.frontend.pytorch.ts_decoder import TorchScriptPythonDecoder
    from optimum.exporters.utils import check_dummy_inputs_are_allowed

    logger.info(f"Using framework PyTorch: {torch.__version__}")
    output = Path(output)

    # TODO: temporary solution but statefulness should be added to the export config earlier
    config.stateful = stateful

    with torch.no_grad():
        if hasattr(model, "config"):
            model.config.torchscript = False
            model.config.return_dict = True
        model.eval()

        # Check if we need to override certain configuration item
        if config.values_override is not None:
            logger.info(f"Overriding {len(config.values_override)} configuration item(s)")
            for override_config_key, override_config_value in config.values_override.items():
                logger.info(f"\t- {override_config_key} -> {override_config_value}")
                setattr(model.config, override_config_key, override_config_value)

        if input_shapes is None:
            input_shapes = {}  # will use the defaults from DEFAULT_DUMMY_SHAPES

        # Check that inputs match, and order them properly
        dummy_inputs = config.generate_dummy_inputs(framework="pt", **input_shapes)
        device = torch.device(device)
        if device.type == "cuda" and torch.cuda.is_available():
            model.to(device)
            dummy_inputs = tree_map(
                lambda value: value.to(device) if isinstance(value, torch.Tensor) else value, dummy_inputs
            )

        dummy_inputs = config.rename_ambiguous_inputs(dummy_inputs)
        dummy_inputs, dict_inputs = remove_none_from_dummy_inputs(dummy_inputs)
        # TorchScript used behind OpenVINO conversion. Optimum supports only return_dict=True models for patching,
        # while TorchScript do not support dictionary with values of mixed types (e.g. Tensor and None) in model input/output
        # To handle it, additional wrapper on patcher forward applied.
        # model.config.torchscript = True can not be used for patching, because it overrides return_dict to False
        patcher = config.patch_model_for_export(model, model_kwargs=model_kwargs)
        patched_forward = patcher.patched_forward
        dummy_input_keys = list(dummy_inputs.keys())

        @functools.wraps(patched_forward)
        def ts_patched_forward(*args, **kwargs):
            ordered_example_inputs = [
                param
                for param in inspect.signature(
                    patcher.orig_forward if library_name != "sentence_transformers" else patcher.patched_forward
                ).parameters
                if param in dummy_input_keys
            ]
            kwargs.update(zip(ordered_example_inputs, args))
            for i in range(len(dict_inputs)):
                input_name, keys = dict_inputs[i]
                tuple_input = kwargs[input_name]
                input_dict = dict(zip(keys, tuple_input))
                kwargs[input_name] = input_dict
            outputs = patched_forward(**kwargs)
            return tuple([value if not isinstance(value, list) else tuple(value) for value in outputs.values()])

        patcher.patched_forward = ts_patched_forward

        ts_decoder_kwargs = {}
        model_config = getattr(model, "config", {})
        model_type = getattr(model_config, "model_type", "")
        if allow_skip_tracing_check(library_name, model_type):
            ts_decoder_kwargs["trace_kwargs"] = {"check_trace": False}

        with patcher:
            check_dummy_inputs_are_allowed(model, dummy_inputs)
            input_info = _get_input_info(model, config, dummy_inputs)
            torch_export = os.getenv("OPENVINO_DYNAMO_EXPORT", "false").lower() == "true"
            if torch_export:
                if hasattr(torch.ops, "_prepare_4d_causal_attention_mask_for_sdpa"):
                    # patch_everywhere breaks torch.ops namespace
                    del torch.ops._prepare_4d_causal_attention_mask_for_sdpa
                dynamic_shapes = _get_dynamic_shapes_info(model, config, dummy_inputs)
                _export_kwargs = {"args": (), "kwargs": _normalize_dummy_inputs(dummy_inputs, _get_model_dtype(model))}
                _export_kwargs["dynamic_shapes"] = dynamic_shapes

                ep = torch.export.export_for_training(model, **_export_kwargs)

                ov_model = convert_model(ep)
            else:
                if patch_16bit_model:
                    from openvino.frontend.pytorch.patch_model import __make_16bit_traceable

                    __make_16bit_traceable(model)

                conversion_extensions = getattr(patcher, "conversion_extensions", None)
                module_extensions = getattr(patcher, "module_extensions", None)
                if module_extensions is not None:
                    ts_decoder_kwargs["module_extensions"] = module_extensions
                ts_decoder = TorchScriptPythonDecoder(model, example_input=dummy_inputs, **ts_decoder_kwargs)
                ov_model = convert_model(
                    ts_decoder,
                    example_input=dummy_inputs,
                    input=[(item.shape, item.type) for item in input_info],
                    extension=conversion_extensions,
                )

                if patch_16bit_model:
                    from openvino.frontend.pytorch.patch_model import unpatch_model

                    unpatch_model(model, "_openvino_module_extension_patch_orig_forward")

        ov_model.validate_nodes_and_infer_types()  # TODO: remove as unnecessary validation?

        output_names = list(config.outputs.keys())
        for idx, out_tensor in enumerate(ov_model.outputs):
            if idx < len(output_names):
                out_tensor.get_tensor().set_names({output_names[idx]})

        input_names = [item.name for item in input_info]
        for idx, inp_tensor in enumerate(ov_model.inputs):
            input_name = input_names[idx]
            inp_tensor.get_tensor().set_names({input_name})

        if stateful:
            patch_stateful(model.config, ov_model)

        library_name = _infer_library_from_model_or_model_class(model=model, library_name=library_name)

        _save_model(
            ov_model,
            output,
            ov_config=ov_config,
            library_name=library_name,
            config=config,
            source_model=model,
        )
        clear_class_registry()
        del ov_model
        del model
        gc.collect()
    return input_names, output_names, False


def export_models(
    models_and_export_configs: Dict[
        str, Tuple[Union["PreTrainedModel", "ModelMixin", "DiffusionPipeline"], "OpenVINOConfig"]
    ],
    output_dir: Path,
    output_names: Optional[List[str]] = None,
    device: str = "cpu",
    input_shapes: Optional[Dict] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
    ov_config: Optional["OVConfig"] = None,
    stateful: bool = True,
    patch_16bit_model: bool = False,
    library_name: Optional[str] = None,
) -> Tuple[List[List[str]], List[List[str]]]:
    """
    Export the models to OpenVINO IR format

    Args:
        models_and_export_configs (Dict[ str, Tuple[Union["PreTrainedModel", "ModelMixin"], "OpenVINOConfig"]):
        output_dir (Path): output directory for saving models
        output_names (Optional[List[str]], optional, Defaults to None): model output names
        device (str, optional, Defaults to "cpu"):
            The device on which the model will be exported. Either `cpu` or `cuda`. Only PyTorch is supported for
            export on CUDA devices.
        input_shapes (Optional[Dict], optional, Defaults to None):
            If specified, allows to use specific shapes for the example input provided to the exporter.
        ov_config (`OVConfig`, *optional*):
            The configuration containing the parameters related to quantization.
        model_kwargs (Optional[Dict[str, Any]], optional):
            Additional kwargs for model export.
        stateful (`bool`, defaults to `True`)
            Produce stateful model where all kv-cache inputs and outputs are hidden in the model and are not exposed as model inputs and outputs. Applicable only for decoder models.

    Raises:
        ValueError: if custom names set not equal of number of models

    Returns:
        list of input_names and output_names from OpenVINO configuration
    """

    outputs = []

    if output_names is not None and len(output_names) != len(models_and_export_configs):
        raise ValueError(
            f"Provided custom names {output_names} for the export of {len(models_and_export_configs)} models. Please provide the same number of names as models to export."
        )

    for i, model_name in enumerate(models_and_export_configs.keys()):
        submodel, sub_export_config = models_and_export_configs[model_name]
        output_name = output_names[i] if output_names is not None else Path(model_name + ".xml")
        output_path = output_dir / output_name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        outputs.append(
            export(
                model=submodel,
                config=sub_export_config,
                output=output_path,
                device=device,
                input_shapes=input_shapes,
                model_kwargs=model_kwargs,
                ov_config=ov_config,
                stateful=stateful[i] if isinstance(stateful, (list, tuple)) else stateful,
                patch_16bit_model=patch_16bit_model,
                library_name=library_name,
            )
        )

    outputs = list(map(list, zip(*outputs)))
    return outputs


def _iter_kokoro_voice_pt_files(repo_id_or_path: str) -> Iterator[Tuple[str, Path]]:
    """Yield (voice_name, local_pt_path) for each Kokoro voice .pt file.

    A local directory is globbed directly. A remote Hub repo id is resolved by downloading
    each voice into a temporary directory that is removed once iteration completes.
    """
    import tempfile

    from huggingface_hub import hf_hub_download, list_repo_files

    if Path(repo_id_or_path).is_dir():
        local_paths = sorted(Path(repo_id_or_path).glob("voices/*.pt"))
        logger.info(f"Found {len(local_paths)} voice files in {repo_id_or_path}.")
        for pt_path in local_paths:
            yield pt_path.stem, pt_path
        return

    try:
        repo_files = list_repo_files(repo_id=repo_id_or_path)
    except Exception as e:
        logger.warning(f"Could not list files for {repo_id_or_path}: {e}. Skipping voice export.")
        return

    remote_paths = sorted(path for path in repo_files if path.startswith("voices/") and path.endswith(".pt"))
    logger.info(f"Found {len(remote_paths)} voice files in {repo_id_or_path}.")
    with tempfile.TemporaryDirectory(prefix="kokoro_voice_pt_") as tmp_dir:
        for remote_path in remote_paths:
            local_pt = Path(hf_hub_download(repo_id=repo_id_or_path, filename=remote_path, local_dir=tmp_dir))
            yield Path(remote_path).stem, local_pt


def _save_kokoro_config_and_assets(model, output: Path):
    """Save Kokoro model config.json and export voice embeddings."""
    import json
    import urllib.request

    import numpy as np
    import torch

    repo_id_or_path = getattr(model, "_kokoro_repo_id", None)

    # Save config.json
    config_dict = {}
    for key in vars(model.config):
        if not key.startswith("_"):
            config_dict[key] = getattr(model.config, key)
    config_path = output / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2)

    # Save misaki data files from GitHub to data dir of output directory
    try:
        MISAKI_DATA_URL = "https://raw.githubusercontent.com/hexgrad/misaki/main/misaki/data"
        MISAKI_DATA_FILES = [
            "gb_gold.json",
            "gb_silver.json",
            "us_gold.json",
            "us_silver.json",
            "vi_acronyms.json",
            "vi_symbols.json",
            "vi_teencode.json",
            "ja_words.txt",
        ]
        data_out = output / "data"
        data_out.mkdir(parents=True, exist_ok=True)
        for fname in MISAKI_DATA_FILES:
            url = f"{MISAKI_DATA_URL}/{fname}"
            dest = data_out / fname
            try:
                urllib.request.urlretrieve(url, dest)
                logger.info(f"Downloaded misaki data file: {fname}")
            except Exception as e:
                logger.warning(f"Failed to download {fname} from {url}: {e}")
    except Exception as e:
        logger.warning(f"Could not download misaki data files: {e}")

    if repo_id_or_path is None:
        return

    # Export voice embeddings to .bin format
    voices_dir = output / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    for voice_name, pt_path in _iter_kokoro_voice_pt_files(repo_id_or_path):
        voice_obj = torch.load(pt_path, map_location="cpu", weights_only=True)
        if isinstance(voice_obj, dict):
            voice_obj = next((v for v in voice_obj.values() if torch.is_tensor(v)), None)
        if not torch.is_tensor(voice_obj):
            logger.warning(f"Unsupported voice format in {pt_path}, skipping.")
            continue

        voice_tensor = voice_obj.detach().cpu().to(torch.float32).contiguous()
        voice_bin = voices_dir / f"{voice_name}.bin"
        np.asarray(voice_tensor.numpy(), dtype=np.float32).tofile(voice_bin)
        logger.info(f"Exported voice {voice_name} -> {voice_bin}")


def _save_qwen3_tts_config_and_assets(model, output: Path):
    """Materialize the original Qwen3-TTS repository files alongside the exported IRs.

    The OpenVINO runtime (:class:`optimum.intel.openvino.modeling_text2speech._OVModelForQwen3TTS`)
    rebuilds the ``qwen_tts`` pipeline from these files and loads the exported IRs for every
    neural component, so the original configs, tokenizer and processor assets must be present
    in ``output``. Two classes of file are left out: OpenVINO IRs that already live in the
    source directory (so a freshly exported graph is not clobbered) and the checkpoints
    themselves.
    """
    import shutil

    repo_id = getattr(model, "_qwen3_tts_repo_id", None)
    if repo_id is None:
        return

    # Checkpoint files are not copied into a Qwen3-TTS export: every parameter of the model - the
    # two decoder stacks, the embedding tables and output heads, the speaker encoder and both codec
    # directions - lives in an exported IR, and the runtime rebuilds the ``qwen_tts`` module tree
    # from its configs alone. The configs, tokenizer, and processor assets are still required and
    # are copied as usual.
    weight_patterns = (
        "*.safetensors",
        "*.safetensors.index.json",
        "*.bin",
        "*.bin.index.json",
        "*.pt",
        "*.pth",
    )

    output = Path(output)
    src = Path(repo_id)
    if not src.is_dir():
        # Resolve the repo into the Hugging Face cache - where the checkpoint already sits, since
        # the model was loaded from it - and copy from there exactly as from a local checkout.
        # Downloading with ``local_dir=output`` instead would leave ``huggingface_hub``'s per-file
        # ``.lock``/``.metadata`` bookkeeping behind in ``output/.cache/huggingface``.
        src = Path(
            snapshot_download(
                repo_id=str(repo_id),
                ignore_patterns=[
                    *weight_patterns,
                    *[f"speech_tokenizer/{pattern}" for pattern in weight_patterns],
                ],
            )
        )

    # Repository bookkeeping and any IR a source directory already holds (so a freshly exported
    # graph is not clobbered) are not part of the export.
    skip_names = {".git", ".gitattributes", ".cache", "openvino_talker_model.xml", "openvino_talker_model.bin"}
    ignore_weights = shutil.ignore_patterns(*weight_patterns)

    # Exporting a directory onto itself: the assets are already in place, and copying would
    # raise SameFileError on the nested `speech_tokenizer` directory.
    if output.is_dir() and src.resolve() == output.resolve():
        return

    for item in src.iterdir():
        if item.name in skip_names or ignore_weights(str(src), [item.name]):
            continue
        dest = output / item.name
        if item.is_dir():
            shutil.copytree(item, dest, dirs_exist_ok=True, ignore=ignore_weights)
        else:
            if dest.resolve() == item.resolve():
                continue
            shutil.copy2(item, dest)


def _save_sensevoice_config_and_assets(model, output: Path):
    """Save SenseVoiceSmall config.json and the CMVN statistics.

    The exported folder contains a single ``openvino_model.xml`` alongside ``am.mvn`` (feature CMVN
    statistics), so the runtime can preprocess audio without a ``funasr`` dependency.
    """
    from optimum.intel.openvino.modeling_funasr import copy_sensevoice_cmvn

    output = Path(output)
    save_config(model.config, output)

    source = getattr(model, "_sensevoice_source", None)
    if source is None:
        logger.warning("SenseVoice source path unknown; skipping CMVN export.")
        return

    copy_sensevoice_cmvn(source, output)


def export_from_model(
    model: Union["PreTrainedModel", "ModelMixin", "DiffusionPipeline"],
    output: Union[str, Path],
    task: Optional[str] = None,
    ov_config: Optional["OVConfig"] = None,
    stateful: bool = True,
    model_kwargs: Optional[Dict[str, Any]] = None,
    custom_export_configs: Optional[Dict[str, "OpenVINOConfig"]] = None,
    fn_get_submodels: Optional[Callable] = None,
    preprocessors: List = None,
    device: str = "cpu",
    trust_remote_code: bool = False,
    patch_16bit_model: bool = False,
    **kwargs_shapes,
):
    model_kwargs = model_kwargs or {}
    # `stateful` is narrowed below by what *this* model's task supports. Nested exports (LTX-2.5's prompt
    # enhancer) are a different task, so they need the caller's request, not the narrowed value.
    requested_stateful = stateful
    # IRs written by nested `export_from_model` calls, which the caller still needs to see (auto
    # compression sizes every returned path) but which are not this model's own components.
    nested_submodel_paths = []

    if ov_config is not None and ov_config.quantization_config and not is_nncf_available():
        raise ImportError(
            f"Compression of the weights to {ov_config.quantization_config} requires nncf, please install it with `pip install nncf`"
        )

    library_name = _infer_library_from_model_or_model_class(model)
    if library_name not in ("open_clip", "kokoro", "qwen3_tts", "funasr"):
        TasksManager.standardize_model_attributes(model, library_name=library_name)

    if hasattr(model.config, "export_model_type") and model.config.export_model_type is not None:
        model_type = model.config.export_model_type
    else:
        model_type = getattr(model.config, "model_type", None) or ""

    if model_type in ONNX_SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"The OpenVINO export of {model_type} models is not officially supported by optimum-intel and has been removed."
        )

    custom_architecture = library_name == "transformers" and model_type not in TasksManager._SUPPORTED_MODEL_TYPE

    if task is not None and task != "auto":
        task = TasksManager.map_from_synonym(task)
    else:
        if library_name in ("kokoro", "qwen3_tts"):
            task = "text-to-audio"
        else:
            try:
                task = TasksManager._infer_task_from_model_or_model_class(model=model)
            except (ValueError, KeyError) as e:
                raise RuntimeError(
                    f"The model task could not be automatically inferred in `export_from_model`. Please provide the argument `task` with the relevant task from {', '.join(TasksManager.get_all_tasks())}. Detailed error: {e}"
                )

        if (
            not custom_architecture
            and library_name != "diffusers"
            and task + "-with-past"
            in TasksManager.get_supported_tasks_for_model_type(model_type, "openvino", library_name=library_name)
        ):
            # -with-past is the default.
            task = task + "-with-past"

        logger.info(f"Automatic task detection to: {task}.")

    is_encoder_decoder = getattr(getattr(model, "config", {}), "is_encoder_decoder", False)

    stateful = stateful and (
        ensure_export_task_support_stateful(task) or ensure_model_type_support_stateful(model_type)
    )

    if (
        stateful
        and is_encoder_decoder
        and not getattr(model, "_supports_cache_class", is_transformers_version(">=", "4.54"))
    ):
        stateful = False
    # TODO: support ov_config.py in the model repo
    if custom_architecture and custom_export_configs is None:
        raise ValueError(
            f"Trying to export a {model_type} model, that is a custom or unsupported architecture, but no custom export configuration was passed as `custom_export_configs`. Please refer to https://huggingface.co/docs/optimum/main/en/exporters/onnx/usage_guides/export_a_model#custom-export-of-transformers-models for an example on how to export custom models. Please open an issue at https://github.com/huggingface/optimum-intel/issues if you would like the model type {model_type} to be supported natively in the OpenVINO export."
        )

    if task.startswith("text-generation") and model.config.is_encoder_decoder:
        raise ValueError(
            f"model.config.is_encoder_decoder is True and task is `{task}`, which are incompatible. If the task was auto-inferred, please fill a bug report"
            f"at https://github.com/huggingface/optimum, if --task was explicitly passed, make sure you selected the right task for the model,"
            f" referring to `optimum.exporters.tasks.TaskManager`'s `_TRANSFORMERS_TASKS_TO_MODEL_LOADERS`."
        )
    if library_name != "diffusers" and model_type in TasksManager._UNSUPPORTED_CLI_MODEL_TYPE:
        raise ValueError(
            f"{model_type} is not supported yet. Only {list(TasksManager._SUPPORTED_CLI_MODEL_TYPE.keys())} are supported. "
            f"If you want to support {model_type} please propose a PR or open up an issue."
        )

    output = Path(output)
    if not output.exists():
        output.mkdir(parents=True)

    # Get the shapes to be used to generate dummy inputs
    input_shapes = {}
    for input_name in DEFAULT_DUMMY_SHAPES.keys():
        if input_name in ["height", "width"]:
            # use H and W from generator defaults
            continue
        input_shapes[input_name] = (
            kwargs_shapes[input_name] if input_name in kwargs_shapes else DEFAULT_DUMMY_SHAPES[input_name]
        )

    if library_name == "open_clip":
        custom_architecture = True
        custom_export_configs, fn_get_submodels = _get_open_clip_submodels_fn_and_export_configs(
            model, library_name, task, preprocessors, custom_export_configs, fn_get_submodels
        )

    if library_name == "kokoro":
        custom_architecture = True
        custom_export_configs, fn_get_submodels = _get_kokoro_submodels_fn_and_export_configs(
            model, library_name, task, preprocessors, custom_export_configs, fn_get_submodels
        )

    if library_name == "qwen3_tts":
        custom_architecture = True
        custom_export_configs, fn_get_submodels = _get_qwen3_tts_submodels_fn_and_export_configs(
            model, library_name, task, preprocessors, custom_export_configs, fn_get_submodels
        )

    is_sensevoice = library_name == "funasr" and getattr(model.config, "export_model_type", None) == "sense_voice"

    if library_name == "diffusers":
        export_config, models_and_export_configs = get_diffusion_models_for_export_ext(model, exporter="openvino")
        # A diffusion task is never a stateful one, so the request is checked per component: only a component with a
        # KV cache (e.g. the Qwen-Image-2.1 transformer) is made stateful.
        stateful_submodels = [
            requested_stateful and getattr(sub_export_config, "STATEFUL_KV_CACHE", False)
            for _, sub_export_config in models_and_export_configs.values()
        ]
    elif stateful and is_encoder_decoder and not custom_architecture:
        export_config, models_and_export_configs = _get_encoder_decoder_stateful_models_for_export(
            model=model, task=task, preprocessors=preprocessors, library_name=library_name, _variant="default"
        )
        stateful_submodels = [False, True]
    else:
        logging.disable(logging.INFO)
        export_config, models_and_export_configs, stateful_submodels = _get_submodels_and_export_configs(
            model=model,
            task=task,
            monolith=False,
            custom_export_configs=custom_export_configs if custom_export_configs is not None else {},
            custom_architecture=custom_architecture,
            fn_get_submodels=fn_get_submodels,
            preprocessors=preprocessors,
            library_name=library_name,
            model_kwargs=model_kwargs,
            _variant="default",
            exporter="openvino",
            stateful=stateful,
        )
        logging.disable(logging.NOTSET)

    if library_name == "open_clip":
        if hasattr(model.config, "save_pretrained"):
            model.config.save_pretrained(output)

        for preprocess in preprocessors:
            if hasattr(preprocess, "save_pretrained"):
                preprocess.save_pretrained(output)

        files_subpaths = ["openvino_" + model_name + ".xml" for model_name in models_and_export_configs.keys()]
    elif library_name == "kokoro":
        _save_kokoro_config_and_assets(model, output)
        files_subpaths = ["openvino_" + model_name + ".xml" for model_name in models_and_export_configs.keys()]
    elif library_name == "qwen3_tts":
        _save_qwen3_tts_config_and_assets(model, output)
        files_subpaths = ["openvino_" + model_name + ".xml" for model_name in models_and_export_configs.keys()]
    elif is_sensevoice:
        _save_sensevoice_config_and_assets(model, output)
        files_subpaths = ["openvino_" + model_name + ".xml" for model_name in models_and_export_configs.keys()]
    elif library_name != "diffusers":
        if is_transformers_version("<", "5"):
            # some model configs may have issues with loading without parameters initialization
            try:
                misplaced_generation_parameters = model.config._get_non_default_generation_parameters()
            except (AttributeError, KeyError, TypeError):
                misplaced_generation_parameters = {}
            if isinstance(model, GenerationMixin) and len(misplaced_generation_parameters) > 0:
                logger.warning(
                    "Moving the following attributes in the config to the generation config: "
                    f"{misplaced_generation_parameters}. You are seeing this warning because you've set "
                    "generation parameters in the model config, as opposed to in the generation config.",
                )
                for param_name, param_value in misplaced_generation_parameters.items():
                    setattr(model.generation_config, param_name, param_value)
                    setattr(model.config, param_name, None)

        # Saving the model config and preprocessor as this is needed sometimes.
        save_config(model.config, output)
        generation_config = getattr(model, "generation_config", None)
        if generation_config is not None:
            if not generation_config.do_sample and generation_config.temperature is not None:
                # Qwen/Qwen3-ASR-0.6B currently sets temperature with do_sample=False, making its generation config
                # invalid so Transformers won't save it. Remove this workaround once the checkpoint is fixed:
                # https://huggingface.co/Qwen/Qwen3-ASR-0.6B/discussions/13
                generation_config = copy.deepcopy(generation_config)
                generation_config.temperature = None
            try:
                generation_config.save_pretrained(output)
            except Exception as exception:
                logger.warning(
                    f"The generation config will not be saved, saving failed with following error:\n{exception}"
                )

        save_preprocessors(preprocessors, model.config, output, trust_remote_code)

        files_subpaths = ["openvino_" + model_name + ".xml" for model_name in models_and_export_configs.keys()]

    else:
        # save the subcomponent configuration
        for model_name in models_and_export_configs:
            subcomponent = models_and_export_configs[model_name][0]
            if hasattr(subcomponent, "save_config"):
                subcomponent.save_config(output / model_name)
            elif hasattr(subcomponent, "config") and hasattr(subcomponent.config, "save_pretrained"):
                subcomponent.config.save_pretrained(output / model_name)

        files_subpaths = [os.path.join(name_dir, OV_XML_FILE_NAME) for name_dir in models_and_export_configs]

        # Saving the additional components needed to perform inference.
        model.scheduler.save_pretrained(output.joinpath("scheduler"))

        feature_extractor = getattr(model, "feature_extractor", None)
        if feature_extractor is not None:
            feature_extractor.save_pretrained(output.joinpath("feature_extractor"))

        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.save_pretrained(output.joinpath("tokenizer"))

        tokenizer_2 = getattr(model, "tokenizer_2", None)
        if tokenizer_2 is not None:
            tokenizer_2.save_pretrained(output.joinpath("tokenizer_2"))

        tokenizer_3 = getattr(model, "tokenizer_3", None)
        if tokenizer_3 is not None:
            tokenizer_3.save_pretrained(output.joinpath("tokenizer_3"))
        processor = getattr(model, "processor", None)
        if processor is not None:
            processor.save_pretrained(output.joinpath("processor"))
        safety_checker = getattr(model, "safety_checker", None)
        if safety_checker is not None:
            safety_checker.save_pretrained(output.joinpath("safety_checker"))

        # Kept out of `files_subpaths`, which doubles as `output_names` for this model's own
        # `export_models` call below and must stay one name per component.
        nested_submodel_paths += _export_ltx2_prompt_enhancer(
            model,
            output,
            ov_config=ov_config,
            stateful=requested_stateful,
            trust_remote_code=trust_remote_code,
            device=device,
        )

        model.save_config(output)

    _set_runtime_options(
        models_and_export_configs,
        task,
        library_name,
        hasattr(ov_config, "quantization_config") and ov_config.quantization_config,
    )

    export_models(
        models_and_export_configs=models_and_export_configs,
        output_dir=output,
        output_names=files_subpaths,
        input_shapes=input_shapes,
        device=device,
        ov_config=ov_config,
        stateful=stateful_submodels,
        model_kwargs=model_kwargs,
        patch_16bit_model=patch_16bit_model,
        library_name=library_name,
    )

    return files_subpaths + nested_submodel_paths


def export_tokenizer(
    tokenizer,
    output: Union[str, Path],
    suffix: Optional[str] = "",
    task: Optional[str] = None,
    processor_chat_template: Optional[str] = None,
):
    # avoid circular imports
    from optimum.intel.openvino import OV_DETOKENIZER_NAME, OV_TOKENIZER_NAME
    from optimum.intel.openvino.utils import maybe_convert_tokenizer_to_fast

    try:
        from openvino_tokenizers import convert_tokenizer
    except ModuleNotFoundError:
        return

    if not isinstance(output, Path):
        output = Path(output)

    if output.exists():
        tokenizer = maybe_convert_tokenizer_to_fast(tokenizer, output)

    if (
        task is not None
        and (task.startswith("text-generation") or task == "image-text-to-text")
        and compare_versions("openvino-tokenizers", ">=", "2024.3.0.0")
    ):
        logger.info(f"Set tokenizer padding side to left for `{task}` task.")
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

    try:
        converted = convert_tokenizer(tokenizer, with_detokenizer=True)
    except NotImplementedError:
        logger.info("Detokenizer is not supported, convert tokenizer only.")
        converted = convert_tokenizer(tokenizer, with_detokenizer=False)
    except OVTypeError:
        logger.debug(f"OpenVINO Tokenizer export for {type(tokenizer).__name__} is not supported.")
        return
    except Exception as exception:
        logger.debug(
            f"OpenVINO Tokenizer export for {type(tokenizer).__name__} is not supported. Exception: {exception}"
        )
        return

    try:
        set_simplified_chat_template(converted[0], processor_chat_template)
    except Exception as exception:
        logger.debug(f"Error during chat template simplification. Exception: {exception}")

    if not isinstance(converted, tuple):
        converted = (converted,)

    for model, file_name in zip(converted, (OV_TOKENIZER_NAME, OV_DETOKENIZER_NAME)):
        save_model(model, output / file_name.format(suffix))


def _add_runtime_options_to_rt_info(model: Model, options: Dict):
    """
    Add runtime optinos
    """
    try:
        for name, value in options.items():
            model.set_rt_info(value, ["runtime_options", name])
    except Exception:
        pass

    return model


def _add_eagle3_mode_to_rt_info(model: Model):
    """
    Add eagle3 mode
    """
    try:
        model.set_rt_info("True", ["eagle3_mode"])
    except Exception:
        pass

    return model


def _add_dflash_mode_to_rt_info(
    model: Model,
    hf_config: "PretrainedConfig",
    candidate_position_offset: int,
    markov_head: Optional[MarkovHeadSpec] = None,
    markov_head_model: bool = False,
) -> Model:
    """
    Add DFlash metadata to DFlash draft model.

    Marks model as DFlash draft model and adds DFlash configuration to the model including
    mask token id, block size, target layer ids, and candidate position offset. A draft with a Markov head
    (`markov_head`: a DSpark draft with markov_rank > 0, or a DFlash-2 draft, whose candidate selector is a gated
    Markov head) also gets markov_rank and markov_head_type, which tell runtimes to load its Markov head model.

    With `markov_head_model`, the model is the Markov head model of the draft instead. It is not marked
    as a draft (dflash_mode marks the draft backbone), and dflash/top_k is the K of its TopK. It repeats
    markov_rank and markov_head_type so that runtimes can check that it belongs to the draft backbone next
    to it. Runtimes find its computations and read their results by port name, so a port whose meaning
    changes needs a new name.
    """
    if markov_head_model:
        model.set_rt_info(str(markov_head.top_k), ["dflash", "top_k"])
        model.set_rt_info(str(markov_head.markov_rank), ["dflash", "markov_rank"])
        model.set_rt_info(markov_head.markov_head_type, ["dflash", "markov_head_type"])
        model.set_rt_info(str(hf_config.vocab_size), ["dflash", "vocab_size"])
        return model

    raw_config = getattr(hf_config, "dflash_config", None) or hf_config.to_dict()
    # Other drafters with a DFlash export config (Muse-Glimmer) get the keys their config has, unvalidated.
    dflash, dflash_config = None, raw_config
    if config_architecture(hf_config) in DFLASH_ARCHITECTURES:
        dflash = parse_and_validate_dflash_config(hf_config)
        dflash_config = dflash.values
    model.set_rt_info("True", ["dflash_mode"])
    if "mask_token_id" in dflash_config:
        model.set_rt_info(str(dflash_config["mask_token_id"]), ["dflash", "mask_token_id"])
    if "target_layer_ids" in dflash_config:
        model.set_rt_info(",".join(map(str, dflash_config["target_layer_ids"])), ["dflash", "target_layer_ids"])
    if "block_size" in raw_config:
        model.set_rt_info(str(raw_config["block_size"]), ["dflash", "block_size"])
    model.set_rt_info(str(candidate_position_offset), ["dflash", "candidate_position_offset"])
    if dflash is not None and dflash.version == 2:
        model.set_rt_info("2", ["dflash", "version"])
        model.set_rt_info(
            str(DFLASH2_GPU_MIN_ACTIVATIONS_SCALE_FACTOR),
            ["dflash", "gpu_min_activations_scale_factor"],
        )
        for name in DFLASH2_OPTIONAL_CONFIG_FIELDS:
            value = dflash_config.get(name)
            if value is not None:
                model.set_rt_info(str(value), ["dflash", name])
    # The Markov keys also let runtimes detect a draft that is loaded without its Markov head model.
    if markov_head is not None:
        model.set_rt_info(str(markov_head.markov_rank), ["dflash", "markov_rank"])
        model.set_rt_info(markov_head.markov_head_type, ["dflash", "markov_head_type"])
    return model


def _add_version_info_to_model(model: Model, library_name: Optional[str] = None):
    """
    Add dependency versions to OpenVINO model
    """
    try:
        model.set_rt_info(_transformers_version, ["optimum", "transformers_version"])
        model.set_rt_info(_torch_version, ["optimum", "pytorch_version"])
        model.set_rt_info(_optimum_intel_version, ["optimum", "optimum_intel_version"])
        model.set_rt_info(_optimum_version, ["optimum", "optimum_version"])

        if any("token_embeddings" in output.get_names() for output in model.outputs):
            import sentence_transformers

            model.set_rt_info(sentence_transformers.__version__, ["optimum", "sentence_transformers_version"])
        if library_name == "diffusers":
            model.set_rt_info(_diffusers_version, ["optimum", "diffusers_version"])
        elif library_name == "timm":
            model.set_rt_info(_timm_version, ["optimum", "timm_version"])
        elif library_name == "open_clip":
            model.set_rt_info(_open_clip_version, ["optimum", "open_clip_version"])
        elif library_name == "kokoro":
            model.set_rt_info(_kokoro_version, ["optimum", "kokoro_version"])
        rt_info = model.get_rt_info()
        if "nncf" in rt_info:
            model.set_rt_info(_nncf_version, ["optimum", "nncf_version"])
        input_model = rt_info["conversion_parameters"].get("input_model", None)
        if input_model is not None and "onnx" in input_model.value:
            import onnx

            model.set_rt_info(onnx.__version__, ["optimum", "onnx_version"])

    except Exception:
        pass

    return model


def _get_multi_modal_submodels_and_export_configs(
    model: "PreTrainedModel",
    task: str,
    library_name: str,
    int_dtype: str,
    float_dtype: str,
    preprocessors: Optional[List[Any]] = None,
    model_kwargs: Optional[Dict] = None,
    stateful: bool = True,
):
    models_for_export = {}
    stateful_parts = []

    model_type = model.config.model_type

    if model_type == "internvl_chat" and preprocessors is not None:
        model.config.img_context_token_id = preprocessors[0].convert_tokens_to_ids("<IMG_CONTEXT>")

    if model_type == "phi3_v":
        model.config.glb_GN = model.model.vision_embed_tokens.glb_GN.tolist()
        model.config.sub_GN = model.model.vision_embed_tokens.sub_GN.tolist()

    if model_type == "phi4mm":
        model.config.glb_GN = model.model.embed_tokens_extend.image_embed.glb_GN.tolist()
        model.config.sub_GN = model.model.embed_tokens_extend.image_embed.sub_GN.tolist()
        model.config.num_img_tokens = model.model.embed_tokens_extend.image_embed.num_img_tokens
        model.config.hd_transform_order = model.model.embed_tokens_extend.image_embed.hd_transform_order
        if model.config.img_processor is None:
            model.config.img_processor = model.model.embed_tokens_extend.image_embed.img_processor.config.to_dict()
    if model_type == "phi4_multimodal":
        model.config.glb_GN = model.model.embed_tokens_extend.image_embed.global_img_feature_extensor.tolist()
        model.config.sub_GN = model.model.embed_tokens_extend.image_embed.sub_img_feature_extensor.tolist()
        model.config.num_img_tokens = model.model.embed_tokens_extend.image_embed.num_img_tokens

    if task == "text-classification":
        # the checkpoint config can name the generative class (e.g. ms-swift seq_cls checkpoints of Qwen3.5), while the
        # exported language model ends in the classification head
        model.config.architectures = [model.__class__.__name__]

    if hasattr(model, "image_newline"):
        model.config.image_newline = model.image_newline.tolist()
    if hasattr(model, "model") and hasattr(model.model, "image_newline"):
        model.config.image_newline = model.model.image_newline.tolist()

    # DeepSeek-OCR-2 keeps a learnable view separator embedding appended after the image tokens;
    # persist it into the config so the OV model can rebuild the merged visual features.
    if model_type == "deepseek_ocr2" and hasattr(model, "model") and hasattr(model.model, "view_separator"):
        model.config.view_separator = model.model.view_separator.tolist()

    main_config_cls = TasksManager.get_exporter_config_constructor(
        model=model, task=task, exporter="openvino", library_name=library_name
    )
    main_config = main_config_cls(
        model.config, int_dtype=int_dtype, float_dtype=float_dtype, preprocessors=preprocessors
    )
    for behavior in main_config.SUPPORTED_BEHAVIORS:
        model_id = f"{behavior}_model"
        model_part_config = main_config.with_behavior(behavior)
        model_part = main_config.get_model_for_behavior(model, behavior)
        models_for_export[model_id] = (model_part, model_part_config)
        stateful_parts.append(stateful if getattr(model_part_config, "use_past", False) else False)
    return main_config, models_for_export, stateful_parts


def _get_submodels_and_export_configs(
    model: Union["PreTrainedModel", "DiffusionPipeline"],
    task: str,
    monolith: bool,
    custom_export_configs: Dict,
    custom_architecture: bool,
    _variant: str,
    library_name: str,
    int_dtype: str = "int64",
    float_dtype: str = "fp32",
    fn_get_submodels: Optional[Callable] = None,
    preprocessors: Optional[List[Any]] = None,
    model_kwargs: Optional[Dict] = None,
    exporter: str = "openvino",
    stateful: bool = False,
):
    if (
        not custom_architecture
        and library_name == "transformers"
        and model.config.model_type in MULTI_MODAL_TEXT_GENERATION_MODELS
    ):
        return _get_multi_modal_submodels_and_export_configs(
            model, task, library_name, int_dtype, float_dtype, preprocessors, model_kwargs, stateful
        )
    elif not custom_architecture and library_name == "transformers" and model.config.model_type == "speecht5":
        return _get_speecht5_tss_model_for_export(
            model, task, library_name, int_dtype, float_dtype, preprocessors, model_kwargs
        )

    export_config, models_for_export = _default_get_submodels_and_export_configs(
        model,
        task,
        monolith,
        custom_export_configs,
        custom_architecture,
        _variant,
        library_name,
        int_dtype,
        float_dtype,
        fn_get_submodels,
        preprocessors,
        model_kwargs,
        exporter,
    )
    stateful_per_model = [stateful] * len(models_for_export)

    # The Markov head of a DFlash-2 or DSpark draft is exported next to the draft backbone.
    if "markov_head" in getattr(export_config, "SUPPORTED_BEHAVIORS", []):
        models_for_export["markov_head_model"] = (
            export_config.get_model_for_behavior(model, "markov_head"),
            export_config.with_behavior("markov_head"),
        )
        # Only models with a KV cache are stateful; the Markov head has none.
        stateful_per_model.append(False)

    # VLM Eagle3 models need stateful KV cache despite model_type being "llama"
    # (not in MULTI_MODAL_TEXT_GENERATION_MODELS) and task being "image-text-to-text".
    if not stateful and getattr(export_config, "eagle3_vlm", False):
        stateful_per_model = [True] * len(models_for_export)

    # Qwen3-TTS is exported under "text-to-audio", which the task check does not treat as stateful,
    # yet its two decoder stacks keep their KV cache in OpenVINO state: the runtime drives that state
    # rather than passing the cache in and out. The rest of the pipeline carries no cache.
    if library_name == "qwen3_tts":
        stateful_per_model = [name in ("talker_model", "code_predictor_model") for name in models_for_export]

    return export_config, models_for_export, stateful_per_model


def get_diffusion_models_for_export_ext(
    pipeline: "DiffusionPipeline",
    int_dtype: str = "int64",
    float_dtype: str = "fp32",
    exporter: str = "openvino",
):
    is_sdxl = pipeline.__class__.__name__.startswith("StableDiffusionXL")
    is_sd3 = pipeline.__class__.__name__.startswith("StableDiffusion3")
    is_flux = pipeline.__class__.__name__.startswith("Flux")
    is_sana = pipeline.__class__.__name__.startswith("Sana")
    is_ltx_video = pipeline.__class__.__name__.startswith("LTX")
    is_qwen_image_21 = pipeline.__class__.__name__.startswith("QwenImage21")
    is_qwen_image = pipeline.__class__.__name__.startswith("QwenImage") and not is_qwen_image_21
    is_zimage = pipeline.__class__.__name__.startswith("ZImage")
    is_wan = pipeline.__class__.__name__.startswith("Wan")
    is_sd = pipeline.__class__.__name__.startswith("StableDiffusion") and not is_sd3
    is_lcm = pipeline.__class__.__name__.startswith("LatentConsistencyModel")

    if is_sd or is_sdxl or is_lcm:
        tokenizer = pipeline.tokenizer_2 if is_sdxl else pipeline.tokenizer
        model_max_length = getattr(tokenizer, "model_max_length", None)
        pipeline.unet.config.model_max_length = model_max_length
        models_for_export = get_diffusion_models_for_export(pipeline, int_dtype, float_dtype, exporter)
        if is_sdxl and pipeline.vae.config.force_upcast:
            models_for_export["vae_encoder"][1].runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "128.0"}
            models_for_export["vae_decoder"][1].runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "128.0"}

        # only SD 2.1 has overflow issue, it uses different prediction_type than other models
        if is_sd and pipeline.scheduler.config.prediction_type == "v_prediction":
            models_for_export["vae_encoder"][1].runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
            models_for_export["vae_decoder"][1].runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}

    elif is_sd3:
        models_for_export = get_sd3_models_for_export(pipeline, exporter, int_dtype, float_dtype)
    elif is_flux:
        models_for_export = get_flux_models_for_export(pipeline, exporter, int_dtype, float_dtype)
    elif is_sana:
        models_for_export = get_sana_models_for_export(pipeline, exporter, int_dtype, float_dtype)
    elif is_qwen_image_21:
        models_for_export = get_qwen_image21_models_for_export(pipeline, exporter, int_dtype, float_dtype)
    elif is_qwen_image:
        models_for_export = get_qwen_image_models_for_export(pipeline, exporter, int_dtype, float_dtype)
    elif is_ltx_video:
        is_ltx2 = pipeline.__class__.__name__.startswith("LTX2")
        if is_ltx2:
            models_for_export = get_ltx2_video_models_for_export(pipeline, exporter, int_dtype, float_dtype)
        else:
            models_for_export = get_ltx_video_models_for_export(pipeline, exporter, int_dtype, float_dtype)
    elif is_zimage:
        models_for_export = get_zimage_models_for_export(pipeline, exporter, int_dtype, float_dtype)
    elif is_wan:
        models_for_export = get_wan_models_for_export(pipeline, exporter, int_dtype, float_dtype)
    else:
        raise ValueError(f"Unsupported pipeline type `{pipeline.__class__.__name__}` provided")
    return None, models_for_export


def get_zimage_models_for_export(pipeline, exporter, int_dtype, float_dtype):
    """
    Build the models_for_export dict for ZImagePipeline (Tongyi-MAI/Z-Image-Turbo).

    Components exported:
      text_encoder   - Qwen3Model → produces cap_feat_dim-dimensional text features
      transformer    - ZImageTransformer2DModel (patched forward)
      vae_encoder    - standard AutoencoderKL encoder
      vae_decoder    - standard AutoencoderKL decoder
    """
    models_for_export = {}

    # ── Text encoder (Qwen3Model) ──────────────────────────────────────────
    text_encoder = pipeline.text_encoder
    text_encoder_config_constructor = TasksManager.get_exporter_config_constructor(
        model=text_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="feature-extraction",
        # Z-Image's own config, not the shared "qwen3-text-encoder": see
        # ZImageTextEncoderOpenVINOConfig for why the registrations must stay separate.
        model_type="z-image-text-encoder",
    )
    text_encoder_export_config = text_encoder_config_constructor(
        text_encoder.config,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
    )
    text_encoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["text_encoder"] = (text_encoder, text_encoder_export_config)

    # ── Transformer (ZImageTransformer2DModel) ─────────────────────────────
    transformer = pipeline.transformer
    # Propagate cap_feat_dim so the export config can size encoder_hidden_states
    transformer.config.text_encoder_projection_dim = transformer.config.cap_feat_dim
    transformer.config.requires_aesthetics_score = False
    transformer.config.time_cond_proj_dim = None
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=transformer,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="z-image-transformer",
    )
    transformer_export_config = export_config_constructor(
        transformer.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    # The feed-forward silu(w1(x)) * w3(x) product reaches ~4.5e4, next to the fp16 limit, and
    # overflows on GPU with a factor of 8 at later denoising steps (larger timesteps).
    transformer_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "32.0"}
    models_for_export["transformer"] = (transformer, transformer_export_config)

    # ── VAE Encoder ────────────────────────────────────────────────────────
    vae_encoder = copy.deepcopy(pipeline.vae)
    vae_encoder.forward = lambda sample: {"latent_parameters": vae_encoder.encode(x=sample)["latent_dist"].parameters}
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="vae-encoder",
    )
    vae_encoder_export_config = vae_config_constructor(
        vae_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_encoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_encoder"] = (vae_encoder, vae_encoder_export_config)

    # ── VAE Decoder ────────────────────────────────────────────────────────
    vae_decoder = copy.deepcopy(pipeline.vae)
    vae_decoder.forward = lambda latent_sample: vae_decoder.decode(z=latent_sample)
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_decoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="vae-decoder",
    )
    vae_decoder_export_config = vae_config_constructor(
        vae_decoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_decoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_decoder"] = (vae_decoder, vae_decoder_export_config)

    return models_for_export


def get_ltx_video_models_for_export(pipeline, exporter, int_dtype, float_dtype):
    models_for_export = {}
    text_encoder = pipeline.text_encoder
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=text_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="feature-extraction",
        model_type="t5-encoder-model",
    )
    export_config = export_config_constructor(
        text_encoder.config,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
    )
    export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["text_encoder"] = (text_encoder, export_config)
    transformer = pipeline.transformer
    transformer.config.vae_temporal_compression_ratio = pipeline.vae_temporal_compression_ratio
    transformer.config.vae_spatial_compression_ratio = pipeline.vae_spatial_compression_ratio
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=transformer,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="ltx-video-transformer",
    )
    transformer_export_config = export_config_constructor(
        transformer.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    models_for_export["transformer"] = (transformer, transformer_export_config)
    # VAE Encoder https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/models/vae.py#L565
    vae_encoder = copy.deepcopy(pipeline.vae)
    vae_encoder.forward = lambda sample: {"latent_parameters": vae_encoder.encode(x=sample)["latent_dist"].parameters}
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="ltx-vae-encoder",
    )
    vae_encoder_export_config = vae_config_constructor(
        vae_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_encoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_encoder"] = (vae_encoder, vae_encoder_export_config)

    # VAE Decoder
    vae_decoder = copy.deepcopy(pipeline.vae)
    vae_decoder.register_to_config(
        **{
            "latents_mean_data": vae_decoder.latents_mean.tolist(),
            "latents_std_data": vae_decoder.latents_std.tolist(),
        }
    )

    vae_decoder.forward = lambda latent_sample, timestep=None: vae_decoder.decode(z=latent_sample, temb=timestep)

    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_decoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="ltx-vae-decoder",
    )
    vae_decoder_export_config = vae_config_constructor(
        vae_decoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_decoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_decoder"] = (vae_decoder, vae_decoder_export_config)

    return models_for_export


def get_wan_models_for_export(pipeline, exporter, int_dtype, float_dtype):
    """
    Build the models_for_export dict for the Wan pipelines (e.g. Wan-AI/Wan2.2-TI2V-5B-Diffusers).

    Components exported:
      text_encoder - UMT5EncoderModel, taking the prompt padding mask
      transformer  - WanTransformer3DModel on the 5D latents, with a per-token timestep for Wan2.2 TI2V
      vae_encoder  - AutoencoderKLWan encoder, run over the whole video (see `WanVaeModelPatcher`)
      vae_decoder  - AutoencoderKLWan decoder, run over the whole video (see `WanVaeModelPatcher`)
    """
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify, unpatchify

    if getattr(pipeline, "transformer_2", None) is not None:
        raise ValueError(
            "Wan pipelines with a second (low-noise) transformer, such as Wan2.2 A14B, are not supported yet."
        )

    models_for_export = {}

    text_encoder = pipeline.text_encoder
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=text_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="feature-extraction",
        model_type="umt5-encoder-model",
    )
    export_config = export_config_constructor(text_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype)
    export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["text_encoder"] = (text_encoder, export_config)

    transformer = pipeline.transformer
    # Whether the transformer takes one timestep per latent token (Wan2.2 TI2V) is a pipeline setting.
    transformer.config.expand_timesteps = bool(pipeline.config.get("expand_timesteps", False))
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=transformer,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="wan-transformer",
    )
    transformer_export_config = export_config_constructor(
        transformer.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    models_for_export["transformer"] = (transformer, transformer_export_config)

    # The VAE encodes/decodes the whole video at once instead of `AutoencoderKLWan`'s chunk-by-chunk loop with a
    # feature cache. The encoder input is expected to have 1 + 4k frames, as the chunked loop drops the others.
    vae_encoder = copy.deepcopy(pipeline.vae)
    patch_size = vae_encoder.config.patch_size

    def _wan_vae_encode(sample, vae_encoder=vae_encoder):
        if patch_size is not None:
            sample = patchify(sample, patch_size=patch_size)
        return {"latent_parameters": vae_encoder.quant_conv(vae_encoder.encoder(sample))}

    vae_encoder.forward = _wan_vae_encode
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="wan-vae-encoder",
    )
    vae_encoder_export_config = vae_config_constructor(
        vae_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    models_for_export["vae_encoder"] = (vae_encoder, vae_encoder_export_config)

    vae_decoder = copy.deepcopy(pipeline.vae)

    def _wan_vae_decode(latent_sample, vae_decoder=vae_decoder):
        # `first_chunk` makes the Wan2.2 residual up blocks drop the frames duplicated from the first latent frame
        sample = vae_decoder.decoder(vae_decoder.post_quant_conv(latent_sample), first_chunk=True)
        if patch_size is not None:
            sample = unpatchify(sample, patch_size=patch_size)
        return torch.clamp(sample, min=-1.0, max=1.0)

    vae_decoder.forward = _wan_vae_decode
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_decoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="wan-vae-decoder",
    )
    vae_decoder_export_config = vae_config_constructor(
        vae_decoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    models_for_export["vae_decoder"] = (vae_decoder, vae_decoder_export_config)

    return models_for_export


def _export_ltx2_prompt_enhancer(model, output: Path, **export_kwargs) -> List[str]:
    """Export LTX-2.5's optional prompt enhancer into `prompt_enhancer/`, returning its IR subpaths.

    The enhancer is a `Gemma4ForConditionalGeneration`, which optimum-intel already exports as an
    `image-text-to-text` VLM: several IRs (language model plus text, per-layer text, vision and audio
    embeddings) rather than the one-IR-per-subfolder shape `get_ltx2_video_models_for_export` can
    express. So it is exported by a nested `export_from_model` call into its own subfolder instead of
    joining the component map.

    Returns an empty list for LTX-2.0/2.3 and for 2.5 checkpoints that register no enhancer, leaving
    their exports untouched.
    """
    if not model.__class__.__name__.startswith("LTX2"):
        return []
    prompt_enhancer = getattr(model, "prompt_enhancer", None)
    if prompt_enhancer is None:
        return []

    import torch

    subfolder = "prompt_enhancer"
    logger.info(f"Exporting the LTX-2 prompt enhancer to {subfolder}/")
    # Tracing a 16-bit module without this fails outright ("expected m1 and m2 to have the same dtype"),
    # and the real enhancer is bf16. Decided off the enhancer's own weights, as `main_export` does for a
    # top-level export, rather than inherited from the pipeline's dtype.
    if getattr(prompt_enhancer, "dtype", None) in (torch.float16, torch.bfloat16):
        export_kwargs["patch_16bit_model"] = True
    # The processor is saved separately at the pipeline root, but the enhancer folder needs its own copy
    # to load as a standalone VLM.
    preprocessors = [p for p in (getattr(model, "processor", None),) if p is not None]
    enhancer_paths = export_from_model(
        model=prompt_enhancer,
        output=output / subfolder,
        task="image-text-to-text",
        preprocessors=preprocessors,
        **export_kwargs,
    )
    return [os.path.join(subfolder, path) for path in enhancer_paths]


def get_ltx2_video_models_for_export(pipeline, exporter, int_dtype, float_dtype):
    models_for_export = {}

    text_encoder = pipeline.text_encoder

    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=text_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="feature-extraction",
        model_type="ltx2-text-encoder",
    )
    export_config = export_config_constructor(
        text_encoder.config,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
    )
    export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["text_encoder"] = (text_encoder, export_config)

    # Connectors
    connectors = pipeline.connectors
    connectors_config_constructor = TasksManager.get_exporter_config_constructor(
        model=connectors,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="ltx2-connectors",
    )
    connectors_export_config = connectors_config_constructor(
        connectors.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    models_for_export["connectors"] = (connectors, connectors_export_config)

    # Transformer
    transformer = pipeline.transformer
    transformer_config_constructor = TasksManager.get_exporter_config_constructor(
        model=transformer,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="ltx2-video-transformer",
    )
    transformer_export_config = transformer_config_constructor(
        transformer.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    models_for_export["transformer"] = (transformer, transformer_export_config)

    # Duration head. Registered from LTX-2.5 onwards; LTX-2.0/2.3 have no such module, so this leaves
    # their export sets untouched.
    duration_head = getattr(pipeline, "duration_head", None)
    if duration_head is not None:
        duration_head_config_constructor = TasksManager.get_exporter_config_constructor(
            model=duration_head,
            exporter=exporter,
            library_name="diffusers",
            task="semantic-segmentation",
            model_type="ltx2-duration-head",
        )
        duration_head_export_config = duration_head_config_constructor(
            duration_head.config, int_dtype=int_dtype, float_dtype=float_dtype
        )
        models_for_export["duration_head"] = (duration_head, duration_head_export_config)

    # VAE Decoder
    vae_decoder = copy.deepcopy(pipeline.vae)
    if hasattr(pipeline.vae, "latents_mean") and pipeline.vae.latents_mean is not None:
        vae_decoder.register_to_config(latents_mean_data=pipeline.vae.latents_mean.tolist())
    if hasattr(pipeline.vae, "latents_std") and pipeline.vae.latents_std is not None:
        vae_decoder.register_to_config(latents_std_data=pipeline.vae.latents_std.tolist())
    if hasattr(pipeline, "audio_vae") and pipeline.audio_vae is not None:
        if hasattr(pipeline.audio_vae, "latents_mean") and pipeline.audio_vae.latents_mean is not None:
            vae_decoder.register_to_config(audio_latents_mean_data=pipeline.audio_vae.latents_mean.tolist())
        if hasattr(pipeline.audio_vae, "latents_std") and pipeline.audio_vae.latents_std is not None:
            vae_decoder.register_to_config(audio_latents_std_data=pipeline.audio_vae.latents_std.tolist())
    vae_decoder.forward = lambda latent_sample: vae_decoder.decode(z=latent_sample)

    vae_decoder_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_decoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="ltx2-vae-decoder",
    )
    vae_decoder_export_config = vae_decoder_config_constructor(
        vae_decoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_decoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_decoder"] = (vae_decoder, vae_decoder_export_config)

    # VAE Encoder (needed for image-to-video and video-to-video conditioning; harmless for text-to-video, which won't load it)
    vae_encoder = copy.deepcopy(pipeline.vae)
    vae_encoder.forward = lambda sample: {"latent_parameters": vae_encoder.encode(x=sample)["latent_dist"].parameters}
    vae_encoder_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="ltx2-vae-encoder",
    )
    vae_encoder_export_config = vae_encoder_config_constructor(
        vae_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_encoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_encoder"] = (vae_encoder, vae_encoder_export_config)

    # Audio VAE decoder and vocoder
    if hasattr(pipeline, "audio_vae") and pipeline.audio_vae is not None:
        # Audio VAE decoder
        audio_vae_decoder = copy.deepcopy(pipeline.audio_vae)
        audio_vae_decoder.forward = lambda latent_sample: {"sample": audio_vae_decoder.decode(z=latent_sample)}
        audio_vae_config_constructor = TasksManager.get_exporter_config_constructor(
            model=audio_vae_decoder,
            exporter=exporter,
            library_name="diffusers",
            task="semantic-segmentation",
            model_type="ltx2-audio-vae-decoder",
        )
        audio_vae_export_config = audio_vae_config_constructor(
            audio_vae_decoder.config, int_dtype=int_dtype, float_dtype=float_dtype
        )
        # Store latents_mean/std in config for un-normalization during inference
        if hasattr(pipeline.audio_vae, "latents_mean") and pipeline.audio_vae.latents_mean is not None:
            audio_vae_decoder.register_to_config(latents_mean_data=pipeline.audio_vae.latents_mean.tolist())
        if hasattr(pipeline.audio_vae, "latents_std") and pipeline.audio_vae.latents_std is not None:
            audio_vae_decoder.register_to_config(latents_std_data=pipeline.audio_vae.latents_std.tolist())
        models_for_export["audio_vae_decoder"] = (audio_vae_decoder, audio_vae_export_config)

        # Vocoder. `LTX2VocoderPatcher` renames the input to `hidden_states` and applies the
        # int32-safe LTX-2.3 trim, and restores the original forward on exit, so unlike the VAEs
        # above this needs no deep copy.
        if hasattr(pipeline, "vocoder") and pipeline.vocoder is not None:
            vocoder = pipeline.vocoder
            vocoder_config_constructor = TasksManager.get_exporter_config_constructor(
                model=vocoder,
                exporter=exporter,
                library_name="diffusers",
                task="semantic-segmentation",
                model_type="ltx2-vocoder",
            )
            vocoder_export_config = vocoder_config_constructor(
                vocoder.config, int_dtype=int_dtype, float_dtype=float_dtype
            )
            models_for_export["vocoder"] = (vocoder, vocoder_export_config)

    return models_for_export


def get_sana_models_for_export(pipeline, exporter, int_dtype, float_dtype):
    models_for_export = {}
    text_encoder = pipeline.text_encoder
    text_encoder_config_constructor = TasksManager.get_exporter_config_constructor(
        model=text_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="feature-extraction",
        model_type="gemma2-text-encoder",
    )
    text_encoder_export_config = text_encoder_config_constructor(
        pipeline.text_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    text_encoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["text_encoder"] = (text_encoder, text_encoder_export_config)
    transformer = pipeline.transformer
    transformer.config.text_encoder_projection_dim = transformer.config.caption_channels
    transformer.config.requires_aesthetics_score = False
    transformer.config.time_cond_proj_dim = None
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=transformer,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="sana-transformer",
    )
    transformer_export_config = export_config_constructor(
        pipeline.transformer.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    models_for_export["transformer"] = (transformer, transformer_export_config)
    # VAE Encoder https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/models/vae.py#L565
    vae_encoder = copy.deepcopy(pipeline.vae)
    vae_encoder.forward = lambda sample: {"latent": vae_encoder.encode(x=sample)["latent"]}
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="dcae-encoder",
    )
    vae_encoder_export_config = vae_config_constructor(
        vae_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_encoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_encoder"] = (vae_encoder, vae_encoder_export_config)

    # VAE Decoder https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/models/vae.py#L600
    vae_decoder = copy.deepcopy(pipeline.vae)
    vae_decoder.forward = lambda latent_sample: vae_decoder.decode(z=latent_sample)
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_decoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="dcae-decoder",
    )
    vae_decoder_export_config = vae_config_constructor(
        vae_decoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_decoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_decoder"] = (vae_decoder, vae_decoder_export_config)

    return models_for_export


def get_sd3_models_for_export(pipeline, exporter, int_dtype, float_dtype):
    models_for_export = {}

    # Text encoder
    text_encoder = getattr(pipeline, "text_encoder", None)
    if text_encoder is not None:
        text_encoder.config.output_hidden_states = True
        # `CLIPTextTransformer` removed since transformers v5.6
        if hasattr(text_encoder, "text_model"):
            text_encoder.text_model.config.output_hidden_states = True
        text_encoder_config_constructor = TasksManager.get_exporter_config_constructor(
            model=text_encoder,
            exporter=exporter,
            library_name="diffusers",
            task="feature-extraction",
            model_type="clip-text-with-projection",
        )
        text_encoder_export_config = text_encoder_config_constructor(
            pipeline.text_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
        )
        models_for_export["text_encoder"] = (text_encoder, text_encoder_export_config)

    transformer = pipeline.transformer
    transformer.config.text_encoder_projection_dim = transformer.config.joint_attention_dim
    transformer.config.requires_aesthetics_score = getattr(pipeline.config, "requires_aesthetics_score", False)
    transformer.config.time_cond_proj_dim = None
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=transformer,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="sd3-transformer",
    )
    transformer_export_config = export_config_constructor(
        pipeline.transformer.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    models_for_export["transformer"] = (transformer, transformer_export_config)

    # VAE Encoder https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/models/vae.py#L565
    vae_encoder = copy.deepcopy(pipeline.vae)
    vae_encoder.forward = lambda sample: {"latent_parameters": vae_encoder.encode(x=sample)["latent_dist"].parameters}
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="vae-encoder",
    )
    vae_encoder_export_config = vae_config_constructor(
        vae_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    models_for_export["vae_encoder"] = (vae_encoder, vae_encoder_export_config)

    # VAE Decoder https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/models/vae.py#L600
    vae_decoder = copy.deepcopy(pipeline.vae)
    vae_decoder.forward = lambda latent_sample: vae_decoder.decode(z=latent_sample)
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_decoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="vae-decoder",
    )
    vae_decoder_export_config = vae_config_constructor(
        vae_decoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    models_for_export["vae_decoder"] = (vae_decoder, vae_decoder_export_config)

    text_encoder_2 = getattr(pipeline, "text_encoder_2", None)
    if text_encoder_2 is not None:
        text_encoder_2.config.output_hidden_states = True
        # `CLIPTextTransformer` removed since transformers v5.6
        if hasattr(text_encoder_2, "text_model"):
            text_encoder_2.text_model.config.output_hidden_states = True
        export_config_constructor = TasksManager.get_exporter_config_constructor(
            model=text_encoder_2,
            exporter=exporter,
            library_name="diffusers",
            task="feature-extraction",
            model_type="clip-text-with-projection",
        )
        export_config = export_config_constructor(text_encoder_2.config, int_dtype=int_dtype, float_dtype=float_dtype)
        models_for_export["text_encoder_2"] = (text_encoder_2, export_config)

    text_encoder_3 = getattr(pipeline, "text_encoder_3", None)
    if text_encoder_3 is not None:
        export_config_constructor = TasksManager.get_exporter_config_constructor(
            model=text_encoder_3,
            exporter=exporter,
            library_name="diffusers",
            task="feature-extraction",
            model_type="t5-encoder-model",
        )
        export_config = export_config_constructor(
            text_encoder_3.config,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
        )
        export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
        models_for_export["text_encoder_3"] = (text_encoder_3, export_config)

    return models_for_export


def get_flux_models_for_export(pipeline, exporter, int_dtype, float_dtype):
    models_for_export = {}

    # Text encoder
    text_encoder = getattr(pipeline, "text_encoder", None)
    if text_encoder is not None:
        text_encoder.config.model_type
        model_type = "clip-text"
        if text_encoder.config.model_type in ["qwen3"]:
            model_type = "qwen3-text-encoder"

        text_encoder_config_constructor = TasksManager.get_exporter_config_constructor(
            model=text_encoder,
            exporter=exporter,
            library_name="diffusers",
            task="feature-extraction",
            model_type=model_type,
        )
        text_encoder_export_config = text_encoder_config_constructor(
            pipeline.text_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
        )
        models_for_export["text_encoder"] = (text_encoder, text_encoder_export_config)

    transformer = pipeline.transformer
    transformer.config.text_encoder_projection_dim = transformer.config.joint_attention_dim
    transformer.config.requires_aesthetics_score = getattr(pipeline.config, "requires_aesthetics_score", False)
    transformer.config.time_cond_proj_dim = None

    if not hasattr(transformer.config, "pooled_projection_dim") and hasattr(transformer.config, "joint_attention_dim"):
        transformer.config.pooled_projection_dim = transformer.config.joint_attention_dim

    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=transformer,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="flux-transformer",
    )
    transformer_export_config = export_config_constructor(
        pipeline.transformer.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    transformer_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["transformer"] = (transformer, transformer_export_config)

    # VAE Encoder https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/models/vae.py#L565
    vae_encoder = copy.deepcopy(pipeline.vae)
    # vae_scaling_factor is used at inference to scale latents
    vae_scaling_factor = None
    if hasattr(vae_encoder, "config") and getattr(vae_encoder.config, "scaling_factor", None) is not None:
        vae_scaling_factor = float(vae_encoder.config.scaling_factor)
        vae_encoder.register_to_config(scaling_factor=vae_scaling_factor)

    vae_encoder.forward = lambda sample: {"latent_parameters": vae_encoder.encode(x=sample)["latent_dist"].parameters}
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="vae-encoder",
    )
    vae_encoder_export_config = vae_config_constructor(
        vae_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_encoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_encoder"] = (vae_encoder, vae_encoder_export_config)

    # VAE Decoder https://github.com/huggingface/diffusers/blob/v0.11.1/src/diffusers/models/vae.py#L600
    vae_decoder = copy.deepcopy(pipeline.vae)
    if vae_scaling_factor is not None:
        vae_decoder.register_to_config(scaling_factor=float(vae_scaling_factor))
    # The transformer operates on normalized latents
    # Before the VAE decoder can reconstruct pixels, the latents must be denormalized back
    if (
        hasattr(vae_decoder, "bn")
        and hasattr(vae_decoder.bn, "running_mean")
        and hasattr(vae_decoder.bn, "running_var")
    ):
        vae_decoder.register_to_config(
            **{
                "bn_running_mean_data": vae_decoder.bn.running_mean.detach().cpu().tolist(),
                "bn_running_var_data": vae_decoder.bn.running_var.detach().cpu().tolist(),
                "bn_eps": float(getattr(vae_decoder.bn, "eps", 1e-5)),
            }
        )
    vae_decoder.forward = lambda latent_sample: vae_decoder.decode(z=latent_sample)
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_decoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="vae-decoder",
    )
    vae_decoder_export_config = vae_config_constructor(
        vae_decoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_decoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_decoder"] = (vae_decoder, vae_decoder_export_config)

    text_encoder_2 = getattr(pipeline, "text_encoder_2", None)
    if text_encoder_2 is not None:
        export_config_constructor = TasksManager.get_exporter_config_constructor(
            model=text_encoder_2,
            exporter=exporter,
            library_name="diffusers",
            task="feature-extraction",
            model_type="t5-encoder-model",
        )
        export_config = export_config_constructor(
            text_encoder_2.config,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
        )
        export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
        models_for_export["text_encoder_2"] = (text_encoder_2, export_config)

    return models_for_export


def get_qwen_image_models_for_export(pipeline, exporter, int_dtype, float_dtype):
    import torch

    models_for_export = {}

    # Text encoder: QwenImage uses a Qwen2.5-VL model that is run text-only. Only the language model
    # part is required to reproduce the prompt embeddings (the last hidden state).
    text_encoder = getattr(pipeline, "text_encoder", None)
    if text_encoder is not None:
        text_encoder = text_encoder.model.language_model
        text_encoder_config_constructor = TasksManager.get_exporter_config_constructor(
            model=text_encoder,
            exporter=exporter,
            library_name="diffusers",
            task="feature-extraction",
            model_type="qwenimage-text-encoder",
        )
        text_encoder_export_config = text_encoder_config_constructor(
            text_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
        )
        text_encoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
        models_for_export["text_encoder"] = (text_encoder, text_encoder_export_config)

    transformer = pipeline.transformer
    transformer.config.time_cond_proj_dim = None
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=transformer,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="qwenimage-transformer",
    )
    transformer_export_config = export_config_constructor(
        pipeline.transformer.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    transformer_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["transformer"] = (transformer, transformer_export_config)

    # VAE Encoder. QwenImage uses a 3D causal-conv (video) VAE; for images it is run on a single
    # temporal frame. We bypass the streaming feature cache (which inserts untraceable None placeholders) -
    # this is numerically identical to the cached path for a single frame.
    vae_encoder = copy.deepcopy(pipeline.vae)

    def _qwen_vae_encode(sample, vae_encoder=vae_encoder):
        vae_encoder.clear_cache()
        latent = vae_encoder.encoder(sample)
        return {"latent_parameters": vae_encoder.quant_conv(latent)}

    vae_encoder.forward = _qwen_vae_encode
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="qwenimage-vae-encoder",
    )
    vae_encoder_export_config = vae_config_constructor(
        vae_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_encoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_encoder"] = (vae_encoder, vae_encoder_export_config)

    # VAE Decoder
    vae_decoder = copy.deepcopy(pipeline.vae)
    vae_decoder.register_to_config(
        latents_mean_data=vae_decoder.config.latents_mean,
        latents_std_data=vae_decoder.config.latents_std,
    )

    def _qwen_vae_decode(latent_sample, vae_decoder=vae_decoder):
        vae_decoder.clear_cache()
        sample = vae_decoder.post_quant_conv(latent_sample)
        sample = vae_decoder.decoder(sample)
        return torch.clamp(sample, min=-1.0, max=1.0)

    vae_decoder.forward = _qwen_vae_decode
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_decoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="qwenimage-vae-decoder",
    )
    vae_decoder_export_config = vae_config_constructor(
        vae_decoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_decoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_decoder"] = (vae_decoder, vae_decoder_export_config)

    return models_for_export


def get_qwen_image21_models_for_export(pipeline, exporter, int_dtype, float_dtype):
    models_for_export = {}

    # Text encoder: QwenImage2.1 uses a Qwen3-VL model that is run text-only for the t2i prompt embeddings.
    # Only the language model part is required to reproduce the prompt embeddings: the pipeline reads the last
    # decoder layer's output before the final norm, which the patcher exports as `last_hidden_state`.
    text_encoder = getattr(pipeline, "text_encoder", None)
    if text_encoder is not None:
        pipeline_text_encoder_class = text_encoder.__class__.__name__
        text_encoder = text_encoder.model.language_model
        # `_class_name` is not written by `transformers` configs (only diffusers ones); set it on the saved
        # sub-config (the language model config) so `text_encoder/config.json` carries it like the
        # transformer/vae, matching the `model_index.json` component class.
        text_encoder.config._class_name = pipeline_text_encoder_class
        text_encoder_config_constructor = TasksManager.get_exporter_config_constructor(
            model=text_encoder,
            exporter=exporter,
            library_name="diffusers",
            task="feature-extraction",
            model_type="qwenimage21-text-encoder",
        )
        text_encoder_export_config = text_encoder_config_constructor(
            text_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
        )
        text_encoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
        models_for_export["text_encoder"] = (text_encoder, text_encoder_export_config)

    # Transformer: exported as a single-pass, block-causal graph. All data-dependent tensors (real rotary
    # cos/sin, the joint-sequence gather index, the dense block-causal attention mask and the modulation
    # mask) are precomputed on the host in the runtime pipeline and passed in as graph inputs, so the trace
    # is pure tensor algebra with a fusable ScaledDotProductAttention and RoPE.
    transformer = pipeline.transformer
    transformer.config.time_cond_proj_dim = None
    transformer.config.model_type = "qwenimage21"
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=transformer,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="qwenimage21-transformer",
    )
    transformer_export_config = export_config_constructor(
        pipeline.transformer.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    transformer_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["transformer"] = (transformer, transformer_export_config)

    # VAE Encoder. QwenImage21 uses a 3D causal-conv (video) VAE run on a single temporal frame. The
    # model's own `_encode` drives the correct single-frame streaming path (its "CausalConv3d" is a Conv2d
    # that squeezes the temporal axis, so the naive cache bypass breaks temporal handling). Input is 4-ch
    # RGBA (the pipeline converts images to RGBA before encoding). `_encode` returns the latent moments.
    vae_encoder = copy.deepcopy(pipeline.vae)

    def _qwen21_vae_encode(sample, vae_encoder=vae_encoder):
        return {"latent_parameters": vae_encoder._encode(sample)}

    vae_encoder.forward = _qwen21_vae_encode
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_encoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="qwenimage21-vae-encoder",
    )
    vae_encoder_export_config = vae_config_constructor(
        vae_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_encoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_encoder"] = (vae_encoder, vae_encoder_export_config)

    # VAE Decoder
    vae_decoder = copy.deepcopy(pipeline.vae)
    vae_decoder.register_to_config(
        latents_mean_data=vae_decoder.config.latents_mean,
        latents_std_data=vae_decoder.config.latents_std,
    )

    def _qwen21_vae_decode(latent_sample, vae_decoder=vae_decoder):
        return vae_decoder._decode(latent_sample).sample

    vae_decoder.forward = _qwen21_vae_decode
    vae_config_constructor = TasksManager.get_exporter_config_constructor(
        model=vae_decoder,
        exporter=exporter,
        library_name="diffusers",
        task="semantic-segmentation",
        model_type="qwenimage21-vae-decoder",
    )
    vae_decoder_export_config = vae_config_constructor(
        vae_decoder.config, int_dtype=int_dtype, float_dtype=float_dtype
    )
    vae_decoder_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
    models_for_export["vae_decoder"] = (vae_decoder, vae_decoder_export_config)

    # Image-to-image (Qwen-Image edit) submodels. When the condition image is present the prompt embeddings
    # come from the full Qwen3-VL model: the vision tower encodes the image and the language model runs over
    # `inputs_embeds` (with vision embeds scattered in) plus DeepStack features. These are exported as two
    # extra graphs. The t2i text_encoder graph (input_ids-based) is kept as-is for the text-only path.
    if text_encoder is not None:
        full_text_encoder = pipeline.text_encoder

        # Vision tower. Consumes host-precomputed grid-derived tensors (bilinear gather indices/weights and
        # rotary cos/sin) so the sequence length stays dynamic; returns merged image embeds + DeepStack.
        vision_model = full_text_encoder.model.visual
        vision_model.config._class_name = vision_model.__class__.__name__
        vision_config_constructor = TasksManager.get_exporter_config_constructor(
            model=vision_model,
            exporter=exporter,
            library_name="diffusers",
            task="feature-extraction",
            model_type="qwenimage21-vision-encoder",
        )
        vision_export_config = vision_config_constructor(
            vision_model.config, int_dtype=int_dtype, float_dtype=float_dtype
        )
        vision_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
        models_for_export["vision_encoder"] = (vision_model, vision_export_config)

        # i2i language model. Same underlying `Qwen3VLTextModel` as the t2i text encoder but traced with
        # `inputs_embeds`, 3D M-RoPE `position_ids` and a dense DeepStack tensor. The top-level Qwen3-VL
        # config is passed because the dummy generator needs both `text_config` and `vision_config`.
        i2i_text_encoder = full_text_encoder.model.language_model
        i2i_text_encoder.config._class_name = full_text_encoder.__class__.__name__
        # The i2i text graph builds the image-pad mask internally from `input_ids`; stash the image token id
        # on the language model's own config where the patcher can read it.
        i2i_text_encoder.config._qwenimage21_image_token_id = full_text_encoder.config.image_token_id
        i2i_text_config_constructor = TasksManager.get_exporter_config_constructor(
            model=i2i_text_encoder,
            exporter=exporter,
            library_name="diffusers",
            task="feature-extraction",
            model_type="qwenimage21-text-encoder-i2i",
        )
        i2i_text_export_config = i2i_text_config_constructor(
            full_text_encoder.config, int_dtype=int_dtype, float_dtype=float_dtype
        )
        i2i_text_export_config.runtime_options = {"ACTIVATIONS_SCALE_FACTOR": "8.0"}
        models_for_export["text_encoder_i2i"] = (i2i_text_encoder, i2i_text_export_config)

    return models_for_export


def _get_encoder_decoder_stateful_models_for_export(
    model: "PreTrainedModel",
    task: str,
    _variant: str,
    library_name: str,
    int_dtype: str = "int64",
    float_dtype: str = "fp32",
    preprocessors: Optional[List[Any]] = None,
):
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=model, exporter="openvino", task=task, library_name=library_name
    )
    export_config = export_config_constructor(
        model.config,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
        preprocessors=preprocessors,
    )

    export_config.variant = _variant
    all_variants = "\n".join([f"    - {name}: {description}" for name, description in export_config.VARIANTS.items()])
    logger.info(f"Using the export variant {export_config.variant}. Available variants are:\n{all_variants}")

    models_for_export = _get_submodels_for_export_encoder_decoder(model, use_past=False)

    encoder_export_config = export_config.with_behavior("encoder")
    models_for_export[ENCODER_NAME] = (models_for_export[ENCODER_NAME], encoder_export_config)

    decoder_export_config_with_past = export_config.with_behavior("decoder", use_past=True, use_past_in_inputs=True)

    decoder_export_config_with_past.stateful = True
    models_for_export[DECODER_NAME] = (
        models_for_export[DECODER_NAME],
        decoder_export_config_with_past,
    )
    return None, models_for_export


def _get_speecht5_tss_model_for_export(
    model: "PreTrainedModel",
    task: str,
    library_name: str,
    int_dtype: str,
    float_dtype: str,
    preprocessors: Optional[List[Any]] = None,
    model_kwargs: Optional[Dict] = None,
):
    if model_kwargs is None or "vocoder" not in model_kwargs:
        raise ValueError(
            'The export of SpeechT5 requires a vocoder. Please pass `--model-kwargs \'{"vocoder": "vocoder_model_name_or_path"}\'` from the command line, or `model_kwargs={"vocoder": "vocoder_model_name_or_path"}` if calling main_export.'
        )
    vocoder_id = model_kwargs["vocoder"]

    # prepare export config
    export_config_constructor = TasksManager.get_exporter_config_constructor(
        model=model, exporter="openvino", task=task, library_name=library_name
    )
    export_config = export_config_constructor(
        model.config,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
        preprocessors=preprocessors,
    )
    export_config.variant = "default"

    models_for_export = {}
    encoder_export_config = export_config.with_behavior("encoder")
    decoder_export_config = export_config.with_behavior("decoder")
    postnet_export_config = export_config.with_behavior("postnet")
    vocoder_export_config = export_config.with_behavior("vocoder")

    vocoder = SpeechT5HifiGan.from_pretrained(vocoder_id).eval()

    models_for_export[ENCODER_NAME] = (model.speecht5.encoder, encoder_export_config)
    models_for_export[DECODER_NAME] = (model, decoder_export_config)
    models_for_export["postnet"] = (model, postnet_export_config)
    models_for_export["vocoder"] = (vocoder, vocoder_export_config)

    stateful_per_model = [False, True, False, False]

    return export_config, models_for_export, stateful_per_model
