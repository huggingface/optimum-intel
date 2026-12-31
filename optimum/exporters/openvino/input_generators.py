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

import math
from typing import List, Optional, Tuple

import torch

from optimum.exporters.openvino.dflash_utils import (
    DFLASH_ARCHITECTURES,
    config_architecture,
    parse_and_validate_dflash_config,
)
from optimum.exporters.openvino.utils import (
    GRANITEMOEHYBRID_ATTENTION_LAYER_TYPE,
    GRANITEMOEHYBRID_MAMBA_LAYER_TYPE,
    LTX2_ROPE_INPUTS,
    build_ltx2_rope_modules,
    compute_ltx2_rope_inputs,
    has_ltx2_extended_guidance_inputs,
)
from optimum.intel.utils.import_utils import is_diffusers_version
from optimum.utils import (
    DEFAULT_DUMMY_SHAPES,
    DummyAudioInputGenerator,
    DummyInputGenerator,
    DummyPastKeyValuesGenerator,
    DummySeq2SeqDecoderTextInputGenerator,
    DummyTextInputGenerator,
    DummyTimestepInputGenerator,
    DummyVisionInputGenerator,
    FalconDummyPastKeyValuesGenerator,
    MistralDummyPastKeyValuesGenerator,
    NormalizedTextConfig,
)
from optimum.utils.input_generators import DTYPE_MAPPER
from optimum.utils.normalized_config import NormalizedConfig, NormalizedVisionConfig


class GPTBigCodeDummyPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    def __init__(self, task: str, normalized_config: NormalizedTextConfig, **kwargs):
        super().__init__(task=task, normalized_config=normalized_config, **kwargs)
        self.multi_query = normalized_config.multi_query

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if self.multi_query:
            shape = (
                self.batch_size,
                1,
                self.sequence_length,
                self.hidden_size // self.num_attention_heads,
            )
        else:
            shape = (
                self.batch_size,
                self.num_attention_heads,
                self.sequence_length,
                self.hidden_size // self.num_attention_heads,
            )
        pkv = [
            (
                self.random_float_tensor(shape, framework=framework, dtype=float_dtype),
                self.random_float_tensor(shape, framework=framework, dtype=float_dtype),
            )
            for _ in range(self.num_layers)
        ]

        return pkv


class DummyQwen3VLLMInputGenerator(DummyTextInputGenerator):
    SUPPORTED_INPUT_NAMES = (
        "input_ids",
        "attention_mask",
        "token_type_ids",
        "position_ids",
        "visual_pos_masks",
        "deepstack_visual_embeds",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        num_choices: int = DEFAULT_DUMMY_SHAPES["num_choices"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        random_sequence_length_range: Optional[Tuple[int, int]] = None,
        random_num_choices_range: Optional[Tuple[int, int]] = None,
        padding_side: str = "right",
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            num_choices=num_choices,
            random_batch_size_range=random_batch_size_range,
            random_sequence_length_range=random_sequence_length_range,
            random_num_choices_range=random_num_choices_range,
            padding_side=padding_side,
            **kwargs,
        )
        self.embed_dim = normalized_config.hidden_size
        self.num_layers = len(self.normalized_config.deepstack_visual_indexes)

    def generate(
        self,
        input_name: str,
        framework: str = "pt",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        bool_dtype: str = "bool",
    ):
        if input_name == "deepstack_visual_embeds":
            return self.random_float_tensor(
                [self.num_layers, 2 * self.sequence_length, self.embed_dim], framework=framework, dtype=float_dtype
            )
        if input_name == "visual_pos_masks":
            return self.constant_tensor(
                shape=[self.batch_size, self.sequence_length],
                framework=framework,
                value=1,
                dtype=DTYPE_MAPPER.pt(bool_dtype),
            )
        return super().generate(input_name, framework, int_dtype, float_dtype)


class OVMiniCPM3DummyPastKeyValuesGenerator(MistralDummyPastKeyValuesGenerator):
    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        random_sequence_length_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            random_batch_size_range=random_batch_size_range,
            random_sequence_length_range=random_sequence_length_range,
            **kwargs,
        )
        self.v_head_dim = getattr(normalized_config, "v_head_dim", self.hidden_size // self.num_attention_heads)
        self.k_head_dim = normalized_config.qk_nope_head_dim + normalized_config.qk_rope_head_dim

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        v_shape = (
            self.batch_size,
            self.num_key_value_heads,
            self.sequence_length,
            self.v_head_dim,
        )
        k_shape = (self.batch_size, self.num_key_value_heads, self.sequence_length, self.k_head_dim)
        return [
            (
                self.random_float_tensor(k_shape, framework=framework, dtype=float_dtype),
                self.random_float_tensor(v_shape, framework=framework, dtype=float_dtype),
            )
            for _ in range(self.num_layers)
        ]


class ChatGLM2DummyPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        random_sequence_length_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            random_batch_size_range=random_batch_size_range,
            random_sequence_length_range=random_sequence_length_range,
        )
        self.multi_query_group_num = normalized_config.multi_query_group_num
        self.head_dim = normalized_config.kv_channels
        self.standart_cache_layout = hasattr(normalized_config, "rope_ratio")

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if not self.standart_cache_layout:
            pkv_shape = (
                self.sequence_length,
                self.batch_size,
                self.multi_query_group_num,
                self.head_dim,
            )
        else:
            pkv_shape = (
                self.batch_size,
                self.multi_query_group_num,
                self.sequence_length,
                self.head_dim,
            )
        return [
            (
                self.random_float_tensor(pkv_shape, framework=framework, dtype=float_dtype),
                self.random_float_tensor(pkv_shape, framework=framework, dtype=float_dtype),
            )
            for _ in range(self.num_layers)
        ]


class Eagle3DummyGenerator(DummyInputGenerator):
    """
    Dummy input generator for Eagle-3 speculative decoding.

    This generator produces synthetic `hidden_states` tensors that mimic the
    intermediate hidden-state outputs of a *main (target) model*, which are
    required by the Eagle-3 draft model during speculative decoding.

    It also generates the inputs of the Markov head model exported next to a DFlash draft, for both its dense
    step and its Top-K lattice. The lattice inputs cover `batch_size` draft blocks of `sequence_length` rows
    each, packed back to back.
    """

    SUPPORTED_INPUT_NAMES = (
        "hidden_states",
        "prev_token_ids",  # previous tokens
        "draft_logits",  # draft logits of all blocks
        "draft_hidden_states",  # draft hidden states of all blocks
        "anchor_token_ids",  # token before each block
        "subsequence_begins",  # start row of each block
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.hidden_size = normalized_config.hidden_size
        self.vocab_size = getattr(normalized_config, "vocab_size", None)
        if config_architecture(normalized_config.config) in DFLASH_ARCHITECTURES:
            dflash_config = parse_and_validate_dflash_config(normalized_config.config).values
        else:
            dflash_config = (
                getattr(normalized_config.config, "dflash_config", None) or normalized_config.config.to_dict()
            )
        self.num_hidden_state_layers = len(dflash_config.get("target_layer_ids", [])) or 3

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name in ("prev_token_ids", "anchor_token_ids"):
            return self.random_int_tensor(
                (self.batch_size,), max_value=self.vocab_size, framework=framework, dtype=int_dtype
            )
        if input_name == "draft_logits":
            shape = (self.batch_size * self.sequence_length, self.vocab_size)
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "draft_hidden_states":
            shape = (self.batch_size * self.sequence_length, self.hidden_size)
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "subsequence_begins":
            return torch.arange(self.batch_size + 1, dtype=DTYPE_MAPPER.pt(int_dtype)) * self.sequence_length
        # hidden_states is provided as a concatenation of hidden-layer outputs from the main model
        shape = (
            self.batch_size,
            self.sequence_length,
            self.hidden_size * self.num_hidden_state_layers,
        )
        return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)


class Eagle3VLMDummyGenerator(DummyInputGenerator):
    """
    Dummy input generator for VLM Eagle-3 speculative decoding.

    Produces `inputs_embeds` (float) and 3D `position_ids` (MRoPE)
    required by VLM Eagle-3 draft models targeting Qwen3-VL.
    """

    SUPPORTED_INPUT_NAMES = ("inputs_embeds", "position_ids")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.hidden_size = normalized_config.hidden_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "inputs_embeds":
            shape = (self.batch_size, self.sequence_length, self.hidden_size)
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "position_ids":
            # The rotary embedding is MRoPE (Multimodal RoPE)
            # MRoPE encodes position along three independent axes: temporal, height, and width
            # https://github.com/Tencent/AngelSlim/blob/main/angelslim/compressor/speculative/train/models/draft/llama_eagle3.py#L211
            shape = (3, self.batch_size, self.sequence_length)
            return self.random_int_tensor(shape, max_value=self.sequence_length, framework=framework, dtype=int_dtype)


class QwenDummyPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        random_sequence_length_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            random_batch_size_range=random_batch_size_range,
            random_sequence_length_range=random_sequence_length_range,
        )
        self.kv_channels = normalized_config.kv_channels

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        past_key_shape = (self.batch_size, self.sequence_length, self.num_attention_heads, self.kv_channels)
        past_value_shape = (self.batch_size, self.sequence_length, self.num_attention_heads, self.kv_channels)
        return [
            (
                self.random_float_tensor(past_key_shape, framework=framework, dtype=float_dtype),
                self.random_float_tensor(past_value_shape, framework=framework, dtype=float_dtype),
            )
            for _ in range(self.num_layers)
        ]


class OVFalconDummyPastKeyValuesGenerator(FalconDummyPastKeyValuesGenerator):
    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        random_sequence_length_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            random_batch_size_range=random_batch_size_range,
            random_sequence_length_range=random_sequence_length_range,
            **kwargs,
        )
        if normalized_config.new_decoder_architecture:
            self.num_kv_heads = normalized_config.num_attention_heads
        else:
            self.num_kv_heads = normalized_config.num_kv_heads if not normalized_config.multi_query else 1

        self.head_dim = self.hidden_size // self.num_attention_heads


class AquilaDummyPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        random_sequence_length_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        super().__init__(
            task,
            normalized_config,
            batch_size,
            sequence_length,
            random_batch_size_range,
            random_sequence_length_range,
            **kwargs,
        )
        self.num_key_value_heads = getattr(
            normalized_config, "num_key_value_heads", normalized_config.num_attention_heads
        )

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        shape = (
            self.batch_size,
            self.num_key_value_heads,
            self.sequence_length,
            self.hidden_size // self.num_attention_heads,
        )
        return [
            (
                self.random_float_tensor(shape, framework=framework, dtype=float_dtype),
                self.random_float_tensor(shape, framework=framework, dtype=float_dtype),
            )
            for _ in range(self.num_layers)
        ]


def _get_config_attr_for_layer_type(config, layer_types, layer_type, attr_name, default=None):
    # some attributes (num_key_value_heads, head_dim) can differ between layer types
    # (sliding vs full attention)
    if hasattr(config, "per_layer_config") and layer_type in layer_types:
        return getattr(config.per_layer_config[layer_types.index(layer_type)], attr_name, default)
    # heterogeneous config raise a non-AttributeError when accessing a per-layer attribute
    # on the global config that getattr default does not catch
    # https://github.com/huggingface/transformers/blob/a73a2ba70af1d0c4998555ac4e9a79a6210f1ccf/src/transformers/integrations/heterogeneity/configuration_utils.py#L298
    try:
        return getattr(config, attr_name, default)
    except Exception:
        return default


class Gemma4DummyPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        random_sequence_length_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            random_batch_size_range=random_batch_size_range,
            random_sequence_length_range=random_sequence_length_range,
        )
        config = normalized_config.config
        self.layer_types = config.layer_types
        self.num_key_value_heads = _get_config_attr_for_layer_type(
            config, self.layer_types, "sliding_attention", "num_key_value_heads"
        )
        if self.num_key_value_heads is None:
            self.num_key_value_heads = normalized_config.num_key_value_heads
        self.head_dim = _get_config_attr_for_layer_type(config, self.layer_types, "sliding_attention", "head_dim")
        if self.head_dim is None:
            self.head_dim = normalized_config.head_dim
        self.global_head_dim = _get_config_attr_for_layer_type(
            config, self.layer_types, "full_attention", "global_head_dim"
        ) or _get_config_attr_for_layer_type(config, self.layer_types, "full_attention", "head_dim", self.head_dim)
        self.num_kv_shared_layers = config.num_kv_shared_layers
        self.sliding_window = config.sliding_window
        # Full-attention layers use fewer KV heads than sliding-attention layers (e.g. 2 vs 8 for 26B-A4B)
        self.num_global_key_value_heads = _get_config_attr_for_layer_type(
            config, self.layer_types, "full_attention", "num_global_key_value_heads", None
        ) or _get_config_attr_for_layer_type(
            config, self.layer_types, "full_attention", "num_key_value_heads", self.num_key_value_heads
        )
        self.model_type = config.model_type

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        # some layers do not produce their own KV-cache, they use the shared KV-cache
        if self.num_kv_shared_layers > 0:
            layer_types = self.layer_types[: -self.num_kv_shared_layers]
        else:
            layer_types = self.layer_types
        past_kv_values = []
        for layer_type in layer_types:
            if layer_type == "sliding_attention":
                # Limit the sliding-attention past-KV length to the dummy past sequence length,
                # to be consistant with the `attention_mask`
                past_seq_len = self.sliding_window
                if self.model_type == "gemma3n_text":
                    past_seq_len = self.sequence_length
                elif self.model_type == "gemma4_text":
                    past_seq_len = min(self.sequence_length, self.sliding_window)
                shape = (
                    self.batch_size,
                    self.num_key_value_heads,
                    past_seq_len,
                    self.head_dim,
                )
            else:
                shape = (
                    self.batch_size,
                    self.num_global_key_value_heads,
                    self.sequence_length,
                    self.global_head_dim,
                )
            past_kv_value = (
                self.random_float_tensor(shape, framework=framework, dtype=float_dtype),
                self.random_float_tensor(shape, framework=framework, dtype=float_dtype),
            )
            past_kv_values.append(past_kv_value)

        return past_kv_values


class DummyGemma4UnifiedVisionInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("pixel_values", "image_position_ids")

    def __init__(self, task, normalized_config, batch_size=DEFAULT_DUMMY_SHAPES["batch_size"], **kwargs):
        super().__init__(task, normalized_config, batch_size, **kwargs)
        self.patch_size = getattr(normalized_config, "patch_size", 16)
        self.pooling_kernel_size = getattr(normalized_config, "pooling_kernel_size", 3)
        self.mm_posemb_size = getattr(normalized_config, "mm_posemb_size", 1120)
        # The gemma4_unified vision embedder is encoder-free and consumes pre-merged patches:
        # each merged patch has model_patch_size = patch_size * pooling_kernel_size pixels per side.
        # The processor pads to max_soft_tokens merged patches, so num_patches == max_soft_tokens.
        max_soft_tokens = getattr(normalized_config, "image_seq_length", None)
        if max_soft_tokens is None:
            max_soft_tokens = getattr(normalized_config, "max_soft_tokens", 280)
        self.num_patches = max_soft_tokens
        self.model_patch_size = self.patch_size * self.pooling_kernel_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "pixel_values":
            # Pre-merged pixel patches: [batch, num_patches, 3 * model_patch_size^2]
            return self.random_float_tensor(
                shape=[self.batch_size, self.num_patches, 3 * self.model_patch_size**2],
                framework=framework,
                dtype=float_dtype,
            )
        if input_name == "image_position_ids":
            # 2D (x, y) patch coordinates. Build a roughly square grid of valid positions
            # bounded by the factorized position embedding table size.
            side = int(math.sqrt(self.num_patches))
            side = max(1, min(side, self.mm_posemb_size - 1))
            dtype = DTYPE_MAPPER.pt(int_dtype)
            grid = torch.stack(
                torch.meshgrid(
                    torch.arange(side, dtype=dtype),
                    torch.arange(side, dtype=dtype),
                    indexing="ij",
                ),
                dim=-1,
            ).reshape(1, -1, 2)
            if grid.shape[1] < self.num_patches:
                pad = torch.full((1, self.num_patches - grid.shape[1], 2), -1, dtype=grid.dtype)
                grid = torch.cat([grid, pad], dim=1)
            else:
                grid = grid[:, : self.num_patches, :]
            return grid.expand(self.batch_size, -1, -1).clone()
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyGemma4UnifiedAudioInputGenerator(DummyInputGenerator):
    """Unified Gemma 4 has no separate audio encoder, so these input features are already audio embeddings;
    the exported audio model projects them into language-model soft tokens that replace the prompt's audio tokens.
    """

    SUPPORTED_INPUT_NAMES = ("input_features",)

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.task = task
        self.normalized_config = normalized_config
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.audio_embed_dim = getattr(normalized_config, "audio_embed_dim", 640)

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        return self.random_float_tensor(
            shape=[self.batch_size, self.sequence_length, self.audio_embed_dim],
            framework=framework,
            dtype=float_dtype,
        )


class DummyGemma4AudioInputGenerator(DummyInputGenerator):
    """Gemma 4 audio preprocessing converts waveforms into padded frame-level acoustic features;
    ``input_features_mask`` marks the valid, non-padding frames in ``input_features``.
    """

    SUPPORTED_INPUT_NAMES = ("input_features", "input_features_mask")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        # Roughly one second of audio at the feature extractor's 10 ms hop
        sequence_length: int = 100,
        **kwargs,
    ):
        self.task = task
        self.normalized_config = normalized_config
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.feature_size = getattr(normalized_config, "feature_size", 128)

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "input_features_mask":
            return torch.ones((self.batch_size, self.sequence_length), dtype=torch.bool)
        return self.random_float_tensor(
            shape=[self.batch_size, self.sequence_length, self.feature_size],
            framework=framework,
            dtype=float_dtype,
        )


class Gemma4AssistantDummyInputGenerator(DummyInputGenerator):
    """
    Generates dummy inputs for the Gemma4 MTP assistant. The assistant has no KV cache of its own: it consumes the
    key/value states of the last full-attention and sliding-attention layers of the target model.
    """

    SUPPORTED_INPUT_NAMES = (
        "inputs_embeds",
        "position_ids",
        "attention_mask",
        "shared_kv_states",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.task = task
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        # The lengths of the query, of the full-attention states and of the sliding-attention states are told apart in
        # the exported graph only if the dummy inputs give them different values: the sliding-attention states of
        # the target are shorter than the full-attention ones once the sequence exceeds the sliding window.
        self.kv_sequence_length = sequence_length + 4
        self.sliding_kv_sequence_length = sequence_length + 2
        config = normalized_config.config
        text_config = config.get_text_config()
        layer_types = text_config.layer_types
        # inputs_embeds is a concatenation of the target token embedding and the target last hidden state
        backbone_hidden_size = getattr(config, "backbone_hidden_size", None) or text_config.hidden_size
        self.inputs_embeds_size = 2 * backbone_hidden_size
        self.num_key_value_heads = _get_config_attr_for_layer_type(
            text_config, layer_types, "sliding_attention", "num_key_value_heads"
        )
        self.head_dim = _get_config_attr_for_layer_type(text_config, layer_types, "sliding_attention", "head_dim")
        self.global_head_dim = _get_config_attr_for_layer_type(
            text_config, layer_types, "full_attention", "global_head_dim"
        ) or _get_config_attr_for_layer_type(text_config, layer_types, "full_attention", "head_dim", self.head_dim)
        self.num_global_key_value_heads = _get_config_attr_for_layer_type(
            text_config, layer_types, "full_attention", "num_global_key_value_heads"
        ) or _get_config_attr_for_layer_type(
            text_config, layer_types, "full_attention", "num_key_value_heads", self.num_key_value_heads
        )

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "inputs_embeds":
            shape = (self.batch_size, self.sequence_length, self.inputs_embeds_size)
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "position_ids":
            shape = (self.batch_size, self.sequence_length)
            return self.random_int_tensor(
                shape, max_value=self.kv_sequence_length, framework=framework, dtype=int_dtype
            )
        if input_name == "attention_mask":
            shape = (self.batch_size, self.kv_sequence_length)
            return self.random_int_tensor(shape, max_value=2, framework=framework, dtype=int_dtype)
        if input_name == "shared_kv_states":
            full_shape = (
                self.batch_size,
                self.num_global_key_value_heads,
                self.kv_sequence_length,
                self.global_head_dim,
            )
            sliding_shape = (self.batch_size, self.num_key_value_heads, self.sliding_kv_sequence_length, self.head_dim)
            return {
                "full_attention": tuple(
                    self.random_float_tensor(full_shape, framework=framework, dtype=float_dtype) for _ in range(2)
                ),
                "sliding_attention": tuple(
                    self.random_float_tensor(sliding_shape, framework=framework, dtype=float_dtype) for _ in range(2)
                ),
            }
        raise ValueError(f"Unsupported input name for Gemma4AssistantDummyInputGenerator: {input_name}")


class DeciDummyPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        random_sequence_length_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            random_batch_size_range=random_batch_size_range,
            random_sequence_length_range=random_sequence_length_range,
        )
        self.num_key_value_heads_per_layer = normalized_config.num_key_value_heads_per_layer

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        past_key_values = []

        for layer_id in range(self.num_layers):
            shape = (
                self.batch_size,
                self.num_key_value_heads_per_layer[layer_id],
                self.sequence_length,
                self.hidden_size // self.num_attention_heads,
            )
            past_key_values.append(
                (
                    self.random_float_tensor(shape, framework=framework, dtype=float_dtype),
                    self.random_float_tensor(shape, framework=framework, dtype=float_dtype),
                )
            )
        return past_key_values


class DummyLLavaMultiModalProjectorInputGenerator(DummyInputGenerator):
    SUPPORTED_INPUT_NAMES = ["image_features"]

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        self.task = task

        self.batch_size = batch_size
        self.hidden_size = normalized_config.hidden_size
        self.num_patches = (normalized_config.image_size // normalized_config.patch_size) ** 2
        self.normalized_config = normalized_config

    def generate(
        self,
        input_name: str,
        framework: str = "pt",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
    ):
        shape = [self.batch_size, self.num_patches, self.hidden_size]
        return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)


class DummyMistral3MultiModalProjectorInputGenerator(DummyLLavaMultiModalProjectorInputGenerator):
    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, random_batch_size_range, **kwargs)
        self.spatial_merge_size = getattr(
            normalized_config.config, "spatial_merge_size", getattr(normalized_config, "spatial_merge_size", 2)
        )
        self.num_merged_patches = self.num_patches // (self.spatial_merge_size**2)

    def generate(
        self,
        input_name: str,
        framework: str = "pt",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
    ):
        input_dim = self.hidden_size * self.spatial_merge_size**2
        shape = [self.num_merged_patches, input_dim]
        return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)


class PooledProjectionsDummyInputGenerator(DummyInputGenerator):
    SUPPORTED_INPUT_NAMES = ["pooled_projections"]

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        self.task = task
        self.batch_size = batch_size
        config = normalized_config.config
        pooled_projection_dim = getattr(config, "pooled_projection_dim", None)
        # FrozenDict / dict requires get() method for attribute access
        # getattr() will just return None
        if pooled_projection_dim is None and hasattr(config, "get"):
            pooled_projection_dim = config.get("pooled_projection_dim", None)
        self.pooled_projection_dim = pooled_projection_dim

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        shape = [self.batch_size, self.pooled_projection_dim]
        return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)


class DummyTransformerTimestpsInputGenerator(DummyTimestepInputGenerator):
    SUPPORTED_INPUT_NAMES = ("timestep", "text_embeds", "time_ids", "timestep_cond", "guidance")

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name in ["timestep", "guidance"]:
            shape = [self.batch_size]
            return self.random_float_tensor(shape, max_value=self.vocab_size, framework=framework, dtype=float_dtype)
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyUnetVisionInputGenerator(DummyVisionInputGenerator):
    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name not in ["sample", "latent_sample"]:
            return super().generate(input_name, framework, int_dtype, float_dtype)
        # add height and width discount for enable any resolution generation
        return self.random_float_tensor(
            shape=[self.batch_size, self.num_channels, self.height - 1, self.width - 1],
            framework=framework,
            dtype=float_dtype,
        )


class DummyUnetTimestepInputGenerator(DummyTimestepInputGenerator):
    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name != "timestep":
            return super().generate(input_name, framework, int_dtype, float_dtype)
        shape = [self.batch_size]
        return self.random_int_tensor(shape, max_value=self.vocab_size, framework=framework, dtype=int_dtype)


class DummySanaTimestepInputGenerator(DummyTimestepInputGenerator):
    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name != "timestep":
            return super().generate(input_name, framework, int_dtype, float_dtype)
        shape = [self.batch_size]
        return self.random_int_tensor(shape, max_value=self.vocab_size, framework=framework, dtype=float_dtype)


class DummyUnetEncoderInputGenerator(DummySeq2SeqDecoderTextInputGenerator):
    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        num_choices: int = DEFAULT_DUMMY_SHAPES["num_choices"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        random_sequence_length_range: Optional[Tuple[int, int]] = None,
        random_num_choices_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        super().__init__(
            task,
            normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            num_choices=num_choices,
            random_batch_size_range=random_batch_size_range,
            random_sequence_length_range=random_sequence_length_range,
            random_num_choices_range=random_num_choices_range,
            **kwargs,
        )
        if hasattr(normalized_config.config, "model_max_length"):
            self.sequence_length = normalized_config.config.model_max_length


class DummySanaSeq2SeqDecoderTextWithEncMaskInputGenerator(DummySeq2SeqDecoderTextInputGenerator):
    SUPPORTED_INPUT_NAMES = (
        "decoder_input_ids",
        "decoder_attention_mask",
        "encoder_outputs",
        "encoder_hidden_states",
        "encoder_attention_mask",
    )


# DummySanaTransformerVisionInputGenerator inherits from DummyUnetVisionInputGenerator (defined above)
class DummySanaTransformerVisionInputGenerator(DummyUnetVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = (
        "pixel_values",
        "pixel_mask",
        "sample",
        "latent_sample",
        "guidance",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"] // 8,
        height: int = DEFAULT_DUMMY_SHAPES["height"] // 8,
        # Reduce img shape by 4 for FLUX to reduce memory usage on conversion
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width=width, height=height, **kwargs)

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "guidance":
            return self.random_float_tensor([self.batch_size], framework=framework, dtype=float_dtype)
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyFluxTransformerInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = (
        "pixel_values",
        "pixel_mask",
        "sample",
        "latent_sample",
        "hidden_states",
        "img_ids",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"] // 4,
        height: int = DEFAULT_DUMMY_SHAPES["height"] // 4,
        # Reduce img shape by 4 for FLUX to reduce memory usage on conversion
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height, **kwargs)
        if getattr(normalized_config, "in_channels", None):
            self.num_channels = normalized_config.in_channels // 4
        self.config = normalized_config.config
        self.is_flux2 = self.config.get("_class_name", "") == "Flux2Transformer2DModel"

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name in ["hidden_states", "sample"]:
            shape = [self.batch_size, (self.height // 2) * (self.width // 2), self.num_channels * 4]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "img_ids":
            img_ids_height = self.height // 2
            img_ids_width = self.width // 2
            img_ids_shape = (
                [self.batch_size, img_ids_height * img_ids_width, 3]
                if is_diffusers_version("<", "0.31.0")
                else [img_ids_height * img_ids_width, 3]
            )
            if self.is_flux2:
                img_ids_shape = [self.batch_size, img_ids_height * img_ids_width, 4]
            return self.random_int_tensor(
                img_ids_shape,
                min_value=0,
                max_value=min(img_ids_height, img_ids_width),
                framework=framework,
                dtype=float_dtype,
            )

        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyFluxTextInputGenerator(DummySeq2SeqDecoderTextInputGenerator):
    SUPPORTED_INPUT_NAMES = (
        "decoder_input_ids",
        "decoder_attention_mask",
        "encoder_outputs",
        "encoder_hidden_states",
        "txt_ids",
    )

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "txt_ids":
            import torch

            is_flux2 = self.normalized_config.config.get("_class_name", "") == "Flux2Transformer2DModel"
            shape = (
                [self.batch_size, self.sequence_length, 3]
                if is_diffusers_version("<", "0.31.0")
                else [self.sequence_length, 3]
            )
            if is_flux2:
                shape = [self.batch_size, self.sequence_length, 4]
            dtype = DTYPE_MAPPER.pt(float_dtype)
            return torch.full(shape, 0, dtype=dtype)
        return super().generate(input_name, framework, int_dtype, float_dtype)


class LTXVaeDummyInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("pixel_values", "pixel_mask", "sample", "latent_sample", "timestep")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"],
        height: int = DEFAULT_DUMMY_SHAPES["height"],
        num_frames: int = 2,
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height, **kwargs)
        self.num_frames = num_frames
        config = normalized_config.config
        down_block_types = getattr(config, "down_block_types", ())
        # LTX Video 0.9.5 encoder blocks require an initial frame followed by one full temporal
        # compression window; decoder latents keep the requested number of frames.
        self.sample_num_frames = (
            getattr(config, "temporal_compression_ratio", 8) + 1
            if "LTXVideo095DownBlock3D" in down_block_types
            else num_frames
        )

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name in ["sample", "latent_sample"]:
            num_frames = self.sample_num_frames if input_name == "sample" else self.num_frames
            return self.random_float_tensor([self.batch_size, self.num_channels, num_frames, self.height, self.width])
        if input_name == "timestep":
            return self.random_float_tensor(
                [self.batch_size], max_value=20, min_value=1, framework=framework, dtype="fp32"
            )

        return super().generate(input_name, framework, int_dtype, float_dtype)


class LTXVaeEncoderDummyInputGenerator(LTXVaeDummyInputGenerator):
    # Encoder's causal temporal downsamplers need temporal_compression_ratio + 1 frames (1 + 8k for
    # LTX-Video 0.9.5), otherwise unflatten over the frame dim fails while tracing
    def __init__(self, task, normalized_config, *args, num_frames: Optional[int] = None, **kwargs):
        if num_frames is None:
            num_frames = (getattr(normalized_config.config, "temporal_compression_ratio", None) or 1) + 1
        super().__init__(task, normalized_config, *args, num_frames=num_frames, **kwargs)


class LTXVaeDecoderDummyInputGenerator(LTXVaeDummyInputGenerator):
    # Downsize default height/width to avoid running out of memory as decoder upsamples the latent 32x spatially and 8x temporally,
    # 64x64 latent result in 2048x2048. height/width are dynamic axes.
    def __init__(self, *args, width: int = 8, height: int = 8, **kwargs):
        super().__init__(*args, width=width, height=height, **kwargs)


class QwenImage21VaeDummyInputGenerator(LTXVaeDummyInputGenerator):
    # QwenImage21's image VAE is run on a single temporal frame; its `_encode`/`_decode` streaming path
    # assumes num_frames == 1 (the temporal upsampling breaks for num_frames > 1).
    def __init__(self, *args, num_frames: int = 1, **kwargs):
        super().__init__(*args, num_frames=num_frames, **kwargs)


class LTXTransformerDummyInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("hidden_states", "width", "height", "num_frames", "rope_interpolation_scale", "timestep")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = 16,
        height: int = 8,
        num_frames: int = 2,
        frame_rate: int = 10,
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height, **kwargs)
        self.num_frames = num_frames
        self.frame_rate = frame_rate
        self.vae_spatial_compression_ratio = normalized_config.config.vae_spatial_compression_ratio
        self.vae_temporal_compression_ratio = normalized_config.config.vae_temporal_compression_ratio

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        import torch

        if input_name == "hidden_states":
            return self.random_float_tensor(
                [self.batch_size, self.num_frames * self.height * self.width, self.num_channels]
            )
        if input_name == "width":
            return torch.tensor(self.width)
        if input_name == "height":
            return torch.tensor(self.height)
        if input_name == "num_frames":
            return torch.tensor(self.num_frames)
        if input_name == "rope_interpolation_scale":
            import torch

            return torch.tensor(
                [
                    self.vae_temporal_compression_ratio / self.frame_rate,
                    self.vae_spatial_compression_ratio,
                    self.vae_spatial_compression_ratio,
                ]
            )
        if input_name == "timestep":
            seq_len = self.num_frames * self.height * self.width
            return self.random_float_tensor([self.batch_size, seq_len], framework=framework, dtype=float_dtype)
        return super().generate(input_name, framework, int_dtype, float_dtype)


class LTX2VaeDummyInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("pixel_values", "pixel_mask", "sample", "latent_sample", "timestep")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        # Small spatial dims to speed up tracing; the exported model uses dynamic shapes at runtime.
        width: int = 16,
        height: int = 8,
        num_frames: int = 1,
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height, **kwargs)
        self.num_frames = num_frames
        # Pixel-space properties used to shape the VAE encoder input (`sample`).
        self.vae_in_channels = getattr(normalized_config.config, "in_channels", 3)
        self.spatial_compression_ratio = getattr(normalized_config.config, "spatial_compression_ratio", 32)

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "sample":
            # Pixel-space input with a single conditioning frame; num_frames=1 satisfies the temporal patchify.
            spatial = self.spatial_compression_ratio
            return self.random_float_tensor([self.batch_size, self.vae_in_channels, 1, spatial, spatial])
        if input_name == "latent_sample":
            return self.random_float_tensor(
                [self.batch_size, self.num_channels, self.num_frames, self.height, self.width]
            )
        if input_name == "timestep":
            return self.random_int_tensor([1], max_value=20, min_value=1, framework=framework, dtype=int_dtype)

        return super().generate(input_name, framework, int_dtype, float_dtype)


class LTX2TransformerDummyInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = (
        "hidden_states",
        "audio_hidden_states",
        "encoder_hidden_states",
        "encoder_attention_mask",
        "video_coords",
        "audio_coords",
        "audio_encoder_hidden_states",
        "audio_encoder_attention_mask",
        "timestep",
        "audio_timestep",
        "cross_modality_gate",
        "stg_perturbation_mask",
        *(name for names in LTX2_ROPE_INPUTS.values() for name in names),
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        # Small spatial/temporal dims to speed up tracing; the exported model uses dynamic shapes at runtime.
        width: int = 16,
        height: int = 8,
        num_frames: int = 2,
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height, **kwargs)
        self.num_frames = num_frames
        self.vae_scale_factors = normalized_config.config.vae_scale_factors
        self.audio_in_channels = normalized_config.config.audio_in_channels
        self.audio_scale_factor = normalized_config.config.audio_scale_factor
        self.cross_attention_dim = normalized_config.config.cross_attention_dim
        self.caption_channels = normalized_config.config.caption_channels
        self.num_layers = normalized_config.config.num_layers
        self.encoder_seq_length = kwargs.get("sequence_length", DEFAULT_DUMMY_SHAPES["sequence_length"])

        # Width of the text embeddings the transformer consumes, per modality.
        #
        # When `use_prompt_embeddings` is True (LTX-2.0) the transformer owns a
        # `caption_projection` (caption_channels -> inner_dim), so it is fed the connector's
        # raw `caption_channels` width for both modalities.
        # When it is False (LTX-2.3) that projection does not exist: the connectors already
        # emit per-modality widths, so the transformer is fed `cross_attention_dim` for video
        # and `audio_cross_attention_dim` for audio.
        if getattr(normalized_config.config, "use_prompt_embeddings", True):
            self.text_embed_dim = self.caption_channels
            self.audio_text_embed_dim = self.caption_channels
        else:
            self.text_embed_dim = self.cross_attention_dim
            self.audio_text_embed_dim = getattr(
                normalized_config.config, "audio_cross_attention_dim", self.cross_attention_dim
            )

        self.has_extended_guidance_inputs = has_ltx2_extended_guidance_inputs(normalized_config.config)
        self.rope_modules = build_ltx2_rope_modules(normalized_config.config)
        self._rope_inputs = None

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        import torch

        if input_name == "hidden_states":
            return self.random_float_tensor(
                [self.batch_size, self.num_frames * self.height * self.width, self.num_channels]
            )
        if input_name == "audio_hidden_states":
            audio_num_frames = max(1, self.num_frames)
            audio_mel_bins = 64 // self.audio_scale_factor
            return self.random_float_tensor(
                [self.batch_size, audio_num_frames * audio_mel_bins, self.audio_in_channels]
            )
        if input_name == "video_coords":
            return self.random_float_tensor([self.batch_size, 3, self.num_frames * self.height * self.width, 2])
        if input_name == "audio_coords":
            audio_num_frames = max(1, self.num_frames)
            audio_mel_bins = 64 // self.audio_scale_factor
            return self.random_float_tensor([self.batch_size, 1, audio_num_frames * audio_mel_bins, 2])
        if any(input_name in names for names in LTX2_ROPE_INPUTS.values()):
            # Real cos/sin of the dummy coordinates, so their shapes follow the rotary layout
            # (`rope_type`) and head split of the checkpoint, exactly as the runtime computes them.
            if self._rope_inputs is None:
                self._rope_inputs = compute_ltx2_rope_inputs(
                    self.rope_modules,
                    self.generate("video_coords", framework, int_dtype, float_dtype),
                    self.generate("audio_coords", framework, int_dtype, float_dtype),
                )
            return self._rope_inputs[input_name]
        if input_name == "encoder_hidden_states":
            return self.random_float_tensor([self.batch_size, self.encoder_seq_length, self.text_embed_dim])
        if input_name == "encoder_attention_mask":
            # LTX-2.0 exported this as i64, from the generic seq2seq generator this one replaced.
            # Keeping the dtype avoids changing its IRs; the mask is only ever used arithmetically.
            # Later architectures (2.3, 2.5) get f32.
            if not self.has_extended_guidance_inputs:
                return self.random_mask_tensor(
                    [self.batch_size, self.encoder_seq_length], framework=framework, dtype=int_dtype
                )
            return self.random_float_tensor([self.batch_size, self.encoder_seq_length])
        if input_name == "audio_encoder_hidden_states":
            return self.random_float_tensor([self.batch_size, self.encoder_seq_length, self.audio_text_embed_dim])
        if input_name == "audio_encoder_attention_mask":
            return self.random_float_tensor([self.batch_size, self.encoder_seq_length])
        if input_name == "timestep":
            # Per-token [B, video_sequence_length]: i2v locks the first frame via the conditioning mask.
            seq_len = self.num_frames * self.height * self.width
            return self.random_float_tensor([self.batch_size, seq_len], framework=framework, dtype=float_dtype)
        if input_name == "audio_timestep":
            # Audio uses a scalar-per-batch [B] timestep (not per-token, unlike video).
            return self.random_float_tensor([self.batch_size], framework=framework, dtype=float_dtype)
        if input_name == "cross_modality_gate":
            # Guidance switches, traced at their neutral values: 1.0 keeps the audio<->video
            # cross-attention residuals, and an all-ones mask leaves every self-attention unperturbed.
            return torch.tensor(1.0)
        if input_name == "stg_perturbation_mask":
            return torch.ones(self.num_layers)
        return super().generate(input_name, framework, int_dtype, float_dtype)


class LTX2ConnectorsDummyInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = (
        "text_encoder_hidden_states",
        "attention_mask",
        "video_connector_rotary_cos",
        "video_connector_rotary_sin",
        "audio_connector_rotary_cos",
        "audio_connector_rotary_sin",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, **kwargs)
        # The learnable-register substitution in the connectors requires the sequence length to be
        # an exact multiple of the register count, so align the dummy length to both modalities.
        # The per-modality keys are the ones the checkpoints actually ship; `num_learnable_registers`
        # is kept as a fallback for hand-written configs.
        config = normalized_config.config
        default_registers = getattr(config, "num_learnable_registers", 128)
        num_registers = math.lcm(
            getattr(config, "video_connector_num_learnable_registers", default_registers),
            getattr(config, "audio_connector_num_learnable_registers", default_registers),
        )
        self.sequence_length = max(sequence_length, num_registers)
        self.sequence_length = (self.sequence_length // num_registers) * num_registers
        self.caption_channels = normalized_config.config.caption_channels
        text_proj_in_factor = getattr(normalized_config.config, "text_proj_in_factor", 1)
        self.input_channels = self.caption_channels * text_proj_in_factor
        self.rope_type = getattr(config, "rope_type", "interleaved")
        # Per connector: (attention heads, head dim), from the `LTX2TextConnectors` defaults when absent.
        self.connector_heads = {
            "video_connector": (
                getattr(config, "video_connector_num_attention_heads", 30),
                getattr(config, "video_connector_attention_head_dim", 128),
            ),
            "audio_connector": (
                getattr(config, "audio_connector_num_attention_heads", 30),
                getattr(config, "audio_connector_attention_head_dim", 128),
            ),
        }

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "text_encoder_hidden_states":
            return self.random_float_tensor([self.batch_size, self.sequence_length, self.input_channels])
        if input_name == "attention_mask":
            import torch

            return torch.ones(self.batch_size, self.sequence_length, dtype=torch.float32)
        if input_name.endswith(("_rotary_cos", "_rotary_sin")):
            # Only the shape matters for tracing, as in the QwenImage2.1 transformer: the layout of
            # `LTX2RotaryPosEmbed1d` for the connector's attention.
            heads, head_dim = self.connector_heads[input_name.rsplit("_rotary_", 1)[0]]
            if self.rope_type == "split":
                shape = [self.batch_size, heads, self.sequence_length, head_dim // 2]
            else:
                shape = [self.batch_size, self.sequence_length, heads * head_dim]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        return super().generate(input_name, framework, int_dtype, float_dtype)


class LTX2DurationHeadDummyInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("video_tokens", "audio_tokens")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, **kwargs)
        self.sequence_length = sequence_length
        # The head is fed the connector outputs verbatim, so these widths are pinned by the input
        # projections' weights: no other width will run.
        config = normalized_config.config
        self.video_channels = config.video_cross_attention_dim
        self.audio_channels = config.audio_cross_attention_dim

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "video_tokens":
            return self.random_float_tensor([self.batch_size, self.sequence_length, self.video_channels])
        if input_name == "audio_tokens":
            return self.random_float_tensor([self.batch_size, self.sequence_length, self.audio_channels])
        return super().generate(input_name, framework, int_dtype, float_dtype)


class LTX2AudioVaeDecoderDummyInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("latent_sample",)

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        # Small dims to speed up tracing; the exported model uses dynamic shapes at runtime.
        num_channels: int = 8,
        num_frames: int = 2,
        mel_bins: int = 16,
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, **kwargs)
        self.latent_channels = getattr(normalized_config.config, "latent_channels", 8)
        self.num_frames = num_frames
        self.mel_bins = mel_bins

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "latent_sample":
            return self.random_float_tensor([self.batch_size, self.latent_channels, self.num_frames, self.mel_bins])
        return super().generate(input_name, framework, int_dtype, float_dtype)


class LTX2VocoderDummyInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("hidden_states",)

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        # Small dims to speed up tracing; the exported model uses dynamic shapes at runtime.
        num_channels: int = 2,
        num_frames: int = 8,
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, **kwargs)
        self.out_channels = getattr(normalized_config.config, "out_channels", 2)
        self.num_frames = num_frames
        # LTX-2.3's vocoder config names the mel bin count; LTX-2.0's does not, and 64 is what both
        # checkpoints actually use. Not a tracing convenience like the dims above: this axis feeds
        # `conv_in` as its input-channel dim, so the weights pin it and no other width will run.
        self.mel_bins = getattr(normalized_config.config, "num_mel_channels", 64)

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "hidden_states":
            return self.random_float_tensor([self.batch_size, self.out_channels, self.num_frames, self.mel_bins])
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyMiniCPMVImageInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("pixel_values", "patch_attention_mask", "position_ids")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"],
        height: int = DEFAULT_DUMMY_SHAPES["height"],
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height)
        self.patch_size = normalized_config.config.patch_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "pixel_values":
            return self.random_float_tensor(
                shape=[
                    self.batch_size,
                    self.num_channels,
                    self.patch_size,
                    (self.height * self.width) // self.patch_size,
                ],
                framework=framework,
                dtype=float_dtype,
            )

        if input_name == "patch_attention_mask":
            return self.random_int_tensor(
                shape=[self.batch_size, 1, (self.height // self.patch_size) * (self.width // self.patch_size)],
                framework=framework,
                dtype=float_dtype,
                min_value=0,
                max_value=2,
            )

        if input_name == "position_ids":
            return self.random_int_tensor(
                shape=[self.batch_size, (self.height // self.patch_size) * (self.width // self.patch_size)],
                max_value=self.patch_size,
            )


class DummyMiniCPMV4_6VisionInputGenerator(DummyVisionInputGenerator):
    """Generate one NaViT-packed image per vision invocation, not a batch of padded images.

    The runtime invokes the vision graph separately for each image, and its spatial
    mergers consume a single packed patch sequence. ``batch_size`` applies to the
    language model, not to this per-image graph.
    """

    SUPPORTED_INPUT_NAMES = ("pixel_values", "position_ids", "window_index", "merge_index")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"],
        height: int = DEFAULT_DUMMY_SHAPES["height"],
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height)
        vision_config = normalized_config.config.vision_config
        self.patch_size = vision_config.patch_size
        self.num_patches_per_side = vision_config.image_size // vision_config.patch_size
        window_h, window_w = vision_config.window_kernel_size
        merge_h, merge_w = normalized_config.config.merge_kernel_size
        # Minimal dummy patch grid divisible by both the window (window merger)
        # and the merge kernel so every spatial merge stays integral.
        self.grid_h = window_h * merge_h
        self.grid_w = window_w * merge_w
        self.num_patches = self.grid_h * self.grid_w
        # number of tokens after the intermediate window-attention merger
        self.num_window_tokens = (self.grid_h // window_h) * (self.grid_w // window_w)

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "pixel_values":
            return self.random_float_tensor(
                shape=[1, self.num_channels, self.patch_size, self.patch_size * self.num_patches],
                framework=framework,
                dtype=float_dtype,
            )
        if input_name == "position_ids":
            return self.constant_tensor(
                shape=[1, self.num_patches], framework=framework, value=0, dtype=DTYPE_MAPPER.pt(int_dtype)
            )
        if input_name == "window_index":
            return torch.arange(self.num_patches, dtype=DTYPE_MAPPER.pt(int_dtype))
        if input_name == "merge_index":
            return torch.arange(self.num_window_tokens, dtype=DTYPE_MAPPER.pt(int_dtype))


class DummyMiniCPMV4_7VisionInputGenerator(DummyVisionInputGenerator):
    """
    Dummy inputs for the per-crop MiniCPM-V 4.7 vision graph: the NaViT-packed patches of one crop plus the host-side
    index tensors (position embedding ids, 2x2 window order for the ViT merger and 2x2 order for the final merger).
    Without the ViT merger ("4x" downsample mode) there is no window order and the final merger regroups the full grid.
    """

    SUPPORTED_INPUT_NAMES = ("pixel_values", "position_ids", "window_index", "merge_index")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"],
        height: int = DEFAULT_DUMMY_SHAPES["height"],
        use_vit_merger: bool = True,
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height)
        config = normalized_config.config
        self.patch_size = config.patch_size
        self.num_positions = (config.image_size // config.patch_size) ** 2
        self.use_vit_merger = use_vit_merger
        # crop grid in patches, both sides divisible by 4 (2x2 window merge followed by 2x2 merge)
        self.grid_height = max(4, self.height // self.patch_size // 4 * 4)
        self.grid_width = max(4, self.width // self.patch_size // 4 * 4)

    @staticmethod
    def _block_order(height: int, width: int) -> torch.Tensor:
        # row-major token indices regrouped so that every 2x2 block is contiguous
        return torch.arange(height * width).view(height // 2, 2, width // 2, 2).permute(0, 2, 1, 3).reshape(-1)

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        num_patches = self.grid_height * self.grid_width
        if input_name == "pixel_values":
            return self.random_float_tensor(
                shape=[1, self.num_channels, self.patch_size, num_patches * self.patch_size],
                framework=framework,
                dtype=float_dtype,
            )
        if input_name == "position_ids":
            return self.random_int_tensor(
                shape=[num_patches], max_value=self.num_positions, framework=framework, dtype=int_dtype
            )
        if input_name == "window_index":
            return self._block_order(self.grid_height, self.grid_width)
        if input_name == "merge_index":
            if not self.use_vit_merger:
                return self._block_order(self.grid_height, self.grid_width)
            return self._block_order(self.grid_height // 2, self.grid_width // 2)


class DummyMiniCPMVResampleInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("image_feature", "pos_embed", "key_padding_mask")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"],
        height: int = DEFAULT_DUMMY_SHAPES["height"],
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height)
        self.patch_size = normalized_config.config.patch_size
        self.hidden_size = normalized_config.config.hidden_size
        self.img_hidden_size = normalized_config.config.vision_config.hidden_size
        self.feat_size = (normalized_config.config.vision_config.image_size // self.patch_size) * (
            normalized_config.config.vision_config.image_size // self.patch_size
        )

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "image_feature":
            return self.random_float_tensor(
                shape=[self.batch_size, self.feat_size, self.img_hidden_size], framework=framework, dtype=float_dtype
            )

        if input_name == "key_padding_mask":
            return self.constant_tensor(
                shape=[self.batch_size, self.feat_size],
                framework=framework,
                value=1,
                dtype=DTYPE_MAPPER.pt(float_dtype),
            )

        if input_name == "pos_embed":
            return self.random_float_tensor(shape=[self.feat_size, self.batch_size, self.hidden_size])


class DummyPhi3VisionProjectionInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("input",)

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = 336,
        height: int = 336,
        crop_size=336,
        **kwargs,
    ):
        self.batch_size = batch_size
        self._embed_layer_realization = (
            normalized_config.config.embd_layer["embedding_cls"]
            if hasattr(normalized_config.config, "embd_layer")
            else "image_audio"
        )
        if not hasattr(normalized_config.config, "vision_config"):
            self.image_dim_out = (
                normalized_config.config.img_processor.get(
                    "image_dim_out", normalized_config.config.img_processor.get("hidden_size")
                )
                if normalized_config.config.img_processor is not None
                else 1152
            )
            if "image_embd_layer" in normalized_config.config.embd_layer:
                self.crop_size = normalized_config.config.embd_layer["image_embd_layer"].get("crop_size", crop_size)
            else:
                self.crop_size = normalized_config.config.embd_layer.get("crop_size", crop_size)
        else:
            self.image_dim_out = normalized_config.config.vision_config.hidden_size
            self.crop_size = normalized_config.config.vision_config.crop_size
        self.height = height
        self.width = width

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        h = self.height // self.crop_size
        w = self.width // self.crop_size
        feat_size = (h * w + 1) * 144 + 1 + (h + 1) * 12
        if self._embed_layer_realization in ["linear", "image_audio"]:
            shape = [self.batch_size, feat_size, self.image_dim_out]
        else:
            shape = [self.batch_size, feat_size, self.image_dim_out * 4]
        return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)


class DummyAudioPhi4MMInputGenerator(DummyInputGenerator):
    SUPPORTED_INPUT_NAMES = ("audio_input", "audio_feature", "audio_mask")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        signal_length=498,
        **kwargs,
    ):
        self.signal_length = signal_length
        if hasattr(normalized_config.config, "audio_processor"):
            self.audio_chunk_size = (
                signal_length // normalized_config.config.audio_processor["config"]["time_reduction"] + 1
            )
            self.input_size = normalized_config.config.audio_processor["config"]["input_size"]
            self.attention_dim = normalized_config.config.audio_processor["config"]["attention_dim"]
        else:
            self.audio_chunk_size = signal_length // normalized_config.config.audio_config.time_reduction + 1
            self.input_size = normalized_config.config.audio_config.input_size
            self.attention_dim = normalized_config.config.audio_config.hidden_size
        self.batch_size = batch_size
        self.task = task
        self.normalized_config = normalized_config

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "audio_input":
            return self.random_float_tensor(
                [self.batch_size, self.signal_length, self.input_size], framework=framework, dtype=float_dtype
            )

        if input_name == "audio_feature":
            return self.random_float_tensor(
                [self.batch_size, self.audio_chunk_size, self.attention_dim], framework=framework, dtype=float_dtype
            )

        if input_name == "audio_mask":
            return self.random_int_tensor(
                [self.batch_size, self.audio_chunk_size, self.audio_chunk_size],
                max_value=2,
                framework=framework,
                dtype="bool",
            )


class DummyVisionPositionIdsPhi4InputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("patch_position_ids", "patch_attention_mask")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"],
        height: int = DEFAULT_DUMMY_SHAPES["height"],
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height, **kwargs)
        if hasattr(normalized_config.config, "vision_conifg"):
            self.patch_size = getattr(normalized_config.config.vision_config, "patch_size", 14)
        else:
            self.patch_size = 14
        self.num_patches_per_side = self.height // self.patch_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "patch_position_ids":
            return self.get_vision_position_ids()
        if input_name == "patch_attention_mask":
            return self.random_int_tensor(
                [self.batch_size, self.height // self.patch_size, self.width // self.patch_size],
                framework=framework,
                dtype="bool",
                max_value=2,
            )
        return super().generate(input_name, framework, int_dtype, float_dtype)

    def get_vision_position_ids(self):
        # Adopted from https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/phi4_multimodal/modeling_phi4_multimodal.py#L494-L512
        import torch

        batch_size = self.batch_size
        max_im_h, max_im_w = self.height, self.width
        max_nb_patches_h, max_nb_patches_w = max_im_h // self.patch_size, max_im_w // self.patch_size
        boundaries = torch.arange(1 / self.num_patches_per_side, 1.0, 1 / self.num_patches_per_side)
        position_ids = torch.full(
            size=(
                batch_size,
                max_nb_patches_h * max_nb_patches_w,
            ),
            fill_value=0,
        )
        patch_attention_mask = torch.ones(
            [self.batch_size, self.height // self.patch_size, self.width // self.patch_size], dtype=torch.int64
        )
        patch_attention_mask[0, self.height - 2 :] = 0

        for batch_idx, p_attn_mask in enumerate(patch_attention_mask):
            nb_patches_h = p_attn_mask[:, 0].sum()
            nb_patches_w = p_attn_mask[0].sum()

            fractional_coords_h = torch.arange(0, 1 - 1e-6, 1 / nb_patches_h)
            fractional_coords_w = torch.arange(0, 1 - 1e-6, 1 / nb_patches_w)

            bucket_coords_h = torch.bucketize(fractional_coords_h, boundaries, right=True)
            bucket_coords_w = torch.bucketize(fractional_coords_w, boundaries, right=True)

            pos_ids = (bucket_coords_h[:, None] * self.num_patches_per_side + bucket_coords_w).flatten()
            position_ids[batch_idx][p_attn_mask.view(-1)] = pos_ids
        return position_ids


class DummyQwen2VLLMInputGenerator(DummyTextInputGenerator):
    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        generated_input = super().generate(input_name, framework, int_dtype, float_dtype)
        if input_name == "position_ids":
            return generated_input.unsqueeze(0).expand(3, -1, -1)
        return generated_input


class DummyMiniCPMV4_7LMInputGenerator(DummyQwen2VLLMInputGenerator):
    """
    (3, batch, seq) M-RoPE `position_ids` and an `attention_mask` that covers the past and the current tokens, the past
    length being the dummy cache length (`sequence_length`) produced by `Qwen3_5DummyPastKeyValuesGenerator`.
    """

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "attention_mask":
            return self.random_int_tensor(
                shape=[self.batch_size, 2 * self.sequence_length],
                min_value=1,
                max_value=2,
                framework=framework,
                dtype=int_dtype,
            )
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyQwen3_5LMInputGenerator(DummyTextInputGenerator):
    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        generated_input = super().generate(input_name, framework, int_dtype, float_dtype)
        if input_name == "position_ids":
            return generated_input.unsqueeze(0).expand(4, -1, -1)
        return generated_input


class DummyQwen3_5SequenceClassificationLMInputGenerator(DummyQwen3_5LMInputGenerator):
    """
    (4, batch, seq) `position_ids` ([text, T, H, W]) and an `attention_mask` that covers the past and the current tokens,
    the past length being the dummy cache length (`sequence_length`): the transformers `DynamicCache` used for the export
    checks the mask against the cache length.
    """

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "attention_mask":
            return self.random_int_tensor(
                shape=[self.batch_size, 2 * self.sequence_length],
                min_value=1,
                max_value=2,
                framework=framework,
                dtype=int_dtype,
            )
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyQwen2VLVisionEmbedInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = (
        "hidden_states",
        "attention_mask",
        "window_attention_mask",
        "window_index",
        "rotary_pos_emb",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = 1,
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = 420,
        height: int = 420,
        **kwargs,
    ):
        self.batch_size = batch_size
        self.height = height
        self.width = width
        self.num_channels = num_channels
        self.temporal_patch_size = normalized_config.config.temporal_patch_size
        self.patch_size = normalized_config.config.patch_size
        if normalized_config.use_embed_dim:
            self.embed_dim = (
                normalized_config.config.embed_dim
                if hasattr(normalized_config.config, "embed_dim")
                else normalized_config.hidden_size
            )
        else:
            self.embed_dim = self.num_channels * self.temporal_patch_size * self.patch_size * self.patch_size
        self.num_heads = normalized_config.config.num_heads
        self.spatial_merge_size = None
        if hasattr(normalized_config.config, "spatial_merge_size"):
            self.spatial_merge_size = normalized_config.config.spatial_merge_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        grid_h, grid_w = self.height // self.patch_size, self.width // self.patch_size
        grid_t = self.batch_size

        if input_name == "hidden_states":
            return self.random_float_tensor(
                [grid_t * grid_h * grid_w, self.embed_dim], framework=framework, dtype=float_dtype
            )

        if input_name in ["attention_mask", "window_attention_mask"]:
            return self.random_mask_tensor(
                [1, grid_t * grid_h * grid_w, grid_t * grid_h * grid_w], framework=framework, dtype=float_dtype
            )

        if input_name == "rotary_pos_emb":
            dim = self.embed_dim // self.num_heads // 2
            return self.random_float_tensor([grid_h * grid_t * grid_w, dim], framework=framework, dtype=float_dtype)

        if input_name == "window_index":
            if self.spatial_merge_size is None:
                raise ValueError(
                    "`spatial_merge_size` parameter is not found in model config. Can not generate dummy input data for `window_index` input"
                )
            spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size
            hidden_size = (grid_t * grid_h * grid_w) // spatial_merge_unit
            return self.random_int_tensor([hidden_size], max_value=hidden_size)


# DummyQwen3VLVisionEmbedInputGenerator inherits from DummyQwen2VLVisionEmbedInputGenerator (defined above)
class DummyQwen3VLVisionEmbedInputGenerator(DummyQwen2VLVisionEmbedInputGenerator):
    SUPPORTED_INPUT_NAMES = (
        "hidden_states",
        "attention_mask",
        "rotary_pos_emb",
        "input",
    )

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        grid_h, grid_w = self.height // self.patch_size, self.width // self.patch_size
        grid_t = self.batch_size

        if input_name == "hidden_states":
            return self.random_float_tensor(
                [grid_t * grid_h * grid_w, self.embed_dim], framework=framework, dtype=float_dtype
            )

        if input_name in ["attention_mask"]:
            return self.random_mask_tensor(
                [1, grid_t * grid_h * grid_w, grid_t * grid_h * grid_w], framework=framework, dtype=float_dtype
            )

        if input_name == "rotary_pos_emb":
            dim = self.embed_dim // self.num_heads // 2
            return self.random_float_tensor([grid_h * grid_t * grid_w, dim], framework=framework, dtype=float_dtype)

        if input_name == "input":
            return self.constant_tensor(
                [4, DEFAULT_DUMMY_SHAPES["sequence_length"]],
                framework=framework,
                value=0,
                dtype=DTYPE_MAPPER.pt(int_dtype),
            )


class CohereAsrDummyAudioInputGenerator(DummyAudioInputGenerator):
    """Dummy input generator for the Cohere ASR Conformer encoder.

    The feature extractor pads to the longest sample of the batch instead of a fixed 30s window,
    so the encoder takes a companion `length` input holding the real frame count per sample."""

    SUPPORTED_INPUT_NAMES = ("input_features", "input_values", "length")

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name != "length":
            return super().generate(input_name, framework=framework, int_dtype=int_dtype, float_dtype=float_dtype)

        # Dummy batches are built without padding, so every sample covers all nb_max_frames frames
        return self.random_int_tensor(
            shape=[self.batch_size],
            min_value=self.nb_max_frames,
            max_value=self.nb_max_frames + 1,
            framework=framework,
            dtype=int_dtype,
        )


class CohereAsrDummySeq2SeqDecoderTextInputGenerator(DummySeq2SeqDecoderTextInputGenerator):
    """Dummy input generator for the Cohere ASR decoder.

    Encoder states reach the decoder before `encoder_decoder_proj` is applied, so `encoder_outputs`
    has to be sized with the Conformer `d_model` and not with the decoder hidden size."""

    def __init__(self, task, normalized_config, **kwargs):
        super().__init__(task, normalized_config, **kwargs)
        self.hidden_size = normalized_config.encoder_hidden_size


class CohereAsrNativeDummyAudioInputGenerator(DummyAudioInputGenerator):
    """Dummy input generator for the transformers native Cohere ASR encoder.

    Features are time major here rather than laid out as in whisper, and padded batches are
    described by a frame level `attention_mask` instead of by an explicit frame count."""

    SUPPORTED_INPUT_NAMES = ("input_features", "attention_mask")

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "attention_mask":
            return self.random_int_tensor(
                shape=[self.batch_size, self.nb_max_frames],
                min_value=1,
                max_value=2,
                framework=framework,
                dtype=int_dtype,
            )

        return self.random_float_tensor(
            shape=[self.batch_size, self.nb_max_frames, self.feature_size],
            min_value=-1,
            max_value=1,
            framework=framework,
            dtype=float_dtype,
        )


class CohereAsrNativeDummySeq2SeqDecoderTextInputGenerator(DummySeq2SeqDecoderTextInputGenerator):
    """Dummy input generator for the transformers native Cohere ASR decoder.

    Encoder states are projected only once they are already inside the decoder, so `encoder_outputs`
    has to be sized with the Parakeet width, and cross attention runs against the subsampled states
    so the mask that reaches the decoder is shorter than the frame level one."""

    SUPPORTED_INPUT_NAMES = DummySeq2SeqDecoderTextInputGenerator.SUPPORTED_INPUT_NAMES + ("attention_mask",)

    def __init__(self, task, normalized_config, **kwargs):
        super().__init__(task, normalized_config, **kwargs)
        self.hidden_size = normalized_config.encoder_hidden_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "attention_mask":
            return self.random_int_tensor(
                shape=[self.batch_size, self.sequence_length],
                min_value=1,
                max_value=2,
                framework=framework,
                dtype=int_dtype,
            )

        return super().generate(input_name, framework=framework, int_dtype=int_dtype, float_dtype=float_dtype)


class Qwen3ASRDummySeq2SeqPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    """Custom KV cache generator for Qwen3-ASR with GQA (num_key_value_heads != num_attention_heads).
    Qwen3-ASR has no cross-attention, so only self-attention KV cache is generated (2 per layer)."""

    def __init__(self, task, normalized_config, **kwargs):
        super().__init__(task, normalized_config, **kwargs)
        self.decoder_num_attention_heads = normalized_config.num_key_value_heads
        self.decoder_head_dim = getattr(normalized_config, "head_dim", None)
        if self.decoder_head_dim is None:
            self.decoder_head_dim = self.hidden_size // normalized_config.num_attention_heads

    def generate(self, input_name, framework="pt", int_dtype="int64", float_dtype="fp32"):
        if input_name == "past_key_values":
            decoder_shape = (
                self.batch_size,
                self.decoder_num_attention_heads,
                self.sequence_length,
                self.decoder_head_dim,
            )
            # Qwen3-ASR has no cross-attention, only self-attention KV cache
            return [
                (
                    self.random_float_tensor(decoder_shape, framework=framework, dtype=float_dtype),
                    self.random_float_tensor(decoder_shape, framework=framework, dtype=float_dtype),
                )
                for _ in range(self.num_layers)
            ]
        return super().generate(input_name, framework=framework, int_dtype=int_dtype, float_dtype=float_dtype)


class FunASRDummyAudioInputGenerator(DummyAudioInputGenerator):
    """Dummy audio feature generator for FunASR.

    FunASR's encoder consumes fbank features laid out as (batch, num_frames, feature_size),
    unlike the default (batch, feature_size, num_frames) layout used by the base generator.
    """

    SUPPORTED_INPUT_NAMES = ("input_features",)

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "input_features":
            return self.random_float_tensor(
                shape=[self.batch_size, self.nb_max_frames, self.feature_size],
                min_value=-1,
                max_value=1,
                framework=framework,
                dtype=float_dtype,
            )
        return super().generate(input_name, framework=framework, int_dtype=int_dtype, float_dtype=float_dtype)


class SenseVoiceDummyInputGenerator(FunASRDummyAudioInputGenerator):
    """Dummy input generator for SenseVoiceSmall (CTC).

    SenseVoiceSmall consumes fbank features laid out as (batch, num_frames, feature_size) plus the per-sample
    valid frame counts (`speech_lengths`) and two integer prefix-query selectors (`language`, `textnorm`)
    that index a small learned embedding table.
    """

    SUPPORTED_INPUT_NAMES = ("input_features", "speech_lengths", "language", "textnorm")

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "speech_lengths":
            # Valid frame count per sample; use the full (padded) frame count so the traced mask is all-ones.
            return self.random_int_tensor(
                shape=[self.batch_size],
                max_value=self.nb_max_frames + 1,
                min_value=self.nb_max_frames,
                framework=framework,
                dtype=int_dtype,
            )
        if input_name in ("language", "textnorm"):
            # Any valid embedding index works for tracing; use 0 (== "auto" language).
            return self.random_int_tensor(
                shape=[self.batch_size], max_value=1, min_value=0, framework=framework, dtype=int_dtype
            )
        return super().generate(input_name, framework=framework, int_dtype=int_dtype, float_dtype=float_dtype)


class DummyGemma4VisionInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("pixel_values", "image_position_ids")

    def __init__(self, task, normalized_config, batch_size=DEFAULT_DUMMY_SHAPES["batch_size"], **kwargs):
        super().__init__(task, normalized_config, batch_size, **kwargs)
        self.patch_size = getattr(normalized_config, "patch_size", 16)
        self.pooling_kernel_size = getattr(normalized_config, "pooling_kernel_size", 3)
        # Gemma4 processor always pads pixel_values to max_soft_tokens * pooling_kernel_size^2 patches.
        # The vision model's pooling uses shape-dependent Python operations that get baked in during tracing,
        # so the dummy input must match the actual inference shapes.
        max_soft_tokens = getattr(normalized_config, "image_seq_length", None)
        if max_soft_tokens is None:
            max_soft_tokens = getattr(normalized_config, "max_soft_tokens", 280)
        self.num_patches = max_soft_tokens * self.pooling_kernel_size**2

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "pixel_values":
            # Gemma4 expects pre-patchified pixel_values: [batch, num_patches, 3 * patch_size^2]
            return self.random_float_tensor(
                shape=[self.batch_size, self.num_patches, 3 * self.patch_size**2],
                framework=framework,
                dtype=float_dtype,
            )
        if input_name == "image_position_ids":
            # Create position ids as a grid. The patch count = h_patches * w_patches
            # where both are divisible by pooling_kernel_size for correct pooling.
            import math

            k = self.pooling_kernel_size
            total_pooled = self.num_patches // (k * k)
            # Find roughly square grid for pooled side
            pooled_side = int(math.sqrt(total_pooled))
            if pooled_side * pooled_side < total_pooled:
                pooled_h = pooled_side
                pooled_w = total_pooled // pooled_h
            else:
                pooled_h = pooled_w = pooled_side
            h_patches = pooled_h * k
            w_patches = pooled_w * k
            pos_ids = torch.stack(
                torch.meshgrid(torch.arange(h_patches), torch.arange(w_patches), indexing="ij"), dim=-1
            ).reshape(1, -1, 2)
            # Pad to num_patches with -1 (padding position)
            if pos_ids.shape[1] < self.num_patches:
                pad = torch.full((1, self.num_patches - pos_ids.shape[1], 2), -1, dtype=pos_ids.dtype)
                pos_ids = torch.cat([pos_ids, pad], dim=1)
            return pos_ids.expand(self.batch_size, -1, -1).clone()
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyVisionPositionIdsInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("patch_attention_mask", "patch_position_ids")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"],
        height: int = DEFAULT_DUMMY_SHAPES["height"],
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height, **kwargs)
        self.patch_size = normalized_config.config.patch_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "patch_attention_mask":
            shape = [self.batch_size, self.height // self.patch_size, self.width // self.patch_size]
            return self.random_int_tensor(shape, max_value=2, framework=framework, dtype="bool")
        if input_name == "patch_position_ids":
            max_nb_patches_h, max_nb_patches_w = self.height // self.patch_size, self.width // self.patch_size
            shape = [self.batch_size, max_nb_patches_h * max_nb_patches_w]
            return self.random_int_tensor(
                shape, max_value=min(max_nb_patches_h, max_nb_patches_w), framework=framework, dtype=int_dtype
            )
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummySpeechT5InputGenerator(DummyInputGenerator):
    SUPPORTED_INPUT_NAMES = (
        "inputs_embeds",
        "output_sequence",
        "speaker_embeddings",
        "spectrogram",
        "raw_spectrogram",
        "encoder_hidden_states",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedConfig,
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.task = task
        self.batch_size = 1

        self.sequence_length = sequence_length
        self.speaker_embedding_dim = normalized_config.speaker_embedding_dim
        self.num_mel_bins = normalized_config.num_mel_bins
        self.reduction_factor = normalized_config.config.reduction_factor
        self.hidden_size = normalized_config.config.hidden_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name in ["output_sequence", "inputs_embeds"]:
            shape = [self.batch_size, self.sequence_length, self.num_mel_bins]
        elif input_name == "speaker_embeddings":
            shape = [self.batch_size, self.speaker_embedding_dim]
        elif input_name == "raw_spectrogram":
            shape = [self.sequence_length, self.batch_size, self.reduction_factor, self.num_mel_bins]
        elif input_name == "encoder_hidden_states":
            shape = [self.batch_size, self.sequence_length, self.hidden_size]
        elif input_name == "spectrogram":
            shape = [self.batch_size, self.sequence_length, self.num_mel_bins]
        else:
            raise ValueError(f"Unsupported input {input_name} for DummySpeechT5InputGenerator")

        return self.random_float_tensor(
            shape=shape,
            min_value=0,
            max_value=1,
            framework=framework,
            dtype=float_dtype,
        )


class MambaCacheDummyInputGenerator(DummyInputGenerator):
    """
    Generates dummy past_ssm_states, past_conv_states and cache_position inputs for Mamba architectures.
    """

    SUPPORTED_INPUT_NAMES = ("cache_params", "cache_position")

    def __init__(
        self,
        task: str,
        normalized_config,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.normalized_config = normalized_config
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.intermediate_size = self.normalized_config.config.intermediate_size
        self.ssm_state_size = self.normalized_config.config.state_size
        self.conv_kernel_size = self.normalized_config.config.conv_kernel

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "cache_params":
            ssm_shape = [self.batch_size, self.intermediate_size, self.ssm_state_size]
            conv_shape = [self.batch_size, self.intermediate_size, self.conv_kernel_size]
            return [
                (
                    self.random_float_tensor(ssm_shape, framework=framework, dtype=float_dtype),
                    self.random_float_tensor(conv_shape, framework=framework, dtype=float_dtype),
                )
                for _ in range(self.normalized_config.num_layers)
            ]
        elif input_name == "cache_position":
            return self.random_int_tensor(
                shape=[self.conv_kernel_size],
                max_value=self.sequence_length,
                framework=framework,
                dtype=int_dtype,
            )

        raise ValueError(f"Unsupported input name {input_name}")


class Zamba2DummyPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    """
    Generates dummy cache_params inputs for Zamba2 architectures.
    """

    SUPPORTED_INPUT_NAMES = ("cache_params",)

    def __init__(
        self,
        task: str,
        normalized_config,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            **kwargs,
        )

        config = normalized_config.config
        self.intermediate_size = int(config.mamba_expand * config.hidden_size)
        self.conv_kernel_size = config.mamba_d_conv
        self.mamba_d_state = config.mamba_d_state
        if config.model_type == "zamba2":
            self.n_mamba_heads = config.n_mamba_heads
            self.mamba_ngroups = config.mamba_ngroups
            self.mamba_headdim = config.mamba_headdim
            self.head_dim = config.attention_head_dim
            # in Zamba2, all layers contain Mamba block
            # some of these layers are hybrid so they contain both attention and mamba blocks
            self.num_attention_layers = len(config.hybrid_layer_ids)
            self.num_mamba_layers = self.num_layers
            import logging

            logger = logging.getLogger(__name__)
            logger.warning(
                "The current support for the 'Zamba2' model type is experimental. "
                "Performance is not optimal with high memory consumption. "
                "Optimizations and improved support will be available in a future OpenVINO release."
            )
        else:
            # currently, this else-branch is applied for GraniteMoeHybrid models
            self.n_mamba_heads = config.mamba_n_heads
            self.mamba_ngroups = config.mamba_n_groups
            self.mamba_headdim = config.mamba_d_head
            self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
            self.num_attention_layers = config.layer_types.count(GRANITEMOEHYBRID_ATTENTION_LAYER_TYPE)
            self.num_mamba_layers = config.layer_types.count(GRANITEMOEHYBRID_MAMBA_LAYER_TYPE)
            self.num_attention_heads = config.num_key_value_heads
            self.sequence_length = 0

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        past_key_values = []
        for i in range(self.num_mamba_layers):
            conv_state_shape = (
                self.batch_size,
                self.intermediate_size + 2 * self.mamba_ngroups * self.mamba_d_state,
                self.conv_kernel_size,
            )
            conv_state = self.random_float_tensor(conv_state_shape, framework=framework, dtype=float_dtype)
            past_key_values.append(conv_state)
            ssm_state_shape = (self.batch_size, self.n_mamba_heads, self.mamba_headdim, self.mamba_d_state)
            ssm_state = self.random_float_tensor(ssm_state_shape, framework=framework, dtype=float_dtype)
            past_key_values.append(ssm_state)

        for i in range(self.num_attention_layers):
            kv_shape = (self.batch_size, self.num_attention_heads, self.sequence_length, self.head_dim)
            k = self.random_float_tensor(kv_shape, framework=framework, dtype=float_dtype)
            v = self.random_float_tensor(kv_shape, framework=framework, dtype=float_dtype)
            past_key_values.append(k)
            past_key_values.append(v)

        return past_key_values


class NemotronHDummyPastKeyValuesGenerator(Zamba2DummyPastKeyValuesGenerator):
    """
    Generates dummy cache_params inputs for NemotronH architectures, with the GraniteMoeHybrid layout:
    conv and SSM states for each Mamba2 layer, followed by keys and values for each attention layer.
    """

    def __init__(
        self,
        task: str,
        normalized_config,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        # `Zamba2DummyPastKeyValuesGenerator.__init__` reads Zamba2 and GraniteMoeHybrid config attributes,
        # so only the base initialization is reused and the cache dimensions are set from the NemotronH config.
        DummyPastKeyValuesGenerator.__init__(
            self,
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            **kwargs,
        )

        config = normalized_config.config
        self.intermediate_size = config.mamba_num_heads * config.mamba_head_dim
        self.conv_kernel_size = config.conv_kernel
        self.mamba_d_state = config.ssm_state_size
        self.n_mamba_heads = config.mamba_num_heads
        self.mamba_ngroups = config.n_groups
        self.mamba_headdim = config.mamba_head_dim
        self.head_dim = config.head_dim
        self.num_attention_heads = config.num_key_value_heads
        self.num_attention_layers = config.layer_types.count(GRANITEMOEHYBRID_ATTENTION_LAYER_TYPE)
        self.num_mamba_layers = config.layer_types.count(GRANITEMOEHYBRID_MAMBA_LAYER_TYPE)
        self.sequence_length = 0


class Lfm2DummyPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    """
    Generates dummy past_key_values inputs for Lfm2 architectures.
    """

    SUPPORTED_INPUT_NAMES = ("cache_params",)

    def __init__(
        self,
        task: str,
        normalized_config,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            **kwargs,
        )
        config = normalized_config.config
        self.num_conv_layers = config.layer_types.count("conv")
        self.num_atten_layers = config.layer_types.count("full_attention")
        self.batch_size = batch_size
        self.normalized_config = normalized_config
        self.hidden_size = self.normalized_config.hidden_size
        self.conv_L_cache = self.normalized_config.conv_L_cache
        self.num_key_value_heads = self.normalized_config.num_key_value_heads
        self.num_hidden_layers = self.normalized_config.num_hidden_layers
        self.head_dim = self.hidden_size // self.num_attention_heads

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        past_key_values = []

        for i in range(self.num_conv_layers):
            conv_state_shape = (self.batch_size, self.hidden_size, self.conv_L_cache)
            conv_state = self.random_float_tensor(conv_state_shape, framework=framework, dtype=float_dtype)
            past_key_values.append(conv_state)

        for i in range(self.num_atten_layers):
            shape = (
                self.batch_size,
                self.num_key_value_heads,
                self.sequence_length,
                self.head_dim,
            )

            kv_shape = shape  # (self.batch_size, self.num_attention_heads, self.sequence_length, self.head_dim)
            k = self.random_float_tensor(kv_shape, framework=framework, dtype=float_dtype)
            v = self.random_float_tensor(kv_shape, framework=framework, dtype=float_dtype)
            past_key_values.append(k)
            past_key_values.append(v)

        return past_key_values


class Lfm3DummyPastKeyValuesGenerator(Lfm2DummyPastKeyValuesGenerator):
    """
    Generates the `cache_params` of the LFM3 language model, also the one of LFM3-VL and LFM3-Omni. Unlike LFM2, it has
    `sliding_attention` layers, which keep a full KV cache too, and its head size can differ from the hidden size per
    head.
    """

    def __init__(self, task, normalized_config, **kwargs):
        super().__init__(task, normalized_config, **kwargs)
        config = normalized_config.config
        self.num_atten_layers = len(config.layer_types) - self.num_conv_layers
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads


class DummyLfm3VlInputGenerator(DummyInputGenerator):
    """
    Generates the `pixel_values` of the LFM3-VL and LFM3-Omni vision encoder, of shape (num_images, grid_height,
    grid_width, patch_dim): Qwen-style flattened patches in raster order, one 2D patch grid per temporal patch.
    """

    SUPPORTED_INPUT_NAMES = ("pixel_values",)

    # The grid size in merge blocks, so that it is divisible by the merge size. Any size works, height != width keeps
    # the two axes from being mixed up in the traced graph.
    GRID_HEIGHT_IN_MERGE_BLOCKS = 4
    GRID_WIDTH_IN_MERGE_BLOCKS = 6

    def __init__(self, task: str, normalized_config: NormalizedVisionConfig, batch_size: int = 2, **kwargs):
        self.task = task
        self.batch_size = batch_size
        config = normalized_config.config
        vision_config = getattr(config, "vision_config", None)
        if vision_config is not None:
            self.patch_dim = (
                vision_config.in_channels * vision_config.temporal_patch_size * vision_config.patch_size**2
            )
            merge_size = config.downsample_factor
        else:
            # the LFM3-VL partner checkpoint (lfm3-vl-1.9b-rl) keeps the vision settings in its flat config
            self.patch_dim = config.vision_patch_dim
            merge_size = config.vision_spatial_merge_size
        self.grid_height = self.GRID_HEIGHT_IN_MERGE_BLOCKS * merge_size
        self.grid_width = self.GRID_WIDTH_IN_MERGE_BLOCKS * merge_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        shape = [self.batch_size, self.grid_height, self.grid_width, self.patch_dim]
        return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)


class DummyLfm3AudioInputGenerator(DummyInputGenerator):
    """
    Generates the inputs of the LFM3-Omni speech submodels: the speech encoder (`input_features`), the speech frame
    embeddings and the depth decoder (`codes`, `hidden_states`, `masked`) and the codec decoder (`audio_codes`).
    """

    SUPPORTED_INPUT_NAMES = ("input_features", "codes", "hidden_states", "masked", "audio_codes")

    # The speech encoder and the codec decoder are run per clip. Any length works; the number of log-mel frames is not
    # a multiple of the stride (8) of the speech encoder downsampler.
    NUM_CLIPS = 1
    NUM_MEL_FRAMES = 59
    NUM_SPEECH_FRAMES = 5

    def __init__(self, task: str, normalized_config: NormalizedVisionConfig, batch_size: int = 2, **kwargs):
        self.task = task
        self.batch_size = batch_size
        config = normalized_config.config
        self.num_mel_bins = config.audio_encoder_config.num_mel_bins
        self.hidden_size = config.text_config.hidden_size
        self.num_codebooks = config.num_codebooks
        self.codebook_size = config.codebook_size
        self.audio_eos_code = config.audio_eos_code

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "input_features":
            shape = [self.NUM_CLIPS, self.num_mel_bins, self.NUM_MEL_FRAMES]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "hidden_states":
            shape = [self.batch_size, self.hidden_size]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "codes":
            shape = [self.batch_size, self.num_codebooks]
            return self.random_int_tensor(shape, max_value=self.codebook_size, framework=framework, dtype=int_dtype)
        if input_name == "masked":
            # the first pass of the depth decoder: all the codebooks of the frame are hidden
            return torch.ones((self.batch_size, self.num_codebooks), dtype=torch.bool)
        if input_name == "audio_codes":
            # the end-of-speech code is never passed to the codec
            shape = [self.NUM_CLIPS, self.num_codebooks, self.NUM_SPEECH_FRAMES]
            return self.random_int_tensor(shape, max_value=self.audio_eos_code, framework=framework, dtype=int_dtype)
        raise ValueError(f"Unsupported input {input_name} for {self.__class__.__name__}")


class DummyVideoChatFlashQwenInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("hidden_states", "rotary_pos_emb")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"],
        height: int = DEFAULT_DUMMY_SHAPES["height"],
        visual_seq_length: int = DEFAULT_DUMMY_SHAPES["visual_seq_length"],
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width, height, visual_seq_length, **kwargs)
        self.num_frames = normalized_config.config.mm_local_num_frames
        self.embed_dim = normalized_config.config.mm_hidden_size
        self.height = normalized_config.config.image_size
        self.width = normalized_config.config.image_size
        self.image_size = (self.height, self.width)
        self.patch_size = normalized_config.config.patch_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "hidden_states":
            return self.random_float_tensor(
                shape=[
                    self.batch_size,
                    self.num_channels,
                    self.num_frames,
                    self.height,
                    self.width,
                ],
                framework=framework,
                dtype=float_dtype,
            )
        elif input_name == "rotary_pos_emb":
            grid_h, grid_w = self.height // self.patch_size, self.width // self.patch_size
            grid_t = self.num_frames
            # Source: https://huggingface.co/OpenGVLab/VideoChat-Flash-Qwen2_5-7B_InternVideo2-1B/blob/main/vision_tower_builder.py#L523
            # The first dimension of rotary_pos_emb is fixed to 1 in the original model.
            # And the second dimension is the total number of tokens for all frames, which is calculated as grid_h * grid_w * grid_t plus 1 for the cls token.
            return self.random_float_tensor(
                [1, 1 + grid_h * grid_t * grid_w, self.embed_dim], framework=framework, dtype=float_dtype
            )


class DummyVideoChatFlashQwenProjectorInputGenerator(DummyInputGenerator):
    SUPPORTED_INPUT_NAMES = ["input"]

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        random_batch_size_range: Optional[Tuple[int, int]] = None,
        **kwargs,
    ):
        self.task = task
        self.batch_size = batch_size
        self.hidden_size = normalized_config.config.mm_hidden_size
        self.num_patches = normalized_config.config.mm_projector_num_tome_tokens
        self.normalized_config = normalized_config

    def generate(
        self,
        input_name: str,
        framework: str = "pt",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
    ):
        shape = [self.batch_size, self.num_patches, self.hidden_size]
        return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)


class Qwen3NextDummyPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    """
    Generates dummy cache_params inputs for Qwen3-Next architectures.
    """

    SUPPORTED_INPUT_NAMES = ("cache_params",)

    def __init__(
        self,
        task: str,
        normalized_config,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            **kwargs,
        )

        config = normalized_config.config
        self.num_full_attn_layers = config.layer_types.count("full_attention")
        self.num_linear_attn_layers = config.layer_types.count("linear_attention")
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.num_key_value_heads = config.num_key_value_heads

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        cache_params = []

        for idx in range(self.num_linear_attn_layers):
            d_inner = self.num_k_heads * (2 * self.head_k_dim + self.head_v_dim * self.num_v_heads // self.num_k_heads)
            conv_state_shape = (
                self.batch_size,
                d_inner,
                self.conv_kernel_size,
            )
            conv_state = self.random_float_tensor(conv_state_shape, framework=framework, dtype=float_dtype)
            cache_params.append(conv_state)
            num_heads = self.num_v_heads
            recurrent_state_shape = (self.batch_size, num_heads, self.head_k_dim, self.head_v_dim)
            recurrent_state = self.random_float_tensor(recurrent_state_shape, framework=framework, dtype=float_dtype)
            cache_params.append(recurrent_state)

        for idx in range(self.num_full_attn_layers):
            kv_shape = (self.batch_size, self.num_key_value_heads, self.sequence_length, self.head_dim)
            k = self.random_float_tensor(kv_shape, framework=framework, dtype=float_dtype)
            v = self.random_float_tensor(kv_shape, framework=framework, dtype=float_dtype)
            cache_params.append(k)
            cache_params.append(v)

        return cache_params


class Qwen3_5DummyPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    """
    Generates dummy cache_params inputs for Qwen3.5 architectures.
    """

    SUPPORTED_INPUT_NAMES = ("cache_params",)

    def __init__(
        self,
        task: str,
        normalized_config,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            **kwargs,
        )

        config = normalized_config.config
        self.num_full_attn_layers = config.layer_types.count("full_attention")
        self.num_linear_attn_layers = config.layer_types.count("linear_attention")
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.num_key_value_heads = config.num_key_value_heads

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        cache_params = []

        for idx in range(self.num_linear_attn_layers):
            d_inner = self.num_k_heads * (2 * self.head_k_dim + self.head_v_dim * self.num_v_heads // self.num_k_heads)
            conv_state_shape = (
                self.batch_size,
                d_inner,
                self.conv_kernel_size,
            )
            conv_state = self.random_float_tensor(conv_state_shape, framework=framework, dtype=float_dtype)
            cache_params.append(conv_state)
            num_heads = self.num_v_heads
            recurrent_state_shape = (self.batch_size, num_heads, self.head_k_dim, self.head_v_dim)
            recurrent_state = self.random_float_tensor(recurrent_state_shape, framework=framework, dtype=float_dtype)
            cache_params.append(recurrent_state)

        for idx in range(self.num_full_attn_layers):
            kv_shape = (self.batch_size, self.num_key_value_heads, self.sequence_length, self.head_dim)
            k = self.random_float_tensor(kv_shape, framework=framework, dtype=float_dtype)
            v = self.random_float_tensor(kv_shape, framework=framework, dtype=float_dtype)
            cache_params.append(k)
            cache_params.append(v)

        return cache_params


class Qwen3_5MTPDummyInputGenerator(DummyTextInputGenerator):
    """
    Dummy input generator for the Qwen3.5 / Qwen3.5-MoE MTP (Multi-Token Prediction) head.

    The MTP head consumes the main model's last-layer `hidden_states` together with the
    current-token `inputs_embeds`, plus the usual `attention_mask` and `position_ids`. The
    KV cache is produced separately by a standard past-key-values generator
    (`MistralDummyPastKeyValuesGenerator`), so it is intentionally not handled here.
    """

    SUPPORTED_INPUT_NAMES = (
        "hidden_states",
        "inputs_embeds",
        "attention_mask",
        "position_ids",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            **kwargs,
        )
        self.hidden_size = normalized_config.hidden_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name in ("hidden_states", "inputs_embeds"):
            return self.random_float_tensor(
                [self.batch_size, self.sequence_length, self.hidden_size], framework=framework, dtype=float_dtype
            )
        if input_name == "attention_mask":
            # The mask spans both the cached (past) tokens and the current tokens; the dummy past
            # length matches the current sequence length (see MistralDummyPastKeyValuesGenerator).
            return self.constant_tensor(
                shape=[self.batch_size, 2 * self.sequence_length],
                value=1,
                framework=framework,
                dtype=DTYPE_MAPPER.pt(int_dtype),
            )
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyKokoroInputGenerator(DummyInputGenerator):
    """Generates dummy inputs for the Kokoro TTS model."""

    SUPPORTED_INPUT_NAMES = ("input_ids", "ref_s", "speed")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedConfig,
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.task = task
        self.batch_size = 1
        self.sequence_length = sequence_length
        self.style_dim = getattr(normalized_config, "style_dim", 128)

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "input_ids":
            shape = [self.batch_size, self.sequence_length]
            input_ids_value = self.random_int_tensor(
                shape=shape, min_value=0, max_value=178, framework=framework, dtype=int_dtype
            )
            input_ids_value[:, 0] = 0
            input_ids_value[:, -1] = 0
            return input_ids_value
        elif input_name == "ref_s":
            shape = [self.batch_size, self.style_dim * 2]
            return self.random_float_tensor(
                shape=shape, min_value=-1, max_value=1, framework=framework, dtype=float_dtype
            )
        elif input_name == "speed":
            return self.random_int_tensor(shape=[1], min_value=1, max_value=10, framework=framework, dtype=float_dtype)
        else:
            raise ValueError(f"Unsupported input {input_name} for DummyKokoroInputGenerator")


class DummyQwen3OmniMoeAudioInputGenerator(DummyInputGenerator):
    SUPPORTED_INPUT_NAMES = ("padded_feature", "padded_mask_after_cnn", "aftercnn_lens", "cu_seqlens")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = 3,
        **kwargs,
    ):
        audio_config = normalized_config.config
        self.num_mels = getattr(audio_config, "num_mel_bins", 128)
        self.time_in = 200  # Mel spectrogram frames (~12.5s audio)
        self.aftercnn_time = self.time_in // 8  # After 3 stride-2 conv layers
        n_window = audio_config.n_window
        n_window_infer = audio_config.n_window_infer
        self.chunks_per_window = n_window_infer // (n_window * 2)
        self.num_windows = 2
        self.num_chunks = self.num_windows * self.chunks_per_window
        window_aftercnn = self.aftercnn_time * self.chunks_per_window
        cumsum = [0]
        for _ in range(self.num_windows):
            cumsum.append(cumsum[-1] + window_aftercnn)
        self._cu_seqlens = cumsum

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "padded_feature":
            return self.random_float_tensor([self.num_chunks, self.num_mels, self.time_in], framework=framework)
        if input_name == "padded_mask_after_cnn":
            return self.constant_tensor(
                [self.num_chunks, self.aftercnn_time], framework=framework, value=1, dtype=DTYPE_MAPPER.pt("bool")
            )
        if input_name == "aftercnn_lens":
            # A single audio spanning all dummy windows (aftercnn_lens is per-audio, not per-chunk).
            return self.constant_tensor(
                [1], framework=framework, value=self.num_chunks * self.aftercnn_time, dtype=DTYPE_MAPPER.pt(int_dtype)
            )
        if input_name == "cu_seqlens":
            import torch

            return torch.tensor(self._cu_seqlens, dtype=torch.int32)
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyQwen3OmniMoeLMInputGenerator(DummyQwen3VLLMInputGenerator):
    def generate(
        self,
        input_name: str,
        framework: str = "pt",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        bool_dtype: str = "bool",
    ):
        if input_name == "position_ids":
            base = DummyTextInputGenerator.generate(self, input_name, framework, int_dtype, float_dtype)
            return base.unsqueeze(0).expand(4, -1, -1)
        return super().generate(input_name, framework, int_dtype, float_dtype, bool_dtype)


class DummyQwen3OmniMoeCode2WavInputGenerator(DummyInputGenerator):
    SUPPORTED_INPUT_NAMES = ("codes",)

    def __init__(self, task: str, normalized_config: NormalizedVisionConfig, batch_size: int = 1, **kwargs):
        self.batch_size = batch_size
        code2wav_config = normalized_config.config
        self.num_quantizers = getattr(code2wav_config, "num_quantizers", 16)
        self.codebook_size = getattr(code2wav_config, "codebook_size", 2048)
        self.seq_len = 10

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "codes":
            return self.random_int_tensor(
                [self.batch_size, self.num_quantizers, self.seq_len],
                min_value=0,
                max_value=self.codebook_size,
                framework=framework,
            )
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyQwen3OmniMoeProjectionInputGenerator(DummyInputGenerator):
    SUPPORTED_INPUT_NAMES = ("hidden_state",)

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        config = normalized_config.config
        # The projection (Qwen3OmniMoeTalkerResizeMLP.linear_fc1) consumes thinker hidden states whose width is
        # talker_config.thinker_hidden_size; fall back to text_config.hidden_size only if it's absent.
        text_config = getattr(config, "text_config", config)
        self.hidden_size = getattr(config, "thinker_hidden_size", None) or text_config.hidden_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "hidden_state":
            return self.random_float_tensor(
                [self.batch_size, self.sequence_length, self.hidden_size], framework=framework
            )
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyQwen3OmniMoeVisionInputGenerator(DummyQwen3VLVisionEmbedInputGenerator):
    SUPPORTED_INPUT_NAMES = ("hidden_states", "pos_embeds", "attention_mask", "rotary_pos_emb", "input")

    def __init__(self, task, normalized_config, batch_size=1, **kwargs):
        super().__init__(task, normalized_config, batch_size=batch_size, **kwargs)
        self.patch_channels = (
            normalized_config.config.in_channels
            * normalized_config.config.temporal_patch_size
            * normalized_config.config.patch_size
            * normalized_config.config.patch_size
        )

    def generate(self, input_name, framework="pt", int_dtype="int64", float_dtype="fp32"):
        grid_h, grid_w = self.height // self.patch_size, self.width // self.patch_size
        seq_len = self.batch_size * grid_h * grid_w

        if input_name == "hidden_states":
            # Raw patch data (patch_channels), not embeddings: the vision model embeds patches internally.
            return self.random_float_tensor([seq_len, self.patch_channels], framework=framework, dtype=float_dtype)

        if input_name == "pos_embeds":
            return self.random_float_tensor([seq_len, self.embed_dim], framework=framework, dtype=float_dtype)

        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyQwenImageTransformerVisionInputGenerator(DummyVisionInputGenerator):
    SUPPORTED_INPUT_NAMES = ("hidden_states",)

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"] // 8,
        height: int = DEFAULT_DUMMY_SHAPES["height"] // 8,
        **kwargs,
    ):
        super().__init__(task, normalized_config, batch_size, num_channels, width=width, height=height, **kwargs)
        self.in_channels = normalized_config.config.in_channels

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "hidden_states":
            shape = [self.batch_size, (self.height // 2) * (self.width // 2), self.in_channels]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyQwenImageTextInputGenerator(DummySeq2SeqDecoderTextInputGenerator):
    SUPPORTED_INPUT_NAMES = ("encoder_hidden_states", "encoder_hidden_states_mask")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hidden_size = self.normalized_config.config.joint_attention_dim

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "encoder_hidden_states":
            shape = [self.batch_size, self.sequence_length, self.hidden_size]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "encoder_hidden_states_mask":
            shape = [self.batch_size, self.sequence_length]
            return self.random_int_tensor(shape, min_value=1, max_value=2, framework=framework, dtype=int_dtype)
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyQwenImageResolutionInputGenerator(DummyInputGenerator):
    SUPPORTED_INPUT_NAMES = ("height", "width")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        num_channels: int = DEFAULT_DUMMY_SHAPES["num_channels"],
        width: int = DEFAULT_DUMMY_SHAPES["width"] // 8,
        height: int = DEFAULT_DUMMY_SHAPES["height"] // 8,
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.task = task
        self.batch_size = batch_size
        # packed latent resolution (matches the packed image sequence of `hidden_states`)
        self.packed_height = height // 2
        self.packed_width = width // 2

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        value = self.packed_height if input_name == "height" else self.packed_width
        return self.constant_tensor([], value=value, dtype=getattr(torch, int_dtype), framework=framework)


class DummyQwenImage21TransformerInputGenerator(DummyInputGenerator):
    # QwenImage21's traceable single-pass transformer consumes host-precomputed tensors instead of the
    # data-dependent joint-sequence assembly / complex rotary / flex attention of the eager model. All
    # inputs must be mutually consistent: a text-to-image layout (text tokens followed by the
    # target image's latent tokens) is generated, for which the joint gather index is the identity.
    # The attention mask spans the cached prefix and the current tokens.
    SUPPORTED_INPUT_NAMES = (
        "hidden_states",
        "encoder_hidden_states",
        "timestep",
        "cos",
        "sin",
        "gather_idx",
        "attn_mask",
        "modulation_mask",
        "past_key_values",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        width: int = DEFAULT_DUMMY_SHAPES["width"] // 8,
        height: int = DEFAULT_DUMMY_SHAPES["height"] // 8,
        **kwargs,
    ):
        self.task = task
        self.normalized_config = normalized_config
        cfg = normalized_config.config
        self.batch_size = batch_size
        self.text_len = sequence_length
        self.in_channels = cfg.in_channels
        self.context_in_dim = cfg.context_in_dim
        self.head_dim = cfg.attention_head_dim
        self.num_heads = cfg.num_attention_heads
        self.num_layers = cfg.num_layers
        # target image latent tokens (patch_size == 1, unpacked), 2x downsampled per axis
        self.n_lat = (height // 2) * (width // 2)
        self.seq = self.text_len + self.n_lat
        # Any past length traces the same graph: the sequence axis of the cache is dynamic through the
        # `past_sequence_length` axis declared in the inputs. 2 avoids empty and size-1 dimensions, which tracing could
        # specialize.
        self.past_len = 2

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "hidden_states":
            return self.random_float_tensor(
                [self.batch_size, self.n_lat, self.in_channels], framework=framework, dtype=float_dtype
            )
        if input_name == "encoder_hidden_states":
            return self.random_float_tensor(
                [self.batch_size, self.text_len, self.context_in_dim], framework=framework, dtype=float_dtype
            )
        if input_name == "timestep":
            return self.random_float_tensor([self.batch_size], framework=framework, dtype=float_dtype)
        if input_name in ("cos", "sin"):
            return self.random_float_tensor([1, self.seq, 1, self.head_dim], framework=framework, dtype=float_dtype)
        if input_name == "gather_idx":
            # text-to-image identity gather: combined = cat([txt, img]) already in joint order
            return self.constant_tensor(
                [self.seq], value=0, dtype=getattr(torch, int_dtype), framework=framework
            ) + torch.arange(self.seq, dtype=getattr(torch, int_dtype))
        if input_name == "attn_mask":
            return self.random_float_tensor(
                [self.batch_size, 1, self.seq, self.past_len + self.seq], framework=framework, dtype=float_dtype
            )
        if input_name == "past_key_values":
            shape = [self.batch_size, self.num_heads, self.past_len, self.head_dim]
            return [
                (
                    self.random_float_tensor(shape, framework=framework, dtype=float_dtype),
                    self.random_float_tensor(shape, framework=framework, dtype=float_dtype),
                )
                for _ in range(self.num_layers)
            ]
        if input_name == "modulation_mask":
            mask = torch.zeros(self.seq, dtype=torch.bool)
            mask[self.text_len :] = True
            return mask
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyQwenImage21VisionInputGenerator(DummyInputGenerator):
    # QwenImage2.1 image-to-image runs the Qwen3-VL vision tower on the condition image. The traceable
    # graph consumes host-precomputed, grid-derived tensors (the bilinear position-embedding gather
    # indices/weights and the rotary cos/sin) instead of recomputing them from `grid_thw` with
    # `.item()`/`.tolist()`, which keeps the sequence length dynamic. A single small image is generated.
    SUPPORTED_INPUT_NAMES = (
        "pixel_values",
        "bilinear_indices",
        "bilinear_weights",
        "cos",
        "sin",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedConfig,
        **kwargs,
    ):
        self.task = task
        self.normalized_config = normalized_config
        cfg = normalized_config.config
        self.spatial_merge_size = cfg.spatial_merge_size
        self.patch_size = cfg.patch_size
        self.temporal_patch_size = cfg.temporal_patch_size
        self.in_channels = cfg.in_channels
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_heads
        self.num_grid_per_side = int(cfg.num_position_embeddings**0.5)
        # A single small image: t=1, h=w=2*spatial_merge_size keeps the trace small yet valid for the
        # patch-merge downsample.
        self.grid_t = 1
        self.grid_h = self.spatial_merge_size * 2
        self.grid_w = self.spatial_merge_size * 2
        self.patch_dim = self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size

    def _grid_derived(self, int_dtype: str):
        from transformers.vision_utils import (
            get_vision_bilinear_indices_and_weights,
            get_vision_position_ids,
        )

        grid_thw = torch.tensor([[self.grid_t, self.grid_h, self.grid_w]], dtype=DTYPE_MAPPER.pt(int_dtype))
        bilinear_indices, bilinear_weights = get_vision_bilinear_indices_and_weights(
            grid_thw, self.num_grid_per_side, self.spatial_merge_size
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size)
        head_dim = self.hidden_size // self.num_heads
        dim = head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        rotary = (position_ids.unsqueeze(-1) * inv_freq).flatten(1)
        seq_len = self.grid_t * self.grid_h * self.grid_w
        rotary = rotary.reshape(seq_len, -1)
        emb = torch.cat((rotary, rotary), dim=-1)
        return bilinear_indices, bilinear_weights, emb.cos(), emb.sin()

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        num_patches = self.grid_t * self.grid_h * self.grid_w
        if input_name == "pixel_values":
            return self.random_float_tensor([num_patches, self.patch_dim], framework=framework, dtype=float_dtype)
        bilinear_indices, bilinear_weights, cos, sin = self._grid_derived(int_dtype)
        tensor = {
            "bilinear_indices": bilinear_indices,
            "bilinear_weights": bilinear_weights.to(DTYPE_MAPPER.pt(float_dtype)),
            "cos": cos.to(DTYPE_MAPPER.pt(float_dtype)),
            "sin": sin.to(DTYPE_MAPPER.pt(float_dtype)),
        }[input_name]
        if framework != "pt":
            return tensor.numpy()
        return tensor


class DummyQwenImage21I2ITextInputGenerator(DummyInputGenerator):
    # QwenImage2.1 image-to-image feeds the Qwen3-VL language model with `input_ids` and the vision
    # `image_embeds`; the graph does the token embedding and scatters the vision embeds into the image-pad
    # positions internally, so no embedding weights are needed on the host. It also takes 3D M-RoPE
    # `position_ids` and the DeepStack visual features as a dense additive tensor (one slice per layer).
    SUPPORTED_INPUT_NAMES = (
        "input_ids",
        "image_embeds",
        "attention_mask",
        "position_ids",
        "deepstack_dense",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = 16,
        **kwargs,
    ):
        self.task = task
        self.normalized_config = normalized_config
        cfg = normalized_config.config
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.hidden_size = cfg.text_config.hidden_size
        self.vocab_size = cfg.text_config.vocab_size
        self.image_token_id = cfg.image_token_id
        self.n_deep = len(cfg.vision_config.deepstack_visual_indexes)
        # A couple of image-pad tokens so the internal masked-scatter path is exercised.
        self.num_image_tokens = 2

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        b, s, d = self.batch_size, self.sequence_length, self.hidden_size
        if input_name == "input_ids":
            ids = torch.randint(0, self.vocab_size, (b, s), dtype=DTYPE_MAPPER.pt(int_dtype))
            # place `num_image_tokens` image-pad tokens per batch so masked_scatter has targets
            ids[:, : self.num_image_tokens] = self.image_token_id
            if framework != "pt":
                return ids.numpy()
            return ids
        if input_name == "image_embeds":
            return self.random_float_tensor([b * self.num_image_tokens, d], framework=framework, dtype=float_dtype)
        if input_name == "attention_mask":
            return self.constant_tensor([b, s], value=1, dtype=DTYPE_MAPPER.pt(int_dtype), framework=framework)
        if input_name == "position_ids":
            pos = torch.arange(s, dtype=DTYPE_MAPPER.pt(int_dtype)).view(1, 1, s).expand(3, b, s).contiguous()
            if framework != "pt":
                return pos.numpy()
            return pos
        if input_name == "deepstack_dense":
            return self.random_float_tensor([self.n_deep, b, s, d], framework=framework, dtype=float_dtype)
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyMuseGlimmerVisionInputGenerator(DummyVisionInputGenerator):
    """Dummy input for the native MuseGlimmer vision stack.

    The native ``MuseGlimmerVisionModel`` consumes already-flattened patches as a
    ``[num_patches, patch_size**2 * 3 * patch_temporal]`` tensor plus
    ``image_grid_thw``. Every tensor the native forward derives from the grid is
    recomputed inside the exported graph, so only these two inputs are generated.
    """

    SUPPORTED_INPUT_NAMES = (
        "pixel_values",
        "image_grid_thw",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = 1,
        **kwargs,
    ):
        self.vision_config = normalized_config.config
        cfg = self.vision_config
        self.patch_size = cfg.patch_size
        self.patch_temporal = cfg.patch_temporal
        self.merge_size = cfg.merge_size
        # A single small image: grid t=1, h=w=2*merge_size keeps it small yet
        # valid for the patch-merge downsample.
        self.grid_t = 1
        self.grid_h = self.merge_size * 2
        self.grid_w = self.merge_size * 2
        self.patch_dim = self.patch_size * self.patch_size * 3 * self.patch_temporal

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        num_patches = self.grid_t * self.grid_h * self.grid_w
        if input_name == "pixel_values":
            shape = [num_patches, self.patch_dim]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "image_grid_thw":
            grid = torch.tensor([[self.grid_t, self.grid_h, self.grid_w]], dtype=DTYPE_MAPPER.pt(int_dtype))
            if framework != "pt":
                return grid.numpy()
            return grid
        raise ValueError(f"Unsupported input name {input_name}")


class DummyDeepseekOCR2VisionInputGenerator(DummyVisionInputGenerator):
    def __init__(self, task, normalized_config, batch_size=1, num_channels=3, **kwargs):
        super().__init__(
            task, normalized_config, batch_size=batch_size, num_channels=num_channels, width=1024, height=1024
        )


class DummyDeepseekOCR2VisionTilesInputGenerator(DummyVisionInputGenerator):
    def __init__(self, task, normalized_config, batch_size=1, num_channels=3, **kwargs):
        super().__init__(
            task, normalized_config, batch_size=batch_size, num_channels=num_channels, width=768, height=768
        )


class DummyZImageTransformerVisionInputGenerator(DummyUnetVisionInputGenerator):
    """Generates dummy latent inputs for ZImageTransformer2DModel export.

    Uses 64x64 latent (= 512x512 / 8) as the trace resolution.  The traced graph is
    resolution agnostic (see ZImageTransformerModelPatcher), so this only determines
    the shape of the example input, not the resolutions the exported model supports.
    """

    SUPPORTED_INPUT_NAMES = (
        "pixel_values",
        "pixel_mask",
        "sample",
        "latent_sample",
        "hidden_states",
    )

    # No __init__ override: DummyVisionInputGenerator already defaults to
    # batch_size=2, num_channels=3, width=64, height=64 (= a 64x64 latent, i.e. a
    # 512x512 image at the VAE's spatial factor of 8), and takes num_channels from
    # the normalized config.

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "hidden_states":
            return self.random_float_tensor(
                [self.batch_size, self.num_channels, self.height, self.width],
                framework=framework,
                dtype=float_dtype,
            )
        return super().generate(input_name, framework, int_dtype, float_dtype)


class DummyZImagePositionIdsInputGenerator(DummyInputGenerator):
    """Generates the position-id and caption-mask inputs for ZImageTransformer2DModel.

    Z-Image takes its RoPE position ids as graph inputs (as the Flux export does) so that a
    single infer request can serve prompts of different lengths: upstream offsets the image
    tokens past each item's caption, so in a ragged batch the image position ids differ per
    batch item and cannot be derived from shapes inside the graph.
    """

    SUPPORTED_INPUT_NAMES = ("encoder_attention_mask", "txt_ids", "img_ids")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedVisionConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        width: int = 64,
        height: int = 64,
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        patch_size: int = 2,
        **kwargs,
    ):
        self.task = task
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.height_tokens = height // patch_size
        self.width_tokens = width // patch_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        from diffusers.models.transformers.transformer_z_image import SEQ_MULTI_OF

        if input_name == "encoder_attention_mask":
            # Eager additive mask: 0 keeps a token, finfo.min drops it. All-zero here means
            # "every dummy caption token is real", which is what the tracer needs to see.
            return torch.zeros(self.batch_size, self.sequence_length, dtype=DTYPE_MAPPER.pt(float_dtype))

        if input_name == "txt_ids":
            ids = torch.zeros(self.batch_size, self.sequence_length, 3, dtype=torch.int32)
            # Caption positions are 1-based; 0 is reserved to mark batch padding.
            ids[:, :, 0] = torch.arange(1, self.sequence_length + 1, dtype=torch.int32)
            return ids

        # img_ids: the (f, h, w) grid offset past the caption, zero-padded to SEQ_MULTI_OF.
        num_tokens = self.height_tokens * self.width_tokens
        padded = num_tokens + (-num_tokens) % SEQ_MULTI_OF
        grid = torch.stack(
            torch.meshgrid(
                torch.arange(1, dtype=torch.int32),
                torch.arange(self.height_tokens, dtype=torch.int32),
                torch.arange(self.width_tokens, dtype=torch.int32),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 3)
        ids = torch.zeros(self.batch_size, padded, 3, dtype=torch.int32)
        ids[:, :num_tokens] = grid
        ids[:, :num_tokens, 0] += self.sequence_length + 1
        return ids


class DummyZImageCapFeatInputGenerator(DummySeq2SeqDecoderTextInputGenerator):
    """Generates dummy text-feature inputs for ZImageTransformer2DModel export."""

    SUPPORTED_INPUT_NAMES = (
        "decoder_input_ids",
        "decoder_attention_mask",
        "encoder_outputs",
        "encoder_hidden_states",
    )


class DummyQwen3TTSDecoderStackInputGenerator(DummyInputGenerator):
    """Generates the inputs for tracing a Qwen3-TTS decoder stack (the talker or the code predictor).

    The stack is traced with its key/value cache passed explicitly, one ``past_key``/``past_value``
    pair per layer, which the stateful transformation then turns into OpenVINO state - so those
    two names drive the trace but are not inputs of the exported IR. The rotary embeddings are
    built inside the graph from ``position_ids``. The IR is left with ``inputs_embeds``,
    ``attention_mask`` and ``position_ids``, plus ``step`` for the code predictor and the
    ``beam_idx`` the stateful transformation adds to the talker.
    """

    SUPPORTED_INPUT_NAMES = (
        "inputs_embeds",
        "attention_mask",
        "position_ids",
        "step",
        "past_key",
        "past_value",
    )

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.task = task
        self.normalized_config = normalized_config
        config = normalized_config.config
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        # Rows of ``position_ids``: interleaved m-RoPE carries three position streams (the
        # talker), plain RoPE a single one (the code predictor).
        self.position_ids_rows = kwargs.get("position_ids_rows", 1)
        # The width of `inputs_embeds`, which is the talker's hidden size for a stack fed from
        # the talker; it only equals this stack's own hidden size when the two match.
        self.input_hidden_size = kwargs.get("input_hidden_size") or config.hidden_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "inputs_embeds":
            shape = [self.batch_size, self.sequence_length, self.input_hidden_size]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "attention_mask":
            # Additive causal mask; at export there is no past so kv_length == sequence_length.
            shape = [self.batch_size, 1, self.sequence_length, self.sequence_length]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "position_ids":
            shape = [self.batch_size, self.sequence_length]
            if self.position_ids_rows > 1:
                shape = [self.position_ids_rows] + shape
            return self.random_int_tensor(shape, max_value=self.sequence_length, framework=framework, dtype=int_dtype)
        if input_name == "step":
            # Scalar depth index selecting one of the code predictor's folded per-depth output heads.
            return torch.tensor(0, dtype=torch.int64)
        if input_name in ("past_key", "past_value"):
            # One layer's cache, with zero past length for the prefill trace.
            shape = [self.batch_size, self.num_key_value_heads, 0, self.head_dim]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        raise ValueError(f"Unsupported input name {input_name} for {self.__class__.__name__}")


class DummyQwen3TTSComponentInputGenerator(DummyInputGenerator):
    """Generates the inputs for the Qwen3-TTS components outside the decoder stacks.

    Covers the speaker encoder (``mel_features``), the codec encoder (``input_values``), the codec
    decoder (``audio_codes``) and the three embedding tables (``input_ids``, plus ``step`` for the
    code predictor's stacked per-depth table). Every time axis is dynamic in the exported IR, so
    the concrete dummy lengths below only need to be large enough to trace.
    """

    SUPPORTED_INPUT_NAMES = ("mel_features", "input_values", "audio_codes", "input_ids", "step")

    # A few frames is enough to exercise every block; the traced graphs stay length-agnostic.
    DUMMY_CODE_FRAMES = 8
    DUMMY_MEL_FRAMES = 128
    DUMMY_SEQUENCE_LENGTH = 4

    def __init__(
        self,
        task: str,
        normalized_config,
        batch_size: int = 1,
        vocab_size: Optional[int] = None,
        **kwargs,
    ):
        self.task = task
        self.normalized_config = normalized_config
        self.config = normalized_config.config
        self.batch_size = batch_size
        # Resolved by the export config, since which config field holds it differs per table
        # (the talker's text vocabulary vs its codec vocabulary).
        self.vocab_size = vocab_size

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "input_ids":
            shape = [self.batch_size, self.DUMMY_SEQUENCE_LENGTH]
            return self.random_int_tensor(shape, max_value=self.vocab_size, framework=framework, dtype=int_dtype)
        if input_name == "step":
            # Scalar depth index selecting one of the code predictor's per-depth tables.
            return torch.tensor(0, dtype=torch.int64)
        if input_name == "mel_features":
            # [B, mel_frames, mel_dim] as produced by ``mel_spectrogram(...).transpose(1, 2)``.
            shape = [self.batch_size, self.DUMMY_MEL_FRAMES, self.config.mel_dim]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "input_values":
            # [B, 1, audio_length]. Any length traces, since the causal convolutions derive their
            # own padding from the input shape; a whole number of codec frames keeps it simple.
            shape = [self.batch_size, 1, self.DUMMY_CODE_FRAMES * self.config.encode_downsample_rate]
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype, min_value=-1, max_value=1)
        if input_name == "audio_codes":
            # [B, num_quantizers, frames], one entry per residual codebook.
            shape = [self.batch_size, self.config.num_quantizers, self.DUMMY_CODE_FRAMES]
            return self.random_int_tensor(
                shape, max_value=self.config.codebook_size, framework=framework, dtype=int_dtype
            )
        raise ValueError(f"Unsupported input name {input_name} for {self.__class__.__name__}")


class DummyQwen4ExpLMInputGenerator(DummyTextInputGenerator):
    """Adds 4D `position_ids` and `ngram_embeddings` of the PLE layers."""

    SUPPORTED_INPUT_NAMES = DummyTextInputGenerator.SUPPORTED_INPUT_NAMES + ("ngram_embeddings",)

    def __init__(self, task: str, normalized_config: NormalizedTextConfig, **kwargs):
        super().__init__(task, normalized_config, **kwargs)
        config = normalized_config.config
        self.num_ple_layers = len(qwen4_exp_ple_layer_ids(config))
        self.ple_embed_dim = getattr(config, "ple_embed_dim", None)

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "ngram_embeddings":
            shape = (self.batch_size, self.sequence_length, self.num_ple_layers, self.ple_embed_dim)
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)
        if input_name == "attention_mask":
            # over the past and the current tokens
            shape = (self.batch_size, 2 * self.sequence_length)
            return self.random_int_tensor(shape, min_value=1, max_value=2, framework=framework, dtype=int_dtype)
        generated_input = super().generate(input_name, framework, int_dtype, float_dtype)
        if input_name == "position_ids":
            return generated_input.unsqueeze(0).expand(4, -1, -1)
        return generated_input


class DummyQwen4ExpNGramInputGenerator(DummyTextInputGenerator):
    """Token ids and the previous `ngram_size - 1` tokens."""

    SUPPORTED_INPUT_NAMES = ("input_ids", "ngram_history")

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "ngram_history":
            shape = (self.batch_size, self.normalized_config.config.ngram_size - 1)
            return self.random_int_tensor(shape, max_value=self.vocab_size, framework=framework, dtype=int_dtype)
        return super().generate(input_name, framework, int_dtype, float_dtype)


def _qwen4_exp_rotary_dim(config, head_dim: int) -> int:
    # number of rotated dimensions
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    factor = getattr(config, "partial_rotary_factor", None) or rope_parameters.get("partial_rotary_factor", 1.0)
    return int(head_dim * factor)


def qwen4_exp_uses_qsa(config) -> bool:
    # dense variants may have no QSA indexer
    return getattr(config, "indexer_budget", None) is not None


def qwen4_exp_ple_layer_ids(config) -> List[int]:
    # `qwen4` has no PLE layers
    return getattr(config, "ple_layer_ids", None) or []


class Qwen4ExpDummyPastKeyValuesGenerator(DummyPastKeyValuesGenerator):
    """`cache_params` in the order of Qwen4ExpTextOpenVINOConfig.add_past_key_values."""

    SUPPORTED_INPUT_NAMES = ("cache_params",)

    def __init__(
        self,
        task: str,
        normalized_config,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        super().__init__(
            task=task,
            normalized_config=normalized_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
            **kwargs,
        )
        self.config = normalized_config.config

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        config = self.config
        layer_types = config.layer_types
        num_linear = layer_types.count("linear_attention")
        num_attn = len(layer_types) - num_linear
        num_qsa = num_attn if qwen4_exp_uses_qsa(config) else 0
        num_ple = len(qwen4_exp_ple_layer_ids(config))
        conv_dim = 2 * config.linear_num_key_heads * config.linear_key_head_dim
        conv_dim += config.linear_num_value_heads * config.linear_value_head_dim
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

        def random_float(shape):
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)

        cache_params = []
        for _ in range(num_linear):
            cache_params.append(random_float((self.batch_size, conv_dim, config.linear_conv_kernel_dim)))
            cache_params.append(
                random_float(
                    (
                        self.batch_size,
                        config.linear_num_value_heads,
                        config.linear_key_head_dim,
                        config.linear_value_head_dim,
                    )
                )
            )
        for _ in range(num_attn):
            kv_shape = (self.batch_size, config.num_key_value_heads, self.sequence_length, head_dim)
            cache_params += [random_float(kv_shape), random_float(kv_shape)]
        if num_qsa:
            ratio = config.indexer_compress_ratio
            for _ in range(num_qsa):
                cache_params.append(random_float((self.batch_size, ratio - 1, config.indexer_head_dim)))
            num_blocks = self.sequence_length // ratio
            for _ in range(num_qsa):
                cache_params.append(random_float((self.batch_size, num_blocks, config.indexer_head_dim)))
            for _ in range(num_qsa):
                cache_params.append(random_float((self.batch_size, 2 * _qwen4_exp_rotary_dim(config, head_dim))))
        for _ in range(num_ple):
            ple_conv_state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size
            cache_params.append(
                random_float((self.batch_size, config.hc_count * config.hidden_size, ple_conv_state_len))
            )
        return cache_params


class Qwen4ExpMTPDummyInputGenerator(DummyInputGenerator):
    """Inputs of the MTP head, `cache_params` in the order of Qwen4ExpMTPOpenVINOConfig.add_past_key_values."""

    SUPPORTED_INPUT_NAMES = ("hidden_states", "inputs_embeds", "attention_mask", "position_ids", "cache_params")

    def __init__(
        self,
        task: str,
        normalized_config: NormalizedTextConfig,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.task = task
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.past_sequence_length = sequence_length
        self.config = normalized_config.config

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        config = self.config
        batch, seq, past = self.batch_size, self.sequence_length, self.past_sequence_length
        hidden_size = config.hidden_size

        def random_float(shape):
            return self.random_float_tensor(shape, framework=framework, dtype=float_dtype)

        if input_name == "hidden_states":
            return random_float((batch, seq, config.hc_count * hidden_size))
        if input_name == "inputs_embeds":
            return random_float((batch, seq, hidden_size))
        if input_name == "attention_mask":
            return self.random_int_tensor(
                (batch, past + seq), min_value=1, max_value=2, framework=framework, dtype=int_dtype
            )
        if input_name == "position_ids":
            position_ids = torch.arange(past, past + seq, dtype=DTYPE_MAPPER.pt(int_dtype))
            return position_ids.view(1, 1, -1).expand(4, batch, -1).contiguous()

        num_layers = config.mtp_num_hidden_layers
        head_dim = getattr(config, "head_dim", None) or hidden_size // config.num_attention_heads
        cache_params = []
        for _ in range(num_layers):
            kv_shape = (batch, config.num_key_value_heads, past, head_dim)
            cache_params += [random_float(kv_shape), random_float(kv_shape)]
        if qwen4_exp_uses_qsa(config):
            ratio = config.indexer_compress_ratio
            for _ in range(num_layers):
                cache_params.append(random_float((batch, ratio - 1, config.indexer_head_dim)))
            for _ in range(num_layers):
                cache_params.append(random_float((batch, past // ratio, config.indexer_head_dim)))
            for _ in range(num_layers):
                cache_params.append(random_float((batch, 2 * _qwen4_exp_rotary_dim(config, head_dim))))
        return cache_params
