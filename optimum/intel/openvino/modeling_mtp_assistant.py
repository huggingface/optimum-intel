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

"""OpenVINO runtime for Gemma4 MTP (multi-token prediction) speculative decoding.

A Gemma4 assistant drafts several tokens autoregressively from one position. Every layer of the assistant
reads the key/value states of the last full-attention and sliding-attention layers of the target that own a
KV cache (`shared_kv_states`), so the assistant has no KV cache of its own. Its input is the concatenation of
the target's embedding of the last token and the target's last hidden state.

The exported target is not changed: the last hidden state is added to the language model as an extra output
at runtime, and the key/value states are read from the variable states that hold the target's KV cache.
"""

from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import numpy as np
import openvino as ov
import torch
from transformers import AutoModelForCausalLM, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

from ..utils.import_utils import is_transformers_version
from .modeling_base import OVBaseModel
from .modeling_dflash import OVDFlashTargetLayer, OVStatefulCacheProxy, add_hidden_state_outputs
from .utils import OV_TO_NP_TYPE


if is_transformers_version(">=", "5.8"):
    from transformers.generation.candidate_generator import SinglePositionMultiTokenCandidateGenerator
else:
    SinglePositionMultiTokenCandidateGenerator = object


ASSISTANT_KV_TYPES = ("full_attention", "sliding_attention")
ASSISTANT_INPUT_NAMES = (
    "inputs_embeds",
    "position_ids",
    "attention_mask",
    "full_attention_key",
    "full_attention_value",
    "sliding_attention_key",
    "sliding_attention_value",
)
ASSISTANT_OUTPUT_NAMES = ("last_hidden_state", "logits")
GEMMA4_ASSISTANT_MODEL_TYPE = "gemma4_assistant"


def is_gemma4_assistant(model_id, config: Optional[PretrainedConfig] = None, **hub_kwargs) -> bool:
    """Whether `model_id` (a hub id or a directory) holds a Gemma4 assistant, judging by its `model_type`."""
    if config is None:
        hub_kwargs = {
            name: hub_kwargs[name]
            for name in ("subfolder", "revision", "token", "cache_dir", "force_download", "local_files_only")
            if name in hub_kwargs
        }
        try:
            config, _ = PretrainedConfig.get_config_dict(model_id, **hub_kwargs)
        except Exception:
            return False
    model_type = config.get("model_type") if isinstance(config, dict) else getattr(config, "model_type", None)
    return model_type == GEMMA4_ASSISTANT_MODEL_TYPE


# --------------------------------------------------------------------------------------
# Target outputs
# --------------------------------------------------------------------------------------


def get_shared_kv_source_layers_indices(text_config: PretrainedConfig) -> Dict[str, int]:
    """Indices of the target's layers whose key/value states are shared with the assistant.

    The trailing `num_kv_shared_layers` layers of the target reuse the cache of an earlier layer of the same
    attention type, so the last layer of each type among the other layers is the source of the shared states.
    """
    layer_types = list(text_config.layer_types)
    num_kv_shared_layers = getattr(text_config, "num_kv_shared_layers", 0) or 0
    own_cache_layer_types = layer_types[: len(layer_types) - num_kv_shared_layers]
    source_layers = {}
    for layer_type in ASSISTANT_KV_TYPES:
        if layer_type not in own_cache_layer_types:
            raise ValueError(f"The target model has no `{layer_type}` layer with its own KV cache.")
        source_layers[layer_type] = len(own_cache_layer_types) - 1 - own_cache_layer_types[::-1].index(layer_type)
    return source_layers


def collect_mtp_outputs(language_model) -> Tuple[Tuple[torch.Tensor], Dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
    """Read what the assistant needs after a forward pass of the target's language model.

    Returns the target's last hidden state, as a one element tuple like the last entry of transformers'
    `hidden_states`, and the shared key/value states.
    """
    request = language_model.request
    hidden_state = request.get_tensor(language_model._mtp_hidden_state_name).data
    if language_model._past_length == hidden_state.shape[1]:
        # Prefill: the assistant drafts from the last prompt position only.
        hidden_state = hidden_state[:, -1:]
    hidden_states = (torch.from_numpy(hidden_state).clone(),)

    states = {state.name: state for state in request.query_state()}

    def read_state(layer_idx: int, kind: str) -> torch.Tensor:
        # The variable id is the name of the cache input followed by the name of the cache output.
        prefix = f"past_key_values.{layer_idx}.{kind}"
        name = next((name for name in states if name.startswith(prefix)), None)
        if name is None:
            raise RuntimeError(f"The language model has no KV cache state `{prefix}`.")
        return torch.from_numpy(states[name].state.data.astype(np.float32))

    shared_kv_states = {
        layer_type: (read_state(layer_idx, "key"), read_state(layer_idx, "value"))
        for layer_type, layer_idx in language_model._mtp_shared_kv_layers.items()
    }
    return hidden_states, shared_kv_states


# --------------------------------------------------------------------------------------
# Assistant runtime
# --------------------------------------------------------------------------------------


class OVGemma4AssistantForCausalLM(OVBaseModel, GenerationMixin):
    """OpenVINO runtime for a Gemma4 MTP draft ("assistant") model.

    Pass an instance as `assistant_model=` to the `generate()` of a Gemma4 `OVModelForVisualCausalLM` to run
    speculative decoding:

    ```python
    from optimum.intel import OVAssistantForCausalLM, OVModelForVisualCausalLM

    model = OVModelForVisualCausalLM.from_pretrained("gemma-4-E2B-it-ov")
    assistant = OVAssistantForCausalLM.from_pretrained("gemma-4-E2B-it-assistant-ov")
    model.generate(**inputs, max_new_tokens=64, assistant_model=assistant)
    ```

    The exported IR is stateless. It takes `inputs_embeds`, `position_ids`, `attention_mask` and the shared
    key/value states of the target, and returns `logits` and the projected `last_hidden_state`, which the
    candidate generator feeds back as the next `inputs_embeds`. `forward` follows the call signature of
    transformers' `SinglePositionMultiTokenCandidateGenerator`.
    """

    export_feature = "text-generation"
    auto_model_class = AutoModelForCausalLM

    def __init__(self, model: ov.Model, config: PretrainedConfig = None, **kwargs):
        super().__init__(model, config=config, **kwargs)
        missing_inputs = [name for name in ASSISTANT_INPUT_NAMES if name not in self.input_names]
        missing_outputs = [name for name in ASSISTANT_OUTPUT_NAMES if name not in self.output_names]
        if missing_inputs or missing_outputs:
            raise ValueError(
                f"{self.model_save_dir} is not a Gemma4 assistant model: it lacks the inputs {missing_inputs} "
                f"and the outputs {missing_outputs}. Export one with `optimum-cli export openvino "
                "--task text-generation` from a `Gemma4AssistantForCausalLM` checkpoint."
            )
        if self._compile_only:
            self.request = self.model.create_infer_request()

    def _supports_logits_to_keep(self) -> bool:
        return False

    def _reshape(self, model: ov.Model, batch_size: int, sequence_length: int, height=None, width=None):
        # Only the batch axis is pinned: the number of key/value heads is defined by the target model and
        # the sequence axes are dynamic.
        shapes = {}
        for model_input in model.inputs:
            shape = model_input.get_partial_shape()
            shape[0] = batch_size
            shapes[model_input] = shape
        model.reshape(shapes)
        return model

    def compile(self):
        if self.request is None:
            super().compile()
            self.request = self.request.create_infer_request()

    def clear_requests(self):
        if not self._compile_only:
            self.request = None

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        shared_kv_states: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        self.compile()
        full_attention_key, full_attention_value = shared_kv_states["full_attention"]
        sliding_attention_key, sliding_attention_value = shared_kv_states["sliding_attention"]
        if attention_mask is None:
            attention_mask = torch.ones(inputs_embeds.shape[0], full_attention_key.shape[2], dtype=torch.long)

        tensors = {
            "inputs_embeds": inputs_embeds,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
            "full_attention_key": full_attention_key,
            "full_attention_value": full_attention_value,
            "sliding_attention_key": sliding_attention_key,
            "sliding_attention_value": sliding_attention_value,
        }
        inputs = {
            name: np.ascontiguousarray(tensor.cpu().numpy(), dtype=OV_TO_NP_TYPE[self.input_dtypes[name]])
            for name, tensor in tensors.items()
        }
        self.request.start_async(inputs, share_inputs=True)
        self.request.wait()
        logits = torch.from_numpy(self.request.get_tensor("logits").data).clone()
        result = CausalLMOutputWithPast(logits=logits)
        result.last_hidden_state = torch.from_numpy(self.request.get_tensor("last_hidden_state").data).clone()
        return result


# --------------------------------------------------------------------------------------
# Candidate generator
# --------------------------------------------------------------------------------------


class _OVGemma4MTPCandidateGenerator(SinglePositionMultiTokenCandidateGenerator):
    """`SinglePositionMultiTokenCandidateGenerator` driving OpenVINO models."""

    # The target returns its last hidden state and the shared key/value states itself (see `_setup_mtp`),
    # so it does not need `output_hidden_states=True` and `return_shared_kv_states=True`.
    model_kwargs_overrides: Dict[str, Any] = {}

    def get_candidates(self, input_ids, model_kwargs, model_outputs, is_first_iteration, n_last_matches, **kwargs):
        if not is_first_iteration and model_outputs is not None and hasattr(model_outputs, "shared_kv_states"):
            # A sliding-attention state keeps only the last positions of the sequence, so slicing the states to
            # the accepted length from the start, as the parent does, does not apply to it: drop the rejected
            # tail instead. The tensors are sliced here for all layers, which the parent's slicing then keeps.
            rejected = max(model_outputs.shared_kv_length - input_ids.shape[1], 0)
            shared_kv_states = {
                layer_type: tuple(state[:, :, : state.shape[2] - rejected, :] for state in states)
                for layer_type, states in model_outputs.shared_kv_states.items()
            }
            model_outputs = SimpleNamespace(
                hidden_states=model_outputs.hidden_states, shared_kv_states=shared_kv_states
            )
        return super().get_candidates(
            input_ids, model_kwargs, model_outputs, is_first_iteration, n_last_matches, **kwargs
        )


# --------------------------------------------------------------------------------------
# Target-side wiring
# --------------------------------------------------------------------------------------


class OVGemma4MTPTargetMixin:
    """Adds Gemma4 MTP speculative decoding to an OpenVINO target model.

    Mixed into models whose language part is an `OVModelWithEmbedForCausalLM`. Setup is lazy: nothing
    changes until `generate()` is actually called with an `OVGemma4AssistantForCausalLM`, so ordinary
    generation is untouched.
    """

    def _setup_mtp(self) -> None:
        if is_transformers_version("<", "5.8"):
            raise ValueError("Gemma4 MTP speculative decoding with OpenVINO models requires transformers >= 5.8.")
        language_model = self.language_model
        if getattr(language_model, "_mtp_hidden_state_name", None) is not None:
            return
        if language_model._compile_only:
            raise ValueError(
                "Gemma4 MTP speculative decoding needs to add a hidden-state output to the language model, "
                "which `compile_only=True` does not allow. Load the target without `compile_only`."
            )

        text_config = self.config.get_text_config()
        language_model._mtp_shared_kv_layers = get_shared_kv_source_layers_indices(text_config)
        # The last hidden state is the value consumed by the lm_head.
        language_model._mtp_hidden_state_name = add_hidden_state_outputs(
            language_model.model, [text_config.num_hidden_layers - 1]
        )[0]
        # The graph gained an output, so the compiled model is stale.
        language_model.clear_requests()
        language_model.compile()

    def generate(self, *args, **kwargs):
        if isinstance(kwargs.get("assistant_model"), OVGemma4AssistantForCausalLM):
            self._setup_mtp()
            # Assisted decoding needs a cache it can crop (transformers raises without one). Pass the proxy over
            # the target's variable states, and reset them as the target does when `past_key_values=None`.
            language_model = self.language_model
            language_model.compile()
            language_model.request.reset_state()
            language_model._past_length = 0
            language_model.next_beam_idx = np.arange(1, dtype=int)
            kwargs.setdefault("past_key_values", OVStatefulCacheProxy(language_model))
        return super().generate(*args, **kwargs)

    def _get_candidate_generator(
        self,
        generation_config,
        input_ids,
        inputs_tensor,
        logits_processor,
        model_kwargs,
        assistant_model=None,
        **kwargs,
    ):
        if not isinstance(assistant_model, OVGemma4AssistantForCausalLM):
            return super()._get_candidate_generator(
                generation_config,
                input_ids,
                inputs_tensor,
                logits_processor,
                model_kwargs,
                assistant_model=assistant_model,
                **kwargs,
            )
        self._setup_mtp()
        return _OVGemma4MTPCandidateGenerator(
            input_ids=input_ids,
            assistant_model=assistant_model,
            target_model_input_embeddings=OVDFlashTargetLayer(self.language_model.embed_tokens),
            generation_config=generation_config,
            model_kwargs=model_kwargs,
            inputs_tensor=inputs_tensor,
            logits_processor=logits_processor,
        )
