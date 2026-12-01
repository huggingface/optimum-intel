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
"""Helpers for Qwen3-TTS OpenVINO production export (fused subcode, static streaming decoders, metadata)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch


QWEN3_TTS_NEG_INF = -3.4028234663852886e38
_STREAM_SPEC_RE = re.compile(r"^c(\d+)_t(\d+)$")

QWEN3_TTS_PROTECTED_LAYER_PATTERNS: Tuple[str, ...] = (
    ".*codec_head.*",
    ".*lm_head.*",
    ".*embedding.*",
    ".*embed.*",
    ".*norm.*",
    ".*RMS.*",
)

QWEN3_TTS_DEFAULT_IGNORED_SCOPE: Dict[str, Any] = {
    "types": ["Gather"],
    "patterns": list(QWEN3_TTS_PROTECTED_LAYER_PATTERNS),
    "validate": False,
}

QWEN3_TTS_DEFAULT_4BIT_TALKER_CONFIG: Dict[str, Any] = {
    "bits": 4,
    "sym": True,
    "group_size": 128,
    "ratio": 1.0,
    "backup_precision": "int8_sym",
    "dq_group_size": 32,
    "ignored_scope": QWEN3_TTS_DEFAULT_IGNORED_SCOPE,
}

QWEN3_TTS_DEFAULT_8BIT_TALKER_CONFIG: Dict[str, Any] = {
    "bits": 8,
    "sym": True,
    "group_size": -1,
    "ratio": 1.0,
    "dq_group_size": 32,
    "ignored_scope": QWEN3_TTS_DEFAULT_IGNORED_SCOPE,
}

QWEN3_TTS_NEVER_COMPRESS_COMPONENTS = frozenset(
    {
        "speaker_encoder",
        "codec_encoder",
        "codec_decoder",
    }
)


def should_export_qwen3_tts_codec_encoder(model, model_kwargs: Optional[Dict[str, Any]] = None) -> bool:
    """Return whether ``openvino_codec_encoder.xml`` should be exported for ``model``.

    Only ``base`` (VoiceClone) checkpoints use the codec encoder for ICL reference audio;
    ``voice_design`` and ``custom_voice`` skip it unless explicitly requested via
    ``model_kwargs={"export_codec_encoder": True}``.
    """
    kwargs = model_kwargs or {}
    explicit = kwargs.get("export_codec_encoder")
    if explicit is not None:
        if isinstance(explicit, str):
            return explicit.strip().lower() in ("1", "true", "yes", "on")
        return bool(explicit)
    tts_model_type = getattr(getattr(model, "config", None), "tts_model_type", None)
    if tts_model_type is not None:
        return str(tts_model_type).strip().lower() == "base"
    return getattr(model, "speaker_encoder", None) is not None


def _merge_ignored_scope_dicts(
    base: Optional[Dict[str, Any]],
    extra: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    validate: Optional[bool] = None
    for scope in (base, extra):
        if not scope or not isinstance(scope, dict):
            continue
        for key, values in scope.items():
            if key == "validate":
                if isinstance(values, bool):
                    validate = values if validate is None else (validate and values)
                continue
            if not values:
                continue
            bucket = merged.setdefault(key, [])
            for item in values:
                if item not in bucket:
                    bucket.append(item)
    if validate is not None:
        merged["validate"] = validate
    return merged


def _config_to_dict(cfg: Any) -> Optional[Dict[str, Any]]:
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        return dict(cfg)
    if hasattr(cfg, "to_dict"):
        return dict(cfg.to_dict())
    return {
        key: getattr(cfg, key)
        for key in (
            "bits",
            "sym",
            "group_size",
            "ratio",
            "all_layers",
            "backup_precision",
            "dq_group_size",
            "ignored_scope",
            "sensitivity_metric",
            "scale_estimation",
            "gptq",
            "lora_correction",
            "quant_method",
            "dataset",
            "num_samples",
        )
        if hasattr(cfg, key) and getattr(cfg, key) is not None
    }


def resolve_qwen3_tts_component_quantization_configs(
    quantization_config: Any,
    available_components: Sequence[str],
    *,
    compress_subcode: bool = False,
    compress_embeddings: bool = False,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Resolve per-component weight-compression configs for Qwen3-TTS.

    Production defaults:
      - ``talker_model``: receives the requested quantization config (W4A16 ``int4_sym`` /
        ``group_size=128`` / ``dq_group_size=32`` when 4-bit) with fragile layers protected
        (``Gather``, ``codec_head``, ``lm_head``, embeddings, norms) unless ``all_layers=True``.
      - ``code_predictor_model`` / ``code_predictor_fused``: kept FP16 (``None``) by default to
        preserve fine acoustic detail across all 15 residual codebooks (opt-in via
        ``compress_subcode=True`` or explicit per-component ``quantization_configs``).
      - ``text_embeddings`` / ``talker_embeddings`` / ``code_predictor_embeddings``: kept FP16
        by default (opt-in via ``compress_embeddings=True`` or explicit per-component config).
      - ``speaker_encoder`` / ``codec_encoder`` / ``codec_decoder`` / ``codec_decoder_stream_*``:
        always kept FP16 (``None``).
    """
    per_component_map = None
    if hasattr(quantization_config, "quantization_configs") and isinstance(
        getattr(quantization_config, "quantization_configs"), dict
    ):
        per_component_map = quantization_config.quantization_configs
    elif isinstance(quantization_config, dict) and isinstance(quantization_config.get("quantization_configs"), dict):
        per_component_map = quantization_config["quantization_configs"]

    resolved: Dict[str, Optional[Dict[str, Any]]] = {}
    if per_component_map is not None:
        for component in available_components:
            if component in QWEN3_TTS_NEVER_COMPRESS_COMPONENTS or component.startswith("codec_decoder_stream_"):
                resolved[component] = None
                continue
            comp_cfg = _config_to_dict(per_component_map.get(component))
            if comp_cfg is not None and not comp_cfg.get("all_layers"):
                comp_cfg["ignored_scope"] = _merge_ignored_scope_dicts(
                    QWEN3_TTS_DEFAULT_IGNORED_SCOPE, comp_cfg.get("ignored_scope")
                )
            resolved[component] = comp_cfg
        return resolved

    base_cfg = _config_to_dict(quantization_config)
    if base_cfg is None:
        return dict.fromkeys(available_components, None)

    requested_bits = base_cfg.get("bits", 8)
    sym = bool(base_cfg.get("sym", False))

    for component in available_components:
        if component in QWEN3_TTS_NEVER_COMPRESS_COMPONENTS or component.startswith("codec_decoder_stream_"):
            resolved[component] = None
            continue
        if component == "talker_model":
            cfg = dict(base_cfg)
            if requested_bits == 4:
                cfg.setdefault("group_size", 128)
                cfg.setdefault("ratio", 1.0)
                if cfg.get("sym"):
                    cfg.setdefault("backup_precision", "int8_sym")
            if cfg.get("dq_group_size") is None and (requested_bits == 4 or sym):
                cfg["dq_group_size"] = 32
            if not cfg.get("all_layers"):
                cfg["ignored_scope"] = _merge_ignored_scope_dicts(
                    QWEN3_TTS_DEFAULT_IGNORED_SCOPE, cfg.get("ignored_scope")
                )
            resolved[component] = cfg
        elif component in ("code_predictor_model", "code_predictor_fused"):
            if compress_subcode:
                resolved[component] = {
                    "bits": 8,
                    "sym": True if requested_bits == 4 else sym,
                    "group_size": -1,
                    "ratio": 1.0,
                    "ignored_scope": dict(QWEN3_TTS_DEFAULT_IGNORED_SCOPE),
                }
            else:
                resolved[component] = None
        elif component in ("text_embeddings", "talker_embeddings", "code_predictor_embeddings"):
            if compress_embeddings:
                resolved[component] = {
                    "bits": 8,
                    "sym": sym,
                    "group_size": -1,
                    "ratio": 1.0,
                }
            else:
                resolved[component] = None
        else:
            resolved[component] = None

    return resolved


@dataclass(frozen=True)
class StreamDecoderSpec:
    """Static streaming codec decoder specification (left-context + emitted chunk frames)."""

    left_context_frames: int
    chunk_frames: int

    def __post_init__(self):
        if self.left_context_frames < 0:
            raise ValueError(f"left_context_frames must be >= 0, got {self.left_context_frames}")
        if self.chunk_frames <= 0:
            raise ValueError(f"chunk_frames must be > 0, got {self.chunk_frames}")

    @property
    def total_frames(self) -> int:
        return self.left_context_frames + self.chunk_frames

    @property
    def submodel_name(self) -> str:
        return f"codec_decoder_stream_c{self.left_context_frames}_t{self.chunk_frames}"

    @property
    def filename(self) -> str:
        return f"openvino_{self.submodel_name}.xml"


DEFAULT_STREAM_DECODER_SPECS: Tuple[StreamDecoderSpec, ...] = (
    StreamDecoderSpec(left_context_frames=0, chunk_frames=8),
    StreamDecoderSpec(left_context_frames=25, chunk_frames=12),
    StreamDecoderSpec(left_context_frames=25, chunk_frames=24),
)


def parse_stream_decoder_specs(raw: Any) -> List[StreamDecoderSpec]:
    """Parse ``stream_decoder_specs`` from ``model_kwargs``.

    Accepts:
      - ``None`` / ``False`` / ``""`` -> ``[]``
      - ``True`` / ``"default"`` -> ``[c0_t8, c25_t12, c25_t24]``
      - Comma-separated string e.g. ``"c0_t8,c25_t12,c25_t24"``
      - Sequence of strings (``"c25_t12"``), dicts (``{"left_context_frames": 25, "chunk_frames": 12}``),
        2-tuples ``(left_context, chunk_frames)``, or :class:`StreamDecoderSpec` instances.
    """
    if raw is None or raw is False or raw == "":
        return []
    if raw is True:
        return list(DEFAULT_STREAM_DECODER_SPECS)
    if isinstance(raw, str):
        stripped = raw.strip().lower()
        if stripped in ("false", "0", "off", "no", "none", ""):
            return []
        if stripped in ("true", "1", "on", "default"):
            return list(DEFAULT_STREAM_DECODER_SPECS)
        items: Sequence[Any] = [part.strip() for part in stripped.split(",") if part.strip()]
    elif isinstance(raw, StreamDecoderSpec):
        items = [raw]
    elif isinstance(raw, Iterable):
        items = list(raw)
    else:
        raise ValueError(f"Unsupported stream_decoder_specs value: {raw!r}")

    specs: List[StreamDecoderSpec] = []
    seen = set()
    for item in items:
        if isinstance(item, StreamDecoderSpec):
            spec = item
        elif isinstance(item, str):
            match = _STREAM_SPEC_RE.fullmatch(item.strip().lower())
            if not match:
                raise ValueError(f"Invalid stream decoder spec {item!r}; expected 'c<left_context>_t<chunk_frames>'")
            spec = StreamDecoderSpec(left_context_frames=int(match.group(1)), chunk_frames=int(match.group(2)))
        elif isinstance(item, dict):
            left_ctx = item.get("left_context_frames", item.get("left_context", 0))
            chunk = item.get("chunk_frames", item.get("chunk"))
            if chunk is None:
                raise ValueError(f"Stream decoder spec dict missing 'chunk_frames': {item!r}")
            spec = StreamDecoderSpec(left_context_frames=int(left_ctx), chunk_frames=int(chunk))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            spec = StreamDecoderSpec(left_context_frames=int(item[0]), chunk_frames=int(item[1]))
        else:
            raise ValueError(f"Unsupported stream decoder spec item: {item!r}")
        key = (spec.left_context_frames, spec.chunk_frames)
        if key not in seen:
            seen.add(key)
            specs.append(spec)
    return specs


def run_static_stream_codec_decoder(
    decoder_fn,
    audio_codes: torch.Tensor,
    left_context_frames: int,
    decode_upsample_rate: int,
) -> torch.Tensor:
    """Run a channel-first ``[B, Q, T]`` codec decoder and trim baked left-context samples.

    Returns ``[B, 1, chunk_frames * decode_upsample_rate]`` float32 waveform.
    """
    codes = torch.clamp(audio_codes, min=0)
    waveform = decoder_fn(codes)
    if waveform.ndim == 2:
        waveform = waveform.unsqueeze(1)
    left_samples = int(left_context_frames) * int(decode_upsample_rate)
    if left_samples > 0:
        waveform = waveform[:, :, left_samples:]
    return waveform


def build_qwen3_tts_openvino_config_metadata(
    stream_specs: Sequence[StreamDecoderSpec],
    decode_upsample_rate: int = 1920,
    fused_subcode_mode: Optional[str] = None,
    fused_subcode_top_k: int = 50,
) -> Dict[str, Any]:
    """Build Qwen3-TTS export metadata for ``openvino_config.json`` (consumed by ``openvino.genai``)."""
    metadata: Dict[str, Any] = {}
    if stream_specs:
        metadata["streaming_codec_decoders"] = {
            "input_layout": "BQT",
            "input_shape": "static",
            "decode_upsample_rate": int(decode_upsample_rate),
            "graphs": [
                {
                    "file": spec.filename,
                    "left_context_frames": spec.left_context_frames,
                    "chunk_frames": spec.chunk_frames,
                    "total_frames": spec.total_frames,
                }
                for spec in stream_specs
            ],
        }
    if fused_subcode_mode is not None:
        metadata["code_predictor_fused"] = {
            "file": "openvino_code_predictor_fused.xml",
            "mode": str(fused_subcode_mode),
            "top_k": int(fused_subcode_top_k),
            "has_tts_pad_embed_input": True,
        }
    return metadata


def write_qwen3_tts_openvino_config(
    output_dir: Path,
    metadata: Dict[str, Any],
    dtype: Optional[str] = None,
) -> Optional[Path]:
    """Merge Qwen3-TTS metadata into ``output_dir / 'openvino_config.json'`` without clobbering existing keys."""
    if not metadata:
        return None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "openvino_config.json"
    existing: Dict[str, Any] = {}
    if config_path.is_file():
        try:
            existing = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    if dtype is not None and "dtype" not in existing:
        existing["dtype"] = dtype
    existing.update(metadata)
    config_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return config_path


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def build_subcode_causal_mask(
    cache_position: torch.Tensor, query_len: int, max_sub_len: int, dtype: torch.dtype
) -> torch.Tensor:
    columns = torch.arange(max_sub_len, device=cache_position.device, dtype=cache_position.dtype)
    allowed = columns.view(1, -1) <= cache_position.view(-1, 1)
    mask = torch.where(
        allowed,
        torch.zeros((), dtype=dtype, device=cache_position.device),
        torch.full((), QWEN3_TTS_NEG_INF, dtype=dtype, device=cache_position.device),
    )
    return mask.view(1, 1, query_len, max_sub_len)


def run_subcode_attention(
    layer,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    past_key: torch.Tensor,
    past_value: torch.Tensor,
    cache_position: torch.Tensor,
):
    attn = layer.self_attn
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)

    query_states = attn.q_proj(hidden_states).view(hidden_shape)
    if getattr(attn, "q_norm", None) is not None:
        query_states = attn.q_norm(query_states)
    query_states = query_states.transpose(1, 2)

    key_states = attn.k_proj(hidden_states).view(hidden_shape)
    if getattr(attn, "k_norm", None) is not None:
        key_states = attn.k_norm(key_states)
    key_states = key_states.transpose(1, 2)

    value_states = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    scatter_index = cache_position.view(1, 1, -1, 1).expand(
        key_states.shape[0],
        key_states.shape[1],
        key_states.shape[2],
        key_states.shape[3],
    )
    full_key = past_key.scatter(2, scatter_index, key_states)
    full_value = past_value.scatter(2, scatter_index, value_states)

    num_kv_groups = getattr(attn, "num_key_value_groups", query_states.shape[1] // full_key.shape[1])
    key_for_attn = repeat_kv(full_key, num_kv_groups)
    value_for_attn = repeat_kv(full_value, num_kv_groups)

    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query_states,
        key_for_attn,
        value_for_attn,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
        scale=getattr(attn, "scaling", attn.head_dim**-0.5),
    )
    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    return attn.o_proj(attn_output), full_key, full_value


def run_subcode_predictor_step(
    code_predictor,
    inputs_embeds: torch.Tensor,
    cache_position: torch.Tensor,
    past_key_values: list[torch.Tensor],
    max_sub_len: int,
):
    predictor_model = code_predictor.model
    hidden_states = code_predictor.small_to_mtp_projection(inputs_embeds)
    position_ids = cache_position.view(1, -1)
    position_embeddings = predictor_model.rotary_emb(hidden_states, position_ids)
    attention_mask = build_subcode_causal_mask(cache_position, hidden_states.shape[1], max_sub_len, hidden_states.dtype)
    present_key_values = []

    for layer_index, decoder_layer in enumerate(predictor_model.layers):
        past_key = past_key_values[layer_index * 2]
        past_value = past_key_values[layer_index * 2 + 1]

        residual = hidden_states
        normed = decoder_layer.input_layernorm(hidden_states)
        attn_output, present_key, present_value = run_subcode_attention(
            decoder_layer,
            normed,
            attention_mask,
            position_embeddings,
            past_key,
            past_value,
            cache_position,
        )
        hidden_states = residual + attn_output

        residual = hidden_states
        hidden_states = decoder_layer.post_attention_layernorm(hidden_states)
        hidden_states = residual + decoder_layer.mlp(hidden_states)
        present_key_values.extend([present_key, present_value])

    return predictor_model.norm(hidden_states), present_key_values


def sample_subcode_gumbel_topk(
    logits: torch.Tensor,
    uniform_noise: torch.Tensor,
    temperature: torch.Tensor,
    top_k: int,
    vocab_size: int,
) -> torch.Tensor:
    scores = logits.to(torch.float32)
    temp_raw = temperature.reshape(()).to(torch.float32)
    is_greedy = temp_raw <= 0.0
    safe_temp = torch.where(is_greedy, torch.ones_like(temp_raw), torch.clamp(temp_raw, min=1.0e-4))
    scores = scores / safe_temp
    effective_top_k = max(1, min(int(top_k), int(vocab_size)))
    if effective_top_k < int(vocab_size):
        top_values = torch.topk(scores, effective_top_k, dim=-1).values
        threshold = top_values[:, -1:].contiguous()
        scores = torch.where(scores < threshold, torch.full_like(scores, QWEN3_TTS_NEG_INF), scores)
    noise = torch.clamp(uniform_noise.to(torch.float32), min=1.0e-6, max=0.999999)
    gumbel = -torch.log(-torch.log(noise))
    gumbel = torch.where(is_greedy, torch.zeros_like(gumbel), gumbel)
    return torch.argmax(scores + gumbel, dim=-1, keepdim=True).to(torch.long)


def run_fused_subcode_loop(
    talker,
    past_hidden: torch.Tensor,
    first_code: torch.Tensor,
    tts_pad_embed: torch.Tensor,
    uniform_noise: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
    top_k: int = 50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run all residual code-predictor depths inside one traceable graph.

    Returns ``(codes [B, num_code_groups], next_embed [B, 1, talker_hidden_size])`` where
    ``next_embed = sum_embed + tts_pad_embed``.
    """
    first_embedding = talker.get_input_embeddings()
    code_predictor = talker.code_predictor
    predictor_model = code_predictor.model
    predictor_cfg = predictor_model.config
    lm_head = code_predictor.lm_head
    sub_embeddings = code_predictor.get_input_embeddings()

    num_sub_groups = len(lm_head)
    max_sub_len = num_sub_groups + 2
    kv_heads = predictor_cfg.num_key_value_heads
    head_dim = getattr(predictor_cfg, "head_dim", predictor_cfg.hidden_size // predictor_cfg.num_attention_heads)
    vocab_size = int(predictor_cfg.vocab_size)

    first_embed = first_embedding(first_code).to(past_hidden.dtype)
    zero_cache = (
        past_hidden.new_zeros((1, 1, 1, 1)).expand(past_hidden.shape[0], kv_heads, max_sub_len, head_dim).clone()
    )
    past_key_values = [zero_cache for _ in range(len(predictor_model.layers) * 2)]

    hidden_states, past_key_values = run_subcode_predictor_step(
        code_predictor,
        torch.cat([past_hidden, first_embed], dim=1),
        torch.arange(2, dtype=torch.long, device=past_hidden.device),
        past_key_values,
        max_sub_len,
    )

    sub_codes = []
    sub_embeds = []
    logits = lm_head[0](hidden_states[:, -1:, :])[:, -1, :]

    for index in range(num_sub_groups):
        if uniform_noise is not None and temperature is not None:
            next_code = sample_subcode_gumbel_topk(logits, uniform_noise[:, index, :], temperature, top_k, vocab_size)
        else:
            next_code = torch.argmax(logits.to(torch.float32), dim=-1, keepdim=True).to(torch.long)
        sub_codes.append(next_code)
        next_embed_step = sub_embeddings[index](next_code).to(past_hidden.dtype)
        sub_embeds.append(next_embed_step)
        if index + 1 < num_sub_groups:
            hidden_states, past_key_values = run_subcode_predictor_step(
                code_predictor,
                next_embed_step,
                torch.tensor([index + 2], dtype=torch.long, device=past_hidden.device),
                past_key_values,
                max_sub_len,
            )
            logits = lm_head[index + 1](hidden_states[:, -1:, :])[:, -1, :]

    codes = torch.cat([first_code] + sub_codes, dim=1)
    sum_embed = torch.cat([first_embed] + sub_embeds, dim=1).sum(1, keepdim=True)
    next_embed = sum_embed + tts_pad_embed
    return codes, next_embed
