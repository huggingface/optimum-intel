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

# Conversion rule for the `RecurrentAttentionCellOp` operation in a Torch graph.
# The `RecurrentAttentionCellOp` appears in the Torch graph as a result of replacing
# the `torch.nn.Module` block `RecurrentAttentionCell` via a registered
# `ModuleExtension` for `RecurrentAttentionCell` in the OpenVINO PyTorch frontend.
import functools
import itertools
from typing import Sequence, Tuple

import numpy as np
import torch

import openvino as ov
import openvino.opset14 as ops


def convert_recurrent_attention_cell(context):
    query = context.get_input(0)
    key = context.get_input(1)
    value = context.get_input(2)
    g = context.get_input(3)
    beta = context.get_input(4)
    last_recurrent_state_old = context.get_input(5)

    value_shape = ops.shape_of(value)
    const_zero = ops.constant(0, dtype=np.float32)
    core_attn_out = ops.broadcast(const_zero, value_shape)
    const_two_out = ops.constant(2, dtype=np.int32)
    const_zero_out = ops.constant(0, dtype=np.int32)
    seq_len = ops.gather(value_shape, const_two_out, const_zero_out)

    timestep_param = ops.parameter([], np.int32, "timestep")
    q_t_param = ops.parameter([-1, -1, 1, -1], np.float32, "q_t")
    k_t_param = ops.parameter([-1, -1, 1, -1], np.float32, "k_t")
    v_t_param = ops.parameter([-1, -1, 1, -1], np.float32, "v_t")
    g_t_param = ops.parameter([-1, -1, 1], np.float32, "g_t")
    beta_t_param = ops.parameter([-1, -1, 1], np.float32, "beta_t")
    last_recurrent_state_t = ops.parameter([-1, -1, -1, -1], np.float32, "last_recurrent_state_t")
    core_attn_out_t = ops.parameter([-1, -1, -1, -1], np.float32, "core_attn_out_t")

    const_two = ops.constant(2, dtype=np.int32)
    q_t = ops.squeeze(q_t_param, const_two)
    k_t = ops.squeeze(k_t_param, const_two)
    v_t = ops.squeeze(v_t_param, const_two)
    const_minus_one = ops.constant(-1, dtype=np.int32)
    g_t = ops.unsqueeze(ops.exp(g_t_param), const_minus_one)
    beta_t = beta_t_param

    last_recurrent_state_in = ops.multiply(last_recurrent_state_t, g_t)
    const_minus_two = ops.constant(-2, dtype=np.int32)
    kv_mem = ops.multiply(last_recurrent_state_in, ops.unsqueeze(k_t, const_minus_one))
    kv_mem = ops.reduce_sum(kv_mem, const_minus_two, False)
    delta = ops.multiply(ops.subtract(v_t, kv_mem), beta_t)
    last_recurrent_state_delta = ops.multiply(
        ops.unsqueeze(k_t, const_minus_one), ops.unsqueeze(delta, const_minus_two)
    )
    last_recurrent_state_in = ops.add(last_recurrent_state_in, last_recurrent_state_delta)
    core_attn_update = ops.multiply(last_recurrent_state_in, ops.unsqueeze(q_t, const_minus_one))
    core_attn_update = ops.reduce_sum(core_attn_update, const_minus_two, True)
    const_zero = ops.constant(0, dtype=np.int32)
    timestep = ops.unsqueeze(timestep_param, const_zero)

    core_attn_out_res = ops.scatter_update(core_attn_out_t, timestep, core_attn_update, const_two)
    last_recurrent_state_res = last_recurrent_state_in

    body_cond = ops.constant([True], dtype=bool)

    body_model = ov.Model(
        [body_cond, last_recurrent_state_res, core_attn_out_res],
        [
            timestep_param,
            q_t_param,
            k_t_param,
            v_t_param,
            g_t_param,
            beta_t_param,
            last_recurrent_state_t,
            core_attn_out_t,
        ],
        "body_model",
    )

    seq_len = ops.convert(seq_len, "i32")
    loop = ops.loop(seq_len, ops.constant(True, dtype="bool"))
    loop.set_function(body_model)

    loop.set_sliced_input(q_t_param, query, 0, 1, 1, -1, 2)
    loop.set_sliced_input(k_t_param, key, 0, 1, 1, -1, 2)
    loop.set_sliced_input(v_t_param, value, 0, 1, 1, -1, 2)
    loop.set_sliced_input(g_t_param, g, 0, 1, 1, -1, 2)
    loop.set_sliced_input(beta_t_param, beta, 0, 1, 1, -1, 2)
    loop.set_merged_input(last_recurrent_state_t, last_recurrent_state_old, last_recurrent_state_res.output(0))
    loop.set_merged_input(core_attn_out_t, core_attn_out.output(0), core_attn_out_res.output(0))
    loop.set_special_body_ports([0, 0])

    core_attn_out_new = loop.get_iter_value(core_attn_out_res.output(0), -1)
    last_recurrent_state_new = loop.get_iter_value(last_recurrent_state_res.output(0), -1)

    flatten_shape = ops.constant([-1], dtype=np.int32)
    core_attn_out_new = ops.reshape(core_attn_out_new, flatten_shape, False)
    last_recurrent_state_new = ops.reshape(last_recurrent_state_new, flatten_shape, False)

    final_output = ops.concat([core_attn_out_new, last_recurrent_state_new], 0)

    return [final_output.output(0)]


# Conversion rule for the `SelectiveSSMRecurrentCellOp` operation in a Torch graph.
#
# This generalizes the recurrent-cell-to-`ov::Loop` approach (originally introduced for the
# GatedDeltaNet block, see `convert_recurrent_attention_cell` above) to the Mamba2 selective
# state-space recurrence used by hybrid Mamba2 models such as GraniteMoeHybrid (Granite-4.0).
#
# The Mamba2 single-step recurrence follows the standard Mamba-2 discretization:
#       state_t = state_{t-1} * dA_t + dBx_t             # [B, H, P, N]
#       y_t     = reduce_sum(state_t * C_t, axis=N)       # [B, H, P]
#
# All the heavy discretization tensors are computed vectorized over the whole sequence BEFORE
# the loop, so the loop body stays as simple as possible. This mirrors the torch reference:
#       dA  = exp(A * dt).reshape(B, T, H, 1, 1)                 # [B, T, H, 1, 1]
#       dB  = dt.reshape(B, T, H, 1) * B                         # [B, T, H, N]
#       dBx = dB.reshape(B, T, H, 1, N) * x.reshape(B, T, H, P, 1)  # [B, T, H, P, N]
#       C   = C.reshape(B, T, H, 1, N)                          # [B, T, H, 1, N]
# The loop then simply slices dA/dBx/C along dim 1 (T) and runs the two-line recurrence.
# Inputs are in [B, T, H, ...] layout; the skip connection `x_t * D` does not depend on the
# recurrent state and is added outside.
#
# The `SelectiveSSMRecurrentCellOp` appears in the Torch graph as a result of replacing the
# `SelectiveSSMRecurrentCell` `torch.nn.Module` via a registered `ModuleExtension` in the OpenVINO
# PyTorch frontend; OpenVINO then applies this conversion rule to the resulting operation.
def convert_recurrent_selective_ssm_cell(context):
    # Inputs match the forward signature of `SelectiveSSMRecurrentCell`:
    #   A          [H]          — negative log-decay rates
    #   dt         [B, T, H]   — time steps
    #   B          [B, T, G, N] — input matrix (G groups, expanded to H before the loop)
    #   x          [B, T, H, P] — input hidden states
    #   C          [B, T, G, N] — output matrix (G groups, expanded to H before the loop)
    #   recurrent_state [B, H, P, N] — initial recurrent state
    A = context.get_input(0)  # [H]
    dt = context.get_input(1)  # [B, T, H]
    B = context.get_input(2)  # [B, T, G, N]
    x = context.get_input(3)  # [B, T, H, P]
    C = context.get_input(4)  # [B, T, G, N]
    recurrent_state = context.get_input(5)  # [B, H, P, N]

    const_zero_axis = ops.constant(0, dtype=np.int32)
    const_one = ops.constant(1, dtype=np.int32)
    const_minus_one = ops.constant(-1, dtype=np.int32)
    const_minus_two = ops.constant(-2, dtype=np.int32)

    # Compute heads_per_group = H / G from the shapes of dt and B.
    dt_shape = ops.shape_of(dt)
    B_shape = ops.shape_of(B)
    const_two = ops.constant(2, dtype=np.int32)
    num_heads = ops.gather(dt_shape, const_two, const_zero_axis)  # H
    num_groups = ops.gather(B_shape, const_two, const_zero_axis)  # G
    heads_per_group = ops.convert(ops.divide(num_heads, num_groups), "i64")

    # Expand grouped B/C from [B, T, G, N] → [B, T, H, N] via repeat_interleave along dim 2:
    # reshape to [B, T, G, 1, N] → tile [1, 1, 1, heads_per_group, 1] → reshape [B, T, H, N]
    B_5d = ops.unsqueeze(B, ops.constant(3, dtype=np.int32))  # [B, T, G, 1, N]
    C_5d = ops.unsqueeze(C, ops.constant(3, dtype=np.int32))  # [B, T, G, 1, N]
    tile_shape = ops.concat(
        [
            ops.constant([1, 1, 1], dtype=np.int64),
            ops.unsqueeze(heads_per_group, const_zero_axis),
            ops.constant([1], dtype=np.int64),
        ],
        0,
    )
    B_tiled = ops.tile(B_5d, tile_shape)  # [B, T, G, H/G, N]
    C_tiled = ops.tile(C_5d, tile_shape)  # [B, T, G, H/G, N]

    # Reshape [B, T, G, H/G, N] → [B, T, H, N]
    x_shape = ops.shape_of(x)
    N = ops.gather(B_shape, ops.constant(3, dtype=np.int32), const_zero_axis)
    BC_shape = ops.concat([ops.constant([0, 0, -1], dtype=np.int64), ops.unsqueeze(N, const_zero_axis)], 0)
    B = ops.reshape(B_tiled, BC_shape, True)  # [B, T, H, N]
    C = ops.reshape(C_tiled, BC_shape, True)  # [B, T, H, N]

    # Vectorized discretization over the whole sequence, before the loop (mirrors torch):
    #   dA  = exp(A * dt).reshape(B, T, H, 1, 1)
    #   dB  = dt.reshape(B, T, H, 1) * B
    #   dBx = dB.reshape(B, T, H, 1, N) * x.reshape(B, T, H, P, 1)  → [B, T, H, P, N]
    #   C   = C.reshape(B, T, H, 1, N)
    dA = ops.exp(ops.multiply(A, dt))  # [B, T, H]
    dA = ops.reshape(dA, ops.constant([0, 0, 0, 1, 1], dtype=np.int64), True)  # [B, T, H, 1, 1]
    dB = ops.multiply(ops.unsqueeze(dt, const_minus_one), B)  # [B, T, H, N]
    dBx = ops.multiply(
        ops.unsqueeze(dB, const_minus_two),  # [B, T, H, 1, N]
        ops.unsqueeze(x, const_minus_one),  # [B, T, H, P, 1]
    )  # [B, T, H, P, N]
    C = ops.unsqueeze(C, const_minus_two)  # [B, T, H, 1, N]

    # Build the zero-initialized output accumulator with shape [B, T, H, P].
    const_zero_f32 = ops.constant(0, dtype=np.float32)
    output = ops.broadcast(const_zero_f32, x_shape)

    # Trip count for the loop equals the sequence length (dim 1 of x).
    seq_len = ops.gather(x_shape, const_one, const_zero_axis)
    seq_len = ops.convert(seq_len, "i32")

    # Body parameters (one timestep slice each along dim 1). All tensors are already discretized.
    timestep_param = ops.parameter([], np.int32, "timestep")
    dA_t_param = ops.parameter([-1, 1, -1, 1, 1], np.float32, "dA_t")  # [B, 1, H, 1, 1]
    dBx_t_param = ops.parameter([-1, 1, -1, -1, -1], np.float32, "dBx_t")  # [B, 1, H, P, N]
    C_t_param = ops.parameter([-1, 1, -1, 1, -1], np.float32, "C_t")  # [B, 1, H, 1, N]
    recurrent_state_t = ops.parameter([-1, -1, -1, -1], np.float32, "recurrent_state_t")  # [B, H, P, N]
    output_t = ops.parameter([-1, -1, -1, -1], np.float32, "output_t")  # [B, T, H, P]

    # Drop the singleton sequence dimension introduced by slicing.
    dA_t = ops.squeeze(dA_t_param, const_one)  # [B, H, 1, 1]
    dBx_t = ops.squeeze(dBx_t_param, const_one)  # [B, H, P, N]
    C_t = ops.squeeze(C_t_param, const_one)  # [B, H, 1, N]

    # output_recurrent_state = output_recurrent_state * dA[:, t] + dBx[:, t]
    recurrent_state_new = ops.add(ops.multiply(recurrent_state_t, dA_t), dBx_t)  # [B, H, P, N]

    # output[:, t] = (output_recurrent_state * C[:, t]).sum(dim=-1)
    y_t = ops.reduce_sum(ops.multiply(recurrent_state_new, C_t), const_minus_one, False)  # [B, H, P]
    y_t = ops.unsqueeze(y_t, const_one)  # [B, 1, H, P]

    timestep = ops.unsqueeze(timestep_param, const_zero_axis)
    output_res = ops.scatter_update(output_t, timestep, y_t, const_one)
    recurrent_state_res = recurrent_state_new

    body_cond = ops.constant([True], dtype=bool)
    body_model = ov.Model(
        [body_cond, recurrent_state_res, output_res],
        [
            timestep_param,
            dA_t_param,
            dBx_t_param,
            C_t_param,
            recurrent_state_t,
            output_t,
        ],
        "selective_ssm_body_model",
    )

    loop = ops.loop(seq_len, ops.constant(True, dtype="bool"))
    loop.set_function(body_model)

    loop.set_sliced_input(dA_t_param, dA.output(0), 0, 1, 1, -1, 1)
    loop.set_sliced_input(dBx_t_param, dBx.output(0), 0, 1, 1, -1, 1)
    loop.set_sliced_input(C_t_param, C.output(0), 0, 1, 1, -1, 1)
    loop.set_merged_input(recurrent_state_t, recurrent_state, recurrent_state_res.output(0))
    loop.set_merged_input(output_t, output.output(0), output_res.output(0))
    loop.set_special_body_ports([0, 0])

    output_new = loop.get_iter_value(output_res.output(0), -1)
    output_recurrent_state_new = loop.get_iter_value(recurrent_state_res.output(0), -1)

    flatten_shape = ops.constant([-1], dtype=np.int32)
    output_new = ops.reshape(output_new, flatten_shape, False)
    output_recurrent_state_new = ops.reshape(output_recurrent_state_new, flatten_shape, False)

    final_output = ops.concat([output_new, output_recurrent_state_new], 0)

    return [final_output.output(0)]


# ----------------------------------------------------------------------------------------------------------------------
# Qwen Sparse Attention (QSA) and n-gram hashing operations.
#
# The torch.nn.Module classes below stand for the OpenVINO operations QSAPrepare-17, SparseAttentionIndexer-17 and
# SparseAttention-17 (docs/articles_en/documentation/openvino-ir-format/operation-sets/operation-specs/sequence in the
# OpenVINO repository). Each module:
#   * keeps the operation attributes as Python attributes,
#   * returns a placeholder of the right shape and type from `forward` (only called while the model is traced),
#   * provides `openvino_extensions()` that returns the `ModuleExtension` replacing the module by a single operation
#     in the traced graph and the `ConversionExtension` that converts this operation with the attributes of the
#     module instance into the public operation of `openvino.opset17` (OpenVINO nightly).
#
# The OpenVINO PyTorch frontend supports a single output per ModuleExtension, so the operations with several outputs
# (QSAPrepare, SparseAttentionIndexer) return them packed into one tensor; `unpack()` restores the outputs of the spec
# through `PackedOutput` modules, whose conversion returns the outputs of the operation itself: the packing does not
# appear in the converted graph, and the public operations stay directly connected.
# ----------------------------------------------------------------------------------------------------------------------


def _const_i64(value):
    return ops.constant(np.array(value, dtype=np.int64))


def _qsa_op(name: str):
    """The QSA operation `openvino.opset17.<name>`."""
    try:
        import openvino.opset17 as opset17

        return getattr(opset17, name)
    except (ImportError, AttributeError):
        raise RuntimeError(
            f"Qwen Sparse Attention needs the `{name}` operation of the OpenVINO opset17, which OpenVINO {ov.__version__} "
            "does not have. Please install OpenVINO nightly: pip install --pre -U openvino openvino-tokenizers "
            "--extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly"
        )


# outputs of the operations packed by `_pack_outputs`, by the id kept in the rt_info of the packing Concat
_PACKED_OUTPUTS = {}
_PACKED_OUTPUTS_KEY = "optimum_packed_outputs"
_packed_outputs_ids = itertools.count()


def _pack_outputs(outputs, like):
    """
    Packs the outputs of an operation into one 1D tensor of the type of `like`, the single output of a ModuleExtension,
    and remembers them: the conversion of `PackedOutput` returns them directly, so the packing Concat is left without
    consumers and is not a part of the converted model.
    """
    flat = _const_i64([-1])
    pack = ops.concat([ops.reshape(ops.convert_like(output, like), flat, False) for output in outputs], 0)
    key = next(_packed_outputs_ids)
    pack.get_rt_info()[_PACKED_OUTPUTS_KEY] = key
    _PACKED_OUTPUTS[key] = [output.output(0) if isinstance(output, ov.Node) else output for output in outputs]
    return pack.output(0)


class _OVOperationModule(torch.nn.Module):
    """
    Base class of the modules that are replaced by a single OpenVINO operation at conversion. The `forward` of the QSA
    operations is only called while tracing and returns zeros of the shape and type of the output.
    """

    _OP_TYPE = None
    _instance_counter = itertools.count()

    def __init__(self):
        super().__init__()
        self._op_name = f"{self._OP_TYPE}Op{next(_OVOperationModule._instance_counter)}"

    def _conversion_attributes(self) -> dict:
        raise NotImplementedError

    @staticmethod
    def _convert(context, **attributes):
        raise NotImplementedError

    def openvino_extensions(self) -> Tuple["ModuleExtension", "ConversionExtension"]:  # noqa: F821
        from openvino.frontend.pytorch import ConversionExtension, ModuleExtension

        convert_fn = functools.partial(self._convert, **self._conversion_attributes())
        return ModuleExtension(self, self._op_name), ConversionExtension(self._op_name, convert_fn)


class PackedOutput(_OVOperationModule):
    """
    Output `index` of an operation module whose outputs are packed into one tensor (see `_pack_outputs`). While traced,
    it is the slice of the packed tensor given by `references`, tensors with the shapes of all the packed outputs in
    the order of the packing (only tensors: ints derived from traced shapes cannot be passed to a ModuleExtension);
    its conversion returns the output of the operation itself, so the references end up unused.
    """

    _OP_TYPE = "PackedOutput"

    def __init__(self, index: int):
        super().__init__()
        self.index = index

    def forward(self, packed, *references):
        start = sum(reference.numel() for reference in references[: self.index])
        reference = references[self.index]
        return packed[start : start + reference.numel()].reshape(reference.shape)

    def _conversion_attributes(self):
        return {"index": self.index}

    @staticmethod
    def _convert(context, index):
        pack = context.get_input(0).get_node()
        key = pack.get_rt_info()[_PACKED_OUTPUTS_KEY].astype(int)
        return [_PACKED_OUTPUTS[key][index]]


def _unpack_outputs(selectors, packed, references):
    """The outputs packed in this order into `packed`, shaped like the tensors `references`."""
    return [selector(packed, *references) for selector in selectors]


class QSAPrepare(_OVOperationModule):
    """
    The QSAPrepare operation: one block index key per complete block of `key_block_size` raw index keys,
    obtained by mean-pooling (f32), RMS normalization with `k_norm_weight` and rotate-half RoPE at the first token
    of the block. It takes the raw index keys and the RoPE of the new tokens only: the keys of the blocks computed by
    the previous calls come from `past_block_index_keys`, and the raw keys and the RoPE row of the past tokens of the
    incomplete block from `past_incomplete_raw_keys` / `past_incomplete_rope`; only the blocks completed by the new
    tokens are computed.

    Batches with padding: sequence `n` has `key_length[n]` valid key tokens, past and current, the last ones of its
    positions (left padding); `max(0, key_length[n] - L)` of them come from the previous calls. Its blocks start at its
    first valid token; the rows after its last complete block are zero.

    Inputs: raw_index_keys [N, L, Di], past_block_index_keys [N, Bp, Di], key_length [N], rope_cos [N, L, Dr],
            rope_sin [N, L, Dr], k_norm_weight [Di], past_incomplete_raw_keys [N, key_block_size - 1, Di],
            past_incomplete_rope [N, 2 * Dr].
    Outputs: block_index_keys [N, B, Di] (B = max(key_length // key_block_size)), incomplete_raw_keys
             [N, key_block_size - 1, Di], incomplete_rope [N, 2 * Dr], returned packed, see `unpack()`.
    An empty `k_norm_weight` disables the normalization, empty `rope_cos` / `rope_sin` / `past_incomplete_rope`
    disable the rotation.
    """

    _OP_TYPE = "QSAPrepare"

    def __init__(self, key_block_size: int, epsilon: float = 1e-6):
        super().__init__()
        if key_block_size < 2:
            raise ValueError("QSAPrepare needs key_block_size >= 2: with single-token blocks no block key is pooled")
        self.key_block_size = key_block_size
        self.epsilon = epsilon
        # packed order: incomplete_raw_keys, incomplete_rope, block_index_keys
        self.packed_outputs = torch.nn.ModuleList([PackedOutput(index) for index in range(3)])

    def unpack(self, packed: torch.Tensor, raw_index_keys: torch.Tensor, rope_cos: torch.Tensor):
        batch_size, _, head_dim = raw_index_keys.shape
        rope_size = 2 * rope_cos.shape[-1] if rope_cos.numel() > 0 else 0
        num_keys, num_rope = batch_size * (self.key_block_size - 1) * head_dim, batch_size * rope_size
        num_blocks = (packed.shape[0] - num_keys - num_rope) // (batch_size * head_dim)
        references = [
            raw_index_keys.new_zeros(batch_size, self.key_block_size - 1, head_dim),
            raw_index_keys.new_zeros(batch_size, rope_size),
            raw_index_keys.new_zeros(batch_size, num_blocks, head_dim),
        ]
        incomplete_raw_keys, incomplete_rope, block_index_keys = _unpack_outputs(
            self.packed_outputs, packed, references
        )
        return block_index_keys, incomplete_raw_keys, incomplete_rope

    def forward(
        self,
        raw_index_keys,
        past_block_index_keys,
        key_length,
        rope_cos,
        rope_sin,
        k_norm_weight,
        past_incomplete_raw_keys,
        past_incomplete_rope,
    ):
        batch_size, _, head_dim = raw_index_keys.shape
        rope_size = 2 * rope_cos.shape[-1] if rope_cos.numel() > 0 else 0
        num_blocks = int(key_length.max()) // self.key_block_size
        num_rows = self.key_block_size - 1 + num_blocks
        return raw_index_keys.new_zeros(batch_size * (num_rows * head_dim + rope_size))

    def _conversion_attributes(self):
        return {"key_block_size": self.key_block_size, "epsilon": self.epsilon}

    @staticmethod
    def _convert(context, key_block_size, epsilon):
        node = _qsa_op("qsa_prepare")(
            *[context.get_input(i) for i in range(8)], key_block_size=key_block_size, epsilon=epsilon
        )
        return [_pack_outputs([node.output(1), node.output(2), node.output(0)], context.get_input(0))]


class SparseAttentionIndexer(_OVOperationModule):
    """
    The SparseAttentionIndexer operation: for every query token at the position `p = key_length[n] - L + l` of its
    sequence scores the `(p + 1) // key_block_size` complete key blocks of the sequence with
    `sum_h w[h] * ReLU(q[h] . k)` over the index query heads of every selection head and selects the
    `token_budget // key_block_size` best ones (stable top-k: equal scores -> smaller block index first). A padding
    query (`p < 0`) selects no blocks.

    Inputs: index_query [N, Hi, L, Di], block_index_keys [N, B, Di], key_length [N] (or [1]),
            index_weights [N, L, Hi] (optional).
    Outputs: block_indices [N, Hs, L, KB] of int32 (padded with -1) and block_count [N, Hs, L] of int32, returned
             packed, see `unpack()`.
    """

    _OP_TYPE = "SparseAttentionIndexer"

    def __init__(
        self,
        key_block_size: int,
        token_budget: int,
        num_selection_heads: int = 1,
    ):
        super().__init__()
        self.key_block_size = key_block_size
        self.token_budget = token_budget
        self.num_selection_heads = num_selection_heads
        # packed order: block_indices, block_count
        self.packed_outputs = torch.nn.ModuleList([PackedOutput(index) for index in range(2)])

    @property
    def block_topk(self):
        return self.token_budget // self.key_block_size

    def unpack(self, packed: torch.Tensor, index_query: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, query_length, _ = index_query.shape
        shape = (batch_size, self.num_selection_heads, query_length)
        references = [packed.new_zeros(*shape, self.block_topk), packed.new_zeros(*shape)]
        block_indices, block_count = _unpack_outputs(self.packed_outputs, packed, references)
        return block_indices, block_count

    def forward(self, index_query, block_index_keys, key_length, index_weights=None):
        batch_size, _, query_length, _ = index_query.shape
        size = batch_size * self.num_selection_heads * query_length * (self.block_topk + 1)
        return torch.zeros(size, dtype=torch.int32)

    def _conversion_attributes(self):
        return {
            "key_block_size": self.key_block_size,
            "token_budget": self.token_budget,
            "num_selection_heads": self.num_selection_heads,
        }

    @staticmethod
    def _convert(context, key_block_size, token_budget, num_selection_heads):
        inputs = [context.get_input(i) for i in range(context.get_input_size())]
        node = _qsa_op("sparse_attention_indexer")(
            *inputs,
            key_block_size=key_block_size,
            token_budget=token_budget,
            num_selection_heads=num_selection_heads,
        )
        return [_pack_outputs([node.output(0), node.output(1)], node.output(0))]


class SparseAttention(_OVOperationModule):
    """
    The SparseAttention operation: attention of every query token over the tokens of the key
    blocks selected for it (`block_indices` / `block_count` of its row `l // query_block_size`) and, in the causal
    mode, over the incomplete block that contains it.

    Batches with padding: sequence `n` has `key_length[n]` valid key tokens, the last ones of the `S` key positions
    (left padding); its blocks and positions are counted from its first valid token, padding tokens are never
    attended and padding queries produce zeros. Without `key_length` there is no padding.

    Inputs: query [N, H, L, E], key [N, Hkv, S, E], value [N, Hkv, S, Ev], block_indices [N, Hs, Lq, KB],
            block_count [N, Hs, Lq], key_length [N] (optional), scale (optional scalar, needs `key_length`).
    Output: [N, H, L, Ev].
    """

    _OP_TYPE = "SparseAttention"

    def __init__(self, key_block_size: int, query_block_size: int = 1, causal: bool = True):
        super().__init__()
        self.key_block_size = key_block_size
        self.query_block_size = query_block_size
        self.causal = causal

    def forward(self, query, key, value, block_indices, block_count, key_length=None, scale=None):
        return query.new_zeros(*query.shape[:-1], value.shape[-1])

    def _conversion_attributes(self):
        return {
            "key_block_size": self.key_block_size,
            "query_block_size": self.query_block_size,
            "causal": self.causal,
        }

    @staticmethod
    def _convert(context, key_block_size, query_block_size, causal):
        inputs = [context.get_input(i) for i in range(context.get_input_size())]
        node = _qsa_op("sparse_attention")(
            *inputs, key_block_size=key_block_size, query_block_size=query_block_size, causal=causal
        )
        return [node.output(0)]


def get_openvino_extensions(modules: Sequence[_OVOperationModule]):
    """Returns `module_extensions` and `conversion_extensions` of a patcher for the given operation modules."""
    module_extensions, conversion_extensions = {}, []
    for module in modules:
        # the operation modules and their PackedOutput modules
        for op_module in module.modules():
            if isinstance(op_module, _OVOperationModule):
                module_extension, conversion_extension = op_module.openvino_extensions()
                module_extensions[op_module] = module_extension
                conversion_extensions.append(conversion_extension)
    return module_extensions, conversion_extensions
