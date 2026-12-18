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

from types import SimpleNamespace

import numpy as np
import openvino as ov
import openvino.opset14 as ops
import pytest
import torch

from optimum.exporters.openvino import _ov_ops, model_patcher
from optimum.intel.utils import import_utils


def _cell_inputs(cell):
    generator = torch.Generator().manual_seed(42)
    sequence_length = 3

    def randn(shape):
        return torch.randn(shape, generator=generator) * 0.2

    if cell == "attention":
        return [
            randn((2, 2, sequence_length, 3)),
            randn((2, 2, sequence_length, 3)),
            randn((2, 2, sequence_length, 4)),
            -torch.rand((2, 2, sequence_length), generator=generator),
            torch.rand((2, 2, sequence_length), generator=generator),
            randn((2, 2, 3, 4)),
        ]
    return [
        torch.tensor([-0.3, -0.5]),
        torch.rand((2, sequence_length, 2), generator=generator) * 0.1,
        randn((2, sequence_length, 1, 4)),
        randn((2, sequence_length, 2, 3)),
        randn((2, sequence_length, 1, 4)),
        randn((2, 2, 3, 4)),
    ]


@pytest.mark.parametrize("cell", ["attention", "ssm"])
@pytest.mark.parametrize("tuple_outputs", [False, True])
def test_recurrent_cell_conversion(cell, tuple_outputs, monkeypatch):
    monkeypatch.setattr(import_utils, "_openvino_version", "2027.0.0" if tuple_outputs else "2026.4.0")
    if cell == "attention":
        module = model_patcher.RecurrentAttentionCell()
        converter = _ov_ops.convert_recurrent_attention_cell
    else:
        module = model_patcher.SelectiveSSMRecurrentCell()
        converter = _ov_ops.convert_recurrent_selective_ssm_cell

    inputs = _cell_inputs(cell)
    reference = module(*inputs)
    expected = reference if tuple_outputs else (reference,)
    parameters = [ops.parameter(list(value.shape), np.float32) for value in inputs]
    context = SimpleNamespace(get_input=lambda index: parameters[index].output(0))
    outputs = converter(context)
    assert len(outputs) == (2 if tuple_outputs else 1)

    converted = ov.Model(outputs, parameters)
    compiled = ov.compile_model(converted, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    result = compiled([value.numpy() for value in inputs])
    for index, value in enumerate(expected):
        np.testing.assert_allclose(result[index], value.numpy(), rtol=1e-5, atol=1e-6)
