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


import numpy as np
import openvino as ov
import pytest
import torch
from transformers import GPTQConfig, Qwen3Config

from optimum.exporters.openvino.__main__ import _autoround_to_gptq_config, main_export


AUTOROUND = {
    "quant_method": "auto-round",
    "packing_format": "auto_round:auto_gptq",
    "data_type": "int",
    "bits": 4,
    "group_size": 128,
    "sym": True,
    "dataset": "NeelNanda/pile-10k",
}


@pytest.mark.parametrize(
    "override",
    [
        {"packing_format": "auto_round:auto_awq"},
        {"bits": 8},
        {"sym": False},
        {"act_bits": 8},
        {"data_type": "nf4"},
        {"group_size": 0},
        {"layer_config": {"model.layers.0.self_attn.q_proj": {"bits": 8}}},
    ],
)
def test_unsupported_autoround_layout(tmp_path, override):
    config = Qwen3Config()
    config.quantization_config = {**AUTOROUND, **override}
    config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="symmetric INT4 AutoRound"):
        main_export(str(tmp_path), tmp_path / "ov", task="text-generation", library_name="transformers")


def test_autoround_block_selection():
    block = "model.language_model.layers"
    config = GPTQConfig.from_dict(_autoround_to_gptq_config({**AUTOROUND, "block_name_to_quantize": block}))
    assert config.block_name_to_quantize == block
    assert config.dataset is None
    assert config.quant_method == "gptq"
    assert config.group_size == 128


def test_autoround_packed_weights():
    # A small GPTQ v1 layer as seen by the OpenVINO frontend after loading.
    class Linear(torch.nn.Module):
        QUANT_TYPE = "torch_fused"
        bits = 4
        group_size = 128
        bias = None

        def __init__(self):
            super().__init__()
            self.register_buffer("qweight", torch.full((32, 8), 0x76543210, dtype=torch.int32))
            # Each post-load zero point is 8, packed eight per int32.
            self.register_buffer("qzeros", torch.full((2, 1), 0x88888888 - 2**32, dtype=torch.int32))
            self.register_buffer("scales", torch.tensor([[0.25] * 8, [0.5] * 8]))

        def forward(self, x):
            raise AssertionError("OpenVINO must replace the quantized kernel")

    model = torch.nn.Sequential(Linear())
    model.config = Qwen3Config()
    model.config.quantization_config = GPTQConfig.from_dict(_autoround_to_gptq_config(AUTOROUND))
    x = torch.eye(256)
    ir = ov.convert_model(model, example_input=x)
    compiled = ov.Core().compile_model(ir, "CPU")
    actual = compiled(x.numpy())[0]
    weights = np.tile(np.arange(8) - 8, 32)[:, None]
    scales = np.repeat([0.25, 0.5], 128)[:, None]
    np.testing.assert_allclose(actual, np.tile(weights * scales, (1, 8)))


def test_autoround_checkpoint_dispatch(tmp_path, monkeypatch):
    from optimum.exporters.tasks import TasksManager

    config = Qwen3Config()
    config.quantization_config = AUTOROUND.copy()
    config.save_pretrained(tmp_path)
    original_cuda_check = torch.cuda.is_available

    class ReachedLoader(Exception):
        pass

    def check_config(*args, **kwargs):
        normalized = kwargs["config"].quantization_config
        assert normalized["quant_method"] == "gptq"
        assert normalized["bits"] == 4
        assert normalized["sym"] is True
        assert "dataset" not in normalized
        raise ReachedLoader

    monkeypatch.setattr(TasksManager, "get_model_from_task", check_config)
    with pytest.raises(ReachedLoader):
        main_export(str(tmp_path), tmp_path / "ov", task="text-generation", library_name="transformers")
    assert torch.cuda.is_available is original_cuda_check
    assert Qwen3Config.from_pretrained(tmp_path).quantization_config == AUTOROUND


def test_autoround_qwen3_export(tmp_path):
    pytest.importorskip("gptqmodel")
    pytest.importorskip("accelerate")
    from safetensors.torch import save_file
    from transformers import Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=128,
        hidden_size=256,
        num_attention_heads=4,
        head_dim=64,
        num_key_value_heads=4,
        intermediate_size=256,
        num_hidden_layers=1,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = Qwen3ForCausalLM(config).eval()
    state = model.state_dict()
    generator = torch.Generator().manual_seed(19)
    for name, layer in model.model.layers.named_modules(prefix="model.layers"):
        if not isinstance(layer, torch.nn.Linear):
            continue
        width, height = layer.weight.shape
        values = torch.randint(0, 16, (height, width), dtype=torch.int32, generator=generator)
        scales = torch.rand((height // 128, width), dtype=torch.float16, generator=generator) * 0.01
        with torch.no_grad():
            layer.weight.copy_(((values - 8) * scales.repeat_interleave(128, dim=0).float()).T)
        del state[name + ".weight"]
        shifts = (torch.arange(8, dtype=torch.int32) * 4)[None, :, None]
        state[name + ".qweight"] = (values.reshape(-1, 8, width) << shifts).sum(1, dtype=torch.int32)
        # GPTQ v1 stores zero points minus one.
        state[name + ".qzeros"] = torch.full((height // 128, width // 8), 0x77777777, dtype=torch.int32)
        state[name + ".scales"] = scales
        state[name + ".g_idx"] = torch.arange(height, dtype=torch.int32) // 128

    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        reference = model(ids, use_cache=False).logits.numpy()
    config.quantization_config = AUTOROUND.copy()
    config.architectures = ["Qwen3ForCausalLM"]
    config.save_pretrained(tmp_path)
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    output = tmp_path / "ov"
    main_export(str(tmp_path), output, task="text-generation", library_name="transformers", stateful=False)
    core = ov.Core()
    ir = core.read_model(output / "openvino_model.xml")
    assert any(
        op.get_type_name() == "Constant" and op.get_element_type() in (ov.Type.i4, ov.Type.u4) for op in ir.get_ops()
    )
    compiled = core.compile_model(ir, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    inputs = {
        "input_ids": ids.numpy(),
        "attention_mask": np.ones_like(ids.numpy()),
        "position_ids": np.arange(4)[None, :],
    }
    actual = compiled({port.any_name: inputs[port.any_name] for port in compiled.inputs})[0]
    np.testing.assert_allclose(actual, reference, atol=3e-3, rtol=3e-3)
