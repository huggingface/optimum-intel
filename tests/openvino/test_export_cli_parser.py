# Copyright 2023 The HuggingFace Team. All rights reserved.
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
from argparse import ArgumentParser

import pytest

from optimum.commands.export.openvino import parse_args_openvino


@pytest.fixture
def export_parser():
    parser = ArgumentParser()
    parse_args_openvino(parser)
    return parser


@pytest.mark.parametrize("weight_format", ["fp16", "fp32", "int4"])
def test_export_precision_options_conflict(export_parser, weight_format, capsys):
    with pytest.raises(SystemExit) as exc:
        export_parser.parse_args(["-m", "model", "output", "--weight-format", weight_format, "--quant-mode", "int8"])

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "--weight-format" in error and "--quant-mode" in error


@pytest.mark.parametrize(
    ("flags", "expected"),
    [([], (None, None)), (["--weight-format", "fp16"], ("fp16", None)), (["--quant-mode", "int8"], (None, "int8"))],
)
def test_export_precision_options_individually(export_parser, flags, expected):
    args = export_parser.parse_args(["-m", "model", "output", *flags])
    assert (args.weight_format, args.quant_mode) == expected
