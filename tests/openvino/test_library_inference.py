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

import pytest
from transformers import BertModel

from optimum.intel.utils.modeling_utils import infer_library_from_model


@pytest.mark.parametrize(
    "model_class,expected",
    [
        (BertModel, "transformers"),
        (type("Pipeline", (), {"__module__": "diffusers.pipelines"}), "diffusers"),
        (type("KModel", (), {"__module__": "kokoro.model"}), "kokoro"),
    ],
)
def test_infer_library_from_model_class(model_class, expected):
    assert infer_library_from_model(model_class) == expected


def test_infer_library_from_model_instance():
    model = type("Pipeline", (), {"__module__": "diffusers.pipelines"})()
    assert infer_library_from_model(model) == "diffusers"
