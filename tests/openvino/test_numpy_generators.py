#  Copyright 2021 The HuggingFace Team. All rights reserved.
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
import torch

from optimum.intel.openvino.utils import np_to_pt_generators


def test_numpy_generator_is_reproducible_without_advancing_state():
    rng = np.random.default_rng(42)
    converted = np_to_pt_generators(rng, "cpu")
    repeated = np_to_pt_generators(np.random.default_rng(42), "cpu")
    assert isinstance(converted, torch.Generator)
    assert torch.equal(torch.rand(8, generator=converted), torch.rand(8, generator=repeated))
    assert rng.random() == np.random.default_rng(42).random()


def test_numpy_generator_batch():
    generators = np_to_pt_generators([np.random.default_rng(1), np.random.default_rng(2)], "cpu")
    assert generators[0].initial_seed() != generators[1].initial_seed()
