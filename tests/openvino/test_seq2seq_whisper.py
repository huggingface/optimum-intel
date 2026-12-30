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
import pytest
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

from optimum.intel import OVModelForSpeechSeq2Seq


@pytest.fixture(scope="module")
def stateful_whisper(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("stateful_whisper")
    config = WhisperConfig(
        vocab_size=128,
        encoder_layers=1,
        decoder_layers=1,
        d_model=32,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_target_positions=80,
        bos_token_id=1,
        pad_token_id=0,
        eos_token_id=2,
        decoder_start_token_id=1,
        suppress_tokens=[],
        begin_suppress_tokens=[],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        WhisperForConditionalGeneration(config).save_pretrained(tmp_path)
    model = OVModelForSpeechSeq2Seq.from_pretrained(tmp_path, export=True, stateful=True, compile=False)
    model.save_pretrained(tmp_path / "ir")
    return tmp_path / "ir"


@pytest.mark.parametrize("compile_only", [False, True])
def test_stateful_whisper_repeated_beam_search(stateful_whisper, compile_only):
    model = OVModelForSpeechSeq2Seq.from_pretrained(
        stateful_whisper, compile_only=compile_only, device="CPU", ov_config={"INFERENCE_PRECISION_HINT": "f32"}
    )
    decoder = model.decoder
    assert decoder.stateful
    hidden = torch.randn(1, model.config.max_source_positions, model.config.d_model, generator=torch.Generator())
    prefix = torch.tensor([[1, 8, 19, 31]]).repeat(2, 1)
    tokens = torch.tensor([[9], [7]])

    def decode(clip):
        # Expand a clip over two beams and take both continuations from the first beam.
        states = clip.repeat(2, 1, 1)
        first = decoder(input_ids=prefix, encoder_hidden_states=states)
        past = decoder._reorder_cache(first.past_key_values, torch.tensor([0, 0]))
        second = decoder(input_ids=tokens, encoder_hidden_states=states, past_key_values=past)

        # Decoding one token from cache must match decoding the entire prefix.
        full = decoder(input_ids=torch.cat([prefix, tokens], dim=1), encoder_hidden_states=states)
        torch.testing.assert_close(second.logits[:, -1], full.logits[:, -1], atol=1e-4, rtol=1e-5)
        # Check ownership even on CPUs where shared inputs happen to produce correct scores.
        assert not np.shares_memory(decoder.request.get_tensor("encoder_hidden_states").data, states.numpy())
        return first.logits, second.logits

    first_clip = decode(hidden)
    second_clip = decode(-hidden)
    assert not torch.allclose(first_clip[0], second_clip[0])
    torch.testing.assert_close(decode(hidden), first_clip)
