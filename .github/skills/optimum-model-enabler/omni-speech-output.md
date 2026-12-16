# Omni and speech-output models — reference

Use this reference when enabling a model that returns speech beside text. It
is the single source of the shared omni rules; the task guide
[any-to-any.md](../tasks/any-to-any.md) and the skills link here instead of
restating them. Each rule names the PR or symbol it comes from. Qwen3-Omni and
LFM3-Omni are worked examples, not a list of supported models. Replace
`<model_type>` and `<Model>` with the requested architecture.

## Classify the speech architecture

| | (A) Two-stage thinker -> talker | (B) In-stream speech |
|---|---|---|
| Speech producer | separate talker LM, code predictor, vocoder | the LM emits audio slots; a depth decoder samples codebooks |
| LM extra outputs | `hidden_states`, `intermediate_hidden_states` | `hidden_states` |
| Config signal | `talker_config`, `code2wav_config` | no talker sub-config |
| Worked example | `qwen3_omni_moe` (#1700) | `lfm3_omni` (#2087) |
| Exported IRs | `language`, `text_embeddings`, `vision_embeddings`, `vision_embeddings_pos`, `audio_encoder`, `talker`, `talker_text_embeddings`, `talker_projections`, `code_predictor`, `code2wav` | `language`, `text_embeddings`, `vision_embeddings`, `audio_encoder`, `audio_out_embeddings`, `depth_decoder`, `audio_decoder` |

Each behavior becomes `openvino_<behavior>_model.xml`. If a model fits
neither class, stop and record how speech is produced before copying either
worked example.

## Task key and export command

```bash
optimum-cli export openvino \
  --model <model_id> \
  --task image-text-to-text \
  <output_dir>
```

`any-to-any` is the Hub `pipeline_tag` and the request name. Neither optimum
nor optimum-intel registers an `any-to-any` export task. The request in #1700
was left for optimum core. Always pass `--task image-text-to-text`: `infer_task`
in `optimum/exporters/openvino/__main__.py` runs before the omni redirect and
raises `KeyError` for omni types. Both export entry points then rewrite the
task:

```python
# optimum/exporters/openvino/__main__.py, in main_export and _main_quantize
elif model_type in ("qwen3_omni_moe", "lfm3_omni"):
    task = "image-text-to-text"
```

- Add `<model_type>` to both tuples. Without the `_main_quantize` redirect,
  reload picked the wrong OpenVINO class (#1700).
- Register at least `image-text-to-text` with `@register_in_tasks_manager`.
  `qwen3_omni_moe` also registers `text-to-audio` and
  `automatic-speech-recognition`. `lfm3_omni` registers only
  `image-text-to-text` (#2087). Every task yields the same artifact.
- `export_from_model` bypasses the redirect (#1700). Test it separately.
- Route `<model_type>` to `OVModelForMultimodalLM` in
  `optimum/intel/pipelines/accelerator_utils.py`. It routes only
  `qwen3_omni_moe` today; `lfm3_omni` is missing there.

## Registration

- **Auto-class gaps.** Transformers maps Qwen3OmniMoe only under
  `MODEL_FOR_TEXT_TO_WAVEFORM`, so #1700 adds version-gated
  `TasksManager._CUSTOM_CLASSES[("pt", "<model_type>", "image-text-to-text")]`
  entries in `model_configs.py`, plus one each for the ASR and
  `text-to-audio` routes. Add one per registered task when the auto mapping
  is missing.
- **Exporter.** Add `<model_type>` to `MULTI_MODAL_TEXT_GENERATION_MODELS`
  (`optimum/exporters/openvino/utils.py`). The multi-submodel exporter then
  loops over `SUPPORTED_BEHAVIORS` (#1700).
- **Runtime.** Add `<model_type>` to `MULTIMODAL_LM_MODEL_TYPES`
  (`optimum/intel/openvino/modeling_visual_language.py`), which gates
  `OVModelForMultimodalLM`. Register `_OV<Model>ForCausalLM` in
  `MODEL_TYPE_TO_CLS_MAPPING` (#1700, #2087).
- **Missing config fields.** Compare the real and tiny configs. Tiny
  Qwen3-Omni checkpoints lack `rope_scaling`/`mrope_section`; `main_export`
  backfills them with `_ensure_qwen3_omni_rope_scaling`, and
  `tests/openvino/test_export.py` mirrors the backfill for direct model loads
  (#1700).

Write the behavior enum with one HF-submodule comment per value, as echarlaix
required in #1700:

```python
class <Model>ConfigBehavior(str, enum.Enum):
    LANGUAGE = "language"  # thinker.model + lm_head
    AUDIO_ENCODER = "audio_encoder"  # thinker.audio_tower
    TALKER = "talker"  # talker.model + codec_head
    CODE2WAV = "code2wav"  # code2wav vocoder
```

`Qwen3OmniMoeOpenVINOConfig` drops the talker behaviors from
`SUPPORTED_BEHAVIORS` only when `talker_config` or `code2wav_config` is None.
The result is a thinker-only export (#1700). `talker_config.accept_hidden_layer`
gates one output: without it the `language` IR has no
`intermediate_hidden_states` output (`Qwen3OmniMoeOpenVINOConfig.outputs`).

## LM hidden-state outputs

```python
class <Model>LMConfigHelper(LMInputEmbedsConfigHelper):
    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return _append_hidden_states_output(
            self.orig_export_config.outputs, include_intermediate=True
        )
```

`_append_hidden_states_output` (`model_configs.py`) inserts `hidden_states`,
and optionally `intermediate_hidden_states`, right after `logits`.

- Class A: the thinker `language` outputs include `intermediate_hidden_states`
  when the talker is configured (`Qwen3OmniMoeLMConfigHelper`,
  `Qwen3OmniMoeOpenVINOConfig.outputs`). The talker helper appends
  `hidden_states` only (`Qwen3OmniMoeTalkerLMConfigHelper`).
- Class B: the `language` helper appends `hidden_states` only
  (`Lfm3OmniLMConfigHelper`).
- Match the config output order to the patcher's return tuple, for example
  `(logits, hidden_states, intermediate_hidden_states, pkv)`. A different
  order maps tensors to the wrong names.

## Patcher rules

Write one patcher per traced part in `model_patcher.py`. Each patched function
links its transformers source line (v5.0.0 in #1700) or the pinned remote-code
commit line (#2087), as echarlaix required.

| Untraceable construct | Seen in | Replacement |
|---|---|---|
| boolean indexing `hidden_states[mask]` | deepstack merge (#1700) | `cumsum` + `index_select` |
| `.nonzero()` and per-expert loop | MoE experts (#1700) | `lfm2_moe_experts_forward` (bmm) |
| `math.ceil` on dynamic shapes | code2wav conv padding (#1700) | extra padding fixed at 0 |
| `torch.multinomial` | code predictor sampling (#1700) | in-graph Gumbel-max with a seeded PRNG |
| `torch.topk` with tensor `k` | code predictor top-k (#1700) | `sort` + `index_select` |
| `cu_seqlens` varlen attention | audio encoder (#1700) | eager batched attention + additive −inf key mask from `padded_mask_after_cnn` |
| `cu_seqlens` varlen attention | vision tower (#2087) | equal-size image batch |

Export the code predictor as a **single-step stateful graph** driven from
Python. The fully unrolled graph peaked at about 4.5 GiB (#1700).
`Qwen3OmniMoeCodePredictorPatcher` stacks the per-step `lm_head` and
codec-embedding weights and selects them by a runtime `step` input, with
`seed`, `temperature`, and `top_k` as inputs. Pass `temperature` and `top_k`
to every step, not only the first (#1700).

Do not:

- Edit shared patchers such as `qwen3_moe` or `qwen3_vl`. rkazants rejected it
  as a Qwen3-VL regression (#1700). Write omni-only patchers.
- Default a value that must come from the config, in dummy generators or
  backfills, or leave a magic number unexplained (#1700 review).
- Accept a patch because conversion completed. Compare patched and original
  PyTorch outputs first ([model-patching-patterns.md](model-patching-patterns.md)).

## MoE experts

Patch the transformers *Experts* module, not the whole sparse block, with
`lfm2_moe_experts_forward` (`model_patcher.py`). #1880 moved the Qwen3-Omni
talker from a static per-expert loop to this path. OpenVINO's
`ConvertTiledMoeBlockToGatherMatmuls` then fuses the experts so that only
routed experts run, and talker int8 weight nodes dropped from 35 to 25.

Prove the fusion with an `ARCH_TO_EXPECTED_TRANSFORMATIONS["<model_type>"]`
entry in `tests/openvino/test_transformations.py` listing
`ConvertTiledMoeBlockToGatherMatmuls` among the compile transformations
(#1880). A successful export is not evidence.

## Version gates

- Remote-code models need both `MIN_TRANSFORMERS_VERSION` and
  `MAX_TRANSFORMERS_VERSION`. echarlaix required the upper bound in #2087.
  `LFM3OmniOpenVINOConfig` pins `MIN = MAX = "5.20.0"`.
- Use the same lower bound in the exporter and the runtime. What not to do:
  `Qwen3OmniMoeOpenVINOConfig` and its text configs require `"5.0"` and
  `main_export` raises below 5.0, but `_OVQwen3OmniMoeForCausalLM` checks only
  `< 4.57.0` (`modeling_visual_language.py`).

## GPU export traps

These broke LFM3-Omni on GPU (#2087):

- RoPE `theta**x` in the graph overflows f16. Precompute frequencies as
  constants.
- `F.fold` lowers to Col2Im, which crashes. Use reshapes, pads, and adds.
- A broadcast i64 `FloorMod` gives wrong results. Use floor-divides.
- Complex `irfft` has no direct lowering. Use a real DFT-basis MatMul.
- `F.linear` on tied weights skips 16-bit weight handling. Register the tied
  weight as an `nn.Linear`.

## Runtime

- Reproduce HF position ids exactly. 1-D `arange` prefill positions diverged
  from HF after the first token on image and audio prompts. #2042 (open)
  calls HF `get_rope_index` instead.
- Pre-chunk audio exactly as the HF processor does (#1700).
- Make `generate(..., return_audio=True)` return `(sequences, waveform)`
  (#1700, #2087). Class B only: consume the torch RNG in HF order so seeded
  speech codes match HF (#2087).
- Default `INFERENCE_PRECISION_HINT` to `f32` for MoE models. BF16 routing
  error compounds through layers (#1700).
- Treat speech parts as optional on load, so thinker-only exports still load
  (#1700). Do not make optional speech IRs mandatory.

## Record in the analysis report

- Output sample rate and waveform shape: 24 kHz, `[1, 1, N]` for both worked
  examples (#1700, `modeling_visual_language.py`).
- Batch-size limits: the Qwen3-Omni talker is batch 1 (#1700), and LFM3-Omni
  `generate()` raises for batch > 1 (`_OVLfm3OmniForCausalLM`).
- The default inference precision (`f32` for MoE, see Runtime).
- Speech-generation kwargs and their defaults (`speaker`, `talker_*`,
  `generation_mode`). LFM3-Omni defaults to `audio_temperature=0.4` and
  `audio_repetition_penalty=1.2` because greedy speech degenerates (#2087).
  Use these defaults in end-to-end speech runs.

## Tests

Add this coverage beside the VLM matrices of the `image-text-to-text` guide:

- `tests/openvino/test_export.py`: map the type to its runtime class and
  assert that every `openvino_<behavior>_model.xml` exists for each registered
  task, as `test_qwen3_omni_moe_export_task` does (#1700).
- `tests/openvino/utils_tests.py`: one `_ARCHITECTURES_TO_EXPECTED_INT8` entry
  per IR. Measure the counts, since they drift
  with OpenVINO and NNCF versions (#2048). Do not copy them from a similar
  model, and update them only after tracing a change to such a version bump.
- `tests/openvino/test_exporters_cli.py`: cover the CLI model/task pair,
  expect 2 tokenizer IRs, and check that the export loads through the
  intended class (#1700).
- `tests/openvino/test_quantization.py`: update auto-compression and
  mixed-precision expectations per IR (#2048).
- `tests/openvino/utils_tests.py`: an `ARCH_TO_MODEL_CLASS` entry with the
  runtime class (`OVModelForMultimodalLM`), read by `test_transformations.py`
  and `test_irs.py`. The existing `lfm3_omni` entry still says
  `OVModelForVisualCausalLM`; do not copy it.
- `tests/openvino/test_transformations.py`: the MoE fusion entry above (#1880).
- `tests/openvino/test_cb_compatible.py`: add the type when the LM must run
  with paged attention. The `lfm3_omni` entry checks PagedAttention
  applicability of the `language` IR, paged conv1d, and the sliding window
  (#2087).
- `tests/openvino/test_seq2seq.py`: add the type to `SUPPORT_AUDIO`, and to
  `SUPPORT_AUDIO_OUTPUT` only per the tiny-model speech rule below. Add a
  dedicated HF parity test per the parity rule below. Do not skip the generic
  HF-vs-OpenVINO compare without such a test: the `qwen3_omni_moe` skip left
  a parity gap that #2042 is still closing.
- `tests/openvino/test_decoder.py`: exclude the internal `<model_type>_text`
  and `<model_type>_talker_text` types from the decoder matrix (#1700).

### Tiny-model speech

Run `generate(..., return_audio=True)` on the exact tiny fixture. If the
waveform is finite, non-empty, and not constant, add `<model_type>` to
`SUPPORT_AUDIO_OUTPUT`. If `waveform is None`, record "speech not exercised on
tiny" in the report, do not add the type to `SUPPORT_AUDIO_OUTPUT`, and treat
real-model speech validation as mandatory
([End-to-end validation](../tasks/any-to-any.md#end-to-end-validation)).
Random weights can break the chat structure the talker needs, which is why
the #1700 tests allow `None`. A `None` result validates nothing.

### HF parity

- **Class B.** Compare greedy text tokens and seeded speech codes with HF
  under the same `set_seed`, as `test_lfm3_omni_compare_to_transformers`
  does: logits within `atol=4e-3`, equal greedy sequences, equal
  speech-generation sequences (#2087).
- **Class A.** Compare greedy text tokens with HF. The `code_predictor` IR
  outputs only `code` and `token_embed`, no logits: run it at fixed inputs
  with `top_k=1` and check that `code` equals the HF argmax of
  `lm_head[step]` on the same hidden states, for every step. Check that the
  waveform is finite, non-empty, and not constant. Do not compare sampled
  speech codes: `_run_talker_generation`
  (`modeling_visual_language.py`) draws the per-step sampler seeds from a
  numpy RNG, so `set_seed` has no effect on them. #2042 (open) asserts exact
  `position_ids` at every step.

## Known gaps

Record these and do not fix them as part of a model enablement:

- No `any-to-any` export task in optimum or optimum-intel (#1700).
- WWB (`whowhatbench` in openvino.genai) has no omni ASR path. Its omni
  support covers speech generation only (openvino.genai #4077).
- WWB speech scoring is broken on the current stack: speechbrain passes
  `use_auth_token`, which `huggingface_hub` removed (CVS-199281). Use the
  Whisper round-trip instead.
- LFM3-Omni has no WWB or llm_bench support. #2087 reports WWB numbers only
  for LFM3 and LFM3-VL.
- Qwen3-Omni rejects video input (#1700).
- Audio input is not testable on the tiny Qwen3-Omni checkpoint
  (CVS-194799). Validate it on a real export and say so in the report.
- CLI `--weight-format` does not control the speech IRs. Only
  `OVWeightQuantizationConfig` from Python does (#1700).
- Dense `qwen3_omni` does not load on transformers 5.1.0; it needs the #1640
  branch (open).
- Open optimum-intel PRs: #2042 (HF-exact mRoPE positions), #1640 (dense
  Qwen3-Omni).
- Open openvino.genai PRs: #4785, #4596, #4886.
- `accelerator_utils.py` does not route `lfm3_omni`.
- Qwen3-Omni exporter and runtime version gates disagree (5.0 vs 4.57.0).
