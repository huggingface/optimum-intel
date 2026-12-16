---
name: tiny-model-creator
description: "Create a small random Hugging Face model that preserves the original architecture and can serve as an Optimum Intel repository test fixture (a Hub fixture for omni models, per the any-to-any task guide)."
disable-model-invocation: false
user-invocable: true
argument-hint: "<model_id> <task>"
---

# Tiny Model Creator

Create a tiny random model for the requested architecture without loading the
original model weights. The artifact must preserve the real architecture and
execute the requested task path.

If repairing a tiny model after a validation or benchmark failure, start from
the exact failing local artifact, creation script, traceback, and task
reproducer. Repair that artifact and rerun the same command; do not generate a
different model and use its success as evidence for the failed one.

## Step 1 — Inspect the original model

Download or load configuration and lightweight code/processor assets only.
Record:

- `model_type`, `architectures`, `auto_map`, and Transformers metadata;
- nested text, vision, audio, and projector configurations;
- hidden-size, head-count, grouping, rotary, cache, vocabulary, and special
  token invariants;
- tokenizer, processor, chat-template, and remote-code files required to load;
- the correct model or pipeline class and execution interface for the task.

Determine and record the Transformers version or version range supported by
the original model, especially for trust-remote-code architectures. Create and
validate the tiny model using a compatible version; do not silently substitute
another model implementation because the active Transformers version lacks the
architecture.

Inspect precision fields under every relevant configuration level. Remote
models may use `dtype`, `torch_dtype`, or both, including separate values in
vision, text, audio, or projector sub-configs.

## Step 2 — Write a reusable constructor

Create `create_tiny_model.py` in the designated working directory. It must:

1. Load the original configuration without loading original weights.
2. Reduce layers, hidden dimensions, intermediate sizes, vocabulary, image
   resolution or patch counts, experts, and similar scale parameters.
3. Preserve divisibility and coupling invariants such as head dimensions,
   grouped-query attention, projector sizes, vision/text bridges, cache
   dimensions, and special-token IDs.
4. Instantiate random weights through the real architecture class.
5. Save every required config, tokenizer, processor, chat template, generation
   config, and remote-code asset.
6. Reuse a completed cached output directory on repeated calls.

Define maximum parameter-count and model-memory budgets, then verify both after
construction so reducing layer count cannot be offset by widening other
dimensions. Estimate weight memory from each parameter's element count and
element size, and reject a candidate that exceeds either budget.

Do not reuse a cache merely because `config.json` and a weight file exist.
Before returning it, validate a cache-format/version marker and all critical
configuration invariants, including architecture identity, dimensions,
special tokens, processor assets, and nested precision fields. Rebuild the
cache when the generator logic or required invariants change.

Keep construction logic easy to adapt into
`_create_tiny_<model_type>_model()` in `tests/openvino/utils_tests.py`.

## Step 3 — Verify architecture identity

Compare the original and tiny configurations. Preserve:

- `model_type` and `architectures`;
- task-relevant sub-config types and component roles;
- cache/stateful and position-ID contracts;
- VLM processor classes, placeholder/image tokens, and merge contracts;
- MoE/expert topology, even when expert counts are reduced.

When deliberately forcing a test model to float32, update and verify every
effective precision field used by the remote configuration (`dtype` and/or
`torch_dtype`, including nested sub-configs). Reload the saved model and check
its actual parameter dtypes; editing an ignored config key is not sufficient.

Never rename the model type, substitute a nearby architecture, or remove a
component merely to make export pass.

If the tiny model's `model_type`, `architectures`, or task-relevant component
identity differs from the original model, stop and report the mismatch. A tiny
model that executes successfully through another architecture is not a valid
fixture.

## Omni models

Apply these checks in Step 3 when the original model is an omni model (text,
image, audio, or video in; text and speech out). The speech classes are
defined in [omni-speech-output.md](../optimum-model-enabler/omni-speech-output.md),
and the fixture form in [any-to-any.md](../tasks/any-to-any.md#repository-tests).

Check every placeholder and special token against the tiny tokenizer. Token
ids sit at the top level of `config.json` (class B) or in a nested sub-config
such as `thinker_config` (class A), so look them up in both places:

```python
def find_key(cfg: dict, key: str):
    if key in cfg:
        return cfg[key]
    found = (find_key(v, key) for v in cfg.values() if isinstance(v, dict))
    return next((v for v in found if v is not None), None)

ids = tiny_tokenizer.encode("<|audio_pad|>", add_special_tokens=False)
assert ids == [find_key(tiny_config, "audio_token_id")], ids
```

Repeat for audio, image, and video pads, start/end markers, role ids, and
audio-slot tokens. Each must encode to one token whose id matches
`config.json`. The old `tiny-random-qwen3-omni` tokenizer split
`<|audio_pad|>` into characters while `thinker_config.audio_token_id` was 9.
The regenerated one encodes it as 265 (openvino.genai #4581, CVS-194799).

Keep the vision and speech sub-configs coupled.

Class A (two-stage, e.g. `qwen3_omni_moe`):

- Vision patch dim is `in_channels * temporal_patch_size * patch_size**2`, and
  the grid is a multiple of `spatial_merge_size`
  (`DummyQwen3OmniMoeVisionInputGenerator` in
  `optimum/exporters/openvino/input_generators.py`).
- `talker_config.thinker_hidden_size` equals the thinker hidden size
  (`DummyQwen3OmniMoeProjectionInputGenerator`).
- `talker_config.accept_hidden_layer` exists and is below the thinker layer
  count. Without it the `language` IR has no `intermediate_hidden_states`
  output (`Qwen3OmniMoeOpenVINOConfig.outputs`).
- `code_predictor_config.num_code_groups` equals code2wav `num_quantizers`.
  The runtime feeds all codes to code2wav as `[B, num_quantizers, T]`
  (`_run_talker_generation` in `modeling_visual_language.py`, #1700).
- Keep `rope_scaling` and `mrope_section` in the tiny config (#1700).
- Export the tiny model with talker and code2wav. The old fixture had no
  working talker (openvino.genai #4599).

Class B (in-stream, e.g. `lfm3_omni`):

- The depth decoder's `num_codebooks` equals the codec's quantizer count. The
  codec config lives in the `audio_tokenizer/` subfolder; save that subfolder
  with the tiny model (`LFM3OmniOpenVINOConfig` loads the codec from it).
- The `audio_out_embeddings` input covers `num_codebooks` x `codebook_size`
  codes and its output is the LM hidden size
  (`Lfm3OmniAudioOutEmbeddingsPatcher`).
- The audio-slot token ids (`audio_out_token_id`, `audio_start_token_id`,
  `text_end_token_id`) each encode to one token (#2087).

Use the transformers pin from the
[Environment](../tasks/any-to-any.md#environment) section of the task guide.
After regenerating a Hub checkpoint, pin its revision, because caches keyed by
model id keep serving stale files (openvino.genai #4575 review).

For speech output on the tiny model, follow the
[tiny-model speech rule](../optimum-model-enabler/omni-speech-output.md#tiny-model-speech).
Audio-input limits of tiny checkpoints are listed under
[Known gaps](../optimum-model-enabler/omni-speech-output.md#known-gaps).

## Step 4 — Validate the real task path

Reload the saved directory through its documented Transformers or pipeline API
and execute the requested task.

Follow the task-specific tiny-model validation and output-validity instructions
supplied for `<task>`.

If task execution fails, repair the violated configuration invariant, recreate
the model, and rerun it. Loading, saving, or a forward pass alone is not
success.

The final validation evidence must load the exact output directory returned by
the creator, execute the requested task, and include the command and output. Do
not validate one directory and return a different cached or previously
generated artifact.

## Rules

- Do not upload the tiny model to Hugging Face.
- Do not edit installed packages or the virtual environment.
- Do not modify system files or system-wide package installations.
- Use a deterministic seed where supported.
- Avoid original weight downloads and large generated artifacts.
- Never commit machine-specific absolute paths.
- Cache repository-test fixtures so test collection does not rebuild them
  unnecessarily.

## Report

Report the output directory, script path, configuration comparison, parameter
count, exact task execution command, output, and any dependency or remote-code
constraints.
