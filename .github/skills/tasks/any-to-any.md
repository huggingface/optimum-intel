# Any to Any

Use these instructions when the requested task is `any-to-any`.

Shared omni rules live in [omni-speech-output.md](../optimum-model-enabler/omni-speech-output.md).
This guide adds the task-specific steps and links there.

## Model analysis

`any-to-any` is the Hugging Face Hub `pipeline_tag` of omni models, not an
export task. Export every omni model with `--task image-text-to-text`
([Task key and export command](../optimum-model-enabler/omni-speech-output.md#task-key-and-export-command)).
Do not register an `any-to-any` export task or pass `--task any-to-any`.
That needs a change in optimum core first (#1700).

Classify the speech path as class A (two-stage, thinker then talker, e.g.
`qwen3_omni_moe`, #1700) or class B (in-stream speech, e.g. `lfm3_omni`,
#2087), record the items under
[Record in the analysis report](../optimum-model-enabler/omni-speech-output.md#record-in-the-analysis-report),
and implement with [optimum-model-enabler](../optimum-model-enabler/SKILL.md).

## Environment

Read `MIN_TRANSFORMERS_VERSION` and `MAX_TRANSFORMERS_VERSION` from the
model's OpenVINO config class in `optimum/exporters/openvino/model_configs.py`
before installing anything. Pins for the worked examples:

| Model | `TRANSFORMERS_SPEC` | Source |
|---|---|---|
| Qwen3-Omni MoE (`qwen3_omni_moe`) | `transformers==5.1.0` (export works from 5.0, tests need 5.1) | `Qwen3OmniMoeOpenVINOConfig`, openvino.genai #4575 |
| LFM3-Omni (`lfm3_omni`) | `transformers==5.20.0` | `LFM3OmniOpenVINOConfig` |
| dense Qwen3-Omni (`qwen3_omni`) | does not load on 5.1.0; set `OPTIMUM_INTEL_REF` to the #1640 head SHA | #1640 |

- `LFM3OmniOpenVINOConfig` pins MIN = MAX = `"5.20.0"`, so
  `check_transformers_version_compatibility` (`optimum/exporters/openvino/utils.py`)
  rejects 5.20.2. openvino.genai CI uses 5.20.2 for its own tests only.
- The LFM3 pin exceeds `setup.py`'s `transformers<5.16`; `pip check` failing is expected.
- For unmerged support, set `OPTIMUM_INTEL_REF` to the PR head commit SHA (fork
  branch names are not refs in `huggingface/optimum-intel`) and
  `TRANSFORMERS_SPEC` to that PR's pin. Different pins need separate environments.

## Repository tests

Follow [image-text-to-text.md](image-text-to-text.md) for the VLM matrices,
then add the omni coverage under
[Tests](../optimum-model-enabler/omni-speech-output.md#tests).

The fixture default for omni models is a Hub fixture named
`optimum-intel-internal-testing/tiny-random-<name>`, as for both existing omni
fixtures. #1700 rejected a local fixture module under `tests/openvino/models/`.
Use a local `_create_tiny_<model_type>_model()` helper only when the
maintainer requested it in the task. Agents never upload, so:

1. Create the tiny model with **tiny-model-creator** and save it locally.
2. Register the Hub id in `HUB_MODEL_NAMES` (`tests/openvino/utils_tests.py`).
3. For the evidence run, map that entry to the local directory and run the
   tests against the local copy. Restore the Hub id before committing and
   record "Hub upload pending (maintainer)" in the report.

Run targeted selections for every modified file:

```bash
python -m pytest -v tests/openvino/test_export.py -k <model_type>
python -m pytest -v tests/openvino/test_exporters_cli.py -k <model_type>
python -m pytest -v tests/openvino/test_seq2seq.py -k <model_type>
python -m pytest -v tests/openvino/test_quantization.py -k <model_type>
python -m pytest -v tests/openvino/test_transformations.py -k <model_type>
python -m pytest -v tests/openvino/test_cb_compatible.py -k <model_type>
python -m pytest -v tests/openvino/test_decoder.py -k <base_arch>
```

`<base_arch>` is the decoder family the omni LM builds on (for example
`qwen3_moe`). The run shows the decoder matrix still passes with the internal
omni types excluded. A `-k` command selecting zero tests is not evidence.

## Tiny-model validation

Run the real `generate()` path on the exact fixture used by the repository
tests, with `return_audio=True` when the model has speech IRs. Loading,
export, or a component-only forward pass is not sufficient.

1. Generate text for at least two distinct inputs, including one with an image.
2. Check that logits are finite, non-empty, and not constant.
3. Apply the [tiny-model speech rule](../optimum-model-enabler/omni-speech-output.md#tiny-model-speech).
4. Compare with HF per the [parity rule](../optimum-model-enabler/omni-speech-output.md#hf-parity).
5. Record the generated token ids, speech codes, and numerical checks.

## End-to-end validation

Export the real model first:

```bash
optimum-cli export openvino -m <model_id> --task image-text-to-text \
  [--trust-remote-code] output_dir
```

```python
import numpy as np
import soundfile as sf
from PIL import Image
from transformers import AutoProcessor, pipeline
from optimum.intel import OVModelForMultimodalLM

model_dir = "output_dir"
processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
model = OVModelForMultimodalLM.from_pretrained(
    model_dir,
    device="CPU",
    trust_remote_code=True,
)
image = Image.open("example.jpg").convert("RGB")
audio, sr = sf.read("example.wav", dtype="float32")
assert sr == 16000, sr  # the feature extractor expects 16 kHz mono

inputs = model.preprocess_inputs(
    text="Given the image and the audio, describe what is happening.",
    image=image,
    audio=audio,
    processor=processor,
)
sequences, waveform = model.generate(
    **inputs,
    max_new_tokens=128,
    return_audio=True,
)
prompt_len = inputs["input_ids"].shape[1]
text = processor.tokenizer.batch_decode(sequences[:, prompt_len:], skip_special_tokens=True)[0]
print(text)

if waveform is None:
    raise RuntimeError("return_audio=True produced no speech")
wave = waveform.squeeze().cpu().numpy()
assert wave.size > 0 and np.isfinite(wave).all() and wave.std() > 0
sf.write("reply.wav", wave, samplerate=24000)

# ASR round-trip; the pipeline resamples 24 kHz input (needs torchaudio)
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")
heard = asr({"raw": wave, "sampling_rate": 24000})["text"]
ref, hyp = ("".join(c for c in s.lower() if c.isalnum() or c.isspace()).split() for s in (text, heard))
row = list(range(len(hyp) + 1))  # word-level edit distance
for i, r in enumerate(ref, 1):
    prev, row[0] = row[0], i
    for j, h in enumerate(hyp, 1):
        prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
print(f"duration={len(wave) / 24000:.1f}s WER={row[-1] / max(len(ref), 1):.2f} ASR={heard!r}")
```

The snippet follows the #1700 PR-body sample. Take model-specific speech
kwargs and defaults from the analysis report. WWB speech scoring is a known gap.

Accept the run when:

1. The decoded text answers the prompt and refers to the image and the audio.
2. The waveform passes the snippet checks and its duration fits the answer.
3. The report records the ASR transcript and WER. No
   threshold applies. Record human listening as "pending (maintainer)".
4. HF parity holds per the parity rule for the model's class.

Record the [known gaps](../optimum-model-enabler/omni-speech-output.md#known-gaps)
in the report. Do not implement them as part of the enablement.
