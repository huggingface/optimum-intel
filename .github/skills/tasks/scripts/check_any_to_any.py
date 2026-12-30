"""Run an exported omni model on image+audio input and check its speech reply with a Whisper round-trip."""

import argparse


INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = ("".join(c for c in s.lower() if c.isalnum() or c.isspace()).split() for s in (reference, hypothesis))
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1] / max(len(ref), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--audio", required=True, help="16 kHz mono wav")
    parser.add_argument("--prompt", default="Given the image and the audio, describe what is happening.")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output", default="reply.wav")
    parser.add_argument("--asr-model", default="openai/whisper-small")
    args = parser.parse_args()

    import numpy as np
    import soundfile as sf
    from PIL import Image
    from transformers import AutoProcessor, pipeline

    from optimum.intel import OVModelForMultimodalLM

    audio, sr = sf.read(args.audio, dtype="float32")
    if sr != INPUT_SAMPLE_RATE:
        parser.error(f"--audio must be {INPUT_SAMPLE_RATE} Hz mono, got {sr} Hz in {args.audio}")
    image = Image.open(args.image).convert("RGB")

    processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
    model = OVModelForMultimodalLM.from_pretrained(args.model_dir, device=args.device, trust_remote_code=True)

    inputs = model.preprocess_inputs(text=args.prompt, image=image, audio=audio, processor=processor)
    # Model-specific speech kwargs from the analysis report go into this call.
    sequences, waveform = model.generate(**inputs, max_new_tokens=args.max_new_tokens, return_audio=True)
    prompt_len = inputs["input_ids"].shape[1]
    text = processor.tokenizer.batch_decode(sequences[:, prompt_len:], skip_special_tokens=True)[0]
    print(text)

    if waveform is None:
        raise RuntimeError("return_audio=True produced no speech")
    wave = waveform.squeeze().cpu().numpy()
    if wave.size == 0 or not np.isfinite(wave).all() or wave.std() == 0:
        raise RuntimeError(f"invalid waveform: size={wave.size}, finite={np.isfinite(wave).all()}, std={wave.std()}")
    sf.write(args.output, wave, samplerate=OUTPUT_SAMPLE_RATE)

    # The ASR pipeline resamples the 24 kHz reply itself (needs torchaudio).
    asr = pipeline("automatic-speech-recognition", model=args.asr_model)
    heard = asr({"raw": wave, "sampling_rate": OUTPUT_SAMPLE_RATE})["text"]
    duration = len(wave) / OUTPUT_SAMPLE_RATE
    print(f"duration={duration:.1f}s WER={word_error_rate(text, heard):.2f} ASR={heard!r}")


if __name__ == "__main__":
    main()
