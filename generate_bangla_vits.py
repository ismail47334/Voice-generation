"""Bangladeshi Bangla VITS (Coqui) base TTS — bangla-speech-processing/bangla_tts_{female,male}.

These are Coqui Trainer VITS checkpoints (pytorch_model.pth + Coqui config.json),
loaded with the Coqui TTS library (TTS==0.22.0), CPU-only, 22.05kHz.
Fixed single-speaker voices (no cloning yet — hear the base quality first).
Reuses text normalization (generate.py) and silence/tempo helpers
(generate_mms_openvoice.py) from the sibling pipelines.
"""

import argparse
import os
import sys
import time

REPOS = {
    "female": "bangla-speech-processing/bangla_tts_female",
    "male": "bangla-speech-processing/bangla_tts_male",
}


def bn_normalize(text):
    """Word-wise Bengali unicode normalization (bnunicodenormalizer), as in community inference."""
    try:
        from bnunicodenormalizer import Normalizer

        normalizer = Normalizer()
        words = []
        for word in text.split():
            normalized = normalizer(word)["normalized"]
            if normalized:
                words.append(normalized)
        return " ".join(words) if words else text
    except Exception as e:
        print(f"WARNING: bnunicodenormalizer unavailable ({e}); using text as-is")
        return text


def main():
    parser = argparse.ArgumentParser(description="Bangla VITS (Coqui) base TTS, CPU only")
    parser.add_argument("--text-file", required=True, help="File with Bengali text to synthesize")
    parser.add_argument("--voice", choices=["female", "male"], default="female")
    parser.add_argument("--speed", type=float, default=1.0, help="Tempo via ffmpeg atempo, applied last")
    parser.add_argument("--output", default="output.wav")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print(f"torch threads: {torch.get_num_threads()}")

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from generate import chunk_text, crossfade_join, normalize_text
    from generate_mms_openvoice import compress_silences, tempo_stretch_file

    start = time.time()
    with open(args.text_file, encoding="utf-8") as f:
        raw_text = f.read()
    text = bn_normalize(normalize_text(raw_text))
    if not text:
        sys.exit("ERROR: input text is empty after normalization")
    chunks = chunk_text(text)
    print(f"voice={args.voice} text: {len(raw_text)} chars -> {len(text)} normalized chars, {len(chunks)} chunk(s)")

    import numpy as np
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from TTS.utils.synthesizer import Synthesizer

    t0 = time.time()
    repo = REPOS[args.voice]
    model_path = hf_hub_download(repo, "pytorch_model.pth")
    config_path = hf_hub_download(repo, "config.json")
    synthesizer = Synthesizer(
        tts_checkpoint=model_path,
        tts_config_path=config_path,
        use_cuda=False,
    )
    sr = synthesizer.output_sample_rate
    print(f"Bangla VITS ({args.voice}) loaded in {time.time() - t0:.1f}s @ {sr}Hz")

    waves = []
    for i, chunk in enumerate(chunks, 1):
        t0 = time.time()
        wav = synthesizer.tts(chunk)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        waves.append(wav)
        print(f"chunk {i}/{len(chunks)}: {len(chunk)} chars, {len(wav) / sr:.2f}s audio, generated in {time.time() - t0:.1f}s")

    final_wave = crossfade_join(waves, sr, fade_seconds=0.1)
    before = len(final_wave) / sr
    final_wave = compress_silences(final_wave, sr)
    print(f"silence compression: {before:.2f}s -> {len(final_wave) / sr:.2f}s")

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    sf.write(args.output, final_wave, sr)
    if args.speed != 1.0:
        try:
            tempo_stretch_file(os.path.abspath(args.output), args.speed)
            print(f"tempo stretched x{args.speed} via ffmpeg atempo")
        except Exception as e:
            print(f"WARNING: tempo stretch failed ({e}); keeping original speed")
    print(f"SUCCESS: {args.output} ({len(final_wave) / sr:.2f}s @ {sr}Hz before tempo, "
          f"total {time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
