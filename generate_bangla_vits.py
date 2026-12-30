"""Bangladeshi Bangla VITS (Coqui) TTS — bangla-speech-processing/bangla_tts_{female,male}.

Coqui Trainer VITS checkpoints (pytorch_model.pth + Coqui config.json) loaded with
Coqui TTS (TTS==0.22.0), CPU-only, 22.05kHz. Fixed single-speaker base voices;
with --convert (default) the base audio is converted to the --ref-audio voice
with OpenVoice v2 ToneColorConverter (same stage as generate_mms_openvoice.py).
Reuses text normalization (generate.py) and silence/tempo helpers
(generate_mms_openvoice.py) from the sibling pipelines.
"""

import argparse
import os
import sys
import tempfile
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
    parser.add_argument("--convert", action=argparse.BooleanOptionalAction, default=True,
                        help="Convert base voice to --ref-audio voice with OpenVoice v2 (default on)")
    parser.add_argument("--ref-audio", default="ref_audio/sample.wav", help="Target voice reference clip")
    parser.add_argument("--tau", type=float, default=0.3, help="Voice conversion strength (OpenVoice default 0.3)")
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

    # --- Optional Stage 2: OpenVoice v2 conversion to the reference voice ----
    converter, target_se = None, None
    if args.convert:
        t0 = time.time()
        ov_config = hf_hub_download("myshell-ai/OpenVoiceV2", "converter/config.json")
        ov_ckpt = hf_hub_download("myshell-ai/OpenVoiceV2", "converter/checkpoint.pth")
        from openvoice.api import OpenVoiceBaseClass, ToneColorConverter

        # Upstream bug workaround: ToneColorConverter forwards enable_watermark to
        # OpenVoiceBaseClass.__init__, which rejects it. Build base directly, watermark off.
        converter = object.__new__(ToneColorConverter)
        OpenVoiceBaseClass.__init__(converter, ov_config, device="cpu")
        converter.watermark_model = None
        converter.version = getattr(converter.hps, "_version_", "v1")
        converter.load_ckpt(ov_ckpt)
        target_se = converter.extract_se([args.ref_audio])
        print(f"OpenVoice converter + target embedding ready in {time.time() - t0:.1f}s")
    else:
        print("OpenVoice conversion disabled (--no-convert): output is raw Bangla VITS base audio")

    waves = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, chunk in enumerate(chunks, 1):
            t0 = time.time()
            wav = synthesizer.tts(chunk)
            wav = np.asarray(wav, dtype=np.float32).reshape(-1)
            t_base = time.time() - t0

            t_conv = 0.0
            if args.convert:
                t0 = time.time()
                base_wav = os.path.join(tmp, f"base_{i}.wav")
                sf.write(base_wav, wav, sr)
                source_se = converter.extract_se([base_wav])
                conv_wav = os.path.join(tmp, f"conv_{i}.wav")
                converter.convert(base_wav, source_se, target_se, conv_wav, tau=args.tau)
                wav, _sr = sf.read(conv_wav)
                if wav.ndim > 1:
                    wav = wav[:, 0]
                wav = np.asarray(wav, dtype=np.float32).reshape(-1)
                t_conv = time.time() - t0

            waves.append(wav)
            print(f"chunk {i}/{len(chunks)}: {len(chunk)} chars, {len(wav) / sr:.2f}s audio "
                  f"(BanglaVITS {t_base:.1f}s, OpenVoice convert {t_conv:.1f}s)")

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
