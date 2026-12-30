"""Bengali voice clone, lightweight CPU pipeline (per GitHub Actions screenshot recipe):

  1. facebook/mms-tts-ben (VITS)  -> clean, intelligible Bengali base audio (16kHz)
  2. OpenVoice v2 ToneColorConverter -> converts base audio to the reference voice (22.05kHz)

CPU-only; SR of the final file is 22050 Hz. Text normalization/chunking is reused
from generate.py (digits -> Bengali words, emoji stripped, <=150 char chunks).
"""

import argparse
import os
import sys
import tempfile
import time

MMS_MODEL = "facebook/mms-tts-ben"
OV_REPO = "myshell-ai/OpenVoiceV2"
OV_CONFIG = "converter/config.json"
OV_CKPT = "converter/checkpoint.pth"
DEVICE = "cpu"


def compress_silences(wave, sr, threshold=0.01, min_gap_s=0.20, keep_s=0.15):
    """Shorten silent runs >= min_gap_s down to keep_s (MMS-Ben pauses excessively)."""
    import numpy as np

    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    frame = max(1, int(sr * 0.01))  # 10ms frames
    n_frames = len(wave) // frame
    if n_frames == 0:
        return wave
    amp = np.abs(wave[: n_frames * frame].reshape(n_frames, frame)).max(axis=1)
    silent = amp < threshold
    min_gap_frames = int(min_gap_s * sr / frame)
    keep_samples = int(keep_s * sr)
    parts, i = [], 0
    while i < n_frames:
        j = i
        while j < n_frames and silent[j] == silent[i]:
            j += 1
        if silent[i] and (j - i) >= min_gap_frames:
            parts.append(wave[i * frame: i * frame + keep_samples])
        else:
            parts.append(wave[i * frame: j * frame])
        i = j
    parts.append(wave[n_frames * frame:])
    return np.concatenate(parts) if parts else wave


def tempo_stretch_file(wav_path, speed):
    """Pitch-preserved tempo change via ffmpeg atempo (WSOLA), applied last."""
    import subprocess

    filters, rate = [], float(speed)
    while rate > 2.0:
        filters.append(2.0)
        rate /= 2.0
    while rate < 0.5:
        filters.append(0.5)
        rate *= 2.0
    filters.append(rate)
    filter_expr = ",".join(f"atempo={f:.4f}" for f in filters)
    tmp = wav_path + ".stretched.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", wav_path, "-filter:a", filter_expr, tmp],
        check=True, capture_output=True, text=True,
    )
    os.replace(tmp, wav_path)


def main():
    parser = argparse.ArgumentParser(description="MMS-TTS-Ben + OpenVoice v2 Bengali voice clone (CPU)")
    parser.add_argument("--text-file", required=True, help="File with Bengali text to synthesize")
    parser.add_argument("--ref-audio", default="ref_audio/sample.wav",
                        help="Target voice reference clip (5-10s clean Bengali)")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=0.3, help="Voice conversion strength (OpenVoice default 0.3)")
    parser.add_argument("--convert", action=argparse.BooleanOptionalAction, default=True,
                        help="Convert to ref voice with OpenVoice v2 (default on; --no-convert = MMS base only)")
    parser.add_argument("--output", default="output.wav")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print(f"torch threads: {torch.get_num_threads()}")

    # Reuse normalization/chunking from the F5-TTS script (pure functions, no heavy imports there)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from generate import chunk_text, crossfade_join, normalize_text

    start = time.time()
    with open(args.text_file, encoding="utf-8") as f:
        raw_text = f.read()
    text = normalize_text(raw_text)
    if not text:
        sys.exit("ERROR: input text is empty after normalization")
    chunks = chunk_text(text)
    print(f"text: {len(raw_text)} chars -> {len(text)} normalized chars, {len(chunks)} chunk(s)")

    import librosa
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, VitsModel

    # --- Stage 1: MMS base audio (per chunk) ---------------------------------
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MMS_MODEL)
    mms_model = VitsModel.from_pretrained(MMS_MODEL).to(DEVICE).eval()
    print(f"MMS model loaded in {time.time() - t0:.1f}s")

    # --- Stage 2: OpenVoice v2 tone converter (skipped with --no-convert) ----
    converter, target_se = None, None
    if args.convert:
        t0 = time.time()
        config_path = hf_hub_download(OV_REPO, OV_CONFIG)
        ckpt_path = hf_hub_download(OV_REPO, OV_CKPT)
        from openvoice.api import OpenVoiceBaseClass, ToneColorConverter

        # Upstream bug: ToneColorConverter.__init__ forwards enable_watermark to
        # OpenVoiceBaseClass.__init__, which rejects it (TypeError). Construct the
        # base part directly and disable the watermark model ourselves instead.
        converter = object.__new__(ToneColorConverter)
        OpenVoiceBaseClass.__init__(converter, config_path, device=DEVICE)
        converter.watermark_model = None
        converter.version = getattr(converter.hps, "_version_", "v1")
        converter.load_ckpt(ckpt_path)
        print(f"OpenVoice converter loaded in {time.time() - t0:.1f}s")

        t0 = time.time()
        target_se = converter.extract_se([args.ref_audio])
        print(f"target speaker embedding extracted in {time.time() - t0:.1f}s")
    else:
        print("OpenVoice conversion disabled (--no-convert): output is raw MMS base audio")

    mms_sr = mms_model.config.sampling_rate
    print(f"speed={args.speed} (applied last via ffmpeg atempo, after conversion)")
    converted_waves, out_sr = [], 22050 if args.convert else mms_sr
    with tempfile.TemporaryDirectory() as tmp:
        for i, chunk in enumerate(chunks, 1):
            t0 = time.time()
            inputs = tokenizer(chunk, return_tensors="pt")
            with torch.no_grad():
                waveform = mms_model(**inputs).waveform
            audio_np = waveform[0].float().numpy()
            # Trim leading/trailing silence only. Tempo is adjusted AFTER voice
            # conversion (stretching the base audibly degraded OpenVoice conversion).
            audio_np, _idx = librosa.effects.trim(audio_np, top_db=40)
            base_wav = os.path.join(tmp, f"base_{i}.wav")
            sf.write(base_wav, audio_np, mms_sr)
            base_dur = len(audio_np) / mms_sr
            t_mms = time.time() - t0

            if args.convert:
                t0 = time.time()
                source_se = converter.extract_se([base_wav])
                conv_wav = os.path.join(tmp, f"conv_{i}.wav")
                converter.convert(base_wav, source_se, target_se, conv_wav, tau=args.tau)
                converted, out_sr = sf.read(conv_wav)
                if converted.ndim > 1:
                    converted = converted[:, 0]
                t_conv = time.time() - t0
                timing = f"MMS {t_mms:.1f}s, OpenVoice convert {t_conv:.1f}s"
            else:
                converted, _sr = sf.read(base_wav)
                if converted.ndim > 1:
                    converted = converted[:, 0]
                timing = f"MMS {t_mms:.1f}s, no conversion"

            converted_waves.append(converted)
            print(f"chunk {i}/{len(chunks)}: {len(chunk)} chars, base {base_dur:.2f}s @ {mms_sr}Hz ({timing})")

    final_wave = crossfade_join(converted_waves, out_sr, fade_seconds=0.1)
    before = len(final_wave) / out_sr
    final_wave = compress_silences(final_wave, out_sr)
    print(f"silence compression: {before:.2f}s -> {len(final_wave) / out_sr:.2f}s")

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    sf.write(args.output, final_wave, out_sr)
    if args.speed != 1.0:
        try:
            tempo_stretch_file(os.path.abspath(args.output), args.speed)
            print(f"tempo stretched x{args.speed} via ffmpeg atempo")
        except Exception as e:
            print(f"WARNING: tempo stretch failed ({e}); keeping original speed")
    print(f"SUCCESS: {args.output} ({len(final_wave) / out_sr:.2f}s @ {out_sr}Hz, "
          f"total {time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
