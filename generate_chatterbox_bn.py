"""Bangla Chatterbox (Banglabox) zero-shot voice cloning — EMTIAZZ/banglabox-bangladeshi-bangla-tts.

True text+ref-audio zero-shot cloning (Chatterbox T3 + Bangla LoRA adapter + S3Gen),
bundled inference kit downloaded from Hugging Face and assembled at runtime:
  kit_root/pretrained_models -> snapshot/pretrained_models
  kit_root/adapter           -> snapshot/checkpoint/adapter
  kit_root/NEW_VOCAB_SIZE.txt <- snapshot/inference/NEW_VOCAB_SIZE.txt
CPU-only. Generation parameters are the kit's locked, ASR-validated settings.
Reuses text normalization (generate.py) and silence/tempo helpers
(generate_mms_openvoice.py) from the sibling pipelines.
"""

import argparse
import os
import shutil
import sys
import tempfile
import time

HF_REPO = "EMTIAZZ/banglabox-bangladeshi-bangla-tts"


def main():
    parser = argparse.ArgumentParser(description="Bangla Chatterbox zero-shot voice clone (CPU)")
    parser.add_argument("--text-file", required=True, help="File with Bengali text to synthesize")
    parser.add_argument("--ref-audio", default="ref_audio/sample.wav", help="Reference speaker clip (5-10s+)")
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
    text = normalize_text(raw_text)
    if not text:
        sys.exit("ERROR: input text is empty after normalization")
    chunks = chunk_text(text)
    print(f"text: {len(raw_text)} chars -> {len(text)} normalized chars, {len(chunks)} chunk(s)")

    import numpy as np
    import soundfile as sf
    from huggingface_hub import snapshot_download

    t0 = time.time()
    snapshot = snapshot_download(
        HF_REPO,
        allow_patterns=["pretrained_models/**", "checkpoint/adapter/**", "inference/**"],
    )
    print(f"kit snapshot downloaded in {time.time() - t0:.1f}s -> {snapshot}")

    tmp_root = tempfile.mkdtemp(prefix="banglabox-kit-")
    kit_root = os.path.join(tmp_root, "kit")
    os.makedirs(kit_root)
    os.symlink(os.path.join(snapshot, "pretrained_models"), os.path.join(kit_root, "pretrained_models"))
    os.symlink(os.path.join(snapshot, "checkpoint", "adapter"), os.path.join(kit_root, "adapter"))
    shutil.copy(os.path.join(snapshot, "inference", "NEW_VOCAB_SIZE.txt"),
                os.path.join(kit_root, "NEW_VOCAB_SIZE.txt"))

    sys.path.insert(0, os.path.join(snapshot, "inference"))
    from infer import BanglaTTS

    t0 = time.time()
    tts = BanglaTTS(kit_root)
    sr = tts.sr
    print(f"Bangla Chatterbox loaded in {time.time() - t0:.1f}s @ {sr}Hz (device={tts.device})")

    waves = []
    for i, chunk in enumerate(chunks, 1):
        t0 = time.time()
        wav, chunk_sr = tts.tts(chunk, args.ref_audio)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        waves.append(wav)
        print(f"chunk {i}/{len(chunks)}: {len(chunk)} chars, {len(wav) / chunk_sr:.2f}s audio, "
              f"generated in {time.time() - t0:.1f}s (CPU, may be slow)")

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
