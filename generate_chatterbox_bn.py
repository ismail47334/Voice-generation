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


def split_units(text):
    """Split into clause/sentence units with a pause (seconds) after each.

    The kit's bn_norm deletes commas and T3 mostly ignores danda prosody, and
    packed-chunk crossfading eats inter-sentence pauses. Generating per clause
    and inserting explicit silences (comma 0.15s, danda 0.35s, ?/! 0.30s)
    restores natural narration pauses regardless of the model's punctuation handling.
    """
    import re

    from generate import chunk_text

    units = []
    sentences = [s.strip() for s in re.findall(r"[^।?!]+[।?!]?", text) if s.strip()]
    for sentence in sentences:
        ender = sentence[-1] if sentence[-1] in "।?!" else ""
        body = sentence[:-1] if ender else sentence
        end_pause = 0.35 if ender == "।" else 0.30 if ender in "?!" else 0.25
        clauses = [c.strip() for c in body.split(",") if c.strip()] or [body.strip()]
        for j, clause in enumerate(clauses):
            pause = 0.15 if j < len(clauses) - 1 else end_pause
            parts = chunk_text(clause, max_chars=150) if len(clause) > 150 else [clause]
            for k, part in enumerate(parts):
                units.append((part, pause if k == len(parts) - 1 else 0.05))
    return units


def edge_fade(wav, sr, fade_ms=10):
    import numpy as np

    n = int(sr * fade_ms / 1000)
    if len(wav) > 2 * n and n > 0:
        wav = np.asarray(wav, dtype=np.float32).copy()
        wav[:n] *= np.linspace(0, 1, n)
        wav[-n:] *= np.linspace(1, 0, n)
    return wav


def main():
    parser = argparse.ArgumentParser(description="Bangla Chatterbox zero-shot voice clone (CPU)")
    parser.add_argument("--text-file", required=True, help="File with Bengali text to synthesize")
    parser.add_argument("--ref-audio", default="ref_audio/sample.wav", help="Reference speaker clip (5-10s+)")
    parser.add_argument("--pauses", action=argparse.BooleanOptionalAction, default=True,
                        help="Per-clause generation with explicit pauses + no kit trim (default on)")
    parser.add_argument("--grapheme-fix", action=argparse.BooleanOptionalAction, default=True,
                        help="Kit grapheme repair (খ→ক donor etc.); --no-grapheme-fix keeps original embeddings")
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
    if args.pauses:
        units = split_units(text)
    else:
        units = [(c, 0.0) for c in chunk_text(text)]
    print(f"text: {len(raw_text)} chars -> {len(text)} normalized chars, {len(units)} unit(s), "
          f"pauses={'on' if args.pauses else 'off'}, grapheme_fix={args.grapheme_fix}")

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
    tts = BanglaTTS(kit_root, apply_grapheme_fix=args.grapheme_fix)
    sr = tts.sr
    print(f"Bangla Chatterbox loaded in {time.time() - t0:.1f}s @ {sr}Hz (device={tts.device})")

    waves = []
    for i, (unit, pause_after) in enumerate(units, 1):
        t0 = time.time()
        # pauses mode: kit trim off (it clips soft final vowels, e.g. জানালো->জানাল)
        wav, chunk_sr = tts.tts(unit, args.ref_audio, trim=not args.pauses)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if args.pauses:
            wav = edge_fade(wav, chunk_sr)
            waves.append(wav)
            if i < len(units):
                waves.append(np.zeros(int(pause_after * chunk_sr), dtype=np.float32))
        else:
            waves.append(wav)
        print(f"unit {i}/{len(units)}: {len(unit)} chars, {len(wav) / chunk_sr:.2f}s audio, "
              f"generated in {time.time() - t0:.1f}s (CPU, may be slow)")

    if args.pauses:
        final_wave = np.concatenate(waves) if waves else np.zeros(0, dtype=np.float32)
        print(f"pauses mode: inserted clause/sentence silences, total {len(final_wave) / sr:.2f}s "
              f"(silence compression skipped — pauses are deliberate)")
    else:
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
