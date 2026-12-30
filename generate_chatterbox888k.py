"""Bangladeshi Bangla TTS — Chatterbox full T3 fine-tune (~888k steps).

Model: EMTIAZZ/bangladeshi-bangla-tts-chatterbox-888k (full T3 fine-tune with a
Bangla-extended grapheme tokenizer, vocab 4240 — aspirated phonemes like খ have
their own trained tokens, unlike the LoRA kit's donor patch).
Code (src/) and frozen S3Gen/VE weights come from the sibling repo
EMTIAZZ/banglabox-bangladeshi-bangla-tts (training/ + pretrained_models/),
following the 888k repo's own inference.py recipe. CPU-only, seed=42.
Per-clause generation with inserted pauses (same as generate_chatterbox_bn.py).
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

HF888_REPO = "EMTIAZZ/bangladeshi-bangla-tts-chatterbox-888k"
HFBB_REPO = "EMTIAZZ/banglabox-bangladeshi-bangla-tts"
# NOTE: upstream recipe's min_new_tokens=150 is for full sentences; applied to
# short clauses it forces over-long generations (mostly leading silence). Use 30.
PARAMS = dict(temperature=0.3, exaggeration=0.5, cfg_weight=0.5,
              repetition_penalty=1.2, min_new_tokens=30)


def main():
    parser = argparse.ArgumentParser(description="Bangla Chatterbox 888k full fine-tune clone (CPU)")
    parser.add_argument("--text-file", required=True, help="File with Bengali text to synthesize")
    parser.add_argument("--ref-audio", default="ref_audio/sample.wav", help="Reference speaker clip")
    parser.add_argument("--speed", type=float, default=1.0, help="Tempo via ffmpeg atempo, applied last")
    parser.add_argument("--output", default="output.wav")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print(f"torch threads: {torch.get_num_threads()}")

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from generate import normalize_text
    from generate_chatterbox_bn import edge_fade, split_units
    from generate_mms_openvoice import tempo_stretch_file

    start = time.time()
    with open(args.text_file, encoding="utf-8") as f:
        raw_text = f.read()
    text = normalize_text(raw_text)
    if not text:
        sys.exit("ERROR: input text is empty after normalization")
    units = split_units(text)
    print(f"text: {len(raw_text)} chars -> {len(text)} normalized chars, {len(units)} unit(s)")

    import librosa
    import numpy as np
    import soundfile as sf
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    t0 = time.time()
    snap888 = snapshot_download(HF888_REPO, allow_patterns=["t3_bangla_888k.safetensors", "tokenizer.json"])
    snapbb = snapshot_download(HFBB_REPO, allow_patterns=["pretrained_models/**", "training/**"])
    print(f"snapshots downloaded in {time.time() - t0:.1f}s")

    # Merged base dir: frozen S3Gen/VE from Banglabox kit + 888k tokenizer
    tmp_root = tempfile.mkdtemp(prefix="chatterbox888k-")
    base_dir = os.path.join(tmp_root, "pretrained_models")
    os.makedirs(base_dir)
    src_pm = os.path.join(snapbb, "pretrained_models")
    for name in os.listdir(src_pm):
        if name != "tokenizer.json":
            os.symlink(os.path.join(src_pm, name), os.path.join(base_dir, name))
    shutil.copy(os.path.join(snap888, "tokenizer.json"), os.path.join(base_dir, "tokenizer.json"))
    with open(os.path.join(snap888, "tokenizer.json"), encoding="utf-8") as f:
        new_vocab_size = len(json.load(f)["model"]["vocab"])
    print(f"888k tokenizer vocab size: {new_vocab_size}")

    sys.path.insert(0, os.path.join(snapbb, "training"))
    from src.chatterbox_.models.t3.t3 import T3
    from src.chatterbox_.tts import ChatterboxTTS

    t0 = time.time()
    engine = ChatterboxTTS.from_local(base_dir, device="cpu")
    t3_config = engine.t3.hp
    t3_config.text_tokens_dict_size = new_vocab_size
    new_t3 = T3(hp=t3_config)
    state_dict = load_file(os.path.join(snap888, "t3_bangla_888k.safetensors"), device="cpu")
    if any(k.startswith("t3.") for k in state_dict):
        state_dict = {k[len("t3."):]: v for k, v in state_dict.items() if k.startswith("t3.")}
    new_t3.load_state_dict(state_dict, strict=True)
    engine.t3 = new_t3
    engine.t3.to("cpu").eval()
    engine.s3gen.to("cpu").eval()
    engine.ve.to("cpu").eval()
    engine.device = "cpu"
    sr = engine.sr
    print(f"888k engine loaded in {time.time() - t0:.1f}s @ {sr}Hz params={PARAMS}")

    waves = []
    # 888k AR generation sometimes degenerates into long near-silent output for a
    # unit (seed-dependent). Retry such units with a new seed / temperature.
    attempt_params = [
        dict(PARAMS),
        dict(PARAMS, temperature=0.7, min_new_tokens=0),
        dict(PARAMS, temperature=0.5, min_new_tokens=0),
    ]
    for i, (unit, pause_after) in enumerate(units, 1):
        t0 = time.time()
        wav = None
        for attempt, params in enumerate(attempt_params):
            torch.manual_seed(42 + i * 100 + attempt * 7)
            with torch.no_grad():
                raw = engine.generate(text=unit, audio_prompt_path=args.ref_audio, **params)
            cand = np.asarray(raw.squeeze().cpu().numpy(), dtype=np.float32).reshape(-1)
            try:  # strip long leading/trailing silence the model sometimes generates
                cand, _idx = librosa.effects.trim(cand, top_db=40)
            except Exception as e:
                print(f"WARNING: silence trim failed ({e}); keeping raw unit audio")
            dur = len(cand) / sr
            rms = float(np.sqrt(np.mean(cand ** 2))) if len(cand) else 0.0
            # Plausible Bengali pace: ~0.04-0.22 s/char, audible level.
            ok = 0.04 * len(unit) <= dur <= 0.22 * len(unit) + 1.0 and rms >= 0.02
            print(f"unit {i} attempt {attempt + 1}: {dur:.2f}s rms={rms:.3f} {'OK' if ok else 'degenerate, retrying'}")
            wav = cand
            if ok:
                break
        wav = edge_fade(wav, sr)
        waves.append(wav)
        if i < len(units):
            waves.append(np.zeros(int(pause_after * sr), dtype=np.float32))
        print(f"unit {i}/{len(units)}: {len(unit)} chars, {len(wav) / sr:.2f}s audio, "
              f"generated in {time.time() - t0:.1f}s (CPU, may be slow)")

    final_wave = np.concatenate(waves) if waves else np.zeros(0, dtype=np.float32)
    print(f"total with inserted pauses: {len(final_wave) / sr:.2f}s")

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
