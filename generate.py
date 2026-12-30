"""CPU-only Bengali zero-shot voice cloning with F5-TTS (OpenBible Bengali).

Model: multilingual-tts/F5-TTS-OpenBible-Bengali (F5-TTS architecture, vocos, 24kHz).
Runs fully on CPU; intended for GitHub Actions (see .github/workflows/generate-voice.yml).
"""

import argparse
import os
import re
import sys
import time

HF_REPO = "multilingual-tts/F5-TTS-OpenBible-Bengali"
CKPT_FILE = "model_last.pt"
VOCAB_FILE = "vocab.txt"
# NOTE: actual filename on HF (there is no "F5-TTS_OpenBible_Bengali.yaml")
CONFIG_FILE = "F5TTS_v1_Base_Open_Bible_Bengali.yaml"
VOCODER_NAME = "vocos"
DEVICE = "cpu"
MAX_CHUNK_CHARS = 150
CROSSFADE_SECONDS = 0.15

# ---------------------------------------------------------------------------
# Text normalization / chunking (pure functions, no heavy imports needed)
# ---------------------------------------------------------------------------

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

_BN_0_99 = [
    "শূন্য", "এক", "দুই", "তিন", "চার", "পাঁচ", "ছয়", "সাত", "আট", "নয়",
    "দশ", "এগারো", "বারো", "তেরো", "চোদ্দ", "পনেরো", "ষোলো", "সতেরো", "আঠারো", "উনিশ",
    "বিশ", "একুশ", "বাইশ", "তেইশ", "চব্বিশ", "পঁচিশ", "ছাব্বিশ", "সাতাশ", "আঠাশ", "ঊনত্রিশ",
    "ত্রিশ", "একত্রিশ", "বত্রিশ", "তেত্রিশ", "চৌত্রিশ", "পঁয়ত্রিশ", "ছত্রিশ", "সাঁইত্রিশ", "আটত্রিশ", "ঊনচল্লিশ",
    "চল্লিশ", "একচল্লিশ", "বিয়াল্লিশ", "তেতাল্লিশ", "চুয়াল্লিশ", "পয়তাল্লিশ", "ছেচল্লিশ", "সাতচল্লিশ", "আটচল্লিশ", "ঊনপঞ্চাশ",
    "পঞ্চাশ", "একান্ন", "বায়ান্ন", "তিপ্পান্ন", "চুয়ান্ন", "পঞ্চান্ন", "ছাপ্পান্ন", "সাতান্ন", "আটান্ন", "ঊনষাট",
    "ষাট", "একষট্টি", "বাষট্টি", "তেষট্টি", "চৌষট্টি", "পঁয়ষট্টি", "ছেষট্টি", "সাতষট্টি", "আটষট্টি", "ঊনসত্তর",
    "সত্তর", "একাত্তর", "বাহাত্তর", "তিয়াত্তর", "চুয়াত্তর", "পঁচাত্তর", "ছিয়াত্তর", "সাতাত্তর", "আটাত্তর", "ঊনআশি",
    "আশি", "একাশি", "বিরাশি", "তিরাশি", "চুরাশি", "পঁচাশি", "ছিয়াশি", "সাতাশি", "আটাশি", "ঊননব্বই",
    "নব্বই", "একানব্বই", "বিরানব্বই", "তিরানব্বই", "চুরানব্বই", "পঁচানব্বই", "ছিয়ানব্বই", "সাতানব্বই", "আটানব্বই", "নিরানব্বই",
]


def _bn_below_1000(n):
    parts = []
    if n >= 100:
        h = n // 100
        parts.append("একশ" if h == 1 else _BN_0_99[h] + "শ")
        n %= 100
    if n:
        parts.append(_BN_0_99[n])
    return " ".join(parts)


def bn_number_words(n):
    """Integer (< 10^9) to Bengali spoken words, South-Asian grouping."""
    if n == 0:
        return _BN_0_99[0]
    parts = []
    if n >= 10_000_000:  # কোটি
        parts.append(_bn_below_1000(n // 10_000_000) + " কোটি")
        n %= 10_000_000
    if n >= 100_000:  # লাখ
        parts.append(_BN_0_99[n // 100_000] + " লাখ")
        n %= 100_000
    if n >= 1_000:  # হাজার
        parts.append(_BN_0_99[n // 1_000] + " হাজার")
        n %= 1_000
    if n:
        parts.append(_bn_below_1000(n))
    return " ".join(parts)


def _number_repl(m):
    token = m.group(0).replace(",", "")
    if "." in token:
        int_part, frac_part = token.split(".", 1)
        int_words = bn_number_words(int(int_part)) if int_part else _BN_0_99[0]
        frac_words = " ".join(_BN_0_99[int(d)] for d in frac_part)
        return f"{int_words} দশমিক {frac_words}"
    n = int(token)
    if n >= 1_000_000_000:  # too large: digit-by-digit fallback
        return " ".join(_BN_0_99[int(d)] for d in token)
    return bn_number_words(n)


def normalize_text(text):
    """BN/EN digits -> Bengali words; drop emoji and other symbols."""
    text = text.translate(_BN_DIGITS)
    text = re.sub(r"\d[\d,]*(?:\.\d+)?", _number_repl, text)
    # Keep Bengali block, Latin letters, spaces, basic punctuation.
    # NOTE: danda (।) is U+0964, just below the Bengali block (U+0980-) — keep it explicitly,
    # otherwise sentence splitting on । breaks.
    text = re.sub(r"[^\u0964\u0980-\u09FFA-Za-z .,?!;:'\"()\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def chunk_text(text, max_chars=MAX_CHUNK_CHARS):
    """Split on sentence enders (। ? !), pack sentences into <= max_chars chunks."""
    sentences = [s.strip() for s in re.findall(r"[^।?!]+[।?!]?", text) if s.strip()]
    chunks, current = [], ""
    for sentence in sentences:
        parts = [sentence] if len(sentence) <= max_chars else _split_long(sentence, max_chars)
        for part in parts:
            if current and len(current) + 1 + len(part) > max_chars:
                chunks.append(current)
                current = part
            else:
                current = f"{current} {part}".strip()
    if current:
        chunks.append(current)
    return chunks


def _split_long(sentence, max_chars):
    parts, current = [], ""
    for word in sentence.split():
        if len(word) > max_chars:  # single over-long word: hard cut
            if current:
                parts.append(current)
                current = ""
            parts.extend(word[i:i + max_chars] for i in range(0, len(word), max_chars))
        elif current and len(current) + 1 + len(word) > max_chars:
            parts.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        parts.append(current)
    return parts


def crossfade_join(waves, sample_rate, fade_seconds=CROSSFADE_SECONDS):
    """Join numpy waves with linear crossfades (same scheme as upstream F5-TTS)."""
    import numpy as np

    if not waves:
        return None
    result = waves[0]
    fade = int(fade_seconds * sample_rate)
    for nxt in waves[1:]:
        f = min(fade, len(result), len(nxt))
        if f <= 0:
            result = np.concatenate([result, nxt])
            continue
        overlap = result[-f:] * np.linspace(1, 0, f) + nxt[:f] * np.linspace(0, 1, f)
        result = np.concatenate([result[:-f], overlap, nxt[f:]])
    return result


# ---------------------------------------------------------------------------
# Model loading / generation (heavy imports kept inside main)
# ---------------------------------------------------------------------------

def load_bengali_model(device=DEVICE):
    import torch
    from huggingface_hub import hf_hub_download
    from hydra.utils import get_class
    from omegaconf import OmegaConf

    from f5_tts.infer.utils_infer import load_model, load_vocoder

    ckpt_path = hf_hub_download(HF_REPO, CKPT_FILE)
    vocab_path = hf_hub_download(HF_REPO, VOCAB_FILE)
    config_path = hf_hub_download(HF_REPO, CONFIG_FILE)
    print(f"checkpoint: {ckpt_path}\nvocab: {vocab_path}\nconfig: {config_path}")

    model_cfg = OmegaConf.load(config_path)
    model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
    model_arc = model_cfg.model.arch

    vocoder = load_vocoder(VOCODER_NAME, device=device)

    try:
        model_obj = load_model(
            model_cls, model_arc, ckpt_path,
            mel_spec_type=VOCODER_NAME, vocab_file=vocab_path,
            use_ema=True, device=device,
        )
    except Exception as e:
        print(f"EMA weights not usable ({e}); retrying with use_ema=False ...")
        model_obj = load_model(
            model_cls, model_arc, ckpt_path,
            mel_spec_type=VOCODER_NAME, vocab_file=vocab_path,
            use_ema=False, device=device,
        )
    return model_obj, vocoder


def main():
    parser = argparse.ArgumentParser(description="Bengali F5-TTS voice clone (CPU only)")
    parser.add_argument("--text-file", required=True, help="File with Bengali text to synthesize")
    parser.add_argument("--ref-audio", required=True, help="Reference audio (5-10s clean Bengali clip)")
    parser.add_argument("--ref-text", default="", help="Exact transcript of --ref-audio (fallback: ref_text.txt)")
    parser.add_argument("--nfe-step", type=int, default=16)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--output", default="output.wav")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print(f"torch threads: {torch.get_num_threads()}")

    with open(args.text_file, encoding="utf-8") as f:
        raw_text = f.read()
    text = normalize_text(raw_text)
    if not text:
        sys.exit("ERROR: input text is empty after normalization")

    ref_text = args.ref_text.strip()
    if not ref_text and os.path.exists("ref_text.txt"):
        with open("ref_text.txt", encoding="utf-8") as f:
            ref_text = f.read().strip()
    if not ref_text:
        sys.exit("ERROR: no --ref-text given and ref_text.txt not found")
    ref_text = normalize_text(ref_text)

    chunks = chunk_text(text)
    print(f"text: {len(raw_text)} chars -> {len(text)} normalized chars, {len(chunks)} chunk(s)")

    from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text

    start = time.time()
    model_obj, vocoder = load_bengali_model()
    print(f"model loaded in {time.time() - start:.1f}s")

    ref_audio_processed, ref_text_processed = preprocess_ref_audio_text(args.ref_audio, ref_text)

    waves, sample_rate = [], 24000
    for i, chunk in enumerate(chunks, 1):
        t0 = time.time()
        wav, sr, _spec = infer_process(
            ref_audio_processed, ref_text_processed, chunk,
            model_obj, vocoder,
            mel_spec_type=VOCODER_NAME,
            cross_fade_duration=CROSSFADE_SECONDS,
            nfe_step=args.nfe_step,
            speed=args.speed,
            device=DEVICE,
        )
        elapsed = time.time() - t0
        if wav is None:
            sys.exit(f"ERROR: chunk {i} produced no audio")
        waves.append(wav)
        sample_rate = sr
        print(f"chunk {i}/{len(chunks)}: {len(chunk)} chars, {len(wav) / sr:.2f}s audio, generated in {elapsed:.1f}s")

    final_wave = crossfade_join(waves, sample_rate)

    import soundfile as sf

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    sf.write(args.output, final_wave, sample_rate)
    print(f"SUCCESS: {args.output} ({len(final_wave) / sample_rate:.2f}s @ {sample_rate}Hz, "
          f"total {time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
