#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forced-alignment SRT builder (Bengali) — Whisper + script.

Why: Gemini timestamps drifted from the real voice. This runs faster-whisper
with word timestamps, then maps the *known* script words onto the audio by
character-level alignment (robust to ASR spelling slips), interpolating any
word Whisper missed. Output timing is anchored to the actual audio.

Inputs (env):
  AUDIO_PATH     default input/voice.mp3
  SCRIPT_PATH    default input/script.txt   (ground-truth text)
  MAX_WORDS      default 4
  MIN_WORDS      default 2
  WHISPER_MODEL  default medium   (tiny|base|small|medium|large-v3)
  OUT_SRT        default output/voice.srt
  OUT_JSON       default output/voice.words.json
  PAD            default 0.05  (cue end padding, s)

Writes: SRT, per-word JSON, and a report to stdout.
"""
from __future__ import annotations

import os
import re
import sys
import json
import difflib

AUDIO = os.environ.get("AUDIO_PATH", "input/voice.mp3")
SCRIPT = os.environ.get("SCRIPT_PATH", "input/script.txt")
MAXW = int(os.environ.get("MAX_WORDS", "4"))
MINW = int(os.environ.get("MIN_WORDS", "2"))
MODEL = os.environ.get("WHISPER_MODEL", "medium")
OUT_SRT = os.environ.get("OUT_SRT", "output/voice.srt")
OUT_JSON = os.environ.get("OUT_JSON", "output/voice.words.json")
PAD = float(os.environ.get("PAD", "0.05"))

STRONG = "।?!.,:;—–"


def norm(s: str) -> str:
    """Keep only letters/digits (Bengali + Latin). Lowercase Latin."""
    s = s.lower()
    return re.sub(r"[^\w\u0980-\u09FF]", "", s, flags=re.UNICODE)


def fmt(t: float) -> str:
    if t < 0:
        t = 0.0
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main() -> None:
    script_text = open(SCRIPT, encoding="utf-8").read().replace("\n", " ")
    tokens = script_text.split()
    tok_norm = [norm(t) for t in tokens]

    print(f"== script: {len(tokens)} tokens")
    print(f"== audio : {AUDIO}")

    from faster_whisper import WhisperModel

    model = WhisperModel(MODEL, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        AUDIO, language="bn", word_timestamps=True, vad_filter=True,
        beam_size=5, condition_on_previous_text=False,
    )
    asr = []  # (norm_text, start, end, raw)
    for seg in segments:
        for w in (seg.words or []):
            raw = (w.word or "").strip()
            nt = norm(raw)
            if not nt:
                continue
            st, en = w.start, w.end
            if st is None:
                st = seg.start
            if en is None or en <= st:
                en = st + 0.12
            asr.append((nt, float(st), float(en), raw))

    print(f"== whisper: {len(asr)} words, lang={getattr(info,'language',None)} "
          f"prob={getattr(info,'language_probability',0):.2f}")

    if not asr:
        sys.exit("Whisper produced no words")

    # ---- character streams with index maps
    asr_chars, asr_cw = [], []
    for wi, (t, s, e, _r) in enumerate(asr):
        for ch in t:
            asr_chars.append(ch)
            asr_cw.append(wi)
    asr_str = "".join(asr_chars)

    scr_chars, scr_ct = [], []
    for ti, t in enumerate(tok_norm):
        for ch in t:
            scr_chars.append(ch)
            scr_ct.append(ti)
    scr_str = "".join(scr_chars)

    sm = difflib.SequenceMatcher(None, asr_str, scr_str, autojunk=False)

    # collect matched asr word indices per script token
    matched = {}  # ti -> list of asr word idx
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            ti = scr_ct[b + k]
            wi = asr_cw[a + k]
            matched.setdefault(ti, set()).add(wi)

    # per-token times
    times = [None] * len(tokens)
    for ti, wis in matched.items():
        ws = sorted(wis)
        st = min(asr[i][1] for i in ws)
        en = max(asr[i][2] for i in ws)
        times[ti] = [st, en]

    known = sum(1 for x in times if x)

    # ---- interpolate missing runs
    # average seconds per normalized char from known tokens
    tot_ch = sum(len(tok_norm[i]) for i, x in enumerate(times) if x)
    tot_dt = sum(times[i][1] - times[i][0] for i, x in enumerate(times) if x)
    spc = (tot_dt / tot_ch) if tot_ch and tot_dt > 0 else 0.09

    def fill_run(i0, i1, left_end, right_start):
        # tokens i0..i1-1 are unknown
        run = list(range(i0, i1))
        lens = [max(1, len(tok_norm[i])) for i in run]
        if left_end is not None and right_start is not None:
            span = max(right_start - left_end, 0.10)
        elif left_end is not None:
            span = sum(l * spc for l in lens)
            right_start = left_end + span
        else:
            span = sum(l * spc for l in lens)
            left_end = max(0.0, right_start - span) if right_start is not None else 0.0
            right_start = left_end + span
        total = sum(lens)
        t = left_end
        for i, l in zip(run, lens):
            d = span * l / total
            times[i] = [t, t + max(0.08, d)]
            t += d

    i = 0
    while i < len(times):
        if times[i] is None:
            j = i
            while j < len(times) and times[j] is None:
                j += 1
            le = times[i - 1][1] if i > 0 else None
            rs = times[j][0] if j < len(times) else None
            fill_run(i, j, le, rs)
            i = j
        else:
            i += 1

    # ---- enforce monotonic, min duration
    for i in range(len(times)):
        s, e = times[i]
        if i > 0 and s < times[i - 1][1]:
            s = times[i - 1][1]
        if e - s < 0.08:
            e = s + 0.08
        times[i] = [s, e]

    # ---- group into cues
    cues = []
    i = 0
    n = len(tokens)
    while i < n:
        j = i
        while j < n:
            cnt = j - i + 1
            dur = times[j][1] - times[i][0]
            if cnt > MAXW:
                break
            # can we end here?
            end_ok = (tokens[j][-1:] in STRONG) or (cnt >= MINW and dur >= 2.4)
            if cnt >= MINW and end_ok:
                break
            j += 1
        j = min(j, n - 1)
        if j < i:
            j = i
        st = times[i][0]
        en = times[j][1]
        # small pad, but not past next cue
        nxt = times[j + 1][0] if j + 1 < n else en + 10
        en = min(en + PAD, nxt - 0.02)
        if en - st < 0.25:
            en = st + 0.25
        text = " ".join(tokens[i:j + 1])
        cues.append((st, en, text))
        i = j + 1

    # ---- write SRT
    os.makedirs(os.path.dirname(OUT_SRT) or ".", exist_ok=True)
    with open(OUT_SRT, "w", encoding="utf-8") as f:
        for k, (st, en, text) in enumerate(cues, 1):
            f.write(f"{k}\n{fmt(st)} --> {fmt(en)}\n{text}\n\n")

    # ---- per-word json
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump([{"w": tokens[i], "s": round(times[i][0], 3), "e": round(times[i][1], 3),
                    "matched": bool(matched.get(i))} for i in range(n)], f,
                  ensure_ascii=False, indent=0)

    # ---- report
    dur = max(times[-1][1], 1e-6)
    covered = sum(en - st for st, en, _ in cues)
    gaps = [cues[k + 1][0] - cues[k][1] for k in range(len(cues) - 1)]

    print("\n=== SRT REPORT (whisper-forced) ===")
    print(f"model          : {MODEL}")
    print(f"audio dur      : {dur:.2f}s")
    print(f"cues           : {len(cues)}")
    print(f"words          : {n}")
    print(f"asr words      : {len(asr)}")
    print(f"script matched : {known}/{n} = {100*known/n:.1f}%  (বাকি ইন্টারপোলেট)")
    print(f"max words/cue  : {max(len(c[2].split()) for c in cues)}")
    print(f"first cue      : {cues[0][0]:.2f}s")
    print(f"last cue end   : {cues[-1][1]:.2f}s")
    print(f"max gap        : {max(gaps) if gaps else 0:.2f}s")
    print(f"coverage       : {100*covered/dur:.1f}%")
    print("\n--- first 12 cues ---")
    for k, (st, en, text) in enumerate(cues[:12], 1):
        print(f"{k:>3}  {st:7.2f}-{en:7.2f}  {text}")
    print(f"\nWROTE {OUT_SRT} ({len(cues)} cues) and {OUT_JSON}")


if __name__ == "__main__":
    main()