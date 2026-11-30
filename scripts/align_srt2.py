#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forced-alignment SRT builder v2 (Bengali).

Fix over v1: single-pass Whisper stopped after the first 30 s window
(92 words / 31 s for a 127 s file). v2 decodes the audio to PCM, cuts it into
~24 s chunks at the quietest point near each boundary, transcribes every chunk
separately with VAD OFF, and offsets the word timestamps. Coverage is then
asserted against the real audio duration.

Then: character-level alignment of the *known script* onto ASR words
(difflib), linear interpolation for missed words, monotonic + non-overlapping
cue grouping.

Env:
  AUDIO_PATH   default input/voice.mp3
  SCRIPT_PATH  default input/script.txt
  MAX_WORDS    default 4
  MIN_WORDS    default 2
  WHISPER_MODEL default medium
  OUT_SRT / OUT_JSON / PAD
  CHUNK        default 24 (seconds)
"""
from __future__ import annotations

import os
import re
import sys
import json
import wave
import subprocess
import difflib

import numpy as np

AUDIO = os.environ.get("AUDIO_PATH", "input/voice.mp3")
SCRIPT = os.environ.get("SCRIPT_PATH", "input/script.txt")
MAXW = int(os.environ.get("MAX_WORDS", "4"))
MINW = int(os.environ.get("MIN_WORDS", "2"))
MODEL = os.environ.get("WHISPER_MODEL", "medium")
OUT_SRT = os.environ.get("OUT_SRT", "output/voice.srt")
OUT_JSON = os.environ.get("OUT_JSON", "output/voice.words.json")
PAD = float(os.environ.get("PAD", "0.05"))
CHUNK = float(os.environ.get("CHUNK", "24"))
SR = 16000

STRONG = "।?!.,:;—–"


def norm(s: str) -> str:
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


def decode(src: str, dst: str) -> float:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-ac", "1",
                    "-ar", str(SR), "-c:a", "pcm_s16le", dst], check=True)
    with wave.open(dst, "rb") as w:
        return w.getnframes() / w.getframerate()


def read_pcm(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def write_pcm(path: str, a: np.ndarray) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())


def cut_points(a: np.ndarray, chunk: float) -> list[int]:
    """Split positions (~chunk s apart) moved to the quietest 50 ms near each,
    staying away from the chunk edges."""
    n = len(a)
    step = int(chunk * SR)
    win = int(0.05 * SR)
    search = int(3.0 * SR)
    pts, pos = [], step
    while pos < n - int(3 * SR):
        lo, hi = max(int(2 * SR), pos - search), min(n - win, pos + search)
        seg = a[lo:hi]
        # frame energies
        k = len(seg) // win
        e = np.array([np.sum(np.abs(seg[i * win:(i + 1) * win])) for i in range(max(1, k))])
        pts.append(lo + int(np.argmin(e)) * win)
        pos = pts[-1] + step
    return pts


def transcribe_chunks(model, a: np.ndarray, tmp: str):
    """Return list of (norm, start, end, raw) for the whole file."""
    cuts = [0] + cut_points(a, CHUNK) + [len(a)]
    out = []
    for i in range(len(cuts) - 1):
        s0, s1 = cuts[i], cuts[i + 1]
        if s1 - s0 < int(0.4 * SR):
            continue
        p = f"{tmp}/chunk{i:02d}.wav"
        write_pcm(p, a[s0:s1])
        off = s0 / SR
        segs, _info = model.transcribe(
            p, language="bn", word_timestamps=True, vad_filter=False,
            beam_size=5, condition_on_previous_text=False, temperature=0.0,
        )
        cnt = 0
        for seg in segs:
            for w in (seg.words or []):
                raw = (w.word or "").strip()
                nt = norm(raw)
                if not nt:
                    continue
                st = off + (w.start if w.start is not None else seg.start)
                en = off + (w.end if w.end is not None else seg.end)
                if en <= st:
                    en = st + 0.12
                out.append((nt, float(st), float(en), raw))
                cnt += 1
        print(f"   chunk {i}: {off:6.1f}-{off + (s1 - s0) / SR:6.1f}s  asr={cnt} w")
    return out


def main() -> None:
    script_text = open(SCRIPT, encoding="utf-8").read().replace("\n", " ")
    tokens = script_text.split()
    tok_norm = [norm(t) for t in tokens]

    tmp = "tmp_align"
    os.makedirs(tmp, exist_ok=True)
    wav = f"{tmp}/full.wav"
    dur = decode(AUDIO, wav)
    a = read_pcm(wav)

    print(f"== script: {len(tokens)} tokens")
    print(f"== audio : {AUDIO}  dur={dur:.2f}s  sr={SR}")

    from faster_whisper import WhisperModel

    model = WhisperModel(MODEL, device="cpu", compute_type="int8")
    asr = transcribe_chunks(model, a, tmp)
    print(f"== whisper: {len(asr)} words")
    if not asr:
        sys.exit("Whisper produced no words")
    last = max(e for _, _, e, _ in asr)
    print(f"== whisper covers up to {last:.2f}s / {dur:.2f}s")
    if last < dur * 0.80:
        sys.exit(f"Whisper coverage too low ({last:.1f}s of {dur:.1f}s) — refusing to write SRT")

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
    matched: dict[int, set] = {}
    for a_i, b_i, size in sm.get_matching_blocks():
        for k in range(size):
            matched.setdefault(scr_ct[b_i + k], set()).add(asr_cw[a_i + k])

    times = [None] * len(tokens)
    for ti, wis in matched.items():
        ws = sorted(wis)
        times[ti] = [min(asr[i][1] for i in ws), max(asr[i][2] for i in ws)]

    known = sum(1 for x in times if x)
    print(f"== script matched: {known}/{len(tokens)} = {100 * known / len(tokens):.1f}%")

    # ---- interpolate missing runs
    tot_ch = sum(len(tok_norm[i]) for i, x in enumerate(times) if x)
    tot_dt = sum(times[i][1] - times[i][0] for i, x in enumerate(times) if x)
    spc = (tot_dt / tot_ch) if tot_ch and tot_dt > 0 else 0.09

    i = 0
    while i < len(times):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(times) and times[j] is None:
            j += 1
        lens = [max(1, len(tok_norm[k])) for k in range(i, j)]
        le = times[i - 1][1] if i > 0 else None
        rs = times[j][0] if j < len(times) else None
        if le is not None and rs is not None:
            span = max(rs - le, 0.10)
        else:
            span = sum(l * spc for l in lens)
            if le is None:
                le = max(0.0, (rs - span)) if rs is not None else 0.0
            rs = le + span
        total = sum(lens) or 1
        t = le
        for k, l in zip(range(i, j), lens):
            d = span * l / total
            times[k] = [t, t + max(0.08, d)]
            t += d
        i = j

    # ---- monotonic + min duration + clamp
    for i in range(len(times)):
        s, e = times[i]
        if i > 0 and s < times[i - 1][1]:
            s = times[i - 1][1]
        s = min(s, dur - 0.12)
        if e - s < 0.08:
            e = s + 0.08
        times[i] = [s, min(e, dur)]

    # ---- group into cues
    cues = []
    i, n = 0, len(tokens)
    while i < n:
        j = i
        while j < n:
            cnt = j - i + 1
            durc = times[j][1] - times[i][0]
            if cnt > MAXW:
                break
            if cnt >= MINW and ((tokens[j][-1:] in STRONG) or durc >= 2.4):
                break
            j += 1
        j = min(j, n - 1)
        st, en = times[i][0], times[j][1]
        nxt = times[j + 1][0] if j + 1 < n else dur
        en = min(en + PAD, nxt - 0.02)
        if en - st < 0.28:
            en = min(st + 0.28, nxt)
        cues.append([st, en, " ".join(tokens[i:j + 1])])
        i = j + 1

    # ---- no overlap, no zero/negative
    for k in range(1, len(cues)):
        if cues[k][0] < cues[k - 1][1]:
            mid = (cues[k][0] + cues[k - 1][1]) / 2
            cues[k - 1][1] = mid - 0.01
            cues[k][0] = mid + 0.01
        if cues[k][1] <= cues[k][0]:
            cues[k][1] = cues[k][0] + 0.24

    os.makedirs(os.path.dirname(OUT_SRT) or ".", exist_ok=True)
    with open(OUT_SRT, "w", encoding="utf-8") as f:
        for k, (st, en, text) in enumerate(cues, 1):
            f.write(f"{k}\n{fmt(st)} --> {fmt(en)}\n{text}\n\n")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump([{"w": tokens[i], "s": round(times[i][0], 3), "e": round(times[i][1], 3),
                    "matched": bool(matched.get(i))} for i in range(n)], f,
                  ensure_ascii=False, indent=0)

    covered = sum(en - st for st, en, _ in cues)
    gaps = [cues[k + 1][0] - cues[k][1] for k in range(len(cues) - 1)]
    print("\n=== SRT REPORT (whisper-forced v2) ===")
    print(f"model          : {MODEL}")
    print(f"audio dur      : {dur:.2f}s")
    print(f"cues           : {len(cues)}")
    print(f"words          : {n}")
    print(f"asr words      : {len(asr)}")
    print(f"script matched : {known}/{n} = {100 * known / n:.1f}%")
    print(f"max words/cue  : {max(len(c[2].split()) for c in cues)}")
    print(f"first cue      : {cues[0][0]:.2f}s")
    print(f"last cue end   : {cues[-1][1]:.2f}s")
    print(f"max gap        : {max(gaps) if gaps else 0:.2f}s")
    print(f"coverage       : {100 * covered / dur:.1f}%")
    print("\n--- first 12 cues ---")
    for k, (st, en, text) in enumerate(cues[:12], 1):
        print(f"{k:>3}  {st:7.2f}-{en:7.2f}  {text}")
    print(f"\nWROTE {OUT_SRT} ({len(cues)} cues) and {OUT_JSON}")


if __name__ == "__main__":
    main()