#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gemini SRT Generator
====================
অডিও (voice) আপলোড করে Gemini Flash-Lite দিয়ে হুবহু টাইমস্ট্যাম্পসহ SRT বানায়।
প্রতিটি ক্যাপশন লাইনে সর্বোচ্চ ৩–৪ শব্দ।

দুইটা মোড:
  1. ALIGN  — স্ক্রিপ্ট ফাইল (ground truth) থাকলে: স্ক্রিপ্টের শব্দগুলোকে অডিওতে বসায়
              (শব্দ বানান/ক্রম ১০০% স্ক্রিপ্টের মতো থাকে)
  2. TRANSCRIBE — স্ক্রিপ্ট না থাকলে: যা শোনে তাই লেখে

ইনপুট (env):
  GEMINI_API_KEY   (আবশ্যক)
  AUDIO_PATH       ডিফল্ট input/voice.mp3
  AUDIO_URL        থাকলে সরাসরি ডাউনলোড (AUDIO_PATH এর বদলে)
  TRANSCRIPT_PATH  ডিফল্ট input/script.txt (না থাকলে transcription mode)
  MAX_WORDS        ডিফল্ট 4  (প্রতি লাইনে সর্বোচ্চ শব্দ)
  MODEL            খালি = অটো (flash-lite খুঁজে নেয়)
  CHUNK_SECONDS    ডিফল্ট 240 (লম্বা অডিও ভাগ করা হবে; 0 = ভাগ নয়)
  CALIBRATE        ডিফল্ট 1  (শেষ কিউ অডিওর শেষ কথার সাথে মিলিয়ে টানানো)
  OUT_NAME         ডিফল্ট voice  -> output/voice.srt

আউটপুট:
  output/<name>.srt          ← মূল ফল
  output/<name>.cues.json    ← কাঁচা কিউ (debug/পরে কাজে লাগবে)
  output/<name>.report.txt   ← গুণমান রিপোর্ট
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from google import genai
from google.genai import types


# ─────────────────────────────────────────────────────────── config
def env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    if v is None or str(v).strip() == "":
        return default
    return str(v).strip()


class QuotaError(RuntimeError):
    """এই মডেলের ফ্রি-টিয়ার কোটা শেষ — রিট্রাই করে সময়/কোটা নষ্ট করবেন না"""


MAX_WORDS = max(1, int(env("MAX_WORDS", "4")))
CHUNK_SECONDS = float(env("CHUNK_SECONDS", "240"))
MODEL_OVERRIDE = env("MODEL", "") or ""
AUDIO_PATH = env("AUDIO_PATH", "input/voice.mp3")
AUDIO_URL = env("AUDIO_URL", "") or ""
TRANSCRIPT_PATH = env("TRANSCRIPT_PATH", "input/script.txt")
CALIBRATE = (env("CALIBRATE", "1") or "1").lower() not in ("0", "false", "no")
ALIGN_MODE = (env("ALIGN_MODE", "auto") or "auto").lower()   # auto|align|transcribe
STRICT = (env("STRICT", "1") or "1").lower() not in ("0", "false", "no")
THINKING_BUDGET = int(env("THINKING_BUDGET", "0"))   # 0 = ভাবা বন্ধ (দ্রুত)
OUT_NAME = env("OUT_NAME", "voice")
OUT_DIR = Path(env("OUT_DIR", "output"))

AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus", ".webm"}
MIME = {
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4",
    ".aac": "audio/aac", ".ogg": "audio/ogg", ".flac": "audio/flac",
    ".opus": "audio/opus", ".webm": "audio/webm",
}


def log(*a) -> None:
    print(*a, flush=True)


# ─────────────────────────────────────────────────────────── ffmpeg utils
def ffprobe_duration(path: Path) -> float:
    try:
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=120,
        )
        return float(p.stdout.strip())
    except Exception:
        return 0.0


def detect_silences(path: Path, noise: str = "-35dB", dur: str = "0.35"):
    """[(silence_start, silence_end|None), ...]"""
    try:
        p = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
             "-af", f"silencedetect=noise={noise}:d={dur}", "-f", "null", "-"],
            capture_output=True, text=True, timeout=600,
        )
        txt = p.stderr
    except Exception as e:
        log("silencedetect failed:", e)
        return []
    starts = [float(x) for x in re.findall(r"silence_start:\s*(-?[0-9.]+)", txt)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", txt)]
    out = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else None
        out.append((max(0.0, s), e))
    return out


def speech_bounds(path: Path, duration: float):
    """আসল কথার শুরু/শেষ (আগে-পরে নীরবতা বাদ দিয়ে)"""
    sil = detect_silences(path)
    start, end = 0.0, duration
    if sil:
        s0, e0 = sil[0]
        if s0 <= 0.08 and e0 is not None and e0 < duration * 0.5:
            start = e0
        for s, e in reversed(sil):
            if e is None or e >= duration - 0.08:
                if s > start + 1.0:
                    end = s
                break
    return start, max(start + 0.5, end)


def cut_chunk(src: Path, start: float, end: float, out: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error",
         "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(src),
         "-ac", "1", "-ar", "24000", "-c:a", "libmp3lame", "-b:a", "64k", str(out)],
        check=True, capture_output=True,
    )


def maybe_shrink(path: Path) -> Path:
    """বড় ফাইল হলে ছোট mp3 বানায় (আপলোড দ্রুত হয়)"""
    try:
        size = path.stat().st_size
    except OSError:
        return path
    if size <= 15_000_000:
        return path
    small = path.with_name(path.stem + "_small.mp3")
    log(f"audio {size/1e6:.1f} MB → transcoding to 64k mono ...")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(path),
         "-ac", "1", "-ar", "24000", "-c:a", "libmp3lame", "-b:a", "64k", str(small)],
        check=True, capture_output=True,
    )
    return small


# ─────────────────────────────────────────────────────────── inputs
def resolve_audio() -> Path:
    if AUDIO_URL:
        Path("input").mkdir(parents=True, exist_ok=True)
        suffix = Path(AUDIO_URL.split("?")[0]).suffix or ".mp3"
        dest = Path("input") / f"downloaded{suffix}"
        log("downloading:", AUDIO_URL)
        urllib.request.urlretrieve(AUDIO_URL, dest)
        return dest

    p = Path(AUDIO_PATH)
    if p.exists():
        return p

    cands = sorted(x for x in Path("input").glob("*") if x.suffix.lower() in AUDIO_EXT)
    if cands:
        log(f"{AUDIO_PATH} নেই → ব্যবহার করছি: {cands[0]}")
        return cands[0]
    raise SystemExit(f"❌ অডিও পাওয়া যায়নি: {AUDIO_PATH}")


def load_script(path: str) -> str | None:
    """স্ক্রিপ্ট ফাইল → পরিষ্কার এক লাইন টেক্সট (হেডার/ব্লক-লেবেল বাদ)"""
    p = Path(path)
    if not p.exists():
        return None
    keep: list[str] = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        # [কথক (male): ...] ধরনের ডিরেকশন হেডার
        if s.startswith("[") and s.endswith("]"):
            continue
        # "০১ · কথক" / "01. Speaker" ব্লক-লেবেল
        if re.match(r"^[\d০-৯]+\s*[·\.\)]\s*\S{1,24}$", s):
            continue
        # লাইনের শুরুতে নম্বর
        s = re.sub(r"^[\d০-৯]+\s*[·\.\)]\s*", "", s).strip()
        if s:
            keep.append(s)
    txt = re.sub(r"\s+", " ", " ".join(keep)).strip()
    return txt or None


# ─────────────────────────────────────────────────────────── model pick
BAD_TOKENS = ("tts", "image", "imagen", "embedding", "veo", "aqa", "live",
              "native-audio", "robotics", "computer-use")

PREFERRED = [
    r"gemini-3\.5-flash",
    r"gemini-3\.[0-9]+-flash",
    r"gemini-[0-9.]+-flash",
    r"gemini-3\.5-flash-lite",
    r"gemini-3\.[0-9]+-flash-lite(-[0-9a-z\-]+)?",
    r"gemini-[0-9.]+-flash-lite(-[0-9a-z\-]+)?",
]


def list_models(client) -> list[str]:
    names: list[str] = []
    try:
        for m in client.models.list():
            n = (getattr(m, "name", "") or "").split("/")[-1]
            if n:
                names.append(n)
    except Exception as e:
        log("⚠️ model list failed:", e)
    return names


def resolve_models(client) -> list[str]:
    """কোটা শেষ হলে যে ক্রমে পরের মডেল চেষ্টা করবে"""
    if MODEL_OVERRIDE:
        chain = [x.strip() for x in MODEL_OVERRIDE.split(",") if x.strip()]
        log(f"model (override): {', '.join(chain)}")
        return chain

    names = list_models(client)
    log(f"available models: {len(names)}")
    usable = [n for n in names if not any(b in n.lower() for b in BAD_TOKENS)]

    chain: list[str] = []
    for pat in PREFERRED:
        rx = re.compile(pat + r"$")
        hits = [n for n in usable if rx.search(n)]
        hits.sort(key=lambda n: ("preview" in n or "exp" in n, len(n)))
        for h in hits:
            if h not in chain:
                chain.append(h)
    if not chain:
        chain = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]

    chain = chain[:4]
    log(f"model chain: {' → '.join(chain)}")
    return chain


# ─────────────────────────────────────────────────────────── upload
def upload_audio(client, path: Path):
    mime = MIME.get(path.suffix.lower(), "audio/mp3")
    log(f"uploading {path.name} ({path.stat().st_size/1e6:.2f} MB, {mime}) ...")
    try:
        f = client.files.upload(file=str(path))
    except Exception:
        f = client.files.upload(file=str(path), config=types.UploadFileConfig(mime_type=mime))

    name = getattr(f, "name", None)
    for _ in range(90):
        state = getattr(getattr(f, "state", None), "name", str(getattr(f, "state", "")))
        if state == "ACTIVE":
            real = getattr(f, "mime_type", None) or mime
            log(f"  file ACTIVE → {f.uri}  ({real})")
            return f, real
        if state == "FAILED":
            raise RuntimeError(f"file upload FAILED: {f}")
        time.sleep(2)
        f = client.files.get(name=name)
    raise RuntimeError("file upload timed out")


# ─────────────────────────────────────────────────────────── prompts
SYSTEM = (
    "You are a meticulous Bengali (Bangla) audio alignment and transcription engine. "
    "You never invent, add or remove words. You output only valid JSON."
)

CUES_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "cues": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "start": types.Schema(type=types.Type.NUMBER),
                    "end": types.Schema(type=types.Type.NUMBER),
                    "text": types.Schema(type=types.Type.STRING),
                },
                required=["start", "end", "text"],
            ),
        )
    },
    required=["cues"],
)

COMMON_RULES = """RULES
1. Each cue holds at most {maxw} words (aim for 3, never more than {maxw}).
   Split at natural pauses and right after punctuation (। , ? ! … — ;).
   Never split inside a word.
2. "start" = the second the FIRST word of the cue begins.
   "end"   = the second its LAST word finishes.
   - seconds from the beginning of THIS audio, 2 decimals
   - cues must never overlap: every start >= the previous end
   - the first cue starts at the first spoken word
   - the last cue ends at the last spoken word
   - no cue longer than 6 seconds
3. "text" must contain ONLY the spoken words. No cue numbers, no speaker names,
   no bracketed labels, no scene numbers, no quotation marks around the cue.
4. Keep Bengali spelling exactly as spoken. English words stay in Latin script.
5. Output JSON only, exactly this shape (no markdown, no commentary):
{{"cues":[{{"start":0.00,"end":1.40,"text":"প্রথম কয়েকটা শব্দ"}}]}}
"""


def prompt_align(script_text: str, dur: float, maxw: int, partial: bool) -> str:
    extra = ""
    if partial:
        extra = (
            "\nNOTE: this audio is ONE SEGMENT of a longer recording. Some words of the script "
            "below are NOT audible in this clip — align only the words you actually hear, in order.\n"
        )
    return f"""TASK
You get ONE audio clip of Bengali narration plus the EXACT script that was spoken.
Put that script on the audio timeline as caption cues.

AUDIO LENGTH: {dur:.2f} seconds.
{extra}
THE SCRIPT (spoken in this exact order):
\"\"\"
{script_text}
\"\"\"

{COMMON_RULES.format(maxw=maxw)}

EXTRA RULE (most important): use ONLY the words of the script above. Do not fix, reword
or reorder anything. Every audible word of the script must appear in exactly one cue.
"""


def prompt_transcribe(dur: float, maxw: int, reference: str | None) -> str:
    ref = ""
    if reference:
        ref = (
            "\nREFERENCE SCRIPT (for correct spelling only — do NOT copy words you cannot hear):\n"
            f"\"\"\"{reference}\"\"\"\n"
        )
    return f"""TASK
Transcribe this Bengali narration audio with exact word-level timestamps as caption cues.

AUDIO LENGTH: {dur:.2f} seconds.
{ref}
{COMMON_RULES.format(maxw=maxw)}

EXTRA RULE: transcribe word for word what is actually audible. Do not summarise,
do not skip sentences, do not add anything that is not spoken.
"""


# ─────────────────────────────────────────────────────────── model call
def parse_cues(text: str | None) -> list[dict]:
    if not text:
        return []
    t = text.strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    i, j = t.find("{"), t.rfind("}")
    if i == -1 or j == -1 or j <= i:
        return []
    try:
        data = json.loads(t[i:j + 1])
    except Exception:
        return []

    raw = None
    if isinstance(data, dict):
        raw = data.get("cues") or data.get("captions") or data.get("segments")
    if raw is None and isinstance(data, list):
        raw = data
    if not isinstance(raw, list):
        return []

    out = []
    for c in raw:
        if not isinstance(c, dict):
            continue
        try:
            s = float(c.get("start"))
            e = float(c.get("end"))
        except (TypeError, ValueError):
            continue
        txt = str(c.get("text", "") or "").strip()
        txt = txt.strip('"').strip()
        if txt:
            out.append({"start": s, "end": e, "text": txt})
    return out


def thinking_cfg():
    try:
        return types.ThinkingConfig(thinking_budget=THINKING_BUDGET)
    except Exception:
        return None


def config_variants(want_schema: bool):
    base = dict(max_output_tokens=65536, response_mime_type="application/json",
                system_instruction=SYSTEM)
    tc = thinking_cfg()
    v = []
    for use_tc in ([tc, None] if tc is not None else [None]):
        for use_schema in ([True, False] if want_schema else [False]):
            kw = dict(base, temperature=0.0)
            if use_schema:
                kw["response_schema"] = CUES_SCHEMA
            if use_tc is not None:
                kw["thinking_config"] = use_tc
            v.append(kw)
    v.append(dict(base))
    v.append(dict(system_instruction=SYSTEM, response_mime_type="text/plain"))
    return v


def audio_part(uri: str, mime: str | None):
    """সার্ভার নিজেই ফাইলের mime জানে — তাই mime ছাড়াই আগে চেষ্টা"""
    for kw in ({"file_uri": uri}, {"file_uri": uri, "mime_type": mime}):
        try:
            return types.Part.from_uri(**{k: v for k, v in kw.items() if v})
        except Exception:
            continue
    return types.Part.from_uri(file_uri=uri)


def call_model(client, model: str, uri: str, mime: str, prompt: str) -> list[dict]:
    contents = [types.Content(role="user", parts=[
        audio_part(uri, mime),
        types.Part(text=prompt),
    ])]
    last_err: Exception | None = None
    for n, kw in enumerate(config_variants(True), 1):
        try:
            cfg = types.GenerateContentConfig(**kw)
        except Exception as e:
            last_err = e
            continue
        try:
            resp = client.models.generate_content(model=model, contents=contents, config=cfg)
            text = getattr(resp, "text", None)
            if not text:
                chunks = []
                for c in (getattr(resp, "candidates", None) or []):
                    for p in (getattr(getattr(c, "content", None), "parts", None) or []):
                        chunks.append(getattr(p, "text", "") or "")
                text = "".join(chunks)
            cues = parse_cues(text)
            if cues:
                return cues
            last_err = RuntimeError("মডেল কোনো কিউ দেয়নি")
            log(f"  variant {n}: no cues, trying next ...")
        except Exception as e:
            msg = str(e)
            last_err = e
            if any(m in msg for m in ("RESOURCE_EXHAUSTED", "429", "PERMISSION_DENIED",
                                      "UNAUTHENTICATED", "API key not valid",
                                      "quota", "Quota")):
                # কোটা/অনুমতি — অন্য ভ্যারিয়েন্ট চেষ্টা করে কোটা নষ্ট করার মানে নেই
                raise QuotaError(msg[:300]) from e
            log(f"  variant {n} failed: {type(e).__name__}: {msg[:160]}")
    raise RuntimeError(f"model call failed: {last_err}")


# ─────────────────────────────────────────────────────────── cue shaping
def fix_overlaps(cues: list[dict]) -> list[dict]:
    for i in range(len(cues) - 1):
        a, b = cues[i], cues[i + 1]
        if a["end"] > b["start"]:
            mid = (a["end"] + b["start"]) / 2
            a["end"] = max(a["start"] + 0.10, mid)
            b["start"] = min(b["end"] - 0.10, mid)
    return cues


def split_long(cues: list[dict], maxw: int) -> list[dict]:
    out: list[dict] = []
    for c in cues:
        words = c["text"].split()
        n = len(words)
        if n <= maxw:
            out.append(c)
            continue
        k = math.ceil(n / maxw)
        base, rem = divmod(n, k)
        groups, idx = [], 0
        for gi in range(k):
            size = base + (1 if gi < rem else 0)
            groups.append(words[idx:idx + size])
            idx += size
        # শূন্য-শব্দের গ্রুপ বাদ
        groups = [g for g in groups if g]
        weights = [max(1, len(" ".join(g))) for g in groups]
        total = sum(weights)
        dur = max(0.45, c["end"] - c["start"])
        t = c["start"]
        for g, w in zip(groups, weights):
            d = max(0.30, dur * (w / total))
            e = min(c["end"], t + d)
            if e <= t:
                e = t + 0.25
            out.append({"start": round(t, 3), "end": round(e, 3), "text": " ".join(g)})
            t = e
    return out


def merge_short(cues: list[dict], maxw: int, min_dur: float = 0.50) -> list[dict]:
    if len(cues) < 2:
        return cues
    out = [dict(c) for c in cues]
    i = 0
    while i < len(out) - 1:
        a, b = out[i], out[i + 1]
        joined = f'{a["text"]} {b["text"]}'
        if (a["end"] - a["start"] < min_dur
                and len(joined.split()) <= maxw
                and b["start"] - a["end"] < 0.45):
            a["end"] = b["end"]
            a["text"] = joined
            out.pop(i + 1)
            continue
        i += 1
    return out


STRONG_PUNCT = "।?!…"
WEAK_PUNCT = ",;—"


def flatten_words(cues: list[dict]):
    """কিউ → [(শব্দ, শুরু, শেষ)] ; কিউয়ের সময় শব্দে ভাগ হয় অক্ষরের ওজনে"""
    out = []
    for c in cues:
        ws = c["text"].split()
        if not ws:
            continue
        weights = [max(1, len(w)) for w in ws]
        total = sum(weights)
        dur = max(0.05, c["end"] - c["start"])
        t = c["start"]
        for w, wt in zip(ws, weights):
            d = dur * wt / total
            out.append((w, t, t + d))
            t += d
    return out


def group_words(words, maxw: int):
    """
    শব্দ → কিউ। নিয়ম:
      - কখনো maxw এর বেশি নয়
      - যতিচিহ্নে ভাঙাকে অগ্রাধিকার (maxw-এ পৌঁছালেও ভেতরের যতিচিহ্নে ভাঙা ভালো)
      - পরের শব্দেই বাক্য শেষ হলে (। ? ! …) একটা শব্দ কমিয়ে ভাঙা
    """
    out: list[list] = []
    cur: list = []
    i = 0
    n = len(words)
    while i < n:
        w, st, en = words[i]
        cur.append((w, st, en))
        i += 1
        last = w[-1:]

        if len(cur) >= maxw:
            # ১) ভেতরে যতিচিহ্ন থাকলে সেখানেই ভাঙো
            cut = -1
            for k in range(len(cur) - 2, 0, -1):
                if cur[k][0][-1:] in STRONG_PUNCT or cur[k][0][-1:] in WEAK_PUNCT:
                    cut = k
                    break
            if cut > 0:
                out.append(cur[:cut + 1])
                cur = cur[cut + 1:]
            elif i < n and words[i][0][-1:] in STRONG_PUNCT and len(cur) > 2:
                # ২) পরের শব্দেই বাক্য শেষ → শেষ শব্দটা পরের কিউতে
                tail = cur.pop()
                out.append(cur)
                cur = [tail]
            else:
                out.append(cur)
                cur = []
            continue

        if len(cur) >= 2 and last in STRONG_PUNCT:
            out.append(cur); cur = []
        elif len(cur) >= max(3, maxw - 1) and last in WEAK_PUNCT:
            out.append(cur); cur = []

    if cur:
        out.append(cur)

    return [
        {"start": round(g[0][1], 3),
         "end": round(max(g[-1][2], g[0][1] + 0.20), 3),
         "text": " ".join(x[0] for x in g)}
        for g in out
    ]


def snap_to_script(cues: list[dict], script: str, maxw: int) -> list[dict]:
    """
    মডেলের টাইমিং রাখে, কিন্তু টেক্সট ১০০% স্ক্রিপ্ট থেকে নেয়।
    - ভুল শোনা শব্দ → স্ক্রিপ্টের শব্দে বদলায় (টাইমিং সেই ব্লকের ভেতরে ভাগ হয়)
    - মডেলের বাড়তি শব্দ (হ্যালুসিনেশন) → বাদ
    - মডেলের বাদ পড়া শব্দ → প্রতিবেশীর ফাঁকে বসায়
    """
    from difflib import SequenceMatcher

    flat = flatten_words(cues)
    if not flat:
        return cues
    a = script.split()
    b = [w for w, _, _ in flat]
    sm = SequenceMatcher(None, a, b, autojunk=False)

    new: list[tuple[str, float, float]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                _, st, en = flat[j1 + k]
                new.append((a[i1 + k], st, en))

        elif tag == "replace":
            words = a[i1:i2]
            if not words:
                continue
            t0 = flat[j1][1]
            t1 = flat[j2 - 1][2]
            span = max(0.05 * len(words), t1 - t0)
            weights = [max(1, len(w)) for w in words]
            tot = sum(weights)
            t = t0
            for w, wt in zip(words, weights):
                d = span * wt / tot
                new.append((w, t, t + d))
                t += d

        elif tag == "delete":
            words = a[i1:i2]
            if not words:
                continue
            prev_end = flat[j1 - 1][2] if j1 > 0 else flat[0][1]
            next_start = flat[j1][1] if j1 < len(flat) else flat[-1][2]
            if next_start <= prev_end + 0.02:
                next_start = prev_end + 0.12 * len(words)
            span = max(0.12 * len(words), next_start - prev_end)
            step = span / len(words)
            for k, w in enumerate(words):
                st = prev_end + k * step
                new.append((w, st, st + step))

        # tag == "insert" → মডেল যা বানিয়েছে, স্ক্রিপ্টে নেই → বাদ

    for i in range(1, len(new)):
        w, st, en = new[i]
        if st < new[i - 1][2]:
            st = new[i - 1][2]
            en = max(st + 0.02, en)
            new[i] = (w, st, en)

    return group_words(new, maxw)


def calibrate(cues: list[dict], sp_start: float, sp_end: float):
    """শেষ কিউ যেন অডিওর শেষ কথায় শেষ হয় — ক্রমিক ড্রিফট ঠিক করে"""
    info = {"applied": False}
    if not cues:
        return cues, info
    first, last = cues[0]["start"], cues[-1]["end"]
    shift = sp_start - first if abs(first - sp_start) > 0.25 else 0.0

    span_model = (last + shift) - sp_start
    span_real = sp_end - sp_start
    scale = 1.0
    if span_model > 0.5 and span_real > 0.5:
        r = span_real / span_model
        if 0.85 <= r <= 1.18 and abs(r - 1.0) > 0.02:
            scale = r

    if shift == 0.0 and scale == 1.0:
        return cues, info

    for c in cues:
        c["start"] = sp_start + (c["start"] + shift - sp_start) * scale
        c["end"] = sp_start + (c["end"] + shift - sp_start) * scale
    info = {"applied": True, "shift": round(shift, 3), "scale": round(scale, 4)}
    return cues, info


def affine_fit(cues: list[dict], r0: float, r1: float) -> list[dict]:
    """
    মডেলের কিউগুলোর স্প্যান → আসল কথার স্প্যানে আফাইন ম্যাপ।
    এতে চাঙ্কের ভেতরে বড় ফাঁক (কথা বাদ পড়া) আর থাকে না।
    """
    if len(cues) < 1:
        return cues
    m0, m1 = cues[0]["start"], cues[-1]["end"]
    if (m1 - m0) < 0.3 or (r1 - r0) < 0.3:
        return cues
    scale = (r1 - r0) / (m1 - m0)
    for c in cues:
        c["start"] = r0 + (c["start"] - m0) * scale
        c["end"] = r0 + (c["end"] - m0) * scale
    return cues


def enforce_min_backward(cues: list[dict], duration: float, min_dur: float = 0.45) -> list[dict]:
    """
    শেষ কিউ থেকে পেছনে হেঁটে প্রতিটা কিউকে min_dur দাও।
    জায়গা না থাকলে আগের কিউ থেকে ধার নেয় (ক্যাসকেড)।
    """
    end = duration
    for i in range(len(cues) - 1, -1, -1):
        c = cues[i]
        c["end"] = min(c["end"], end)
        if c["end"] - c["start"] < min_dur:
            c["start"] = max(0.0, c["end"] - min_dur)
        end = c["start"] - 0.01
    return cues


def merge_tiny(cues: list[dict], maxw: int, min_dur: float = 0.35) -> list[dict]:
    """০.৩৫ সেকেন্ডের কম কিউ — সম্ভব হলে প্রতিবেশীর সাথে জোড়া লাগাও"""
    changed = True
    while changed and len(cues) > 1:
        changed = False
        for i, c in enumerate(cues):
            if c["end"] - c["start"] >= min_dur:
                continue
            if i > 0 and len((cues[i - 1]["text"] + " " + c["text"]).split()) <= maxw:
                cues[i - 1]["end"] = c["end"]
                cues[i - 1]["text"] = cues[i - 1]["text"] + " " + c["text"]
                cues.pop(i)
                changed = True
                break
            if i + 1 < len(cues) and len((c["text"] + " " + cues[i + 1]["text"]).split()) <= maxw:
                cues[i + 1]["start"] = c["start"]
                cues[i + 1]["text"] = c["text"] + " " + cues[i + 1]["text"]
                cues.pop(i)
                changed = True
                break
    return cues


def widen_short(cues: list[dict], min_dur: float = 0.45, duration: float | None = None) -> list[dict]:
    """পড়া যায় না এমন ছোট কিউ — আগের ফাঁক/কিউ থেকে সময় নিয়ে বড় করে (অডিওর শেষ ছাড়িয়ে নয়)"""
    n = len(cues)
    for i in range(n - 1, -1, -1):
        c = cues[i]
        d = c["end"] - c["start"]
        if d >= min_dur:
            continue
        need = min_dur - d

        prev_end = cues[i - 1]["end"] if i > 0 else 0.0
        gap = max(0.0, c["start"] - prev_end)
        take = min(need, gap)
        c["start"] -= take
        need -= take

        if need > 0.01 and i > 0:
            prev = cues[i - 1]
            room = max(0.0, (prev["end"] - prev["start"]) - min_dur)
            give = min(need, room)
            prev["end"] -= give
            c["start"] -= give
            need -= give

        if need > 0.01:
            limit = cues[i + 1]["start"] if i + 1 < n else (duration if duration else c["end"] + need)
            c["end"] = min(c["end"] + need, limit)

        c["start"] = max(0.0, c["start"])
        c["end"] = max(c["start"] + 0.15, c["end"])
        if duration:
            c["end"] = min(c["end"], duration)
            if c["start"] > duration - 0.1:
                c["start"] = max(0.0, duration - 0.1)
    return cues


def fmt_ts(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: list[dict], path: Path) -> None:
    lines = []
    for i, c in enumerate(cues, 1):
        lines.append(str(i))
        lines.append(f"{fmt_ts(c['start'])} --> {fmt_ts(c['end'])}")
        lines.append(c["text"])
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────── chunking
def plan_chunks(path: Path, duration: float) -> list[tuple[float, float]]:
    if CHUNK_SECONDS <= 0 or duration <= CHUNK_SECONDS * 1.2:
        return [(0.0, duration)]

    n = int(math.ceil(duration / CHUNK_SECONDS))
    sil = detect_silences(path)
    mids = [(s + e) / 2 for s, e in sil if e is not None and (e - s) >= 0.15]

    bounds = [0.0]
    for k in range(1, n):
        target = k * duration / n
        cands = [m for m in mids if bounds[-1] + 20 < m < duration - 15]
        bounds.append(min(cands, key=lambda m: abs(m - target)) if cands else target)
    bounds.append(duration)

    bounds = sorted({round(b, 2) for b in bounds})
    parts = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

    # খুব ছোট টুকরো (যেমন স্পিচ-গ্যাপে পড়ে ১ সেকেন্ড) প্রতিবেশীর সাথে জোড়া
    merged: list[tuple[float, float]] = []
    for st, en in parts:
        if merged and ((en - st) < 8.0 or (merged[-1][1] - merged[-1][0]) < 8.0):
            merged[-1] = (merged[-1][0], en)
        else:
            merged.append((st, en))
    return merged


def slice_script(script: str, c0: float, c1: float, duration: float) -> str:
    w = script.split()
    n = len(w)
    if n < 5 or duration <= 0:
        return script
    pad = 0.12
    i0 = int(max(0, (c0 / duration - pad) * n))
    i1 = int(min(n, (c1 / duration + pad) * n))
    return " ".join(w[i0:i1]) or script


# ─────────────────────────────────────────────────────────── main
def main() -> int:
    api_key = env("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("❌ GEMINI_API_KEY নেই (repo secret দেখুন)")

    client = genai.Client(api_key=api_key)

    audio = resolve_audio()
    audio = maybe_shrink(audio)
    duration = ffprobe_duration(audio)
    if duration <= 0:
        raise SystemExit(f"❌ অডিও পড়া যাচ্ছে না: {audio}")
    log(f"audio     : {audio}  ({duration:.2f}s)")

    script = load_script(TRANSCRIPT_PATH)
    if script:
        log(f"script    : {len(script.split())} words → ALIGN mode")
    else:
        log("script    : নেই → TRANSCRIBE mode")

    models = resolve_models(client)
    model = models[0]

    sp_start, sp_end = speech_bounds(audio, duration)
    log(f"speech    : {sp_start:.2f}s → {sp_end:.2f}s")

    chunks = plan_chunks(audio, duration)
    log(f"chunks    : {len(chunks)}")

    tmp = Path("_chunks")
    tmp.mkdir(exist_ok=True)

    all_cues: list[dict] = []
    chunk_covs: list[float] = []
    used_mode = ("align" if (script and ALIGN_MODE != "transcribe") else "transcribe")
    used_mode += f"/{len(chunks)}chunk"

    for idx, (c0, c1) in enumerate(chunks, 1):
        if len(chunks) == 1:
            src = audio
        else:
            src = tmp / f"chunk{idx:02d}.mp3"
            cut_chunk(audio, c0, c1, src)
        d = ffprobe_duration(src) or (c1 - c0)
        ls, le = speech_bounds(src, d)
        log(f"— chunk {idx}/{len(chunks)}  {c0:.1f}s→{c1:.1f}s  ({d:.2f}s, কথা {ls:.1f}-{le:.1f})")

        f, mime = upload_audio(client, src)
        want_align = bool(script) and ALIGN_MODE != "transcribe"
        if want_align:
            seg = script if len(chunks) == 1 else slice_script(script, c0, c1, duration)
            prompt = prompt_align(seg, d, MAX_WORDS, partial=len(chunks) > 1)
        else:
            prompt = prompt_transcribe(d, MAX_WORDS, None)

        cues = None
        for mi, mname in enumerate(models):
            try:
                cues = call_model(client, mname, f.uri, mime, prompt)
                if mi > 0:
                    log(f"  ↪ ব্যবহার করছি: {mname}")
                model = mname
                models = [mname] + [m for m in models if m != mname]  # পরের চাঙ্কেও এটাই
                break
            except QuotaError as qe:
                log(f"  ⚠️ {mname}: কোটা শেষ — পরের মডেল")
                if mi == len(models) - 1:
                    raise SystemExit(f"❌ সব মডেলের ফ্রি কোটা শেষ ({mname}): {qe}")
                continue
        if cues is None:
            raise SystemExit("❌ কোনো মডেল থেকে ফল আসেনি")
        if cues:
            before = cues[-1]["end"] - cues[0]["start"]
            if (le - ls) > 0.3:
                chunk_covs.append(min(1.0, before / (le - ls)))
            cues = affine_fit(cues, ls, le)
            after = cues[-1]["end"] - cues[0]["start"]
            log(f"  span: model {before:.1f}s → speech {after:.1f}s")
        log(f"  → {len(cues)} cues")

        for c in cues:
            c["start"] += c0
            c["end"] += c0
        all_cues.extend(cues)

        try:
            client.files.delete(name=f.name)
        except Exception:
            pass

    if not all_cues:
        raise SystemExit("❌ কোনো কিউ তৈরি হয়নি")

    # ── শেপিং
    all_cues.sort(key=lambda x: x["start"])
    all_cues = fix_overlaps(all_cues)
    all_cues = split_long(all_cues, MAX_WORDS)
    all_cues = merge_short(all_cues, MAX_WORDS)
    all_cues = fix_overlaps(all_cues)

    calib = {"applied": False}
    if CALIBRATE:
        all_cues, calib = calibrate(all_cues, sp_start, sp_end)

    cleaned = []
    for c in all_cues:
        s = max(0.0, min(c["start"], duration))
        e = max(s + 0.15, min(c["end"], duration))
        if e - s >= 0.12 and c["text"].strip():
            cleaned.append({"start": round(s, 3), "end": round(e, 3), "text": c["text"].strip()})
    cleaned = fix_overlaps(cleaned)

    # ── গুণমান গেট (মডেলের কাঁচা ফলের ওপর): খারাপ হলে SRT লিখে চুপ করে যাবে না
    span = max(0.1, sp_end - sp_start)
    coverage = ((cleaned[-1]["end"] - cleaned[0]["start"]) / span) if cleaned else 0.0
    from difflib import SequenceMatcher
    order_ratio = 1.0
    raw_words = sum(len(c["text"].split()) for c in cleaned)
    if script and cleaned:
        joined = " ".join(c["text"] for c in cleaned)
        order_ratio = SequenceMatcher(None, script, joined).ratio()
    log(f"raw       : coverage {coverage*100:.1f}%  text-order {order_ratio*100:.1f}%  "
        f"words {raw_words}")
    problems = []
    raw_cov = min(chunk_covs) if chunk_covs else 1.0
    log(f"model span : {raw_cov*100:.0f}% (মডেলের কাঁচা টাইমিং কতটা জুড়েছিল)")
    if raw_cov < 0.45:
        problems.append(f"মডেলের টাইমিং খুব সংকুচিত ({raw_cov*100:.0f}%) — ফল বিশ্বাসযোগ্য নয়")
    if script:
        sw = len(script.split())
        if sw and not (0.85 <= raw_words / sw <= 1.25):
            problems.append(f"শব্দসংখ্যা অনেক কম/বেশি: স্ক্রিপ্ট {sw}, মডেল {raw_words}")
        if order_ratio < 0.55:
            problems.append(f"লাইনের ক্রম এলোমেলো ({order_ratio*100:.0f}% মিল)")
    if problems and STRICT:
        raise SystemExit("❌ গুণমান গেট ব্যর্থ:\n  - " + "\n  - ".join(problems)
                         + "\n  (STRICT=0 দিলে জোর করে লিখবে)")

    # ── টেক্সট স্ক্রিপ্টে স্ন্যাপ (হুবহু বানান), টাইমিং মডেলের
    snapped = False
    if script:
        before = len(cleaned)
        cleaned = snap_to_script(cleaned, script, MAX_WORDS)
        cleaned = fix_overlaps(cleaned)
        snapped = True
        log(f"snap      : {before} cues → {len(cleaned)} cues, text locked to script")
        if cleaned:
            cov2 = (cleaned[-1]["end"] - cleaned[0]["start"]) / span
            log(f"snapped   : coverage {cov2*100:.1f}%")
            if cov2 < 0.80 and STRICT:
                raise SystemExit(f"❌ স্ন্যাপের পরেও coverage কম ({cov2*100:.0f}%)")

    # ── চূড়ান্ত clamp
    final = []
    for c in cleaned:
        st = max(0.0, min(c["start"], duration))
        en = max(st + 0.15, min(c["end"], duration))
        if en - st >= 0.12 and c["text"].strip():
            final.append({"start": round(st, 3), "end": round(en, 3), "text": c["text"].strip()})
    cleaned = fix_overlaps(final)
    cleaned = widen_short(cleaned, 0.45, duration)
    cleaned = enforce_min_backward(cleaned, duration, 0.45)
    cleaned = merge_tiny(cleaned, MAX_WORDS, 0.35)
    cleaned = fix_overlaps(cleaned)
    for c in cleaned:
        c["start"] = round(max(0.0, min(c["start"], duration)), 3)
        c["end"] = round(max(c["start"] + 0.15, min(c["end"], duration)), 3)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    srt_path = OUT_DIR / f"{OUT_NAME}.srt"
    json_path = OUT_DIR / f"{OUT_NAME}.cues.json"
    rep_path = OUT_DIR / f"{OUT_NAME}.report.txt"

    write_srt(cleaned, srt_path)
    json_path.write_text(
        json.dumps({"audio": str(audio), "duration": duration, "model": model,
                    "mode": used_mode, "chunks": len(chunks), "calibration": calib,
                    "cues": cleaned}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ── রিপোর্ট
    words = sum(len(c["text"].split()) for c in cleaned)
    lens = [c["end"] - c["start"] for c in cleaned]
    wpc = [len(c["text"].split()) for c in cleaned]
    gaps = [cleaned[i + 1]["start"] - cleaned[i]["end"] for i in range(len(cleaned) - 1)]
    over = [i + 1 for i, n in enumerate(wpc) if n > MAX_WORDS]
    tiny = [i + 1 for i, d in enumerate(lens) if d < 0.35]
    longc = [i + 1 for i, d in enumerate(lens) if d > 6.0]
    biggap = [(i + 1, round(g, 2)) for i, g in enumerate(gaps) if g > 2.0]

    rep = []
    rep.append("=== SRT REPORT ===")
    rep.append(f"model          : {model}")
    rep.append(f"mode           : {used_mode}")
    rep.append(f"chunks         : {len(chunks)}")
    rep.append(f"audio          : {duration:.2f}s")
    rep.append(f"speech window  : {sp_start:.2f}s → {sp_end:.2f}s")
    rep.append(f"cues           : {len(cleaned)}")
    rep.append(f"words          : {words}")
    rep.append(f"max words/cue  : {MAX_WORDS}")
    if cleaned:
        rep.append(f"cue length     : min {min(lens):.2f} / avg {sum(lens)/len(lens):.2f} / max {max(lens):.2f} s")
        rep.append(f"words per cue  : min {min(wpc)} / avg {sum(wpc)/len(wpc):.2f} / max {max(wpc)}")
        rep.append(f"first cue      : {cleaned[0]['start']:.2f}s")
        rep.append(f"last cue end   : {cleaned[-1]['end']:.2f}s")
        if gaps:
            rep.append(f"max gap        : {max(gaps):.2f}s")
    rep.append(f"calibration    : {calib}")
    rep.append(f"snapped        : {snapped}  (টেক্সট স্ক্রিপ্ট থেকে লক করা)")
    rep.append(f"model span     : {raw_cov*100:.0f}%  (কাঁচা টাইমিং; ১০০% এর কম হলে টেনে ঠিক করা হয়েছে)")
    rep.append(f"coverage       : {coverage*100:.1f}%  (কথার কতটা জুড়ে আছে)")
    rep.append(f"text order     : {order_ratio*100:.1f}%  (স্ক্রিপ্টের সাথে মিল)")
    rep.append("")
    rep.append("=== WARNINGS ===")
    rep.append(f"cues over {MAX_WORDS} words : {over[:12] if over else 'none ✓'}")
    rep.append(f"cues under 0.35s     : {tiny[:12] if tiny else 'none ✓'}")
    rep.append(f"cues over 6s         : {longc[:12] if longc else 'none ✓'}")
    rep.append(f"gaps over 2s         : {biggap[:12] if biggap else 'none ✓'}")
    rep.append("")
    rep.append("=== SRT ===")
    rep.append(srt_path.read_text(encoding="utf-8"))

    report = "\n".join(rep)
    rep_path.write_text(report, encoding="utf-8")
    log("\n" + "\n".join(rep[:22]))

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("## SRT তৈরি হয়েছে\n\n```\n")
            fh.write("\n".join(rep[:22]))
            fh.write("\n```\n\n### প্রথম ২৫ লাইন\n\n```srt\n")
            fh.write("\n".join(srt_path.read_text(encoding="utf-8").splitlines()[:25]))
            fh.write("\n```\n")

    log(f"\n✅ saved: {srt_path}  ({len(cleaned)} cues, {words} words)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
