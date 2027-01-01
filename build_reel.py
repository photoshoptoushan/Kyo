#!/usr/bin/env python3
"""
Reel builder: raw footage -> finished 9:16 reel.

Runs in GitHub Actions (ffmpeg + optional faster-whisper). Everything is
controlled by config.json, so a new video only needs a new input/raw.mp4.

Pipeline
  1. Read raw video (auto-rotate, duration).
  2. Word timings: faster-whisper if installed, otherwise evenly spaced
     words from config "script" inside config "speech_window".
  3. Speed ramps (config "ramp").
  4. Video: ramp -> resize/crop 9:16 -> colour grade -> whip blur at ramp
     cuts -> flash at cuts -> PNG stickers (config "stickers") -> kinetic
     word captions (pop + slide, emphasis words bigger/bold/coloured).
  5. Audio: same ramp applied to voice (atempo), sound effects
     (whoosh at cuts, pop on every word) mixed in.
  6. Encode H.264 + AAC to output/reel_final.mp4.
"""
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import wave

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
CFG = json.load(open("config.json", encoding="utf-8"))

RAW = CFG.get("raw", "input/raw.mp4")
WORK = "work"
OUT_DIR = "output"
OUT_FILE = os.path.join(OUT_DIR, "reel_final.mp4")
W, H, FPS = 1080, 1920, 30
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_EMPH = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf"
SR = 44100

os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-4000:])
        raise SystemExit(f"command failed: {' '.join(cmd[:4])} ...")
    return r.stdout


def probe_duration(path):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "csv=p=0", path]).strip())


def norm(word):
    return re.sub(r"[^\w]", "", word).lower()


# ---------------------------------------------------------------- 1. input
if not os.path.exists(RAW):
    raise SystemExit(f"Missing raw video: {RAW}")
RAW_DUR = probe_duration(RAW)
SPEECH_WAV = os.path.join(WORK, "speech.wav")
run(["ffmpeg", "-y", "-v", "error", "-i", RAW, "-vn", "-ac", "1", "-ar", "16000", SPEECH_WAV])

# ---------------------------------------------------------------- 2. words
def transcribe():
    """Word timings from faster-whisper. Returns None if unavailable."""
    try:
        from faster_whisper import WhisperModel
    except Exception:
        return None
    try:
        model = WhisperModel(CFG.get("whisper_model", "small"), device="cpu", compute_type="int8")
        segments, _ = model.transcribe(SPEECH_WAV, word_timestamps=True,
                                       language=CFG.get("language") or None, vad_filter=True)
        words = []
        for seg in segments:
            for w in seg.words or []:
                t = w.word.strip()
                if t:
                    words.append({"text": t, "start": float(w.start), "end": float(w.end)})
        return words or None
    except Exception as exc:  # fall back rather than fail the whole render
        print(f"transcription failed, using script fallback: {exc}")
        return None


def words_from_script():
    script = CFG.get("script", "").split()
    if not script:
        return []
    a, b = CFG.get("speech_window", [0.0, max(0.0, RAW_DUR - 0.5)])
    step = (b - a) / len(script)
    return [{"text": w, "start": a + i * step, "end": a + (i + 1) * step}
            for i, w in enumerate(script)]


WORDS = []
CAPTION_SOURCE = "none"
if CFG.get("captions", True):
    WORDS = transcribe() if CFG.get("use_transcription", True) else None
    if WORDS:
        CAPTION_SOURCE = "transcript"
    else:
        WORDS = words_from_script()
        CAPTION_SOURCE = "script" if WORDS else "none"
print(f"captions: {len(WORDS)} words from {CAPTION_SOURCE}")

# ---------------------------------------------------------------- 3. ramp
RAMP = CFG.get("ramp") or [[0, 2.5, 1.0], [2.5, 4.5, 0.5], [4.5, RAW_DUR, 1.25]]
RAMP[-1][1] = RAW_DUR  # last segment always runs to the end
SEGS = []  # (input_start, input_end, speed, output_start)
out_t = 0.0
for s, e, sp in RAMP:
    SEGS.append((float(s), float(e), float(sp), out_t))
    out_t += (float(e) - float(s)) / float(sp)
OUT_DUR = out_t


def f_out(t):
    """input time -> output time"""
    for s, e, sp, so in SEGS:
        if t < e:
            return so + (max(t, s) - s) / sp
    s, e, sp, so = SEGS[-1]
    return so + (t - s) / sp


def setpts_expr():
    """Nested if() expression for ffmpeg setpts (T = input seconds)."""
    s, e, sp, so = SEGS[-1]
    expr = f"({so:.4f}+(T-{s:.4f})/{sp:.4f})"
    for s, e, sp, so in reversed(SEGS[:-1]):
        expr = f"if(lt(T,{e:.4f}),({so:.4f}+(T-{s:.4f})/{sp:.4f}),{expr})"
    return f"'{expr}/TB'"


def atempo_chain(sp):
    """atempo only accepts 0.5..2.0 per stage; chain when needed."""
    parts = []
    while sp > 2.0:
        parts.append(2.0); sp /= 2.0
    while sp < 0.5:
        parts.append(0.5); sp /= 0.5
    parts.append(sp)
    return ",".join(f"atempo={p:.4f}" for p in parts)


# ---------------------------------------------------------------- 4. audio
sfx_cfg = CFG.get("sfx", {})
voice_gain = float(CFG.get("voice_gain", 1.0))
sfx_gain = float(CFG.get("sfx_gain", 0.6))

total = int((OUT_DUR + 1.0) * SR)
buf = [[0.0] * total, [0.0] * total]


def mix_samples(samples, start_s, gain=1.0):
    s0 = int(start_s * SR)
    for i, v in enumerate(samples):
        idx = s0 + i
        if idx >= total:
            break
        buf[0][idx] += v * gain
        buf[1][idx] += v * gain


def synth_pop():
    n = int(0.09 * SR)
    return [math.sin(2 * math.pi * 1050 * i / SR) * math.exp(-i / (0.02 * SR)) * 0.45 for i in range(n)]


def load_wav_mono(path):
    with wave.open(path) as w:
        nch, sw, rate, nf = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(nf)
    vals = []
    step = sw * nch
    for i in range(0, len(raw) - sw + 1, step):
        v = int.from_bytes(raw[i:i + sw], "little", signed=True) / (2 ** (8 * sw - 1))
        vals.append(v)
    if rate != SR:  # simple resample by nearest sample
        ratio = rate / SR
        vals = [vals[min(len(vals) - 1, int(i * ratio))] for i in range(int(len(vals) / ratio))]
    return vals


def synth_whoosh():
    rnd = random.Random(7)
    n = int(0.6 * SR)
    out = []
    lp = 0.0
    for i in range(n):
        env = math.sin(math.pi * i / n) ** 2
        lp += 0.12 * (rnd.uniform(-1, 1) - lp)
        out.append(lp * env * 0.9)
    return out


whoosh_file = sfx_cfg.get("whoosh_file", "assets/sfx_whoosh.wav")
whoosh = load_wav_mono(whoosh_file) if os.path.exists(whoosh_file) else synth_whoosh()
pop = synth_pop()

if sfx_cfg.get("enabled", True):
    for s, e, sp, so in SEGS[1:]:
        mix_samples(whoosh, so, sfx_gain)
    for w in WORDS:
        mix_samples(pop, f_out(w["start"]), sfx_gain * 0.8)

SFX_WAV = os.path.join(WORK, "sfx.wav")
with wave.open(SFX_WAV, "wb") as o:
    o.setnchannels(2)
    o.setsampwidth(2)
    o.setframerate(SR)
    frames = bytearray()
    for i in range(total):
        for c in range(2):
            frames += int(max(-1.0, min(1.0, buf[c][i])) * 32767).to_bytes(2, "little", signed=True)
    o.writeframes(bytes(frames))

audio_parts = []
for idx, (s, e, sp, so) in enumerate(SEGS):
    chain = f"[0:a]atrim={s:.4f}:{e:.4f},asetpts=PTS-STARTPTS"
    if abs(sp - 1.0) > 1e-3:
        chain += "," + atempo_chain(sp)
    audio_parts.append(f"{chain}[a{idx}]")
concat_in = "".join(f"[a{i}]" for i in range(len(SEGS)))
audio_graph = ";".join(audio_parts) + f";{concat_in}concat=n={len(SEGS)}:v=0:a=1,volume={voice_gain}[va];" \
              f"[va][1:a]amix=inputs=2:duration=first:weights=1 1[aout]"

# ---------------------------------------------------------------- 5. video
grade = CFG.get("grade", {})
base = (
    f"[0:v]setpts={setpts_expr()},fps={FPS},"
    f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
    f"eq=contrast={grade.get('contrast', 1.12)}:saturation={grade.get('saturation', 1.25)}:"
    f"gamma={grade.get('gamma', 1.04)},"
    f"colorbalance=rs={grade.get('warm_r', 0.06)}:gs={grade.get('warm_g', 0.02)}:bs={grade.get('warm_b', -0.05)}:rm=0.04"
)
# whip blur around every ramp cut
if CFG.get("whip", True) and len(SEGS) > 1:
    wins = "+".join(f"between(t,{so - 0.15:.3f},{so + 0.15:.3f})" for _, _, _, so in SEGS[1:])
    base += f",boxblur=luma_radius=18:luma_power=1:enable='{wins}'"
# white flash on each cut
if CFG.get("flash", True) and len(SEGS) > 1:
    for _, _, _, so in SEGS[1:]:
        base += f",drawbox=x=0:y=0:w=iw:h=ih:color=white@0.55:t=fill:enable='between(t,{so:.3f},{so + 0.07:.3f})'"
base += ",vignette=PI/6[vb]"

# stickers (PNG/WebP in assets/), timings are OUTPUT seconds
stickers = CFG.get("stickers", [])
sticker_inputs = []
sticker_count = 0
graph_parts = [base]
prev = "[vb]"
for i, st in enumerate(stickers):
    path = st["file"]
    if not os.path.exists(path):
        print(f"sticker missing, skipped: {path}")
        continue
    idx = 2 + sticker_count  # inputs 0 and 1 are the raw video and the sfx track
    sticker_count += 1
    sticker_inputs += ["-loop", "1", "-t", f"{OUT_DUR:.3f}", "-i", path]
    x = st.get("x", 0); y = st.get("y", 0); sw = st.get("width", 400)
    a = st.get("start", 0); b = st.get("end", OUT_DUR)
    graph_parts.append(f"[{idx}:v]scale={sw}:-1,format=rgba,fps={FPS}[s{i}]")
    graph_parts.append(f"{prev}[s{i}]overlay={x}:{y}:enable='between(t,{a:.3f},{b:.3f})':shortest=0[ov{i}]")
    prev = f"[ov{i}]"

# kinetic captions
EMPH = {w.lower() for w in CFG.get("emphasis", [])}
cap_y = CFG.get("caption_y", 1150)
cap_chain = []
for i, w in enumerate(WORDS):
    A = f_out(w["start"])
    nxt = f_out(WORDS[i + 1]["start"]) if i + 1 < len(WORDS) else A + 0.6
    B = min(nxt, A + 0.8)
    tf = os.path.join(WORK, f"w{i}.txt")
    with open(tf, "w", encoding="utf-8") as fh:
        fh.write(w["text"])
    emph = norm(w["text"]) in EMPH
    font = FONT_EMPH if emph else FONT_BOLD
    size = CFG.get("emph_size", 165) if emph else CFG.get("word_size", 105)
    color = CFG.get("emph_color", "0xFFD400") if emph else CFG.get("word_color", "white")
    cap_chain.append(
        f"drawtext=fontfile={font}:textfile={tf}:fontsize={size}:fontcolor={color}:"
        f"borderw=7:bordercolor=black:x=(w-text_w)/2:"
        f"y='{cap_y}+if(lt(t-{A:.3f},0.12),(0.12-(t-{A:.3f}))*350,0)':"
        f"alpha='if(lt(t-{A:.3f},0.1),(t-{A:.3f})/0.1,1)':"
        f"enable='between(t,{A:.3f},{B:.3f})'"
    )
if cap_chain:
    graph_parts.append(prev + ",".join(cap_chain) + "[v]")
else:
    graph_parts.append(prev + "null[v]")

video_graph = ";".join(graph_parts)
# the first element of graph_parts is the base chain which must start from [0:v]; keep the
# base chain label consistent: base already ends with [vb]
filter_complex = video_graph + ";" + audio_graph

cmd = ["ffmpeg", "-y", "-v", "error", "-i", RAW, "-i", SFX_WAV] + sticker_inputs + [
    "-filter_complex", filter_complex,
    "-map", "[v]", "-map", "[aout]",
    "-t", f"{OUT_DUR:.3f}",
    "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
    OUT_FILE,
]
# sticker inputs are added after the two base inputs, so their indexes start at 2
print("rendering", round(OUT_DUR, 2), "s ->", OUT_FILE)
run(cmd)
print("done:", OUT_FILE, round(probe_duration(OUT_FILE), 2), "s")
