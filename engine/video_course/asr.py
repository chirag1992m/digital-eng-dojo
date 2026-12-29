"""Smart Hybrid Audio Transcription (ASR):
1. Uses creator-written manual YouTube captions when available (instant, zero GPU).
2. Otherwise extracts 16 kHz mono WAV and runs local `faster-whisper` in an isolated
   short-lived subprocess (avoiding tokenizers>=1.0 conflicts & guaranteeing 100% VRAM release).
3. Also supports external OpenAI-compatible `/v1/audio/transcriptions` and captions-only mode.
"""
import json
import mimetypes
import pathlib
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import uuid

from .providers import find_ffmpeg, hf_env


_VTT_TIME_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")


def _to_sec(h, m, s, ms):
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_vtt(vtt_text, source="yt_manual"):
    """Parse WebVTT subtitle file into clean deduplicated timestamped segments."""
    raw = []
    lines = (vtt_text or "").replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        m = _VTT_TIME_RE.search(lines[i])
        if not m:
            i += 1
            continue
        start_s = _to_sec(m.group(1), m.group(2), m.group(3), m.group(4))
        end_s = _to_sec(m.group(5), m.group(6), m.group(7), m.group(8))
        i += 1
        txt_lines = []
        while i < len(lines) and lines[i].strip():
            clean = _TAG_RE.sub("", lines[i]).strip()
            clean = clean.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&#39;", "'").replace("&quot;", '"')
            if clean:
                txt_lines.append(clean)
            i += 1
        text = " ".join(txt_lines).strip()
        text = re.sub(r"\s+", " ", text)
        if text and end_s > start_s:
            raw.append({"start_s": round(start_s, 2), "end_s": round(end_s, 2), "text": text, "source": source})

    # Deduplicate rolling YouTube auto-caption overlaps & merge short fragments
    cleaned = []
    for seg in raw:
        t = seg["text"]
        if cleaned:
            prev = cleaned[-1]
            if t == prev["text"]:
                prev["end_s"] = max(prev["end_s"], seg["end_s"])
                continue
            if t.startswith(prev["text"]):
                extra = t[len(prev["text"]):].strip()
                if not extra:
                    prev["end_s"] = max(prev["end_s"], seg["end_s"])
                    continue
                seg = {**seg, "text": extra}
            elif prev["text"].endswith(t) and seg["start_s"] - prev["end_s"] < 1.5:
                continue
        cleaned.append(seg)

    # Group tiny 1-2s cues into natural ~8-15s readable sentences/segments
    grouped = []
    for seg in cleaned:
        if not grouped:
            grouped.append(dict(seg))
            continue
        cur = grouped[-1]
        gap = seg["start_s"] - cur["end_s"]
        dur = seg["end_s"] - cur["start_s"]
        ends_sent = bool(re.search(r"[.?!]\s*$", cur["text"]))
        if gap <= 1.2 and dur <= 14.0 and len(cur["text"]) < 220 and not (ends_sent and dur >= 5.0):
            cur["text"] = (cur["text"] + " " + seg["text"]).strip()
            cur["end_s"] = max(cur["end_s"], seg["end_s"])
        else:
            grouped.append(dict(seg))
    return grouped


def extract_wav_16k(video_path, wav_path):
    """Extract 16 kHz mono PCM WAV from a video/audio file using ffmpeg."""
    ff = find_ffmpeg()
    if not ff:
        raise RuntimeError("ffmpeg not found. Install ffmpeg or `uv sync --extra video`.")
    cmd = [
        ff, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav",
        str(wav_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not pathlib.Path(wav_path).is_file():
        raise RuntimeError(f"ffmpeg audio extraction failed: {r.stderr.strip()[:400]}")
    return pathlib.Path(wav_path)


_FASTER_WHISPER_SCRIPT = r"""
import json, sys, wave
import numpy as np
from faster_whisper import WhisperModel

wav_path, model_name, device, compute_type, lang = sys.argv[1:6]
# Read 16 kHz PCM WAV directly into float32 numpy to avoid PyAV>=19 `metadata_errors` incompatibility in decode_audio()
with wave.open(wav_path, "rb") as wf:
    raw = wf.readframes(wf.getnframes())
    sw = wf.getsampwidth()
    ch = wf.getnchannels()
if sw == 2:
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
elif sw == 4:
    audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
else:
    audio = wav_path
if isinstance(audio, np.ndarray) and ch > 1:
    audio = audio.reshape(-1, ch).mean(axis=1)

if device == "auto":
    try:
        import ctranslate2
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        device = "cpu"
if compute_type == "auto":
    compute_type = "float16" if device == "cuda" else "int8"

model = WhisperModel(model_name, device=device, compute_type=compute_type)
kwargs = {"vad_filter": True, "beam_size": 3}
if lang:
    kwargs["language"] = lang
segs_iter, info = model.transcribe(audio, **kwargs)
out = []
for s in segs_iter:
    txt = (s.text or "").strip()
    if txt:
        out.append({"start_s": round(float(s.start), 2), "end_s": round(float(s.end), 2), "text": txt, "source": "faster_whisper"})
print(json.dumps({"language": getattr(info, "language", ""), "segments": out}))
"""


def run_faster_whisper_subprocess(wav_path, asr_cfg, emit_cb=None):
    """Run faster-whisper inside an isolated subprocess (zero tokenizers conflict & 100% VRAM release)."""
    model_name = (asr_cfg.get("whisper_model") or "large-v3-turbo").strip()
    device = (asr_cfg.get("device") or "auto").strip()
    compute_type = (asr_cfg.get("compute_type") or "auto").strip()
    lang = (asr_cfg.get("language") or "").strip()

    try:
        import faster_whisper  # noqa: F401
        cmd = [sys.executable, "-c", _FASTER_WHISPER_SCRIPT, str(wav_path), model_name, device, compute_type, lang]
    except ImportError:
        uv = shutil.which("uv")
        if not uv:
            raise RuntimeError(
                "faster-whisper is not installed and `uv` was not found to run it in isolation. "
                "Switch ASR to YouTube captions or install `uv`."
            )
        if emit_cb:
            emit_cb("transcribing", f"Running local faster-whisper ({model_name}) via isolated uv environment…", 0.25)
        cmd = [
            uv, "run", "--no-project", "--with", "faster-whisper",
            "python", "-c", _FASTER_WHISPER_SCRIPT,
            str(wav_path), model_name, device, compute_type, lang,
        ]

    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=hf_env())
    if r.returncode != 0:
        raise RuntimeError(f"faster-whisper failed (code {r.returncode}): {r.stderr.strip()[-1200:]}")
    lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return []
    data = json.loads(lines[-1])
    return data.get("segments") or []


def run_openai_audio_transcription(wav_path, asr_cfg):
    """Send WAV audio to an external OpenAI-compatible `/v1/audio/transcriptions` endpoint."""
    endpoint = (asr_cfg.get("endpoint") or "").strip().rstrip("/")
    if not endpoint:
        raise RuntimeError("External ASR selected, but no audio endpoint URL is configured.")
    if not endpoint.endswith("/audio/transcriptions"):
        if not endpoint.endswith("/v1"):
            endpoint += "/v1"
        endpoint += "/audio/transcriptions"

    boundary = f"----DojoAudio{uuid.uuid4().hex}"
    fields = [
        ("model", asr_cfg.get("whisper_model") or "whisper-1"),
        ("response_format", "verbose_json"),
    ]
    if asr_cfg.get("language"):
        fields.append(("language", asr_cfg["language"]))

    parts = []
    for k, v in fields:
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))

    fp = pathlib.Path(wav_path)
    ctype = mimetypes.guess_type(fp.name)[0] or "audio/wav"
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{fp.name}\"\r\nContent-Type: {ctype}\r\n\r\n".encode("utf-8")
    )
    parts.append(fp.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if asr_cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {asr_cfg['api_key']}"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=900) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    segs = []
    for s in res.get("segments") or []:
        txt = (s.get("text") or "").strip()
        if txt:
            segs.append({
                "start_s": round(float(s.get("start", 0)), 2),
                "end_s": round(float(s.get("end", 0)), 2),
                "text": txt,
                "source": "openai_audio",
            })
    if not segs and res.get("text"):
        segs.append({"start_s": 0.0, "end_s": 0.0, "text": res["text"].strip(), "source": "openai_audio"})
    return segs


def transcribe_video(tmp_dir, video_path, manual_vtt_path, auto_vtt_path, settings, route_options, llama_mgr, emit_cb=None):
    """Smart Hybrid ASR dispatcher. Returns `(segments, source_label)`."""
    asr_cfg = dict((settings or {}).get("asr") or {})
    mode = (route_options or {}).get("asr_mode") or asr_cfg.get("mode") or "smart_hybrid"

    # 1. Manual captions fast-path for smart_hybrid or youtube_captions
    if mode in ("smart_hybrid", "youtube_captions") and manual_vtt_path and pathlib.Path(manual_vtt_path).is_file():
        if emit_cb:
            emit_cb("transcribing", "Using creator-written YouTube captions (instant)…", 0.9)
        segs = parse_vtt(pathlib.Path(manual_vtt_path).read_text(encoding="utf-8", errors="replace"), source="yt_manual")
        if segs:
            return segs, "yt_manual"

    if mode == "youtube_captions":
        if auto_vtt_path and pathlib.Path(auto_vtt_path).is_file():
            if emit_cb:
                emit_cb("transcribing", "Using YouTube auto-captions…", 0.9)
            segs = parse_vtt(pathlib.Path(auto_vtt_path).read_text(encoding="utf-8", errors="replace"), source="yt_auto")
            if segs:
                return segs, "yt_auto"
        # If YouTube rate-limited (429) or had no captions and we downloaded audio as fallback, continue to local ASR!
        if not video_path or not pathlib.Path(video_path).is_file():
            return [], "none"
        if emit_cb:
            emit_cb("transcribing", "YouTube captions unavailable (or 429 rate-limited); using local faster-whisper…", 0.1)

    # 2. Local / external audio ASR requires extracting 16kHz WAV from downloaded video
    if not video_path or not pathlib.Path(video_path).is_file():
        # Fall back to auto captions if no media file was downloaded
        if auto_vtt_path and pathlib.Path(auto_vtt_path).is_file():
            segs = parse_vtt(pathlib.Path(auto_vtt_path).read_text(encoding="utf-8", errors="replace"), source="yt_auto")
            return segs, "yt_auto"
        return [], "none"

    if emit_cb:
        emit_cb("transcribing", "Extracting 16 kHz audio track with ffmpeg…", 0.15)
    wav_path = extract_wav_16k(video_path, pathlib.Path(tmp_dir) / "audio.wav")

    try:
        if mode == "openai_audio":
            if emit_cb:
                emit_cb("transcribing", "Transcribing via external local ASR endpoint…", 0.45)
            segs = run_openai_audio_transcription(wav_path, asr_cfg)
            return segs, "openai_audio"

        # Default local faster-whisper: release managed GPU llama-server first to avoid VRAM OOM!
        if llama_mgr is not None:
            llama_mgr.release_gpu_for_other_work()
        if emit_cb:
            emit_cb("transcribing", f"Transcribing with local faster-whisper ({asr_cfg.get('whisper_model', 'large-v3-turbo')})…", 0.4)
        segs = run_faster_whisper_subprocess(wav_path, asr_cfg, emit_cb=emit_cb)
        if segs:
            return segs, "faster_whisper"
    except Exception as exc:
        # Graceful fallback to YouTube auto-captions if local ASR fails
        if auto_vtt_path and pathlib.Path(auto_vtt_path).is_file():
            if emit_cb:
                emit_cb("transcribing", f"Local ASR unavailable ({exc}); falling back to YouTube auto-captions…", 0.85)
            segs = parse_vtt(pathlib.Path(auto_vtt_path).read_text(encoding="utf-8", errors="replace"), source="yt_auto")
            if segs:
                return segs, "yt_auto_fallback"
        raise

    return [], "none"
