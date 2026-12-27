"""Scene-change keyframe extraction, perceptual dHash deduplication, VLM frame analysis,
and optional tiny WebP slide thumbnail generation.
"""
import pathlib
import re
import subprocess

import numpy as np
from PIL import Image

from .providers import find_ffmpeg


_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


def compute_dhash(image_path, hash_size=8):
    """Compute a 64-bit difference hash (dHash) using Pillow + numpy for fast slide deduplication."""
    with Image.open(image_path) as im:
        gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming_distance(a, b):
    return (int(a) ^ int(b)).bit_count()


def extract_deduped_keyframes(
    video_path,
    frames_dir,
    scene_threshold=0.25,
    min_gap_s=10.0,
    max_gap_s=55.0,
    max_frames=70,
):
    """Extract scene-change + periodic keyframes via ffmpeg, then deduplicate near-identical slides.

    Returns list of dicts: `[{"path": Path, "t_s": float, "end_s": float, "dhash": int}, ...]`.
    """
    ff = find_ffmpeg()
    if not ff:
        raise RuntimeError("ffmpeg not found. Install ffmpeg or `uv sync --extra video`.")

    fdir = pathlib.Path(frames_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    out_pattern = str(fdir / "frame_%04d.jpg")

    sel = (
        f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{float(min_gap_s):.1f})"
        f"*(gt(scene,{float(scene_threshold):.2f})+gte(t-prev_selected_t,{float(max_gap_s):.1f}))',"
        "scale='min(1280,iw)':-2,showinfo"
    )
    def _run_extract(vfr_flag):
        cmd = [
            ff, "-y", "-hide_banner",
            "-i", str(video_path),
            "-vf", sel,
            vfr_flag, "vfr",
            "-q:v", "4",
            out_pattern,
        ]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=900)

    r = _run_extract("-fps_mode")
    if r.returncode != 0 and "Unrecognized option 'fps_mode'" in (r.stderr or ""):
        r = _run_extract("-vsync")
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg keyframe extraction failed: {r.stderr.strip()[-500:]}")

    pts = [float(m.group(1)) for m in _PTS_RE.finditer(r.stderr)]
    files = sorted(fdir.glob("frame_*.jpg"))
    if not files:
        return []

    raw = []
    for idx, fp in enumerate(files):
        t_s = pts[idx] if idx < len(pts) else float(idx * max_gap_s)
        raw.append({"path": fp, "t_s": round(t_s, 1)})

    # Deduplicate frames against recent unique hashes (collapses repeated speaker <-> same slide cuts)
    unique = []
    recent_hashes = []
    for item in raw:
        try:
            h = compute_dhash(item["path"])
        except Exception:
            continue
        is_dup = any(hamming_distance(h, prev_h) <= 5 for prev_h in recent_hashes[-8:])
        if is_dup:
            continue
        item["dhash"] = h
        unique.append(item)
        recent_hashes.append(h)

    # Cap total frames evenly if lecture had high visual churn
    if len(unique) > int(max_frames):
        idxs = np.linspace(0, len(unique) - 1, int(max_frames), dtype=int)
        unique = [unique[i] for i in sorted(set(int(x) for x in idxs))]

    # Compute end_s intervals
    for i, item in enumerate(unique):
        item["end_s"] = unique[i + 1]["t_s"] if i + 1 < len(unique) else round(item["t_s"] + max_gap_s, 1)
    return unique


def save_tiny_thumbnail(src_image_path, dest_webp_path, max_width=440):
    """Save a lightweight compressed WebP preview (~10-18 KB) when keep_thumbnails is enabled."""
    dest = pathlib.Path(dest_webp_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_image_path) as im:
        im = im.convert("RGB")
        if im.width > max_width:
            ratio = max_width / float(im.width)
            im = im.resize((max_width, max(1, int(round(im.height * ratio)))), Image.Resampling.LANCZOS)
        im.save(dest, format="WEBP", quality=72, method=4)
    return dest


_FRAME_PROMPT = (
    "You are analyzing a single keyframe from an educational lecture video.\n"
    "Classify the frame and extract useful study notes for a student.\n"
    "Return ONLY valid JSON with these exact keys:\n"
    "{\n"
    '  "kind": "slide" | "code" | "diagram" | "whiteboard" | "equation" | "demo" | "speaker_only",\n'
    '  "title": "short slide/section heading if visible, else empty string",\n'
    '  "description": "1-2 concise sentences describing what diagram, slide, or step is shown (empty string if speaker_only)",\n'
    '  "ocr_text": "key visible text or bullet points concisely transcribed (empty string if speaker_only)",\n'
    '  "code_or_math": "visible code snippets or LaTeX/text formulas if any, else empty string"\n'
    "}\n"
    "If the frame ONLY shows a talking head / speaker with no meaningful board, slide, code, or diagram, "
    "set kind to \"speaker_only\" and leave the other fields empty."
)


def analyze_keyframes_with_vlm(
    keyframes,
    settings,
    model_client,
    thumbs_dir=None,
    keep_thumbnails=False,
    emit_cb=None,
    cancel_check=None,
):
    """Run local VLM over deduplicated keyframes and return structured visual timeline entries."""
    vis_cfg = (settings or {}).get("vision") or {}
    if vis_cfg.get("mode") == "disabled" or not keyframes:
        return []

    results = []
    total = len(keyframes)
    for idx, kf in enumerate(keyframes):
        if cancel_check and cancel_check():
            break
        if emit_cb:
            emit_cb("vision", f"Analyzing keyframe {idx + 1} of {total}…", (idx + 0.2) / max(1, total))
        try:
            obj = model_client.describe_image(settings, kf["path"], _FRAME_PROMPT, max_tokens=500, timeout=180)
        except Exception as exc:
            # Don't abort whole video on one VLM frame error; record error note and continue
            if idx == 0 and ("not found" in str(exc).lower() or "could not reach" in str(exc).lower() or "mmproj" in str(exc).lower()):
                raise
            continue

        kind = str(obj.get("kind") or "slide").strip().lower()
        if kind not in ("slide", "code", "diagram", "whiteboard", "equation", "demo", "speaker_only"):
            kind = "slide"

        entry = {
            "t_s": float(kf["t_s"]),
            "end_s": float(kf["end_s"]),
            "kind": kind,
            "title": str(obj.get("title") or "").strip()[:200],
            "description": str(obj.get("description") or "").strip()[:800],
            "ocr_text": str(obj.get("ocr_text") or "").strip()[:1200],
            "code_or_math": str(obj.get("code_or_math") or "").strip()[:1200],
            "thumb_file": None,
        }
        if kind != "speaker_only" and keep_thumbnails and thumbs_dir is not None:
            fn = f"kf_{idx + 1:03d}_{int(kf['t_s'])}s.webp"
            try:
                save_tiny_thumbnail(kf["path"], pathlib.Path(thumbs_dir) / fn)
                entry["thumb_file"] = fn
            except Exception:
                pass
        results.append(entry)
    return results
