"""Stage 0 (Playlist Discovery) and Stage 0.5 (Two-Layer Course Verification Gate).

Ensures any submitted YouTube URL is genuinely a multi-video educational course or tutorial
playlist BEFORE a single video is downloaded or a route is created:
  Layer 1: Fast deterministic URL + structural heuristics (rejects single videos, Shorts
           compilations, YouTube Mix/Radio lists, tiny clips, pure music/gaming/comedy lists).
  Layer 2: Local LLM course classifier returning strict JSON verdict (`verified_course`,
           `borderline_learning`, or `rejected`), coherence score, subject domain,
           automatic trailer/promo exclusions, and suggested Acts/Modules.
"""
import json
import random
import re
import subprocess
import time
import urllib.parse

from .providers import ytdlp_js_opts


_AUTO_MIX_PREFIXES = ("RD", "WL", "LL", "LM", "FL")
_NON_EDU_CATEGORIES = {"Music", "Gaming", "Comedy", "Sports", "Pets & Animals", "Autos & Vehicles"}
_EDU_HINT_RE = re.compile(
    r"\b(course|lecture|lesson|tutorial|bootcamp|class|seminar|cs\d+|mit\s*\d+|stanford|"
    r"fundamentals|introduction\s+to|intro\s+to|crash\s+course|full\s+course|series|"
    r"module|chapter|week\s*\d+|part\s*\d+|algorithms|machine\s+learning|deep\s+learning|"
    r"systems|programming|math|calculus|linear\s+algebra|physics|chemistry|biology|history|"
    r"architecture|databases|compilers|operating\s+systems|networking|security)\b",
    re.IGNORECASE,
)
_NUMBERED_RE = re.compile(
    r"(^|\b)(lec(ture)?|lesson|part|ep(isode)?|week|module|chapter|unit|day|session|lab)\s*#?\d+\b"
    r"|^\s*#?\d{1,3}\s*[\.\-\:\)\|]",
    re.IGNORECASE,
)
_TRAILER_RE = re.compile(
    r"\b(trailer|teaser|promo|channel\s+update|announcement|subscribe|coming\s+soon|welcome\s+to\s+my\s+channel)\b",
    re.IGNORECASE,
)


def parse_youtube_playlist_url(url):
    """Validate URL is a YouTube playlist (reject bare single videos, Shorts, and Mixes)."""
    raw = (url or "").strip()
    if not raw:
        return None, "Please paste a YouTube playlist URL."
    try:
        u = urllib.parse.urlparse(raw)
    except ValueError:
        return None, "That does not look like a valid URL."

    host = (u.netloc or "").lower().lstrip("www.").lstrip("m.")
    if host not in ("youtube.com", "youtu.be", "music.youtube.com"):
        return None, "Only YouTube playlist URLs (youtube.com / youtu.be) are supported."

    if "/shorts/" in (u.path or "").lower():
        return None, "YouTube Shorts links are not courses. Paste a full YouTube course playlist URL."

    qs = urllib.parse.parse_qs(u.query)
    plist = (qs.get("list") or [None])[0]
    if not plist:
        return None, (
            "This looks like a single YouTube video rather than a course playlist. "
            "Paste a playlist URL containing `?list=...`."
        )

    for pref in _AUTO_MIX_PREFIXES:
        if plist.startswith(pref):
            return None, (
                f"Auto-generated YouTube playlists (Mix / Watch Later / Liked Videos: `{plist[:6]}...`) "
                "cannot be imported as a course. Please use a dedicated course playlist."
            )

    canonical = f"https://www.youtube.com/playlist?list={urllib.parse.quote(plist)}"
    return {"playlist_id": plist, "url": canonical}, None


def _ytdlp_opts(settings):
    opts = {
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,
        "sleep_interval_requests": 1.5,
        "retries": 2,
        **ytdlp_js_opts(),
    }
    browser = (((settings or {}).get("processing") or {}).get("cookies_from_browser") or "").strip()
    if browser:
        opts["cookiesfrombrowser"] = (browser,)
    return opts


def _extract_info_python(url, opts):
    import yt_dlp
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


def _extract_info_cli(url, flat=True):
    cmd = ["yt-dlp", "--dump-single-json", "--no-warnings", "--ignore-errors"]
    if flat:
        cmd.append("--flat-playlist")
    else:
        cmd.append("--skip-download")
    cmd.append(url)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(r.stderr.strip() or "yt-dlp failed to inspect playlist.")
    return json.loads(r.stdout)


def discover_playlist(url, settings=None, max_sample_videos=3):
    """Stage 0: Fetch playlist manifest + sample video categories without downloading media."""
    parsed, err = parse_youtube_playlist_url(url)
    if err:
        raise ValueError(err)

    canon_url = parsed["url"]
    use_py = True
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        use_py = False

    if use_py:
        opts = {**_ytdlp_opts(settings), "extract_flat": "in_playlist", "skip_download": True}
        info = _extract_info_python(canon_url, opts)
    else:
        info = _extract_info_cli(canon_url, flat=True)

    if not info:
        raise RuntimeError("Could not fetch playlist metadata from YouTube. Check that the playlist is public or unlisted.")

    raw_entries = info.get("entries") or []
    videos = []
    for idx, e in enumerate(raw_entries):
        if not e:
            continue
        vid = e.get("id")
        if not vid:
            continue
        title = (e.get("title") or "").strip()
        avail = (e.get("availability") or "").lower()
        unavail = (
            title in ("[Deleted video]", "[Private video]", "Deleted video", "Private video")
            or avail in ("private", "needs_auth", "subscriber_only")
        )
        thumbs = e.get("thumbnails") or []
        thumb = thumbs[-1].get("url") if thumbs else f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
        videos.append({
            "id": vid,
            "index": idx,
            "title": title or f"Video {idx + 1}",
            "duration_s": float(e.get("duration") or 0),
            "channel": (e.get("channel") or e.get("uploader") or info.get("channel") or info.get("uploader") or "").strip(),
            "url": f"https://www.youtube.com/watch?v={vid}",
            "thumbnail": thumb,
            "unavailable": unavail,
        })

    playable = [v for v in videos if not v["unavailable"]]
    sample_details = []
    if playable and max_sample_videos > 0:
        n = len(playable)
        idxs = sorted({0, n // 2, n - 1})[:max_sample_videos]
        for sample_pos, i in enumerate(idxs):
            if sample_pos > 0:
                time.sleep(random.uniform(1.2, 2.2))
            v = playable[i]
            try:
                if use_py:
                    s_info = _extract_info_python(v["url"], {**_ytdlp_opts(settings), "skip_download": True})
                else:
                    s_info = _extract_info_cli(v["url"], flat=False)
                if s_info:
                    sample_details.append({
                        "id": v["id"],
                        "title": s_info.get("title") or v["title"],
                        "duration_s": float(s_info.get("duration") or v["duration_s"] or 0),
                        "categories": s_info.get("categories") or [],
                        "tags": (s_info.get("tags") or [])[:12],
                        "description_excerpt": (s_info.get("description") or "")[:400],
                        "has_manual_captions": bool(s_info.get("subtitles")),
                        "has_auto_captions": bool(s_info.get("automatic_captions")),
                        "channel": s_info.get("channel") or s_info.get("uploader") or v["channel"],
                    })
                    if not v["duration_s"] and s_info.get("duration"):
                        v["duration_s"] = float(s_info["duration"])
            except Exception:
                continue

    pl_thumbs = info.get("thumbnails") or []
    return {
        "playlist_id": info.get("id") or parsed["playlist_id"],
        "url": canon_url,
        "title": (info.get("title") or "Untitled Playlist").strip(),
        "channel": (info.get("channel") or info.get("uploader") or (playable[0]["channel"] if playable else "")).strip(),
        "description": (info.get("description") or "")[:1500],
        "thumbnail": pl_thumbs[-1].get("url") if pl_thumbs else (playable[0]["thumbnail"] if playable else ""),
        "videos": videos,
        "playable_count": len(playable),
        "unavailable_count": len(videos) - len(playable),
        "sample_details": sample_details,
    }


def heuristic_course_check(playlist_meta):
    """Layer 1: Fast deterministic structural & category checks before calling local LLM."""
    videos = playlist_meta.get("videos") or []
    playable = [v for v in videos if not v.get("unavailable")]
    title = (playlist_meta.get("title") or "").strip()
    desc = (playlist_meta.get("description") or "").strip()
    samples = playlist_meta.get("sample_details") or []

    red_flags = []
    signals = []
    suggested_exclusions = []

    if len(playable) < 2:
        return {
            "passed_heuristics": False,
            "verdict": "rejected",
            "classification": "single_or_empty",
            "coherence_score": 0,
            "pedagogical_signals": [],
            "red_flags": ["Playlist has fewer than 2 playable videos."],
            "reason": "A course route requires a multi-video playlist (at least 2 playable lectures).",
            "suggested_exclusions": [],
            "metrics": {"playable_count": len(playable), "total_duration_s": 0},
        }

    durations = [float(v.get("duration_s") or 0) for v in playable]
    known_durs = [d for d in durations if d > 0]
    total_dur = sum(known_durs)
    avg_dur = (total_dur / len(known_durs)) if known_durs else 0.0
    shorts_cnt = sum(1 for d in known_durs if d < 75.0)
    shorts_ratio = (shorts_cnt / len(known_durs)) if known_durs else 0.0

    channels = [v.get("channel", "").lower() for v in playable if v.get("channel")]
    top_ch_ratio = 1.0
    if channels:
        counts = {}
        for c in channels:
            counts[c] = counts.get(c, 0) + 1
        top_ch_ratio = max(counts.values()) / len(channels)

    numbered_cnt = sum(1 for v in playable if _NUMBERED_RE.search(v.get("title") or ""))
    numbered_ratio = numbered_cnt / len(playable)

    edu_title_hits = sum(1 for v in playable if _EDU_HINT_RE.search(v.get("title") or ""))
    has_edu_meta = bool(_EDU_HINT_RE.search(title) or _EDU_HINT_RE.search(desc) or edu_title_hits >= max(1, len(playable) * 0.25))

    sample_cats = []
    for s in samples:
        sample_cats.extend(s.get("categories") or [])
    unique_cats = sorted(set(sample_cats))

    # Flag obvious trailers / promos for auto-unchecking
    for v in playable:
        d = float(v.get("duration_s") or 0)
        if _TRAILER_RE.search(v.get("title") or "") and (d == 0 or d < 180):
            suggested_exclusions.append(v["id"])

    # Hard heuristic rejections
    if known_durs and shorts_ratio >= 0.60:
        return {
            "passed_heuristics": False,
            "verdict": "rejected",
            "classification": "shorts_or_clips",
            "coherence_score": 10,
            "pedagogical_signals": [],
            "red_flags": [f"{round(100 * shorts_ratio)}% of videos are under 75 seconds (Shorts / short clips)."],
            "reason": "This playlist is mostly very short clips or Shorts rather than full instructional course lessons.",
            "suggested_exclusions": suggested_exclusions,
            "metrics": {"playable_count": len(playable), "total_duration_s": round(total_dur), "shorts_ratio": round(shorts_ratio, 2)},
        }

    if known_durs and total_dur < 480 and not has_edu_meta:
        return {
            "passed_heuristics": False,
            "verdict": "rejected",
            "classification": "shorts_or_clips",
            "coherence_score": 15,
            "pedagogical_signals": [],
            "red_flags": [f"Total playlist duration is only {round(total_dur / 60, 1)} minutes with no course indicators."],
            "reason": "This playlist is too brief and lacks structured educational indicators to form a course route.",
            "suggested_exclusions": suggested_exclusions,
            "metrics": {"playable_count": len(playable), "total_duration_s": round(total_dur)},
        }

    if unique_cats and all(c in _NON_EDU_CATEGORIES for c in unique_cats) and not has_edu_meta:
        cat_str = ", ".join(unique_cats)
        cls = "music_playlist" if "Music" in unique_cats else "entertainment_or_vlogs"
        return {
            "passed_heuristics": False,
            "verdict": "rejected",
            "classification": cls,
            "coherence_score": 8,
            "pedagogical_signals": [],
            "red_flags": [f"Sampled videos are categorized as {cat_str} with no educational signals."],
            "reason": f"This appears to be a {cat_str.lower()} playlist rather than an educational course.",
            "suggested_exclusions": suggested_exclusions,
            "metrics": {"playable_count": len(playable), "total_duration_s": round(total_dur), "categories": unique_cats},
        }

    # Positive & cautionary signals for Layer 2
    if top_ch_ratio >= 0.85:
        signals.append("Single consistent instructor/channel")
    elif top_ch_ratio < 0.45:
        red_flags.append(f"Mixed channels ({len(set(channels))} different channels)")

    if numbered_ratio >= 0.40:
        signals.append(f"Sequential lecture/lesson numbering ({round(100 * numbered_ratio)}% of titles)")
    if has_edu_meta:
        signals.append("Educational/course keywords present in playlist metadata")
    if any(c in ("Education", "Science & Technology", "Howto & Style") for c in unique_cats):
        signals.append(f"YouTube category: {', '.join(unique_cats)}")
    if avg_dur >= 600:
        signals.append(f"Substantial lesson length (avg {round(avg_dur / 60, 1)} min)")

    return {
        "passed_heuristics": True,
        "pedagogical_signals": signals,
        "red_flags": red_flags,
        "suggested_exclusions": suggested_exclusions,
        "metrics": {
            "playable_count": len(playable),
            "total_duration_s": round(total_dur),
            "avg_duration_s": round(avg_dur),
            "single_channel_ratio": round(top_ch_ratio, 2),
            "numbered_title_ratio": round(numbered_ratio, 2),
            "categories": unique_cats,
        },
    }


def verify_course_playlist(playlist_meta, settings, llm_client=None):
    """Two-layer Course Verification Gate.

    Returns a structured verdict dict:
      - `verdict`: 'verified_course' | 'borderline_learning' | 'rejected' | 'needs_llm'
      - `can_create`: bool (True for verified_course; True for borderline if strict_verification is False)
      - `requires_confirmation`: bool (True when borderline_learning and allowed)
    """
    h = heuristic_course_check(playlist_meta)
    strict = bool(((settings or {}).get("processing") or {}).get("strict_verification", False))

    if not h.get("passed_heuristics"):
        return {
            **h,
            "can_create": False,
            "requires_confirmation": False,
            "llm_verified": False,
            "subject_domain": "",
            "suggested_acts": [],
        }

    if llm_client is None:
        return {
            **h,
            "verdict": "needs_llm",
            "classification": "unverified",
            "coherence_score": None,
            "can_create": False,
            "requires_confirmation": False,
            "llm_verified": False,
            "subject_domain": "",
            "reason": "Connect or configure a local LLM in Settings to run the Course Verification Gate before creating this route.",
            "suggested_acts": [],
        }

    playable = [v for v in (playlist_meta.get("videos") or []) if not v.get("unavailable")]
    video_lines = [
        f"{i + 1}. [id={v['id']}] {v['title']} ({round(float(v.get('duration_s') or 0) / 60, 1)} min, ch={v.get('channel') or '?'})"
        for i, v in enumerate(playable[:45])
    ]
    if len(playable) > 45:
        video_lines.append(f"... ({len(playable) - 45} more videos)")

    sample_lines = []
    for s in (playlist_meta.get("sample_details") or [])[:3]:
        sample_lines.append(
            f"- {s['title']} | categories={s.get('categories')} | desc={s.get('description_excerpt', '')[:220]}"
        )

    prompt = (
        "You are the Course Verification Gate for Digital Eng Dojo, an engineering & STEM learning platform.\n"
        "Decide whether the following YouTube playlist is genuinely a coherent educational COURSE or tutorial series "
        "(worth turning into a structured learning route with quizzes & notes) versus random videos, music, vlogs, "
        "gaming, entertainment, or loosely related clips.\n\n"
        f"Playlist Title: {playlist_meta.get('title')}\n"
        f"Channel: {playlist_meta.get('channel')}\n"
        f"Description: {(playlist_meta.get('description') or '')[:600]}\n"
        f"Heuristics: {json.dumps(h['metrics'])}\n"
        f"Signals: {json.dumps(h['pedagogical_signals'])}\n"
        f"Heuristic Red Flags: {json.dumps(h['red_flags'])}\n\n"
        "Videos:\n" + "\n".join(video_lines) + "\n\n"
        + ("Sample Video Metadata:\n" + "\n".join(sample_lines) + "\n\n" if sample_lines else "")
        + "Return ONLY a single JSON object with these exact keys:\n"
        "{\n"
        '  "verdict": "verified_course" | "borderline_learning" | "rejected",\n'
        '  "classification": "structured_course" | "tutorial_series" | "curated_learning_playlist" | "conference_talks" | "podcast_interviews" | "entertainment_or_vlogs" | "music_playlist" | "random_mixed_playlist" | "shorts_or_clips",\n'
        '  "subject_domain": "concise 2-6 word subject (e.g. Neural Networks from Scratch)",\n'
        '  "coherence_score": 0 to 100 integer,\n'
        '  "pedagogical_signals": ["short bullet", ...],\n'
        '  "red_flags": ["short bullet", ...],\n'
        '  "reason": "Clear 1-2 sentence explanation for the user",\n'
        '  "suggested_exclusions": ["video_id of any promo/trailer/unrelated clip to skip"],\n'
        '  "suggested_acts": [{"title": "Act title", "desc": "short desc", "video_ids": ["id1", ...]}]\n'
        "}\n"
        "Guidelines:\n"
        "- Use `verified_course` for structured university lectures, technical courses, coding/math/science tutorial series, or coherent multi-part study playlists.\n"
        "- Use `borderline_learning` for genuinely educational playlists that are NOT sequential courses (e.g., technical conference talks, research seminars, educational interviews/podcasts).\n"
        "- Use `rejected` for music playlists, vlogs, gaming, comedy, sports highlights, reaction/news compilations, random mixed 'watch later' dumps, or unrelated viral videos.\n"
        "- If `verdict` is `rejected`, `suggested_acts` may be empty [].\n"
        "- If `verdict` is `verified_course` or `borderline_learning`, group the non-excluded videos into 1–6 logical sequential `suggested_acts`."
    )

    try:
        res = llm_client.chat_json(
            "llm",
            settings,
            [
                {"role": "system", "content": "You are a strict educational course classifier. Output valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=2200,
        )
    except Exception as e:
        return {
            **h,
            "verdict": "needs_llm",
            "classification": "unverified",
            "coherence_score": None,
            "can_create": False,
            "requires_confirmation": False,
            "llm_verified": False,
            "subject_domain": "",
            "reason": f"Local LLM verification failed: {e}",
            "suggested_acts": [],
        }

    verdict = str(res.get("verdict") or "rejected").strip().lower()
    if verdict not in ("verified_course", "borderline_learning", "rejected"):
        verdict = "rejected"

    classification = str(res.get("classification") or "random_mixed_playlist").strip()
    if classification in ("music_playlist", "entertainment_or_vlogs", "random_mixed_playlist", "shorts_or_clips"):
        verdict = "rejected"

    coherence = max(0, min(100, int(res.get("coherence_score") or 0)))
    if coherence < 40:
        verdict = "rejected"

    if strict and verdict == "borderline_learning":
        verdict = "rejected"

    valid_ids = {v["id"] for v in playable}
    exclusions = list(dict.fromkeys(
        list(h.get("suggested_exclusions") or [])
        + [x for x in (res.get("suggested_exclusions") or []) if x in valid_ids]
    ))

    can_create = verdict in ("verified_course", "borderline_learning")
    return {
        "passed_heuristics": True,
        "llm_verified": True,
        "verdict": verdict,
        "classification": classification,
        "subject_domain": str(res.get("subject_domain") or "").strip()[:120],
        "coherence_score": coherence,
        "pedagogical_signals": list(res.get("pedagogical_signals") or h.get("pedagogical_signals") or [])[:6],
        "red_flags": list(res.get("red_flags") or h.get("red_flags") or [])[:6],
        "reason": str(res.get("reason") or "").strip()[:500],
        "suggested_exclusions": exclusions,
        "suggested_acts": res.get("suggested_acts") or [],
        "metrics": h["metrics"],
        "can_create": can_create,
        "requires_confirmation": verdict == "borderline_learning",
    }
