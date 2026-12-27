"""Sequential single-video-at-a-time multimodal ingestion queue with live SSE updates.

Guarantees:
- Only ONE video is ever downloaded at a time into `workspace/custom_routes/<rid>/.tmp/<vid>/`.
- Raw downloaded video, WAV audio, and temporary raw frames are ALWAYS deleted in `finally:`
  immediately after metadata (`transcript.json`, `visuals.json`, `study_guide.json`, SQLite index)
  is saved locally.
- Resumable: already `ready` videos are skipped unless explicitly reprocessed.
- Re-synthesizable: can regenerate `study_guide.json` from saved transcript + visuals without re-downloading.
"""
import collections
import glob
import pathlib
import random
import shutil
import threading
import time

from .asr import transcribe_video
from .keyframes import analyze_keyframes_with_vlm, extract_deduped_keyframes
from .providers import find_ffmpeg, ytdlp_js_opts
from .store import build_aligned_chunks
from .synthesize import synthesize_study_guide


SUBTITLE_429_COOLDOWN_S = 900.0  # 15 min circuit-breaker on YouTube's strict /api/timedtext endpoint
MAX_429_AUTO_RETRIES = 2


def is_rate_limit_error(err):
    s = str(err or "").lower()
    return ("429" in s) or ("too many requests" in s) or ("rate limit" in s)


def compute_backoff_s(strike, base_s=30.0, cap_s=300.0, jitter=True):
    """Exponential backoff with optional jitter: ~30s -> ~90s -> ~270s (capped at 300s)."""
    s = max(1, int(strike))
    raw = min(float(cap_s), float(base_s) * (3 ** (s - 1)))
    if jitter:
        raw = min(float(cap_s), raw * random.uniform(1.0, 1.25))
    return round(raw, 1)


def _polite_http_retry_sleep(n):
    return min(60.0, 4.0 * (2 ** min(int(n), 4))) * random.uniform(0.9, 1.25)


class _QuietLogger:
    """Suppresses noisy yt-dlp stderr prints while capturing the last error message."""

    def __init__(self):
        self.last_error = ""

    def debug(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        self.last_error = str(msg or "")


def _pick_subtitle_lang(tracks, lang_pref="en"):
    """Pick ONE best matching subtitle language code that actually exists in yt-dlp metadata."""
    if not isinstance(tracks, dict) or not tracks:
        return None
    pref = (lang_pref or "en").strip().lower()
    candidates = [pref, f"{pref}-orig", f"{pref}-us", f"{pref}-gb", "en", "en-orig", "en-us", "en-gb"]
    lower_map = {str(k).lower(): k for k in tracks.keys()}
    for c in candidates:
        if c in lower_map:
            return lower_map[c]
    for lk, orig in lower_map.items():
        if lk.startswith(pref + "-") or lk.startswith("en-"):
            return orig
    return None


def _download_single_vtt(video_url, out_prefix, lang_code, is_auto, base_opts):
    """Download at most ONE subtitle track gracefully (HTTP 429 returns (None, err) instead of crashing)."""
    import yt_dlp

    logger = _QuietLogger()
    opts = {
        **base_opts,
        "logger": logger,
        "ignoreerrors": True,
        "skip_download": True,
        "writesubtitles": not is_auto,
        "writeautomaticsub": bool(is_auto),
        "subtitleslangs": [lang_code],
        "subtitlesformat": "vtt/best",
        "sleep_interval_subtitles": 4,
        "outtmpl": f"{out_prefix}.%(ext)s",
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([video_url])
    except Exception as exc:
        return None, str(exc)

    parent = pathlib.Path(out_prefix).parent
    stem = pathlib.Path(out_prefix).name
    for p in sorted(parent.glob(f"{stem}*.vtt")):
        if p.is_file() and p.stat().st_size > 0:
            return p, None
    return None, (logger.last_error or "subtitle download unavailable")


def _find_downloaded_files(tmp_dir, vid):
    """Locate downloaded media file and manual vs auto VTT captions in `tmp_dir`."""
    d = pathlib.Path(tmp_dir)
    media = None
    for ext in ("mp4", "mkv", "webm", "m4a", "mp3", "opus"):
        cands = sorted(d.glob(f"{vid}*.{ext}"))
        if cands:
            media = cands[0]
            break
    manual_vtt = None
    auto_vtt = None
    for vtt in sorted(d.glob("*.vtt")):
        name = vtt.name.lower()
        if ".auto." in name or name.startswith("auto_"):
            if auto_vtt is None:
                auto_vtt = vtt
        else:
            if manual_vtt is None:
                manual_vtt = vtt
    return media, manual_vtt, auto_vtt


def download_single_video(
    video_url,
    vid,
    tmp_dir,
    preset,
    quality,
    settings,
    emit_cb=None,
    route_options=None,
    skip_subtitles=False,
    wait_fn=None,
):
    """Download ONE video (plus optional captions/chapters) into `tmp_dir` politely using yt-dlp.

    Politeness & resilience guarantees:
    - Passes bundled `imageio-ffmpeg` (or system `ffmpeg`) via `ffmpeg_location` so format merging works.
    - Uses yt-dlp built-in request pacing (`sleep_interval_requests`, jittered `sleep_interval`,
      `concurrent_fragment_downloads=1`, exponential HTTP retry sleep).
    - When subtitles aren't needed (or during subtitle 429 cooldown), downloads video + chapters in a
      SINGLE yt-dlp request instead of probing twice.
    - Otherwise probes once, waits politely before fetching at most ONE matching subtitle track, and
      reports `subtitle_rate_limited=True` on HTTP 429 so the queue activates a 15-min subtitle cooldown
      and seamlessly transcribes locally with `faster-whisper`.
    """
    import yt_dlp

    d = pathlib.Path(tmp_dir)
    d.mkdir(parents=True, exist_ok=True)
    height = 720 if str(quality) == "720p" else 480
    need_video = preset == "full"
    need_audio = preset in ("full", "audio_llm")
    asr_mode = (route_options or {}).get("asr_mode") or (((settings or {}).get("asr") or {}).get("mode") or "smart_hybrid")
    ff = find_ffmpeg()

    def hook(info):
        if not emit_cb:
            return
        if info.get("status") == "downloading":
            tot = info.get("total_bytes") or info.get("total_bytes_estimate") or 0
            got = info.get("downloaded_bytes") or 0
            frac = (got / tot) if tot else None
            pct = f" {round(100 * frac)}%" if frac is not None else ""
            emit_cb("downloading", f"Downloading temporary video for local analysis{pct}…", frac)

    browser = (((settings or {}).get("processing") or {}).get("cookies_from_browser") or "").strip()
    common = {
        "quiet": True,
        "no_warnings": True,
        "outtmpl": str(d / f"{vid}.%(ext)s"),
        "progress_hooks": [hook],
        "noplaylist": True,
        "concurrent_fragment_downloads": 1,
        "sleep_interval_requests": 1.5,
        "sleep_interval": 3,
        "max_sleep_interval": 8,
        "retries": 3,
        "fragment_retries": 3,
        "retry_sleep_functions": {"http": _polite_http_retry_sleep},
        **ytdlp_js_opts(),
    }
    if ff:
        common["ffmpeg_location"] = ff
    if browser:
        common["cookiesfrombrowser"] = (browser,)

    def _media_dl_opts():
        dl_opts = {**common}
        if need_video:
            if ff:
                dl_opts["format"] = (
                    f"bestvideo[height<={height}][ext=mp4]+bestaudio[ext=m4a]/"
                    f"best[height<={height}][ext=mp4]/"
                    f"bestvideo[height<={height}]+bestaudio/"
                    f"best[height<={height}]/best"
                )
                dl_opts["merge_output_format"] = "mp4"
            else:
                dl_opts["format"] = f"best[height<={height}][acodec!=none][vcodec!=none][ext=mp4]/best[height<={height}][acodec!=none][vcodec!=none]/best"
        else:
            dl_opts["format"] = "bestaudio[ext=m4a]/bestaudio/best"
        return dl_opts

    want_subtitles = (not skip_subtitles) and (asr_mode in ("smart_hybrid", "youtube_captions"))
    manual_vtt = None
    auto_vtt = None
    subtitle_rate_limited = False
    meta_info = {}
    media_path = None

    def _download_with_403_fallback(extract_meta=False):
        opts = _media_dl_opts()
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                if extract_meta:
                    return ydl.extract_info(video_url, download=True) or {}
                ydl.download([video_url])
                return {}
        except Exception as exc:
            if "403" not in str(exc):
                raise
            # Fallback to progressive single-stream MP4 if DASH stream returns HTTP 403
            if emit_cb:
                emit_cb("downloading", "HTTP 403 on split stream; retrying with progressive format…", 0.12)
            fb_opts = {
                **common,
                "format": f"best[height<={height}][acodec!=none][vcodec!=none][ext=mp4]/18/best[acodec!=none][vcodec!=none]/best",
            }
            with yt_dlp.YoutubeDL(fb_opts) as ydl:
                if extract_meta:
                    return ydl.extract_info(video_url, download=True) or {}
                ydl.download([video_url])
                return {}

    # Single-request fast-path when subtitles aren't needed (or during 429 subtitle cooldown)
    if not want_subtitles:
        if emit_cb and skip_subtitles and asr_mode in ("smart_hybrid", "youtube_captions"):
            emit_cb("downloading", "Subtitle cooldown active (polite to YouTube); downloading media for local Whisper ASR…", 0.08)
        meta_info = _download_with_403_fallback(extract_meta=True)
        media_path, _, _ = _find_downloaded_files(d, vid)
        return {
            "media_path": media_path,
            "manual_vtt": None,
            "auto_vtt": None,
            "subtitle_rate_limited": False,
            "duration_s": float(meta_info.get("duration") or 0),
            "yt_chapters": meta_info.get("chapters") or [],
        }

    def _pace(sec):
        if wait_fn is not None:
            return bool(wait_fn(sec))
        time.sleep(sec)
        return True

    def _empty_result():
        return {
            "media_path": None,
            "manual_vtt": None,
            "auto_vtt": None,
            "subtitle_rate_limited": subtitle_rate_limited,
            "duration_s": float(meta_info.get("duration") or 0),
            "yt_chapters": meta_info.get("chapters") or [],
        }

    # Step A: Single metadata-only probe (zero subtitle HTTP calls yet)
    with yt_dlp.YoutubeDL({**common, "skip_download": True, "logger": _QuietLogger()}) as ydl:
        meta_info = ydl.extract_info(video_url, download=False) or {}

    lang_pref = (((settings or {}).get("asr") or {}).get("language") or "").strip() or "en"
    man_lang = _pick_subtitle_lang(meta_info.get("subtitles"), lang_pref)
    if man_lang:
        if not _pace(random.uniform(2.0, 4.0)):
            return _empty_result()
        manual_vtt, sub_err = _download_single_vtt(video_url, str(d / f"manual_{vid}"), man_lang, False, common)
        if not manual_vtt and sub_err and is_rate_limit_error(sub_err):
            subtitle_rate_limited = True
            if emit_cb:
                emit_cb("downloading", "YouTube rate-limited subtitles (HTTP 429) — cooling down subtitles & using local Whisper ASR…", 0.1)

    if not manual_vtt and not subtitle_rate_limited and asr_mode == "youtube_captions":
        auto_lang = _pick_subtitle_lang(meta_info.get("automatic_captions"), lang_pref)
        if auto_lang:
            if not _pace(random.uniform(2.5, 4.5)):
                return _empty_result()
            auto_vtt, sub_err = _download_single_vtt(video_url, str(d / f"auto_{vid}"), auto_lang, True, common)
            if not auto_vtt and sub_err and is_rate_limit_error(sub_err):
                subtitle_rate_limited = True
                if emit_cb:
                    emit_cb("downloading", "YouTube rate-limited auto-captions (HTTP 429) — downloading audio for local Whisper ASR…", 0.1)

    # Step B: Download temporary media when required for vision or audio ASR (including 429 caption fallback)
    need_media_for_asr = (
        asr_mode in ("faster_whisper", "openai_audio")
        or (asr_mode == "smart_hybrid" and not manual_vtt)
        or (asr_mode == "youtube_captions" and not manual_vtt and not auto_vtt)
    )

    if need_video or (need_audio and need_media_for_asr) or need_media_for_asr:
        if not _pace(random.uniform(2.0, 4.0)):
            return _empty_result()
        _download_with_403_fallback(extract_meta=False)
        media_path, _, _ = _find_downloaded_files(d, vid)

    return {
        "media_path": media_path,
        "manual_vtt": manual_vtt,
        "auto_vtt": auto_vtt,
        "subtitle_rate_limited": subtitle_rate_limited,
        "duration_s": float(meta_info.get("duration") or 0),
        "yt_chapters": meta_info.get("chapters") or [],
    }


class _RouteStream:
    def __init__(self):
        self.events = collections.deque(maxlen=200)
        self.seq = 0
        self.cond = threading.Condition()

    def push(self, event):
        with self.cond:
            self.seq += 1
            ev = {"seq": self.seq, "at": round(time.time(), 2), **event}
            self.events.append(ev)
            self.cond.notify_all()
            return ev


class IngestionManager:
    """Background single-video-at-a-time processor with SSE streaming, pause/resume, and prioritize."""

    def __init__(self, store, llama_mgr, model_client, downloader=None):
        self.store = store
        self.llama_mgr = llama_mgr
        self.model_client = model_client
        self.downloader = downloader or download_single_video

        self.lock = threading.RLock()
        self._cond = threading.Condition(self.lock)
        self._queue = collections.deque()  # list of {"rid": str, "vid": str, "force": bool, "resynth_only": bool}
        self._paused_routes = set()
        self._global_pause = False
        self._cancel_current = False
        self._current = None  # {"rid", "vid", "stage", "detail", "frac"}
        self._streams = {}  # rid -> _RouteStream
        self._stop_all = False
        self._subtitle_cooldown_until = 0.0
        self._rate_limit_strikes = 0
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    def _interruptible_wait(self, seconds):
        """Sleep up to `seconds`, waking immediately if paused, cancelled, or shutting down."""
        deadline = time.time() + max(0.0, float(seconds))
        with self.lock:
            while not self._stop_all and not self._cancel_current and not self._global_pause:
                rem = deadline - time.time()
                if rem <= 0:
                    return True
                self._cond.wait(timeout=min(rem, 1.0))
        return False

    def subtitle_cooldown_active(self):
        return time.time() < self._subtitle_cooldown_until

    def trigger_subtitle_cooldown(self, duration_s=SUBTITLE_429_COOLDOWN_S):
        self._subtitle_cooldown_until = max(self._subtitle_cooldown_until, time.time() + float(duration_s))

    def stream_for(self, rid):
        with self.lock:
            s = self._streams.get(rid)
            if s is None:
                s = self._streams[rid] = _RouteStream()
            return s

    def _emit(self, rid, event):
        self.stream_for(rid).push(event)

    def queue_state(self, rid):
        with self.lock:
            cur = dict(self._current) if (self._current and self._current["rid"] == rid) else None
            queued = [x["vid"] for x in self._queue if x["rid"] == rid]
            return {
                "route_id": rid,
                "paused": rid in self._paused_routes or self._global_pause,
                "active": cur,
                "queued_video_ids": queued,
                "queued_count": len(queued),
            }

    def enqueue_route(self, rid, only_pending=True):
        """Queue all pending (or failed) videos in `rid` in playlist order."""
        videos = self.store.list_videos(rid)
        added = 0
        with self.lock:
            self._paused_routes.discard(rid)
            self._global_pause = False
            already = {(x["rid"], x["vid"]) for x in self._queue}
            if self._current:
                already.add((self._current["rid"], self._current["vid"]))
            for v in videos:
                st = v.get("status", "pending")
                if only_pending and st in ("ready", "skipped_non_instructional"):
                    continue
                if (rid, v["id"]) in already:
                    continue
                self._queue.append({"rid": rid, "vid": v["id"], "force": False, "resynth_only": False})
                already.add((rid, v["id"]))
                added += 1
            self._cond.notify_all()
        self._emit(rid, {"t": "queue", "state": self.queue_state(rid)})
        return added

    def prioritize_video(self, rid, vid, force=False, resynth_only=False):
        """Move `vid` to the front of the queue (and unpause its route)."""
        with self.lock:
            self._paused_routes.discard(rid)
            self._global_pause = False
            self._queue = collections.deque(x for x in self._queue if not (x["rid"] == rid and x["vid"] == vid))
            if self._current and self._current["rid"] == rid and self._current["vid"] == vid:
                return False
            self._queue.appendleft({"rid": rid, "vid": vid, "force": bool(force), "resynth_only": bool(resynth_only)})
            self._cond.notify_all()
        self._emit(rid, {"t": "queue", "state": self.queue_state(rid)})
        return True

    def pause_route(self, rid):
        with self.lock:
            self._paused_routes.add(rid)
            if self._current and self._current["rid"] == rid:
                self._cancel_current = True
            self._cond.notify_all()
        self._emit(rid, {"t": "queue", "state": self.queue_state(rid)})

    def resume_route(self, rid):
        with self.lock:
            self._paused_routes.discard(rid)
            self._global_pause = False
            self._cond.notify_all()
        if not any(x["rid"] == rid for x in self._queue):
            self.enqueue_route(rid, only_pending=True)
        self._emit(rid, {"t": "queue", "state": self.queue_state(rid)})

    def pause_for_external_gpu(self):
        """Pause ingestion cleanly when a Dojo GPU PyTorch lab experiment begins."""
        with self.lock:
            self._global_pause = True
            if self._current:
                self._cancel_current = True
            self._cond.notify_all()

    def clear_route(self, rid):
        with self.lock:
            self._paused_routes.discard(rid)
            self._queue = collections.deque(x for x in self._queue if x["rid"] != rid)
            if self._current and self._current["rid"] == rid:
                self._cancel_current = True
            self._cond.notify_all()

    def shutdown(self):
        with self.lock:
            self._stop_all = True
            self._cancel_current = True
            self._cond.notify_all()

    def _next_job(self):
        with self.lock:
            while not self._stop_all:
                if not self._global_pause:
                    for i, item in enumerate(self._queue):
                        if item["rid"] not in self._paused_routes:
                            del self._queue[i]
                            self._cancel_current = False
                            self._current = {"rid": item["rid"], "vid": item["vid"], "stage": "starting", "detail": "Starting…", "frac": 0.0}
                            return item
                self._cond.wait(timeout=2.0)
            return None

    def _run_loop(self):
        while not self._stop_all:
            job = self._next_job()
            if job is None:
                return
            rid, vid = job["rid"], job["vid"]
            retries = int(job.get("retries", 0))
            hit_429 = False
            try:
                self.process_one_video(rid, vid, force=job["force"], resynth_only=job["resynth_only"])
                self._rate_limit_strikes = 0
            except Exception as exc:
                if is_rate_limit_error(exc) and retries < MAX_429_AUTO_RETRIES and not self._stop_all and not self._cancel_current:
                    hit_429 = True
                    self._rate_limit_strikes += 1
                    wait_s = compute_backoff_s(self._rate_limit_strikes)
                    self.trigger_subtitle_cooldown()
                    if self.store.has_route(rid):
                        detail = f"Rate-limited by YouTube (HTTP 429) — politely backing off for {int(round(wait_s))}s before retry {retries + 1}/{MAX_429_AUTO_RETRIES}…"
                        self.store.update_video_meta(rid, vid, {"status": "downloading", "stage_detail": detail, "error": None})
                        self._emit(rid, {"t": "progress", "video_id": vid, "stage": "downloading", "detail": detail, "frac": None})
                    if self._interruptible_wait(wait_s):
                        with self.lock:
                            self._queue.appendleft({**job, "retries": retries + 1})
            finally:
                with self.lock:
                    self._current = None
                if self.store.has_route(rid):
                    self._emit(rid, {"t": "queue", "state": self.queue_state(rid), "summary": self.store.route_summary(rid)})

            # Polite jittered delay between sequential YouTube downloads (interruptible on pause/stop)
            settings = self.store.get_settings()
            base_delay = max(0.0, float(((settings.get("processing") or {}).get("delay_between_videos_s", 8))))
            has_more = bool(self._queue)
            if base_delay > 0 and has_more and not hit_429 and not job["resynth_only"] and not self._stop_all:
                jittered = min(60.0, base_delay * random.uniform(0.75, 1.35))
                if self.store.has_route(rid):
                    self._emit(rid, {
                        "t": "queue",
                        "state": self.queue_state(rid),
                        "summary": self.store.route_summary(rid),
                        "pacing_s": round(jittered, 1),
                    })
                self._interruptible_wait(jittered)

    def process_one_video(self, rid, vid, force=False, resynth_only=False):
        """Process a single video end-to-end and ALWAYS delete its ephemeral `.tmp/<vid>/` folder."""
        route = self.store.get_route(rid)
        meta = self.store.get_video_meta(rid, vid)
        if not route or not meta:
            return None
        if not force and not resynth_only and meta.get("status") in ("ready", "skipped_non_instructional"):
            return meta

        settings = self.store.get_settings()
        preset = route.get("preset", "full")
        route_opts = route.get("options") or {}
        proc_cfg = settings.get("processing") or {}
        tmp_dir = self.store.tmp_dir(rid, vid)

        def is_cancelled():
            return self._stop_all or self._cancel_current

        def emit_stage(stage, detail, frac=None):
            with self.lock:
                if self._current and self._current["rid"] == rid and self._current["vid"] == vid:
                    self._current.update({"stage": stage, "detail": detail, "frac": frac})
            self.store.update_video_meta(rid, vid, {"status": stage, "stage_detail": detail, "error": None})
            self._emit(rid, {
                "t": "progress",
                "video_id": vid,
                "stage": stage,
                "detail": detail,
                "frac": frac,
            })

        try:
            if resynth_only and meta.get("has_transcript"):
                transcript = self.store.get_transcript(rid, vid)
                visuals = self.store.get_visuals(rid, vid)
                src_label = meta.get("transcript_source") or "cached"
            else:
                if is_cancelled():
                    self.store.update_video_meta(rid, vid, {"status": "pending", "stage_detail": "Paused"})
                    return None

                emit_stage("downloading", "Downloading temporary video & captions (deleted right after processing)…", 0.05)
                dl_kwargs = {"emit_cb": emit_stage}
                if self.downloader is download_single_video:
                    dl_kwargs["route_options"] = route_opts
                    dl_kwargs["skip_subtitles"] = self.subtitle_cooldown_active()
                    dl_kwargs["wait_fn"] = self._interruptible_wait
                dl = self.downloader(
                    meta["url"],
                    vid,
                    tmp_dir,
                    preset,
                    route_opts.get("video_quality") or proc_cfg.get("video_quality", "480p"),
                    settings,
                    **dl_kwargs,
                )
                if dl.get("subtitle_rate_limited"):
                    self.trigger_subtitle_cooldown()
                if dl.get("duration_s"):
                    meta["duration_s"] = dl["duration_s"]
                if dl.get("yt_chapters"):
                    meta["yt_chapters"] = dl["yt_chapters"]
                self.store.update_video_meta(rid, vid, {"duration_s": meta.get("duration_s", 0), "yt_chapters": meta.get("yt_chapters", [])})

                if is_cancelled():
                    self.store.update_video_meta(rid, vid, {"status": "pending", "stage_detail": "Paused"})
                    return None

                # Stage 2A: Smart Hybrid ASR
                emit_stage("transcribing", "Starting Smart Hybrid audio transcription…", 0.05)
                transcript, src_label = transcribe_video(
                    tmp_dir,
                    dl.get("media_path"),
                    dl.get("manual_vtt"),
                    dl.get("auto_vtt"),
                    settings,
                    route_opts,
                    self.llama_mgr,
                    emit_cb=emit_stage,
                )
                self.store.save_transcript(rid, vid, transcript)
                self.store.update_video_meta(rid, vid, {"has_transcript": bool(transcript), "transcript_source": src_label})

                if is_cancelled():
                    self.store.update_video_meta(rid, vid, {"status": "pending", "stage_detail": "Paused"})
                    return None

                # Stage 2B: Deduplicated Keyframe Extraction + Local VLM
                visuals = []
                vis_enabled = preset == "full" and ((settings.get("vision") or {}).get("mode") != "disabled")
                if vis_enabled and dl.get("media_path") and pathlib.Path(dl["media_path"]).is_file():
                    emit_stage("vision", "Extracting deduplicated scene-change keyframes…", 0.05)
                    kfs = extract_deduped_keyframes(
                        dl["media_path"],
                        tmp_dir / "frames",
                        scene_threshold=float(proc_cfg.get("scene_threshold", 0.25)),
                        min_gap_s=float(proc_cfg.get("min_frame_gap_s", 10)),
                        max_gap_s=float(proc_cfg.get("max_frame_gap_s", 55)),
                        max_frames=int(proc_cfg.get("max_keyframes_per_video", 70)),
                    )
                    if kfs:
                        keep_thumbs = bool(route_opts.get("keep_thumbnails", proc_cfg.get("keep_thumbnails", False)))
                        thumbs_dir = self.store.video_dir(rid, vid) / "thumbs"
                        visuals = analyze_keyframes_with_vlm(
                            kfs,
                            settings,
                            self.model_client,
                            thumbs_dir=thumbs_dir,
                            keep_thumbnails=keep_thumbs,
                            emit_cb=emit_stage,
                            cancel_check=is_cancelled,
                        )
                self.store.save_visuals(rid, vid, visuals)
                self.store.update_video_meta(rid, vid, {
                    "has_visuals": bool(visuals),
                    "keyframes_count": sum(1 for v in visuals if v.get("kind") != "speaker_only"),
                })

            if is_cancelled():
                self.store.update_video_meta(rid, vid, {"status": "pending", "stage_detail": "Paused"})
                return None

            # Stage 3: Hierarchical LLM Study Guide Synthesis
            emit_stage("synthesizing", "Synthesizing chapters, main concepts, checkpoints, and quiz…", 0.2)
            prior_concepts = self._collect_prior_concepts(rid, meta.get("index", 0))
            guide = synthesize_study_guide(
                meta,
                transcript,
                visuals,
                settings,
                self.model_client,
                course_title=route.get("title", ""),
                prior_concepts=prior_concepts,
                emit_cb=emit_stage,
            )

            if guide.get("non_instructional"):
                final = self.store.update_video_meta(rid, vid, {
                    "status": "skipped_non_instructional",
                    "stage_detail": guide.get("reason") or "Skipped (minimal instructional content)",
                    "processed_at": time.time(),
                    "error": None,
                })
                self._emit(rid, {"t": "video_done", "video_id": vid, "meta": final, "summary": self.store.route_summary(rid)})
                return final

            self.store.save_study_guide(rid, vid, guide)

            # Stage 4: Aligned Multimodal Chunking + SQLite FTS5 (+ optional embeddings)
            chunks = build_aligned_chunks(transcript, visuals, guide.get("chapters") or [])
            if chunks and ((settings.get("embeddings") or {}).get("mode", "disabled") != "disabled"):
                try:
                    vecs = self.model_client.embed_texts(settings, [c["combined_text"][:2000] for c in chunks])
                    if vecs and len(vecs) == len(chunks):
                        for ch, vec in zip(chunks, vecs):
                            ch["embedding"] = vec
                except Exception:
                    pass
            self.store.index_video_chunks(rid, vid, meta.get("index", 0), meta.get("title", ""), chunks)

            final = self.store.update_video_meta(rid, vid, {
                "status": "ready",
                "stage_detail": f"Ready · {len(guide.get('chapters') or [])} chapters · {len(guide.get('concepts') or [])} concepts",
                "has_study_guide": True,
                "processed_at": time.time(),
                "error": None,
                "concepts_preview": [c["name"] for c in (guide.get("concepts") or [])[:5]],
            })
            self._emit(rid, {"t": "video_done", "video_id": vid, "meta": final, "summary": self.store.route_summary(rid)})
            return final

        except Exception as exc:
            err_msg = str(exc)[:600]
            if self.store.has_route(rid):
                final = self.store.update_video_meta(rid, vid, {
                    "status": "failed",
                    "stage_detail": "Processing failed",
                    "error": err_msg,
                })
                self._emit(rid, {"t": "video_error", "video_id": vid, "error": err_msg, "meta": final})
            raise
        finally:
            # GUARANTEED ZERO VIDEO RETENTION: always remove ephemeral scratch folder!
            shutil.rmtree(tmp_dir, ignore_errors=True)
            parent_tmp = tmp_dir.parent
            try:
                if parent_tmp.is_dir() and not any(parent_tmp.iterdir()):
                    parent_tmp.rmdir()
            except OSError:
                pass

    def _collect_prior_concepts(self, rid, cur_index):
        out = []
        for v in self.store.list_videos(rid):
            if v.get("index", 0) >= cur_index:
                break
            out.extend(v.get("concepts_preview") or [])
        return list(dict.fromkeys(out))
