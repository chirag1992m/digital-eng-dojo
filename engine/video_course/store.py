"""Persistent local store for custom YouTube course routes, progress, and SQLite FTS5/vector search.

All data lives under gitignored `workspace/custom_routes/<route_id>/`.
Raw video/audio files are strictly ephemeral in `.tmp/` and never persisted here.
"""
import copy
import hashlib
import json
import math
import pathlib
import re
import shutil
import sqlite3
import threading
import time
import uuid

import numpy as np


DEFAULT_SETTINGS = {
    "llm": {
        "mode": "managed",  # "managed" | "external"
        "endpoint": "http://127.0.0.1:8080/v1",
        "api_key": "",
        "model": "",
        "gguf_path": "",
        "mmproj_path": "",
        "hf_repo": "",
        "ctx_size": 16384,
        "gpu_layers": 99,
        "idle_timeout_s": 600,
        "port": 18080,
    },
    "vision": {
        "mode": "same_as_llm",  # "same_as_llm" | "managed" | "external" | "disabled"
        "endpoint": "http://127.0.0.1:8080/v1",
        "api_key": "",
        "model": "",
        "gguf_path": "",
        "mmproj_path": "",
        "hf_repo": "",
        "ctx_size": 8192,
        "gpu_layers": 99,
        "idle_timeout_s": 600,
        "port": 18081,
    },
    "asr": {
        "mode": "smart_hybrid",  # "smart_hybrid" | "faster_whisper" | "openai_audio" | "youtube_captions"
        "whisper_model": "large-v3-turbo",
        "device": "auto",  # "auto" | "cuda" | "cpu"
        "compute_type": "auto",  # "auto" | "float16" | "int8"
        "endpoint": "",
        "api_key": "",
        "language": "",
    },
    "embeddings": {
        "mode": "disabled",  # "disabled" | "external" | "managed"
        "endpoint": "http://127.0.0.1:18082/v1",
        "api_key": "",
        "model": "",
        "gguf_path": "",
        "hf_repo": "",
        "port": 18082,
        "idle_timeout_s": 600,
    },
    "processing": {
        "video_quality": "480p",  # "480p" | "720p"
        "keep_thumbnails": False,
        "delay_between_videos_s": 8,
        "scene_threshold": 0.25,
        "min_frame_gap_s": 10,
        "max_frame_gap_s": 55,
        "max_keyframes_per_video": 70,
        "strict_verification": False,
        "cookies_from_browser": "",
        "model_scan_dirs": [],
    },
}

COURSE_RANKS = [
    [0.00, "Enrolled"],
    [0.15, "Listener"],
    [0.35, "Note-taker"],
    [0.60, "Practitioner"],
    [0.85, "Course Scholar"],
]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,80}$")


def read_json(path, default):
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return copy.deepcopy(default)


def write_json(path, data):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def deep_merge(base, override):
    out = copy.deepcopy(base)
    if not isinstance(override, dict):
        return out
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def slugify_route_id(playlist_id, title=""):
    h = hashlib.sha1((playlist_id or title or str(time.time())).encode("utf-8")).hexdigest()[:8]
    slug = re.sub(r"[^a-z0-9]+", "_", (title or "course").lower()).strip("_")[:28]
    return f"yt_{slug}_{h}" if slug else f"yt_{h}"


def validate_safe_id(value):
    return bool(value and _SAFE_ID_RE.match(str(value)))


# ---- Watch-interval math --------------------------------------------------

def merge_intervals(intervals, gap_tol=1.5):
    """Merge overlapping or near-adjacent [start, end] playback intervals."""
    clean = []
    for item in intervals or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        try:
            a, b = float(item[0]), float(item[1])
        except (TypeError, ValueError):
            continue
        a = max(0.0, a)
        if b <= a or not math.isfinite(a) or not math.isfinite(b):
            continue
        clean.append([round(a, 1), round(b, 1)])
    if not clean:
        return []
    clean.sort(key=lambda x: (x[0], x[1]))
    merged = [clean[0]]
    for a, b in clean[1:]:
        if a <= merged[-1][1] + gap_tol:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def watched_seconds(intervals, duration_s=None):
    total = sum(max(0.0, b - a) for a, b in merge_intervals(intervals))
    if duration_s and duration_s > 0:
        return min(float(duration_s), round(total, 1))
    return round(total, 1)


def _fts_query(raw):
    tokens = re.findall(r"[A-Za-z0-9_]{2,}", (raw or "").lower())
    stop = {
        "the", "and", "for", "that", "this", "with", "from", "what", "when", "where",
        "which", "how", "why", "does", "did", "are", "was", "were", "can", "could",
        "would", "should", "about", "into", "your", "have", "has", "had", "here",
        "there", "video", "lecture", "explain", "tell", "mean", "just",
    }
    filtered = [t for t in tokens if t not in stop][:12]
    if not filtered:
        filtered = tokens[:8]
    if not filtered:
        return ""
    return " OR ".join(f'"{t}"' for t in filtered)


def _pack_vec(vec):
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    if n > 0:
        arr = arr / n
    return arr.tobytes()


def _unpack_vec(blob):
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32)


class CustomRouteStore:
    """Thread-safe local persistence & search index for custom YouTube video courses."""

    def __init__(self, work_dir):
        self.work = pathlib.Path(work_dir)
        self.base = self.work / "custom_routes"
        self.base.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    # -- global settings ----------------------------------------------------
    @property
    def settings_path(self):
        return self.base / "settings.json"

    def get_settings(self):
        with self.lock:
            saved = read_json(self.settings_path, {})
            return deep_merge(DEFAULT_SETTINGS, saved)

    def update_settings(self, patch):
        with self.lock:
            cur = self.get_settings()
            merged = deep_merge(cur, patch or {})
            write_json(self.settings_path, merged)
            return merged

    # -- route paths --------------------------------------------------------
    def route_dir(self, rid):
        if not validate_safe_id(rid):
            raise ValueError(f"Invalid route id: {rid}")
        return self.base / rid

    def video_dir(self, rid, vid):
        if not validate_safe_id(vid):
            raise ValueError(f"Invalid video id: {vid}")
        return self.route_dir(rid) / "videos" / vid

    def tmp_dir(self, rid, vid=None):
        base = self.route_dir(rid) / ".tmp"
        if vid is not None:
            if not validate_safe_id(vid):
                raise ValueError(f"Invalid video id: {vid}")
            return base / vid
        return base

    def cleanup_orphaned_tmp(self):
        """Remove any leftover `.tmp/` folders from prior interrupted runs."""
        removed = 0
        if not self.base.is_dir():
            return 0
        for d in self.base.iterdir():
            if not d.is_dir():
                continue
            t = d / ".tmp"
            if t.exists():
                shutil.rmtree(t, ignore_errors=True)
                removed += 1
        return removed

    # -- route CRUD ---------------------------------------------------------
    def has_route(self, rid):
        if not validate_safe_id(rid):
            return False
        return (self.route_dir(rid) / "route.json").is_file()

    def list_route_ids(self):
        if not self.base.is_dir():
            return []
        ids = []
        for d in sorted(self.base.iterdir()):
            if d.is_dir() and (d / "route.json").is_file():
                ids.append(d.name)
        return ids

    def get_route(self, rid):
        with self.lock:
            if not self.has_route(rid):
                return None
            return read_json(self.route_dir(rid) / "route.json", None)

    def save_route(self, rid, data):
        with self.lock:
            write_json(self.route_dir(rid) / "route.json", data)
            return data

    def create_route(self, playlist_meta, verification, selected_video_ids=None, preset="full", options=None):
        """Create a new custom YouTube course route skeleton on disk."""
        with self.lock:
            rid = slugify_route_id(playlist_meta.get("playlist_id") or playlist_meta.get("url", ""), playlist_meta.get("title", ""))
            # Ensure uniqueness if user re-adds a playlist
            base_rid = rid
            suffix = 2
            while self.has_route(rid):
                rid = f"{base_rid}_{suffix}"
                suffix += 1

            all_videos = playlist_meta.get("videos", [])
            if selected_video_ids is not None:
                sel = set(selected_video_ids)
                videos = [v for v in all_videos if v["id"] in sel]
            else:
                excl = set((verification or {}).get("suggested_exclusions") or [])
                videos = [v for v in all_videos if v["id"] not in excl and not v.get("unavailable")]

            if not videos:
                raise ValueError("No playable videos selected for this course.")

            now = time.time()
            opts = dict(options or {})
            acts = self._initial_acts(videos, verification)

            route = {
                "id": rid,
                "kind": "video_course",
                "title": playlist_meta.get("title") or "Untitled Course",
                "tagline": (verification or {}).get("subject_domain")
                or playlist_meta.get("channel")
                or "Custom YouTube Course",
                "channel": playlist_meta.get("channel") or "",
                "playlist_id": playlist_meta.get("playlist_id") or "",
                "playlist_url": playlist_meta.get("url") or "",
                "description": (playlist_meta.get("description") or "")[:1500],
                "thumbnail": playlist_meta.get("thumbnail") or (videos[0].get("thumbnail") if videos else ""),
                "created_at": now,
                "updated_at": now,
                "preset": preset,  # "full" | "audio_llm" | "captions_llm"
                "options": {
                    "keep_thumbnails": bool(opts.get("keep_thumbnails", False)),
                    "video_quality": opts.get("video_quality", "480p"),
                    "asr_mode": opts.get("asr_mode", "smart_hybrid"),
                },
                "verification": verification or {},
                "acts": acts,
                "video_ids": [v["id"] for v in videos],
                "ranks": COURSE_RANKS,
            }

            rdir = self.route_dir(rid)
            (rdir / "videos").mkdir(parents=True, exist_ok=True)
            self.save_route(rid, route)

            for idx, v in enumerate(videos):
                vmeta = {
                    "id": v["id"],
                    "index": idx,
                    "title": v.get("title") or f"Lesson {idx + 1}",
                    "duration_s": float(v.get("duration_s") or 0),
                    "channel": v.get("channel") or route["channel"],
                    "url": v.get("url") or f"https://www.youtube.com/watch?v={v['id']}",
                    "thumbnail": v.get("thumbnail") or f"https://i.ytimg.com/vi/{v['id']}/hqdefault.jpg",
                    "act": self._video_act(v["id"], acts),
                    "status": "pending",  # pending | downloading | transcribing | vision | synthesizing | ready | skipped_non_instructional | failed
                    "stage_detail": "Queued for processing",
                    "error": None,
                    "processed_at": None,
                    "yt_chapters": v.get("chapters") or [],
                    "has_transcript": False,
                    "has_visuals": False,
                    "has_study_guide": False,
                    "transcript_source": None,
                    "keyframes_count": 0,
                    "concepts_preview": [],
                }
                write_json(self.video_dir(rid, v["id"]) / "meta.json", vmeta)

            write_json(rdir / "progress.json", {"videos": {}, "last_video_id": videos[0]["id"], "last_played_at": None})
            self._init_db(rid)
            return route

    def _initial_acts(self, videos, verification):
        suggested = (verification or {}).get("suggested_acts")
        vid_set = {v["id"] for v in videos}
        if isinstance(suggested, list) and suggested:
            acts = []
            assigned = set()
            for i, a in enumerate(suggested, 1):
                vids = [x for x in (a.get("video_ids") or []) if x in vid_set and x not in assigned]
                if not vids:
                    continue
                assigned.update(vids)
                acts.append({
                    "n": len(acts) + 1,
                    "title": str(a.get("title") or f"Module {i}")[:90],
                    "desc": str(a.get("desc") or "")[:200],
                    "video_ids": vids,
                })
            leftover = [v["id"] for v in videos if v["id"] not in assigned]
            if leftover:
                if acts:
                    acts[-1]["video_ids"].extend(leftover)
                else:
                    acts.append({"n": 1, "title": "Course Lectures", "desc": "", "video_ids": leftover})
            if acts:
                return acts
        # Deterministic grouping fallback (~5-7 videos per module if large)
        n = len(videos)
        if n <= 8:
            return [{"n": 1, "title": "Course Lectures", "desc": f"{n} lessons", "video_ids": [v["id"] for v in videos]}]
        chunk = 6 if n <= 24 else 8
        acts = []
        for i in range(0, n, chunk):
            part = videos[i : i + chunk]
            m_idx = len(acts) + 1
            acts.append({
                "n": m_idx,
                "title": f"Module {m_idx}",
                "desc": f"Lessons {i + 1}–{i + len(part)}",
                "video_ids": [v["id"] for v in part],
            })
        return acts

    @staticmethod
    def _video_act(vid, acts):
        for a in acts:
            if vid in (a.get("video_ids") or []):
                return a["n"]
        return 1

    def delete_route(self, rid):
        with self.lock:
            if not self.has_route(rid):
                return False
            shutil.rmtree(self.route_dir(rid), ignore_errors=True)
            return True

    def sync_playlist_videos(self, rid, playlist_meta):
        """Append newly added playlist videos without touching existing processed metadata or progress."""
        with self.lock:
            route = self.get_route(rid)
            if not route:
                raise ValueError("Route not found")
            existing = set(route.get("video_ids") or [])
            added = []
            for v in playlist_meta.get("videos", []):
                if v.get("unavailable") or v["id"] in existing:
                    continue
                idx = len(route["video_ids"])
                route["video_ids"].append(v["id"])
                existing.add(v["id"])
                if route["acts"]:
                    route["acts"][-1].setdefault("video_ids", []).append(v["id"])
                    act_n = route["acts"][-1]["n"]
                else:
                    route["acts"] = [{"n": 1, "title": "Course Lectures", "desc": "", "video_ids": [v["id"]]}]
                    act_n = 1
                vmeta = {
                    "id": v["id"],
                    "index": idx,
                    "title": v.get("title") or f"Lesson {idx + 1}",
                    "duration_s": float(v.get("duration_s") or 0),
                    "channel": v.get("channel") or route["channel"],
                    "url": v.get("url") or f"https://www.youtube.com/watch?v={v['id']}",
                    "thumbnail": v.get("thumbnail") or f"https://i.ytimg.com/vi/{v['id']}/hqdefault.jpg",
                    "act": act_n,
                    "status": "pending",
                    "stage_detail": "Added by playlist sync",
                    "error": None,
                    "processed_at": None,
                    "yt_chapters": v.get("chapters") or [],
                    "has_transcript": False,
                    "has_visuals": False,
                    "has_study_guide": False,
                    "transcript_source": None,
                    "keyframes_count": 0,
                    "concepts_preview": [],
                }
                write_json(self.video_dir(rid, v["id"]) / "meta.json", vmeta)
                added.append(vmeta)
            route["updated_at"] = time.time()
            self.save_route(rid, route)
            return added

    # -- per-video metadata & artifacts -------------------------------------
    def get_video_meta(self, rid, vid):
        with self.lock:
            return read_json(self.video_dir(rid, vid) / "meta.json", None)

    def update_video_meta(self, rid, vid, patch):
        with self.lock:
            p = self.video_dir(rid, vid) / "meta.json"
            cur = read_json(p, {"id": vid})
            cur.update(patch)
            write_json(p, cur)
            return cur

    def list_videos(self, rid):
        with self.lock:
            route = self.get_route(rid)
            if not route:
                return []
            out = []
            for idx, vid in enumerate(route.get("video_ids") or []):
                m = self.get_video_meta(rid, vid)
                if m:
                    m["index"] = idx
                    out.append(m)
            return out

    def get_transcript(self, rid, vid):
        return read_json(self.video_dir(rid, vid) / "transcript.json", [])

    def save_transcript(self, rid, vid, segments):
        with self.lock:
            write_json(self.video_dir(rid, vid) / "transcript.json", segments)

    def get_visuals(self, rid, vid):
        return read_json(self.video_dir(rid, vid) / "visuals.json", [])

    def save_visuals(self, rid, vid, frames):
        with self.lock:
            write_json(self.video_dir(rid, vid) / "visuals.json", frames)

    def get_study_guide(self, rid, vid):
        return read_json(self.video_dir(rid, vid) / "study_guide.json", None)

    def save_study_guide(self, rid, vid, guide):
        with self.lock:
            write_json(self.video_dir(rid, vid) / "study_guide.json", guide)

    def get_chat(self, rid, vid):
        return read_json(self.video_dir(rid, vid) / "chat.json", [])

    def append_chat(self, rid, vid, messages):
        with self.lock:
            hist = self.get_chat(rid, vid)
            hist.extend(messages)
            hist = hist[-80:]
            write_json(self.video_dir(rid, vid) / "chat.json", hist)
            return hist

    def clear_chat(self, rid, vid):
        with self.lock:
            write_json(self.video_dir(rid, vid) / "chat.json", [])
            return []

    def thumb_path(self, rid, vid, filename):
        if not validate_safe_id(rid) or not validate_safe_id(vid):
            return None
        base = (self.video_dir(rid, vid) / "thumbs").resolve()
        target = (base / filename).resolve()
        if base in target.parents and target.is_file():
            return target
        return None

    # -- progress, bookmarks, checkpoints & quizzes -------------------------
    def _progress_path(self, rid):
        return self.route_dir(rid) / "progress.json"

    def get_progress(self, rid):
        with self.lock:
            p = read_json(self._progress_path(rid), {"videos": {}, "last_video_id": None, "last_played_at": None})
            p.setdefault("videos", {})
            return p

    def _save_progress(self, rid, prog):
        write_json(self._progress_path(rid), prog)

    def get_video_progress(self, rid, vid):
        with self.lock:
            prog = self.get_progress(rid)
            vp = prog["videos"].get(vid) or {}
            return self._normalize_vp(vp)

    @staticmethod
    def _normalize_vp(vp):
        return {
            "resume_s": float(vp.get("resume_s") or 0.0),
            "watched_ranges": merge_intervals(vp.get("watched_ranges") or []),
            "watched_s": float(vp.get("watched_s") or 0.0),
            "watch_pct": float(vp.get("watch_pct") or 0.0),
            "playback_rate": float(vp.get("playback_rate") or 1.0),
            "completed": bool(vp.get("completed", False)),
            "manual_unwatched": bool(vp.get("manual_unwatched", False)),
            "auto_pause_checkpoints": bool(vp.get("auto_pause_checkpoints", True)),
            "checkpoints": dict(vp.get("checkpoints") or {}),
            "quiz": dict(vp.get("quiz") or {"mcq": {}, "free": {}, "best_pct": None, "attempts": 0}),
            "bookmarks": list(vp.get("bookmarks") or []),
            "updated_at": vp.get("updated_at"),
        }

    def record_playback(
        self,
        rid,
        vid,
        current_s=None,
        interval=None,
        duration_s=None,
        playback_rate=None,
        completed=None,
        auto_pause_checkpoints=None,
    ):
        with self.lock:
            prog = self.get_progress(rid)
            vp = self._normalize_vp(prog["videos"].get(vid) or {})
            meta = self.get_video_meta(rid, vid) or {}
            dur = float(duration_s or meta.get("duration_s") or 0.0)
            if dur > 0 and (not meta.get("duration_s") or abs(dur - float(meta.get("duration_s") or 0)) > 5):
                self.update_video_meta(rid, vid, {"duration_s": round(dur, 1)})

            if current_s is not None:
                vp["resume_s"] = round(max(0.0, float(current_s)), 1)
                prog["last_video_id"] = vid
                prog["last_played_at"] = time.time()

            if interval and isinstance(interval, (list, tuple)) and len(interval) == 2:
                a, b = float(interval[0]), float(interval[1])
                # Ignore huge jump deltas (e.g. user scrubbing 20 minutes ahead)
                if 0.0 <= a < b and (b - a) <= 35.0:
                    vp["watched_ranges"] = merge_intervals(vp["watched_ranges"] + [[a, b]])

            vp["watched_s"] = watched_seconds(vp["watched_ranges"], dur if dur > 0 else None)
            vp["watch_pct"] = round(min(1.0, vp["watched_s"] / dur), 4) if dur > 0 else 0.0

            if playback_rate is not None:
                vp["playback_rate"] = max(0.25, min(3.0, float(playback_rate)))

            if auto_pause_checkpoints is not None:
                vp["auto_pause_checkpoints"] = bool(auto_pause_checkpoints)

            if completed is not None:
                vp["completed"] = bool(completed)
                vp["manual_unwatched"] = not bool(completed)
            elif not vp["manual_unwatched"] and vp["watch_pct"] >= 0.88:
                vp["completed"] = True

            vp["updated_at"] = time.time()
            prog["videos"][vid] = vp
            self._save_progress(rid, prog)
            return vp

    def add_bookmark(self, rid, vid, t_s, text, pinned_from_chat=False):
        with self.lock:
            prog = self.get_progress(rid)
            vp = self._normalize_vp(prog["videos"].get(vid) or {})
            bm = {
                "id": uuid.uuid4().hex[:10],
                "t_s": round(max(0.0, float(t_s)), 1),
                "text": str(text or "").strip()[:2000],
                "pinned_from_chat": bool(pinned_from_chat),
                "created_at": time.time(),
            }
            vp["bookmarks"].append(bm)
            vp["bookmarks"].sort(key=lambda x: x["t_s"])
            vp["updated_at"] = time.time()
            prog["videos"][vid] = vp
            self._save_progress(rid, prog)
            return vp["bookmarks"]

    def delete_bookmark(self, rid, vid, bookmark_id):
        with self.lock:
            prog = self.get_progress(rid)
            vp = self._normalize_vp(prog["videos"].get(vid) or {})
            vp["bookmarks"] = [b for b in vp["bookmarks"] if b.get("id") != bookmark_id]
            vp["updated_at"] = time.time()
            prog["videos"][vid] = vp
            self._save_progress(rid, prog)
            return vp["bookmarks"]

    def record_checkpoint_answer(self, rid, vid, checkpoint_id, selected_idx, correct):
        with self.lock:
            prog = self.get_progress(rid)
            vp = self._normalize_vp(prog["videos"].get(vid) or {})
            prev = vp["checkpoints"].get(checkpoint_id) or {}
            vp["checkpoints"][checkpoint_id] = {
                "selected_idx": int(selected_idx),
                "correct": bool(correct),
                "attempts": int(prev.get("attempts", 0)) + 1,
                "answered_at": time.time(),
            }
            vp["updated_at"] = time.time()
            prog["videos"][vid] = vp
            self._save_progress(rid, prog)
            return vp

    def record_quiz_submission(self, rid, vid, mcq_results=None, free_results=None, total_questions=0):
        with self.lock:
            prog = self.get_progress(rid)
            vp = self._normalize_vp(prog["videos"].get(vid) or {})
            q = vp["quiz"]
            q.setdefault("mcq", {})
            q.setdefault("free", {})
            for qid, res in (mcq_results or {}).items():
                q["mcq"][qid] = {**res, "answered_at": time.time()}
            for qid, res in (free_results or {}).items():
                q["free"][qid] = {**res, "graded_at": time.time()}

            scores = []
            for r in q["mcq"].values():
                scores.append(100.0 if r.get("correct") else 0.0)
            for r in q["free"].values():
                if r.get("score_0_100") is not None:
                    scores.append(float(r["score_0_100"]))

            denom = max(len(scores), int(total_questions or 0), 1)
            pct = round(sum(scores) / denom) if scores else None
            q["attempts"] = int(q.get("attempts", 0)) + 1
            q["last_pct"] = pct
            if pct is not None:
                q["best_pct"] = max(pct, q.get("best_pct") or 0)
            q["updated_at"] = time.time()
            vp["quiz"] = q
            vp["updated_at"] = time.time()
            prog["videos"][vid] = vp
            self._save_progress(rid, prog)
            return vp

    def reset_course_progress(self, rid):
        with self.lock:
            route = self.get_route(rid)
            if not route:
                return None
            first = (route.get("video_ids") or [None])[0]
            prog = {"videos": {}, "last_video_id": first, "last_played_at": None}
            self._save_progress(rid, prog)
            return prog

    # -- summaries for Route Hub & Course Roadmap ---------------------------
    def video_scores(self, rid, vid, vp=None, guide=None):
        vp = vp if vp is not None else self.get_video_progress(rid, vid)
        guide = guide if guide is not None else self.get_study_guide(rid, vid)
        watch_pct = 100 if vp.get("completed") else round(100 * float(vp.get("watch_pct") or 0))
        cps = (guide or {}).get("checkpoints") or []
        if cps:
            cp_ok = sum(1 for c in cps if (vp.get("checkpoints") or {}).get(c["id"], {}).get("correct"))
            cp_pct = round(100 * cp_ok / len(cps))
        else:
            cp_pct = None
        quiz_pct = (vp.get("quiz") or {}).get("best_pct")
        return {"watch_pct": watch_pct, "checkpoint_pct": cp_pct, "quiz_pct": quiz_pct}

    def route_summary(self, rid):
        with self.lock:
            route = self.get_route(rid)
            if not route:
                return None
            vids = route.get("video_ids") or []
            prog = self.get_progress(rid)
            total = len(vids)
            ready = processing = failed = completed = 0
            watch_sum = 0.0
            quiz_scores = []
            total_dur = 0.0
            for vid in vids:
                m = self.get_video_meta(rid, vid) or {}
                st = m.get("status", "pending")
                if st in ("ready", "skipped_non_instructional"):
                    ready += 1
                elif st in ("downloading", "transcribing", "vision", "synthesizing"):
                    processing += 1
                elif st == "failed":
                    failed += 1
                total_dur += float(m.get("duration_s") or 0)
                vp = self._normalize_vp((prog.get("videos") or {}).get(vid) or {})
                if vp["completed"]:
                    completed += 1
                    watch_sum += 1.0
                else:
                    watch_sum += float(vp["watch_pct"] or 0.0)
                bp = (vp.get("quiz") or {}).get("best_pct")
                if bp is not None:
                    quiz_scores.append(float(bp))

            watch_pct = round(100 * watch_sum / total) if total else 0
            quiz_avg = round(sum(quiz_scores) / len(quiz_scores)) if quiz_scores else None
            mastery_frac = ((watch_pct / 100.0) * 0.55 + ((quiz_avg or 0) / 100.0) * 0.45) if total else 0.0
            ranks = route.get("ranks") or COURSE_RANKS
            rank = [r[1] for r in ranks if mastery_frac >= r[0]][-1]

            last_vid = prog.get("last_video_id")
            if last_vid not in vids:
                last_vid = vids[0] if vids else None
            last_meta = self.get_video_meta(rid, last_vid) if last_vid else None
            last_vp = self._normalize_vp((prog.get("videos") or {}).get(last_vid) or {}) if last_vid else None

            return {
                "total_videos": total,
                "ready_videos": ready,
                "processing_videos": processing,
                "failed_videos": failed,
                "completed_videos": completed,
                "watch_pct": watch_pct,
                "quiz_avg": quiz_avg,
                "quizzes_taken": len(quiz_scores),
                "total_duration_s": round(total_dur),
                "rank": rank,
                "resume": {
                    "video_id": last_vid,
                    "title": (last_meta or {}).get("title") or "",
                    "resume_s": (last_vp or {}).get("resume_s", 0.0),
                } if last_vid else None,
            }

    def list_routes_with_summaries(self):
        out = []
        for rid in self.list_route_ids():
            r = self.get_route(rid)
            if r:
                out.append({**r, "summary": self.route_summary(rid)})
        out.sort(key=lambda x: x.get("created_at", 0), reverse=True)
        return out

    # -- SQLite FTS5 + vector course index ----------------------------------
    def _db_path(self, rid):
        return self.route_dir(rid) / "course_index.sqlite"

    def _connect(self, rid):
        con = sqlite3.connect(str(self._db_path(rid)), timeout=30)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self, rid):
        with self._connect(rid) as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    video_idx INTEGER NOT NULL,
                    video_title TEXT NOT NULL,
                    chapter_id TEXT DEFAULT '',
                    start_s REAL NOT NULL,
                    end_s REAL NOT NULL,
                    speech_text TEXT DEFAULT '',
                    visual_text TEXT DEFAULT '',
                    combined_text TEXT NOT NULL,
                    embedding BLOB
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_vid_time ON chunks(video_id, start_s, end_s);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    combined_text,
                    video_title,
                    content='chunks',
                    content_rowid='id',
                    tokenize='porter unicode61'
                );
                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, combined_text, video_title)
                    VALUES (new.id, new.combined_text, new.video_title);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, combined_text, video_title)
                    VALUES('delete', old.id, old.combined_text, old.video_title);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, combined_text, video_title)
                    VALUES('delete', old.id, old.combined_text, old.video_title);
                    INSERT INTO chunks_fts(rowid, combined_text, video_title)
                    VALUES (new.id, new.combined_text, new.video_title);
                END;
                """
            )

    def index_video_chunks(self, rid, vid, video_idx, video_title, chunks):
        """Replace all indexed chunks for `vid` inside a single SQLite transaction."""
        with self.lock:
            self._init_db(rid)
            with self._connect(rid) as con:
                con.execute("DELETE FROM chunks WHERE video_id = ?", (vid,))
                rows = []
                for ch in chunks or []:
                    speech = (ch.get("speech_text") or "").strip()
                    visual = (ch.get("visual_text") or "").strip()
                    combined = ch.get("combined_text") or "\n".join(x for x in (speech, visual) if x)
                    if not combined.strip():
                        continue
                    rows.append((
                        vid,
                        int(video_idx),
                        str(video_title or ""),
                        str(ch.get("chapter_id") or ""),
                        float(ch.get("start_s") or 0.0),
                        float(ch.get("end_s") or 0.0),
                        speech,
                        visual,
                        combined,
                        _pack_vec(ch.get("embedding")),
                    ))
                con.executemany(
                    """
                    INSERT INTO chunks(
                        video_id, video_idx, video_title, chapter_id,
                        start_s, end_s, speech_text, visual_text, combined_text, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            return len(rows)

    def get_window_chunks(self, rid, vid, center_s, before_s=120.0, after_s=35.0):
        """Fetch chunks overlapping `[center_s - before_s, center_s + after_s]` for immediate timestamp context."""
        if not self._db_path(rid).is_file():
            return []
        lo = max(0.0, float(center_s) - float(before_s))
        hi = float(center_s) + float(after_s)
        with self._connect(rid) as con:
            rows = con.execute(
                """
                SELECT id, video_id, video_idx, video_title, chapter_id, start_s, end_s, speech_text, visual_text, combined_text
                FROM chunks
                WHERE video_id = ? AND end_s >= ? AND start_s <= ?
                ORDER BY start_s ASC
                """,
                (vid, lo, hi),
            ).fetchall()
        return [dict(r) for r in rows]

    def search_chunks(
        self,
        rid,
        query,
        video_id=None,
        max_time_s=None,
        max_video_idx=None,
        query_embedding=None,
        limit=8,
    ):
        """Hybrid FTS5 BM25 + optional dense cosine retrieval with optional spoiler-free filtering."""
        if not self._db_path(rid).is_file():
            return []

        where = []
        params = []
        if video_id is not None:
            where.append("c.video_id = ?")
            params.append(video_id)
            if max_time_s is not None:
                where.append("c.start_s <= ?")
                params.append(float(max_time_s))
        elif max_video_idx is not None:
            if max_time_s is not None:
                where.append("(c.video_idx < ? OR (c.video_idx = ? AND c.start_s <= ?))")
                params.extend([int(max_video_idx), int(max_video_idx), float(max_time_s)])
            else:
                where.append("c.video_idx <= ?")
                params.append(int(max_video_idx))

        where_sql = (" AND " + " AND ".join(where)) if where else ""
        fq = _fts_query(query)
        fts_hits = []
        with self._connect(rid) as con:
            if fq:
                try:
                    rows = con.execute(
                        f"""
                        SELECT c.id, c.video_id, c.video_idx, c.video_title, c.chapter_id,
                               c.start_s, c.end_s, c.speech_text, c.visual_text, c.combined_text,
                               bm25(chunks_fts) AS rank
                        FROM chunks_fts
                        JOIN chunks c ON c.id = chunks_fts.rowid
                        WHERE chunks_fts MATCH ? {where_sql}
                        ORDER BY rank ASC
                        LIMIT ?
                        """,
                        [fq, *params, max(limit * 3, 20)],
                    ).fetchall()
                    fts_hits = [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    fts_hits = []

            vec_hits = []
            if query_embedding is not None:
                qvec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
                qn = float(np.linalg.norm(qvec))
                if qn > 0:
                    qvec = qvec / qn
                    cond = ("WHERE c.embedding IS NOT NULL " + where_sql) if where_sql else "WHERE c.embedding IS NOT NULL"
                    vrows = con.execute(
                        f"""
                        SELECT c.id, c.video_id, c.video_idx, c.video_title, c.chapter_id,
                               c.start_s, c.end_s, c.speech_text, c.visual_text, c.combined_text, c.embedding
                        FROM chunks c {cond}
                        """,
                        params,
                    ).fetchall()
                    scored = []
                    for r in vrows:
                        v = _unpack_vec(r["embedding"])
                        if v is not None and v.shape == qvec.shape:
                            sim = float(np.dot(qvec, v))
                            d = dict(r)
                            d.pop("embedding", None)
                            d["sim"] = sim
                            scored.append((sim, d))
                    scored.sort(key=lambda x: x[0], reverse=True)
                    vec_hits = [d for _, d in scored[: max(limit * 3, 20)]]

            if not fts_hits and not vec_hits:
                # Fallback: evenly sampled / earliest chunks within filter
                cond = ("WHERE " + " AND ".join(where)) if where else ""
                rows = con.execute(
                    f"""
                    SELECT c.id, c.video_id, c.video_idx, c.video_title, c.chapter_id,
                           c.start_s, c.end_s, c.speech_text, c.visual_text, c.combined_text
                    FROM chunks c {cond}
                    ORDER BY c.video_idx ASC, c.start_s ASC
                    LIMIT ?
                    """,
                    [*params, limit],
                ).fetchall()
                return [dict(r) for r in rows]

        # Reciprocal Rank Fusion
        rrf = {}
        by_id = {}
        for rank, item in enumerate(fts_hits):
            cid = item["id"]
            by_id[cid] = item
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (50.0 + rank)
        for rank, item in enumerate(vec_hits):
            cid = item["id"]
            by_id[cid] = item
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (50.0 + rank)
        ordered = sorted(rrf.items(), key=lambda x: x[1], reverse=True)
        return [by_id[cid] for cid, _ in ordered[:limit]]

    # -- portable metadata export / import (zero video files) ---------------
    def export_route_bundle(self, rid):
        with self.lock:
            route = self.get_route(rid)
            if not route:
                raise ValueError("Route not found")
            videos = {}
            for vid in route.get("video_ids") or []:
                videos[vid] = {
                    "meta": self.get_video_meta(rid, vid),
                    "transcript": self.get_transcript(rid, vid),
                    "visuals": self.get_visuals(rid, vid),
                    "study_guide": self.get_study_guide(rid, vid),
                }
            return {
                "format": "digital-eng-dojo-video-course-v1",
                "exported_at": time.time(),
                "route": route,
                "videos": videos,
            }

    def import_route_bundle(self, bundle):
        if not isinstance(bundle, dict) or bundle.get("format") != "digital-eng-dojo-video-course-v1":
            raise ValueError("Unsupported course bundle format.")
        src_route = copy.deepcopy(bundle.get("route") or {})
        videos_map = bundle.get("videos") or {}
        if not src_route.get("video_ids"):
            raise ValueError("Bundle contains no videos.")

        with self.lock:
            rid = slugify_route_id(src_route.get("playlist_id") or src_route.get("id", ""), src_route.get("title", ""))
            base_rid = rid
            n = 2
            while self.has_route(rid):
                rid = f"{base_rid}_{n}"
                n += 1
            src_route["id"] = rid
            src_route["imported_at"] = time.time()
            rdir = self.route_dir(rid)
            (rdir / "videos").mkdir(parents=True, exist_ok=True)
            self.save_route(rid, src_route)
            write_json(rdir / "progress.json", {"videos": {}, "last_video_id": src_route["video_ids"][0], "last_played_at": None})
            self._init_db(rid)

            for idx, vid in enumerate(src_route["video_ids"]):
                vdata = videos_map.get(vid) or {}
                meta = vdata.get("meta") or {"id": vid, "index": idx, "title": f"Lesson {idx + 1}", "status": "pending"}
                meta["index"] = idx
                write_json(self.video_dir(rid, vid) / "meta.json", meta)
                tr = vdata.get("transcript") or []
                vis = vdata.get("visuals") or []
                sg = vdata.get("study_guide")
                if tr:
                    self.save_transcript(rid, vid, tr)
                if vis:
                    self.save_visuals(rid, vid, vis)
                if sg:
                    self.save_study_guide(rid, vid, sg)
                chunks = build_aligned_chunks(tr, vis, (sg or {}).get("chapters") or [])
                if chunks:
                    self.index_video_chunks(rid, vid, idx, meta.get("title", ""), chunks)
            return src_route


def build_aligned_chunks(transcript, visuals, chapters=None, window_s=75.0, overlap_s=15.0):
    """Build ~75s overlapping multimodal chunks aligning spoken transcript + visual frame notes."""
    segs = [s for s in (transcript or []) if (s.get("text") or "").strip()]
    vis = [v for v in (visuals or []) if v.get("kind") != "speaker_only" and (v.get("description") or v.get("ocr_text") or v.get("code_or_math"))]
    if not segs and not vis:
        return []

    max_t = 0.0
    if segs:
        max_t = max(max_t, max(float(s.get("end_s", s.get("start_s", 0))) for s in segs))
    if vis:
        max_t = max(max_t, max(float(v.get("end_s", v.get("t_s", 0))) for v in vis))
    max_t = max(max_t, 1.0)

    def find_chapter(t):
        for ch in chapters or []:
            if float(ch.get("start_s", 0)) <= t <= float(ch.get("end_s", 1e12)):
                return str(ch.get("id") or ch.get("title") or "")
        return ""

    chunks = []
    step = max(20.0, window_s - overlap_s)
    t = 0.0
    while t < max_t:
        hi = min(max_t, t + window_s)
        s_parts = [
            f"[{fmt_ts(s.get('start_s', 0))}] {s['text'].strip()}"
            for s in segs
            if float(s.get("end_s", s.get("start_s", 0))) >= t and float(s.get("start_s", 0)) <= hi
        ]
        v_parts = []
        for v in vis:
            vt = float(v.get("t_s", 0))
            if t <= vt <= hi:
                bits = [f"[{fmt_ts(vt)} {str(v.get('kind') or 'visual').upper()}]"]
                if v.get("title"):
                    bits.append(str(v["title"]))
                if v.get("description"):
                    bits.append(str(v["description"]))
                if v.get("code_or_math"):
                    bits.append(f"Code/Math: {v['code_or_math']}")
                if v.get("ocr_text"):
                    bits.append(f"Slide text: {v['ocr_text']}")
                v_parts.append(" ".join(bits))

        speech_text = " ".join(s_parts).strip()
        visual_text = "\n".join(v_parts).strip()
        if speech_text or visual_text:
            combined = "\n".join(x for x in (speech_text, visual_text) if x)
            chunks.append({
                "chapter_id": find_chapter((t + hi) * 0.5),
                "start_s": round(t, 1),
                "end_s": round(hi, 1),
                "speech_text": speech_text,
                "visual_text": visual_text,
                "combined_text": combined,
            })
        if hi >= max_t:
            break
        t += step
    return chunks


def fmt_ts(seconds):
    s = max(0, int(round(float(seconds or 0))))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"
