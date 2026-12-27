"""Local HTTP server for Digital Eng Dojo. Run:  uv run serve.py   then open http://127.0.0.1:8765

Routes, levels, progress, scoring, and job execution live in `engine/` and `routes/<id>/`.
Custom YouTube course routes live in `engine/video_course/` and persist under `workspace/custom_routes/`.
This server listens on localhost only and rejects cross-site requests.
"""
import argparse
import http.server
import json
import mimetypes
import pathlib
import threading
import time
import urllib.parse
import uuid

from engine.harness import ROOT, WORK
from engine.progress import ProgressStore
from engine.routes import RouteRegistry
from engine.runner import Runner
from engine.video_course.ingest import IngestionManager
from engine.video_course.llama_manager import LlamaServerManager, scan_local_ggufs
from engine.video_course.providers import LocalModelClient, check_prerequisites
from engine.video_course.qa import generate_extra_practice_questions, grade_free_response, stream_answer
from engine.video_course.store import CustomRouteStore
from engine.video_course.verify import discover_playlist, verify_course_playlist

REG = RouteRegistry(ROOT)
STORE = ProgressStore(WORK, REG)
CUSTOM_STORE = CustomRouteStore(WORK)
LLAMA_MGR = LlamaServerManager()
MODEL_CLIENT = LocalModelClient(LLAMA_MGR)
INGEST = IngestionManager(CUSTOM_STORE, LLAMA_MGR, MODEL_CLIENT)


def _before_dojo_gpu_job():
    INGEST.pause_for_external_gpu()
    LLAMA_MGR.release_gpu_for_other_work()


RUNNER = Runner(ROOT, WORK, REG, STORE, on_before_gpu_job=_before_dojo_gpu_job)
PORT = 8765

# Short-lived in-memory preview cache so `/create` enforces server-side Course Verification Gate results.
_PREVIEW_LOCK = threading.Lock()
_PREVIEWS = {}  # token -> {"at": float, "playlist": dict, "verification": dict}

CSP = (
    "default-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self' https://www.youtube.com https://s.ytimg.com; "
    "frame-src https://www.youtube.com https://www.youtube-nocookie.com; "
    "img-src 'self' data: https://i.ytimg.com https://i9.ytimg.com https://yt3.ggpht.com; "
    "frame-ancestors 'none'"
)


def _prune_previews():
    cutoff = time.time() - 1800
    for k in [k for k, v in _PREVIEWS.items() if v["at"] < cutoff]:
        _PREVIEWS.pop(k, None)


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def allowed(self):
        host = (self.headers.get("Host") or "").lower()
        ok = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        origin = self.headers.get("Origin")
        return host in ok and (origin is None or origin.lower() in {"http://" + h for h in ok})

    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CSP)
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self, limit=2_000_000):
        n = int(self.headers.get("Content-Length") or 0)
        if n > limit:
            return None, (413, {"error": "too large"})
        try:
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw or b"{}"), None
        except ValueError:
            return None, (400, {"error": "invalid JSON body"})

    def do_GET(self):
        if not self.allowed():
            return self.send(403, {"error": "local requests only"})
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))

        if u.path == "/api/state":
            routes = [
                {**r, "kind": r.get("kind", "lab"), "summary": STORE.route_summary(r["id"]), "gallery": REG.gallery(r["id"])}
                for r in REG.routes
            ]
            return self.send(200, {
                "routes": routes,
                "custom_routes": CUSTOM_STORE.list_routes_with_summaries(),
                "missions": REG.levels(),
                "refs": REG.refs(),
                "progress": STORE.all_progress(),
                "watched": STORE.watched(),
                "snapshots": REG.snapshot_ids(),
                "device": RUNNER.device["label"],
                "device_type": RUNNER.device["type"],
                "device_info": RUNNER.device,
                "race": STORE.load_race(),
            })

        # ---- Custom YouTube Course Route GET endpoints ----
        if u.path == "/api/custom-routes":
            return self.send(200, {"routes": CUSTOM_STORE.list_routes_with_summaries()})

        if u.path == "/api/custom-routes/settings":
            settings = CUSTOM_STORE.get_settings()
            extra_dirs = (settings.get("processing") or {}).get("model_scan_dirs") or []
            return self.send(200, {
                "settings": settings,
                "health": check_prerequisites(settings, LLAMA_MGR),
                "ggufs": scan_local_ggufs(extra_dirs),
            })

        if u.path == "/api/custom-routes/health":
            settings = CUSTOM_STORE.get_settings()
            return self.send(200, check_prerequisites(settings, LLAMA_MGR))

        parts = [urllib.parse.unquote(p) for p in u.path.split("/") if p]
        if len(parts) >= 3 and parts[0] == "api" and parts[1] == "custom-routes":
            rid = parts[2]
            if not CUSTOM_STORE.has_route(rid):
                return self.send(404, {"error": "no such custom route"})

            if len(parts) == 3:
                route = CUSTOM_STORE.get_route(rid)
                videos = CUSTOM_STORE.list_videos(rid)
                prog = CUSTOM_STORE.get_progress(rid)
                enriched = []
                for v in videos:
                    vp = CUSTOM_STORE._normalize_vp((prog.get("videos") or {}).get(v["id"]) or {})
                    guide = CUSTOM_STORE.get_study_guide(rid, v["id"]) if v.get("has_study_guide") else None
                    enriched.append({
                        **v,
                        "progress": vp,
                        "scores": CUSTOM_STORE.video_scores(rid, v["id"], vp=vp, guide=guide),
                    })
                return self.send(200, {
                    "route": route,
                    "summary": CUSTOM_STORE.route_summary(rid),
                    "videos": enriched,
                    "progress": prog,
                    "queue": INGEST.queue_state(rid),
                })

            if len(parts) == 4 and parts[3] == "events":
                return self.stream_course(rid)

            if len(parts) == 4 and parts[3] == "export":
                bundle = CUSTOM_STORE.export_route_bundle(rid)
                payload = json.dumps(bundle, indent=1, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{rid}-course-bundle.json"')
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", CSP)
                self.end_headers()
                self.wfile.write(payload)
                return

            if len(parts) == 6 and parts[3] == "thumb":
                tp = CUSTOM_STORE.thumb_path(rid, parts[4], parts[5])
                if tp:
                    return self.send(200, tp.read_bytes(), mimetypes.guess_type(tp.name)[0] or "image/webp")
                return self.send(404, {"error": "thumbnail not found"})

            if len(parts) == 5 and parts[3] == "video":
                vid = parts[4]
                meta = CUSTOM_STORE.get_video_meta(rid, vid)
                if not meta:
                    return self.send(404, {"error": "no such video in route"})
                vp = CUSTOM_STORE.get_video_progress(rid, vid)
                guide = CUSTOM_STORE.get_study_guide(rid, vid)
                return self.send(200, {
                    "meta": meta,
                    "progress": vp,
                    "scores": CUSTOM_STORE.video_scores(rid, vid, vp=vp, guide=guide),
                    "study_guide": guide,
                    "transcript": CUSTOM_STORE.get_transcript(rid, vid),
                    "visuals": CUSTOM_STORE.get_visuals(rid, vid),
                    "chat": CUSTOM_STORE.get_chat(rid, vid),
                })

            return self.send(404, {"error": "not found"})

        # ---- Built-in Lab Route GET endpoints ----
        if u.path == "/api/code" and REG.has_level(q.get("id", "")):
            return self.send(200, STORE.read_code(q["id"]))

        if u.path == "/api/lesson" and REG.has_level(q.get("id", "")):
            d = REG.level_dir(q["id"])
            return self.send(200, {"solution": (d / "solution.py").read_text(), "starter": (d / "starter.py").read_text()})

        if u.path == "/api/runs" and REG.has_level(q.get("id", "")):
            return self.send(200, {"runs": STORE.load_runs(q["id"])})

        if u.path == "/api/snapshot" and REG.snapshot(q.get("id", "")) is not None:
            return self.send(200, REG.snapshot(q["id"]))

        if u.path == "/api/events":
            return self.stream(int(q.get("job", 0)))

        # Route-scoped lesson scripts: /routes/<rid>/lessons/<file>.js
        if len(parts) == 4 and parts[0] == "routes" and parts[2] == "lessons":
            lf = REG.lesson_file(parts[1], parts[3])
            if lf:
                return self.send(200, lf.read_bytes(), mimetypes.guess_type(lf.name)[0] or "application/javascript")
            return self.send(404, {"error": "not found"})

        # Static web shell
        name = "index.html" if u.path == "/" else u.path.lstrip("/")
        f = (ROOT / "web" / name).resolve()
        if (ROOT / "web") in f.parents and f.is_file():
            return self.send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        self.send(404, {"error": "not found"})

    def stream(self, jid):
        job = RUNNER.job
        if not job or job.id != jid:
            return self.send(404, {"error": "no such run"})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        i = 0
        try:
            while True:
                with job.cond:
                    if i >= len(job.events) and not job.done:
                        job.cond.wait(10)
                    new = job.events[i:]
                i += len(new)
                self.wfile.write(("".join(f"data: {json.dumps(e)}\n\n" for e in new) or ": ping\n\n").encode())
                self.wfile.flush()
                if new and new[-1]["t"] == "end":
                    return
        except (BrokenPipeError, ConnectionResetError):
            pass

    def stream_course(self, rid):
        st = INGEST.stream_for(rid)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        last_seq = 0
        try:
            init = {"t": "queue", "state": INGEST.queue_state(rid), "summary": CUSTOM_STORE.route_summary(rid)}
            self.wfile.write(f"data: {json.dumps(init)}\n\n".encode("utf-8"))
            self.wfile.flush()
            while CUSTOM_STORE.has_route(rid):
                with st.cond:
                    new = [e for e in st.events if e["seq"] > last_seq]
                    if not new:
                        st.cond.wait(10)
                        new = [e for e in st.events if e["seq"] > last_seq]
                if new:
                    last_seq = new[-1]["seq"]
                    payload = "".join(f"data: {json.dumps(e)}\n\n" for e in new)
                else:
                    payload = ": ping\n\n"
                self.wfile.write(payload.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_DELETE(self):
        if not self.allowed() or self.headers.get("X-Lab") != "1":
            return self.send(403, {"error": "local requests only"})
        u = urllib.parse.urlparse(self.path)
        parts = [urllib.parse.unquote(p) for p in u.path.split("/") if p]
        if len(parts) == 3 and parts[0] == "api" and parts[1] == "custom-routes":
            rid = parts[2]
            INGEST.clear_route(rid)
            if not CUSTOM_STORE.delete_route(rid):
                return self.send(404, {"error": "no such custom route"})
            return self.send(200, {"deleted": rid})
        return self.send(404, {"error": "not found"})

    def do_POST(self):
        # A custom header cannot be sent cross-site without a CORS preflight, which this server never answers.
        if not self.allowed() or self.headers.get("X-Lab") != "1":
            return self.send(403, {"error": "local requests only"})
        u = urllib.parse.urlparse(self.path)
        path = u.path
        limit = 25_000_000 if path == "/api/custom-routes/import" else 2_000_000
        b, err = self.read_json_body(limit=limit)
        if err:
            return self.send(*err)

        # ---- Custom YouTube Course Route POST endpoints ----
        if path == "/api/custom-routes/import":
            try:
                route = CUSTOM_STORE.import_route_bundle(b.get("bundle", b))
            except Exception as e:
                return self.send(400, {"error": str(e)})
            return self.send(200, {"route": {**route, "summary": CUSTOM_STORE.route_summary(route["id"])}})
        if path == "/api/custom-routes/settings":
            updated = CUSTOM_STORE.update_settings(b.get("settings", b))
            extra_dirs = (updated.get("processing") or {}).get("model_scan_dirs") or []
            return self.send(200, {
                "settings": updated,
                "health": check_prerequisites(updated, LLAMA_MGR),
                "ggufs": scan_local_ggufs(extra_dirs),
            })

        if path == "/api/custom-routes/models/action":
            settings = CUSTOM_STORE.get_settings()
            slot = b.get("slot", "llm")
            action = b.get("action", "status")
            try:
                if action == "stop":
                    LLAMA_MGR.stop_slot(slot)
                    return self.send(200, {"ok": True, "health": check_prerequisites(settings, LLAMA_MGR)})
                if action == "start":
                    ep = LLAMA_MGR.ensure_slot(slot, settings)
                    return self.send(200, {"ok": True, "endpoint": ep, "health": check_prerequisites(settings, LLAMA_MGR)})
                if action == "test":
                    if slot == "embeddings":
                        vecs = MODEL_CLIENT.embed_texts(settings, ["hello dojo"])
                        return self.send(200, {
                            "ok": bool(vecs),
                            "reply": f"Embedding dim = {len(vecs[0])}" if vecs else "Embeddings disabled",
                            "health": check_prerequisites(settings, LLAMA_MGR),
                        })
                    reply = MODEL_CLIENT.chat_text(
                        slot,
                        settings,
                        [{"role": "user", "content": "Reply with exactly: OK"}],
                        temperature=0.0,
                        max_tokens=16,
                        timeout=120,
                    )
                    return self.send(200, {"ok": True, "reply": reply[:120], "health": check_prerequisites(settings, LLAMA_MGR)})
                return self.send(400, {"error": f"Unknown action: {action}"})
            except Exception as e:
                return self.send(400, {"error": str(e), "health": check_prerequisites(settings, LLAMA_MGR)})

        if path == "/api/custom-routes/preview":
            url = b.get("url", "")
            settings = CUSTOM_STORE.get_settings()
            try:
                playlist = discover_playlist(url, settings)
            except Exception as e:
                return self.send(400, {"error": str(e)})
            health = check_prerequisites(settings, LLAMA_MGR)
            llm_client = MODEL_CLIENT if health["llm_ready_or_configured"] else None
            ver = verify_course_playlist(playlist, settings, llm_client=llm_client)
            token = uuid.uuid4().hex
            with _PREVIEW_LOCK:
                _prune_previews()
                _PREVIEWS[token] = {"at": time.time(), "playlist": playlist, "verification": ver}
            return self.send(200, {
                "preview_token": token,
                "playlist": playlist,
                "verification": ver,
                "health": health,
            })

        if path == "/api/custom-routes":
            settings = CUSTOM_STORE.get_settings()
            token = b.get("preview_token")
            entry = None
            if token:
                with _PREVIEW_LOCK:
                    entry = _PREVIEWS.get(token)
            if entry:
                playlist, ver = entry["playlist"], entry["verification"]
            else:
                url = b.get("url", "")
                try:
                    playlist = discover_playlist(url, settings)
                except Exception as e:
                    return self.send(400, {"error": str(e)})
                health = check_prerequisites(settings, LLAMA_MGR)
                llm_client = MODEL_CLIENT if health["llm_ready_or_configured"] else None
                ver = verify_course_playlist(playlist, settings, llm_client=llm_client)

            if not ver.get("can_create"):
                return self.send(400, {
                    "error": ver.get("reason") or "Playlist did not pass the Course Verification Gate.",
                    "verification": ver,
                })
            if ver.get("requires_confirmation") and not b.get("confirmed_borderline"):
                return self.send(409, {
                    "error": "This playlist was flagged as borderline educational content. Please confirm before creating.",
                    "verification": ver,
                })

            preset = b.get("preset", "full")
            if preset not in ("full", "audio_llm", "captions_llm"):
                preset = "full"
            proc_defaults = settings.get("processing") or {}
            asr_defaults = settings.get("asr") or {}
            opts = {
                "keep_thumbnails": bool(b.get("keep_thumbnails", proc_defaults.get("keep_thumbnails", False))),
                "video_quality": b.get("video_quality") or proc_defaults.get("video_quality", "480p"),
                "asr_mode": "youtube_captions" if preset == "captions_llm" else (b.get("asr_mode") or asr_defaults.get("mode", "smart_hybrid")),
            }
            try:
                route = CUSTOM_STORE.create_route(
                    playlist,
                    ver,
                    selected_video_ids=b.get("selected_video_ids"),
                    preset=preset,
                    options=opts,
                )
            except Exception as e:
                return self.send(400, {"error": str(e)})
            if token:
                with _PREVIEW_LOCK:
                    _PREVIEWS.pop(token, None)
            if b.get("auto_process", True):
                INGEST.enqueue_route(route["id"], only_pending=True)
            return self.send(200, {
                "route": {**route, "summary": CUSTOM_STORE.route_summary(route["id"])},
                "queue": INGEST.queue_state(route["id"]),
            })

        parts = [urllib.parse.unquote(p) for p in path.split("/") if p]
        if len(parts) >= 3 and parts[0] == "api" and parts[1] == "custom-routes":
            rid = parts[2]
            if not CUSTOM_STORE.has_route(rid):
                return self.send(404, {"error": "no such custom route"})

            if len(parts) == 4 and parts[3] == "delete":
                INGEST.clear_route(rid)
                CUSTOM_STORE.delete_route(rid)
                return self.send(200, {"deleted": rid})

            if len(parts) == 4 and parts[3] == "process":
                act = b.get("action", "start")
                vid = b.get("video_id")
                if act == "pause":
                    INGEST.pause_route(rid)
                elif act == "resume":
                    INGEST.resume_route(rid)
                elif act == "prioritize" and vid:
                    INGEST.prioritize_video(rid, vid, force=False)
                elif act == "reprocess" and vid:
                    INGEST.prioritize_video(rid, vid, force=True)
                elif act == "resynthesize" and vid:
                    INGEST.prioritize_video(rid, vid, force=True, resynth_only=True)
                else:
                    INGEST.enqueue_route(rid, only_pending=not bool(b.get("force")))
                return self.send(200, {"queue": INGEST.queue_state(rid)})

            if len(parts) == 4 and parts[3] == "sync":
                route = CUSTOM_STORE.get_route(rid)
                pl_url = (route or {}).get("playlist_url")
                if not pl_url:
                    return self.send(400, {"error": "This course has no source playlist URL to sync."})
                try:
                    pl = discover_playlist(pl_url, CUSTOM_STORE.get_settings(), max_sample_videos=0)
                    added = CUSTOM_STORE.sync_playlist_videos(rid, pl)
                except Exception as e:
                    return self.send(400, {"error": str(e)})
                if added:
                    INGEST.enqueue_route(rid, only_pending=True)
                return self.send(200, {
                    "added_count": len(added),
                    "added": added,
                    "summary": CUSTOM_STORE.route_summary(rid),
                    "queue": INGEST.queue_state(rid),
                })

            if len(parts) == 4 and parts[3] == "ask":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    for ev in stream_answer(
                        CUSTOM_STORE,
                        MODEL_CLIENT,
                        rid,
                        b.get("question", ""),
                        video_id=b.get("video_id"),
                        current_s=b.get("current_s", 0.0),
                        scope=b.get("scope", "up_to_now"),
                    ):
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            if len(parts) == 4 and parts[3] == "reset-progress":
                prog = CUSTOM_STORE.reset_course_progress(rid)
                return self.send(200, {"progress": prog, "summary": CUSTOM_STORE.route_summary(rid)})

            if len(parts) == 6 and parts[3] == "video":
                vid, action = parts[4], parts[5]
                if not CUSTOM_STORE.get_video_meta(rid, vid):
                    return self.send(404, {"error": "no such video in route"})

                if action == "progress":
                    vp = CUSTOM_STORE.record_playback(
                        rid,
                        vid,
                        current_s=b.get("current_s"),
                        interval=b.get("interval"),
                        duration_s=b.get("duration_s"),
                        playback_rate=b.get("playback_rate"),
                        completed=b.get("completed"),
                        auto_pause_checkpoints=b.get("auto_pause_checkpoints"),
                    )
                    return self.send(200, {
                        "progress": vp,
                        "scores": CUSTOM_STORE.video_scores(rid, vid, vp=vp),
                        "summary": CUSTOM_STORE.route_summary(rid),
                    })

                if action == "bookmarks":
                    op = b.get("op", "add")
                    if op == "delete":
                        bms = CUSTOM_STORE.delete_bookmark(rid, vid, b.get("bookmark_id", ""))
                    else:
                        if not (b.get("text") or "").strip():
                            return self.send(400, {"error": "Bookmark note cannot be empty."})
                        bms = CUSTOM_STORE.add_bookmark(
                            rid, vid, b.get("t_s", 0), b.get("text", ""), pinned_from_chat=bool(b.get("pinned_from_chat"))
                        )
                    return self.send(200, {"bookmarks": bms})

                if action == "chat-clear":
                    return self.send(200, {"chat": CUSTOM_STORE.clear_chat(rid, vid)})

                if action == "checkpoint":
                    guide = CUSTOM_STORE.get_study_guide(rid, vid) or {}
                    cp_id = b.get("checkpoint_id", "")
                    cp = next((c for c in (guide.get("checkpoints") or []) if c.get("id") == cp_id), None)
                    if not cp:
                        return self.send(404, {"error": "unknown checkpoint"})
                    sel = int(b.get("selected_idx", -1))
                    correct = sel == int(cp.get("answer_idx", 0))
                    vp = CUSTOM_STORE.record_checkpoint_answer(rid, vid, cp_id, sel, correct)
                    return self.send(200, {
                        "correct": correct,
                        "answer_idx": int(cp.get("answer_idx", 0)),
                        "explanation": cp.get("explanation", ""),
                        "review_s": cp.get("review_s", 0),
                        "progress": vp,
                        "scores": CUSTOM_STORE.video_scores(rid, vid, vp=vp, guide=guide),
                        "summary": CUSTOM_STORE.route_summary(rid),
                    })

                if action == "quiz":
                    guide = CUSTOM_STORE.get_study_guide(rid, vid) or {}
                    quiz = guide.get("quiz") or {}
                    mcqs = quiz.get("mcq") or []
                    frees = quiz.get("free_response") or []
                    if b.get("free_question_id"):
                        try:
                            out = grade_free_response(
                                CUSTOM_STORE, MODEL_CLIENT, rid, vid, b["free_question_id"], b.get("answer", "")
                            )
                            return self.send(200, out)
                        except Exception as e:
                            return self.send(400, {"error": str(e)})
                    mcq_answers = b.get("mcq_answers") or {}
                    if not mcq_answers:
                        return self.send(400, {"error": "No quiz answers submitted."})
                    by_id = {q["id"]: q for q in mcqs}
                    results = {}
                    for qid, sel in mcq_answers.items():
                        q = by_id.get(qid)
                        if not q:
                            continue
                        s_idx = int(sel)
                        results[qid] = {
                            "selected_idx": s_idx,
                            "correct": s_idx == int(q.get("answer_idx", 0)),
                            "answer_idx": int(q.get("answer_idx", 0)),
                        }
                    vp = CUSTOM_STORE.record_quiz_submission(
                        rid, vid, mcq_results=results, total_questions=len(mcqs) + len(frees)
                    )
                    return self.send(200, {
                        "results": results,
                        "progress": vp,
                        "scores": CUSTOM_STORE.video_scores(rid, vid, vp=vp, guide=guide),
                        "summary": CUSTOM_STORE.route_summary(rid),
                    })

                if action == "quiz-generate":
                    try:
                        out = generate_extra_practice_questions(
                            CUSTOM_STORE,
                            MODEL_CLIENT,
                            rid,
                            vid,
                            focus_concepts=b.get("focus_concepts"),
                            count=b.get("count", 3),
                        )
                        return self.send(200, out)
                    except Exception as e:
                        return self.send(400, {"error": str(e)})

            return self.send(404, {"error": "not found"})

        # ---- Built-in Lab Route POST endpoints ----
        if path == "/api/stop":
            RUNNER.stop("Stopped by you.")
            return self.send(200, {})

        if path == "/api/watched":
            if "ids" in b:
                return self.send(200, {"watched": STORE.add_watched_batch(b["ids"])})
            return self.send(200, {"watched": STORE.set_watched(b.get("id", ""), bool(b.get("watched", True)))})

        if path == "/api/reset-curriculum":
            rid = b.get("route")
            if rid is not None and not REG.has_route(rid):
                return self.send(404, {"error": "no such route"})
            return self.send(200, {"watched": STORE.reset_curriculum(rid)})

        mid = b.get("id", "")
        if not REG.has_level(mid):
            return self.send(404, {"error": "no such mission"})
        m = REG.level(mid)

        if path == "/api/code":
            return self.send(200, {"hash": STORE.write_code(mid, b["code"])})
        if path == "/api/hint":
            return self.send(200, STORE.reveal_hint(mid))
        if path == "/api/solution":
            return self.send(200, STORE.peek_solution(mid))
        if path == "/api/diagnose":
            code, payload = STORE.commit_diagnosis(mid, b.get("guesses"))
            return self.send(code, payload)
        if path == "/api/reset":
            return self.send(200, STORE.reset_level(mid))
        if path == "/api/run":
            known = {k["id"]: k for k in m.get("knobs", [])}
            knobs = {k: v for k, v in b.get("knobs", {}).items() if k in known}
            if b.get("lesson"):
                broken = bool(b.get("broken")) and bool(m.get("run_any"))
                job = RUNNER.start({"id": mid, "kind": "experiment", "knobs": knobs, "reference": not broken, "broken": broken, "lesson": True})
                return self.send(200, {"job": job.id})
            h = STORE.digest(mid)
            ref = bool(b.get("reference"))
            if b["kind"] == "experiment" and not ref and not m.get("run_any") and STORE.passed_hash(mid) != h:
                return self.send(409, {"error": "Run the tests first. The experiment uses your code, and this version has not passed."})
            guesses = b.get("guesses")
            if b["kind"] == "experiment" and m.get("kind") != "incident" and m.get("predict") and not STORE.has_answers(mid) and guesses is not None:
                knobs = {k["id"]: k["default"] for k in m.get("knobs", [])}
            job = RUNNER.start({"id": mid, "kind": b["kind"], "knobs": knobs, "guesses": guesses, "reference": ref, "hash": h})
            return self.send(200, {"job": job.id})
        self.send(404, {"error": "not found"})


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    PORT = ap.parse_args().port
    CUSTOM_STORE.cleanup_orphaned_tmp()
    srv = Server(("127.0.0.1", PORT), H)
    RUNNER.boot()
    print(f"Digital Eng Dojo: http://127.0.0.1:{PORT}   (your code: {WORK})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        INGEST.shutdown()
        LLAMA_MGR.shutdown()
        RUNNER.shutdown()
