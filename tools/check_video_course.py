"""Automated tests for Digital Eng Dojo custom YouTube course routes (`engine/video_course/`).

Run:  uv run python tools/check_video_course.py
"""
import json
import pathlib
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.video_course.asr import parse_vtt
from engine.video_course.ingest import IngestionManager, _pick_subtitle_lang, compute_backoff_s, is_rate_limit_error
from engine.video_course.keyframes import compute_dhash, extract_deduped_keyframes, hamming_distance, save_tiny_thumbnail
from engine.video_course.llama_manager import LlamaServerManager
from engine.video_course.model_presets import MODEL_PRESETS, build_settings_patch, recommend_preset
from engine.video_course.providers import extract_json_object, find_ffmpeg, strip_thinking
from engine.video_course.qa import build_qa_messages, generate_extra_practice_questions, grade_free_response, stream_answer
from engine.video_course.store import CustomRouteStore, build_aligned_chunks, merge_intervals, watched_seconds
from engine.video_course.verify import heuristic_course_check, parse_youtube_playlist_url, verify_course_playlist


class FakeLLMClient:
    def __init__(self, reply_obj):
        self.reply_obj = reply_obj
        self.calls = 0

    def chat_json(self, slot, settings, messages, **kw):
        self.calls += 1
        if callable(self.reply_obj):
            return self.reply_obj(messages)
        return self.reply_obj


def test_url_parsing():
    # Valid playlist URLs
    p, err = parse_youtube_playlist_url("https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ")
    assert err is None and p["playlist_id"] == "PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ", (p, err)

    p2, err2 = parse_youtube_playlist_url("https://www.youtube.com/watch?v=VMj-3S1tku0&list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ")
    assert err2 is None and p2["playlist_id"] == "PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ"

    # Reject single video, Shorts, Mix, non-YouTube
    for bad in [
        "https://www.youtube.com/watch?v=VMj-3S1tku0",
        "https://www.youtube.com/shorts/abc123?list=PL1234",
        "https://www.youtube.com/watch?v=abc&list=RDMMabc123",
        "https://www.youtube.com/playlist?list=WL",
        "https://vimeo.com/123456",
        "",
    ]:
        ok, e = parse_youtube_playlist_url(bad)
        assert ok is None and e, f"Expected rejection for {bad}"


def test_verification_gate():
    # 1. Single video playlist -> rejected by Layer 1
    single = {"title": "Single", "videos": [{"id": "a1", "title": "Lecture 1", "duration_s": 1800, "unavailable": False}]}
    v = verify_course_playlist(single, {})
    assert v["verdict"] == "rejected" and not v["can_create"]

    # 2. Shorts compilation -> rejected by Layer 1
    shorts = {
        "title": "Cool Clips",
        "videos": [{"id": f"s{i}", "title": f"Clip {i}", "duration_s": 35, "unavailable": False} for i in range(6)],
    }
    v = verify_course_playlist(shorts, {})
    assert v["verdict"] == "rejected" and v["classification"] == "shorts_or_clips"

    # 3. Music playlist -> rejected by Layer 1
    music = {
        "title": "Chill Beats 2026",
        "videos": [{"id": f"m{i}", "title": f"Track {i}", "duration_s": 240, "channel": "Lofi", "unavailable": False} for i in range(5)],
        "sample_details": [{"id": "m0", "title": "Track 0", "categories": ["Music"], "description_excerpt": "chill beats"}],
    }
    v = verify_course_playlist(music, {})
    assert v["verdict"] == "rejected" and v["classification"] == "music_playlist"

    # 4. Real course without LLM -> needs_llm (never silently bypassed!)
    course = {
        "playlist_id": "PL_KARPATHY",
        "url": "https://www.youtube.com/playlist?list=PL_KARPATHY",
        "title": "Neural Networks: Zero to Hero",
        "channel": "Andrej Karpathy",
        "description": "A course on building neural networks from scratch.",
        "videos": [
            {"id": "v_promo", "title": "Course Trailer & Welcome", "duration_s": 55, "channel": "Andrej Karpathy", "unavailable": False},
            {"id": "v1", "title": "Lecture 1: Micrograd & Backprop", "duration_s": 5400, "channel": "Andrej Karpathy", "unavailable": False},
            {"id": "v2", "title": "Lecture 2: Makemore Bigram LM", "duration_s": 4800, "channel": "Andrej Karpathy", "unavailable": False},
            {"id": "v3", "title": "Lecture 3: MLP Language Model", "duration_s": 5100, "channel": "Andrej Karpathy", "unavailable": False},
        ],
        "sample_details": [{"id": "v1", "title": "Lecture 1", "categories": ["Science & Technology"], "description_excerpt": "Backprop"}],
    }
    h = heuristic_course_check(course)
    assert h["passed_heuristics"] and "v_promo" in h["suggested_exclusions"]
    v_nollm = verify_course_playlist(course, {}, llm_client=None)
    assert v_nollm["verdict"] == "needs_llm" and not v_nollm["can_create"]

    # 5. Real course with LLM -> verified_course
    fake_ok = FakeLLMClient({
        "verdict": "verified_course",
        "classification": "structured_course",
        "subject_domain": "Neural Networks from Scratch",
        "coherence_score": 96,
        "pedagogical_signals": ["Sequential lectures", "Single instructor"],
        "red_flags": [],
        "reason": "Structured progressive deep learning course.",
        "suggested_exclusions": ["v_promo"],
        "suggested_acts": [{"title": "Foundations", "desc": "Backprop & LMs", "video_ids": ["v1", "v2", "v3"]}],
    })
    v_ok = verify_course_playlist(course, {}, llm_client=fake_ok)
    assert v_ok["verdict"] == "verified_course" and v_ok["can_create"] and not v_ok["requires_confirmation"]
    assert "v_promo" in v_ok["suggested_exclusions"]

    # 6. Borderline series -> requires confirmation in default mode, rejected in strict mode
    fake_border = FakeLLMClient({
        "verdict": "borderline_learning",
        "classification": "conference_talks",
        "subject_domain": "Distributed Systems Talks",
        "coherence_score": 68,
        "pedagogical_signals": ["Technical depth"],
        "red_flags": ["Standalone talks, not sequential"],
        "reason": "Conference talks on a common domain, not a sequential course.",
        "suggested_exclusions": [],
        "suggested_acts": [],
    })
    v_b = verify_course_playlist(course, {"processing": {"strict_verification": False}}, llm_client=fake_border)
    assert v_b["verdict"] == "borderline_learning" and v_b["can_create"] and v_b["requires_confirmation"]
    v_bs = verify_course_playlist(course, {"processing": {"strict_verification": True}}, llm_client=fake_border)
    assert v_bs["verdict"] == "rejected" and not v_bs["can_create"]

    # 7. Random mixed playlist caught by LLM -> hard rejected
    fake_rej = FakeLLMClient({
        "verdict": "rejected",
        "classification": "random_mixed_playlist",
        "subject_domain": "",
        "coherence_score": 18,
        "pedagogical_signals": [],
        "red_flags": ["Unrelated topics across videos"],
        "reason": "Random unrelated videos rather than an educational course.",
        "suggested_exclusions": [],
        "suggested_acts": [],
    })
    v_r = verify_course_playlist(course, {}, llm_client=fake_rej)
    assert v_r["verdict"] == "rejected" and not v_r["can_create"]


def test_json_and_thinking_cleanup():
    raw = '<think>Let me analyze this carefully...</think>\n```json\n{"verdict": "verified_course", "score": 92,}\n```'
    assert strip_thinking(raw).startswith("```json")
    obj = extract_json_object(raw)
    assert obj["verdict"] == "verified_course" and obj["score"] == 92


def test_store_intervals_bookmarks_and_fts():
    assert merge_intervals([[0, 10], [9, 25], [26, 40], [100, 120]]) == [[0.0, 40.0], [100.0, 120.0]]
    assert watched_seconds([[0, 10], [9, 25], [100, 120]], duration_s=200) == 45.0

    with tempfile.TemporaryDirectory() as td:
        store = CustomRouteStore(td)
        pl = {
            "playlist_id": "PL_TEST",
            "url": "https://www.youtube.com/playlist?list=PL_TEST",
            "title": "Intro to Compilers",
            "channel": "Prof X",
            "videos": [
                {"id": "vidA123", "title": "1. Lexing", "duration_s": 600},
                {"id": "vidB456", "title": "2. Parsing", "duration_s": 900},
            ],
        }
        ver = {"verdict": "verified_course", "subject_domain": "Compilers", "coherence_score": 95, "can_create": True}
        route = store.create_route(pl, ver)
        rid = route["id"]
        assert store.has_route(rid)

        # Orphan tmp cleanup
        orphan = store.tmp_dir(rid, "vidA123")
        orphan.mkdir(parents=True, exist_ok=True)
        (orphan / "temp.mp4").write_bytes(b"fake")
        assert store.cleanup_orphaned_tmp() == 1
        assert not (store.route_dir(rid) / ".tmp").exists()

        # Watch interval tracking + auto-complete at >=88%
        vp = store.record_playback(rid, "vidA123", current_s=25, interval=[0, 25], duration_s=600)
        assert vp["resume_s"] == 25.0 and vp["watched_s"] == 25.0 and not vp["completed"]
        # Huge jump ignored as watch interval
        vp2 = store.record_playback(rid, "vidA123", current_s=500, interval=[25, 500], duration_s=600)
        assert vp2["watched_s"] == 25.0 and vp2["resume_s"] == 500.0

        # Bookmarks sorted by timestamp
        store.add_bookmark(rid, "vidA123", 120, "DFA minimization")
        bms = store.add_bookmark(rid, "vidA123", 30, "Token regexes")
        assert [b["t_s"] for b in bms] == [30.0, 120.0]
        bms = store.delete_bookmark(rid, "vidA123", bms[0]["id"])
        assert len(bms) == 1 and bms[0]["t_s"] == 120.0

        # Aligned chunks + SQLite FTS5 spoiler-free retrieval
        tr = [
            {"start_s": 5, "end_s": 40, "text": "Finite automata recognize regular languages using states."},
            {"start_s": 180, "end_s": 220, "text": "LR parsing uses shift-reduce stacks for context-free grammars."},
        ]
        vis = [
            {"t_s": 15, "end_s": 50, "kind": "diagram", "title": "DFA Diagram", "description": "Transitions between q0 and q1"},
        ]
        chunks = build_aligned_chunks(tr, vis)
        n = store.index_video_chunks(rid, "vidA123", 0, "1. Lexing", chunks)
        assert n >= 2
        # Spoiler-free search at t=60 should find automata, NOT LR parsing at t=180
        hits_early = store.search_chunks(rid, "LR parsing shift reduce", video_id="vidA123", max_time_s=60)
        assert all(h["start_s"] <= 60 for h in hits_early)
        hits_full = store.search_chunks(rid, "LR parsing shift reduce", video_id="vidA123")
        assert any("LR parsing" in h["combined_text"] for h in hits_full)
        win = store.get_window_chunks(rid, "vidA123", center_s=20, before_s=20, after_s=20)
        assert any("DFA Diagram" in w["visual_text"] for w in win)


def test_http_api_smoke():
    """Spin up serve.py handler on an ephemeral localhost port and verify Phase 1 endpoints & CSP."""
    import serve

    orig_port = serve.PORT
    orig_store = serve.CUSTOM_STORE
    with tempfile.TemporaryDirectory() as td:
        serve.CUSTOM_STORE = CustomRouteStore(td)
        srv = serve.Server(("127.0.0.1", 0), serve.H)
        port = srv.server_address[1]
        serve.PORT = port
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            # Verify /api/state includes custom_routes and YouTube CSP
            with urllib.request.urlopen(base + "/api/state", timeout=5) as r:
                csp = r.headers.get("Content-Security-Policy", "")
                assert "https://www.youtube.com" in csp and "https://www.youtube-nocookie.com" in csp
                st = json.loads(r.read().decode())
                assert "custom_routes" in st and isinstance(st["custom_routes"], list)

            # Verify settings endpoint
            with urllib.request.urlopen(base + "/api/custom-routes/settings", timeout=5) as r:
                cfg = json.loads(r.read().decode())
                assert "settings" in cfg and "health" in cfg and "ggufs" in cfg

            # Verify CSRF guard rejects POST without X-Lab: 1
            req = urllib.request.Request(base + "/api/custom-routes/preview", data=b'{"url":""}', method="POST")
            try:
                urllib.request.urlopen(req, timeout=5)
                assert False, "Expected 403 without X-Lab header"
            except urllib.error.HTTPError as e:
                assert e.code == 403

            # Verify single video URL rejected by preview endpoint
            req2 = urllib.request.Request(
                base + "/api/custom-routes/preview",
                data=json.dumps({"url": "https://www.youtube.com/watch?v=VMj-3S1tku0"}).encode(),
                headers={"X-Lab": "1", "Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(req2, timeout=5)
                assert False, "Expected 400 for single video URL"
            except urllib.error.HTTPError as e:
                assert e.code == 400
        finally:
            srv.shutdown()
            srv.server_close()
            serve.PORT = orig_port
            serve.CUSTOM_STORE = orig_store


def test_vtt_and_keyframe_dedup():
    vtt = """WEBVTT

00:00:01.000 --> 00:00:04.000
Hello and welcome to

00:00:04.000 --> 00:00:07.000
Hello and welcome to lecture one on backprop.

00:00:07.500 --> 00:00:12.000
Today we derive the chain rule step by step.
"""
    segs = parse_vtt(vtt, source="yt_manual")
    assert len(segs) >= 1 and "chain rule" in " ".join(s["text"] for s in segs)
    assert segs[0]["source"] == "yt_manual"

    from PIL import Image, ImageDraw
    with tempfile.TemporaryDirectory() as td:
        p1, p2, p3 = pathlib.Path(td) / "a.png", pathlib.Path(td) / "b.png", pathlib.Path(td) / "c.png"
        im1 = Image.new("RGB", (160, 90), (240, 240, 240))
        ImageDraw.Draw(im1).rectangle([10, 10, 80, 40], fill=(20, 20, 20))
        im1.save(p1)
        im1.save(p2)
        im3 = Image.new("RGB", (160, 90), (20, 20, 20))
        ImageDraw.Draw(im3).rectangle([70, 40, 150, 85], fill=(240, 240, 240))
        im3.save(p3)
        h1, h2, h3 = compute_dhash(p1), compute_dhash(p2), compute_dhash(p3)
        assert hamming_distance(h1, h2) == 0 and hamming_distance(h1, h3) > 10
        thumb = save_tiny_thumbnail(p1, pathlib.Path(td) / "t.webp")
        assert thumb.is_file() and thumb.stat().st_size > 0

        # Real ffmpeg keyframe extraction smoke test (verifies -fps_mode vfr compatibility)
        ff = find_ffmpeg()
        if ff:
            import subprocess
            mp4 = pathlib.Path(td) / "synth.mp4"
            subprocess.run(
                [ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=4:size=320x240:rate=5", "-pix_fmt", "yuv420p", str(mp4)],
                check=True,
            )
            kfs = extract_deduped_keyframes(mp4, pathlib.Path(td) / "frames", min_gap_s=1.0, max_gap_s=2.0, max_frames=10)
            assert len(kfs) >= 1 and kfs[0]["path"].is_file()


def test_ingestion_cleanup_and_resumability():
    """Verify ephemeral `.tmp/` is ALWAYS deleted (on success AND failure) and ready videos are skipped."""
    with tempfile.TemporaryDirectory() as td:
        store = CustomRouteStore(td)
        pl = {
            "playlist_id": "PL_ING",
            "url": "https://www.youtube.com/playlist?list=PL_ING",
            "title": "Systems Engineering",
            "channel": "Prof Y",
            "videos": [
                {"id": "lec001", "title": "1. Virtual Memory", "duration_s": 900},
                {"id": "lec002", "title": "2. Page Tables", "duration_s": 900},
            ],
        }
        route = store.create_route(pl, {"verdict": "verified_course", "can_create": True}, preset="captions_llm")
        rid = route["id"]

        dl_calls = []

        def fake_dl(url, vid, tmp_dir, preset, quality, settings, emit_cb=None):
            dl_calls.append(vid)
            pathlib.Path(tmp_dir).mkdir(parents=True, exist_ok=True)
            (pathlib.Path(tmp_dir) / f"{vid}.mp4").write_bytes(b"fake video bytes")
            vtt = pathlib.Path(tmp_dir) / f"manual_{vid}.en.vtt"
            vtt.write_text(
                "WEBVTT\n\n00:00:05.000 --> 00:01:00.000\n"
                + "Virtual memory gives each process an isolated address space mapped to physical frames via page tables. " * 6
                + "\n\n00:02:00.000 --> 00:04:00.000\n"
                + "The TLB caches recent virtual-to-physical page translations so memory access stays fast. " * 6,
                encoding="utf-8",
            )
            return {"media_path": pathlib.Path(tmp_dir) / f"{vid}.mp4", "manual_vtt": vtt, "auto_vtt": None, "duration_s": 900, "yt_chapters": []}

        fake_guide = {
            "tldr": "Introduces virtual memory, page tables, and TLBs.",
            "learning_objectives": ["Explain address translation", "Explain TLB caching"],
            "prerequisites": ["Pointers"],
            "chapters": [
                {"id": "ch1", "title": "Address Spaces", "start_s": 0, "end_s": 120, "summary": "Process isolation.", "visual_highlights": []},
                {"id": "ch2", "title": "TLB Caching", "start_s": 120, "end_s": 900, "summary": "Fast lookups.", "visual_highlights": []},
            ],
            "concepts": [
                {"name": "Page Table", "summary": "Maps virtual pages to physical frames.", "first_seen_s": 15, "timestamps": [15], "formula_or_code": ""},
                {"name": "TLB", "summary": "Hardware cache for page table entries.", "first_seen_s": 130, "timestamps": [130], "formula_or_code": ""},
            ],
            "checkpoints": [
                {"id": "cp1", "trigger_s": 180, "review_s": 120, "concept": "TLB", "prompt": "What does the TLB cache?", "options": ["Disk blocks", "Page translations", "Registers", "Sockets"], "answer_idx": 1, "explanation": "TLB caches virtual-to-physical mappings."},
            ],
            "quiz": {
                "mcq": [{"id": "q1", "concept": "Page Table", "review_s": 15, "prompt": "What translates virtual pages?", "options": ["ALU", "Page table", "NIC", "Compiler"], "answer_idx": 1, "explanation": "Page tables translate virtual to physical frames."}],
                "free_response": [{"id": "fr1", "concept": "TLB", "review_s": 130, "prompt": "Why does a TLB miss hurt latency?", "rubric": ["Extra memory lookups for page walk"], "model_answer": "A TLB miss requires walking page tables in main memory."}],
            },
        }
        mgr = IngestionManager(store, LlamaServerManager(), FakeLLMClient(fake_guide), downloader=fake_dl)
        try:
            meta = mgr.process_one_video(rid, "lec001")
            assert meta["status"] == "ready"
            # Raw video & temp directory MUST be deleted!
            assert not store.tmp_dir(rid, "lec001").exists()
            assert not (store.route_dir(rid) / ".tmp").exists()
            assert store.get_study_guide(rid, "lec001")["tldr"].startswith("Introduces")

            # Calling again without force MUST skip (resumability — no duplicate download!)
            mgr.process_one_video(rid, "lec001", force=False)
            assert dl_calls == ["lec001"]

            # Failure path MUST ALSO delete `.tmp/`
            def failing_dl(url, vid, tmp_dir, *a, **kw):
                pathlib.Path(tmp_dir).mkdir(parents=True, exist_ok=True)
                (pathlib.Path(tmp_dir) / "partial.mp4").write_bytes(b"partial")
                raise RuntimeError("Simulated network failure")

            mgr.downloader = failing_dl
            try:
                mgr.process_one_video(rid, "lec002")
                assert False, "Expected simulated failure"
            except RuntimeError:
                pass
            assert not store.tmp_dir(rid, "lec002").exists()
            assert store.get_video_meta(rid, "lec002")["status"] == "failed"
        finally:
            mgr.shutdown()


def test_qa_timestamp_window_and_spoiler_free():
    """Verify Ask-the-Video injects current slide/speech, respects spoiler-free scope, and persists chat."""
    with tempfile.TemporaryDirectory() as td:
        store = CustomRouteStore(td)
        pl = {
            "playlist_id": "PL_QA",
            "url": "https://www.youtube.com/playlist?list=PL_QA",
            "title": "Deep Learning Foundations",
            "channel": "Prof Z",
            "videos": [
                {"id": "dl1", "title": "1. Attention", "duration_s": 1200},
                {"id": "dl2", "title": "2. RoPE", "duration_s": 1200},
            ],
        }
        route = store.create_route(pl, {"verdict": "verified_course", "can_create": True})
        rid = route["id"]
        tr1 = [
            {"start_s": 30, "end_s": 80, "text": "Scaled dot-product attention divides QK transpose by sqrt(d_k) to stabilize softmax gradients."},
            {"start_s": 700, "end_s": 760, "text": "Multi-head latent attention compresses KV caches into a low-rank latent vector."},
        ]
        vis1 = [
            {"t_s": 45, "end_s": 90, "kind": "equation", "title": "Attention Formula", "description": "Shows softmax(QK^T / sqrt(d_k)) V", "code_or_math": "softmax(QK^T / sqrt(d_k)) V"},
        ]
        guide1 = {
            "tldr": "Covers attention and later MLA.",
            "chapters": [
                {"id": "ch1", "title": "Scaled Attention", "start_s": 0, "end_s": 300, "summary": "QK^T scaling"},
                {"id": "ch2", "title": "MLA", "start_s": 650, "end_s": 1200, "summary": "Latent KV compression"},
            ],
            "concepts": [
                {"name": "Scaled Dot-Product Attention", "summary": "Divides by sqrt(d_k)", "first_seen_s": 30, "timestamps": [30], "formula_or_code": "QK^T / sqrt(d_k)"},
                {"name": "MLA", "summary": "Low-rank KV compression", "first_seen_s": 700, "timestamps": [700], "formula_or_code": ""},
            ],
            "checkpoints": [],
            "quiz": {"mcq": [], "free_response": []},
        }
        store.save_transcript(rid, "dl1", tr1)
        store.save_visuals(rid, "dl1", vis1)
        store.save_study_guide(rid, "dl1", guide1)
        store.index_video_chunks(rid, "dl1", 0, "1. Attention", build_aligned_chunks(tr1, vis1, guide1["chapters"]))
        store.update_video_meta(rid, "dl1", {"has_study_guide": True, "concepts_preview": ["Scaled Dot-Product Attention"]})

        # Spoiler-free at t=60s MUST include current equation slide and MUST NOT leak MLA from t=700s
        msgs_early, srcs = build_qa_messages(store, rid, "Explain what is on screen and mention MLA", video_id="dl1", current_s=60, scope="up_to_now")
        sys_txt = msgs_early[0]["content"]
        assert "sqrt(d_k)" in sys_txt and "Attention Formula" in sys_txt
        assert "Low-rank KV compression" not in sys_txt and "Multi-head latent attention" not in sys_txt
        assert srcs

        # Full-video scope DOES include MLA from t=700s
        msgs_full, _ = build_qa_messages(store, rid, "How does MLA compress KV cache?", video_id="dl1", current_s=60, scope="video")
        assert "Multi-head latent attention" in msgs_full[0]["content"]

        # Streaming answer persists chat history
        class StreamFakeClient:
            def stream_chat(self, *a, **kw):
                yield "Attention divides by sqrt(d_k) "
                yield "as shown at [00:45]."

        events = list(stream_answer(store, StreamFakeClient(), rid, "Why divide by sqrt(d_k)?", video_id="dl1", current_s=60, scope="up_to_now"))
        assert any(e["t"] == "sources" for e in events)
        assert any(e["t"] == "done" and "[00:45]" in e["answer"] for e in events)
        hist = store.get_chat(rid, "dl1")
        assert len(hist) == 2 and hist[1]["role"] == "assistant"


def test_checkpoints_quizzes_and_feynman_grading():
    """Verify checkpoint scoring, MCQ quiz scoring, LLM Feynman grading, and extra practice generation."""
    with tempfile.TemporaryDirectory() as td:
        store = CustomRouteStore(td)
        pl = {
            "playlist_id": "PL_QUIZ",
            "url": "https://www.youtube.com/playlist?list=PL_QUIZ",
            "title": "Distributed Consensus",
            "channel": "Prof K",
            "videos": [{"id": "raft1", "title": "1. Raft Consensus", "duration_s": 1000}],
        }
        route = store.create_route(pl, {"verdict": "verified_course", "can_create": True})
        rid = route["id"]
        guide = {
            "tldr": "Covers Raft leader election and log replication.",
            "chapters": [{"id": "ch1", "title": "Leader Election", "start_s": 0, "end_s": 500, "summary": "Terms and split votes"}],
            "concepts": [{"name": "Term", "summary": "Logical clock in Raft", "first_seen_s": 60, "timestamps": [60], "formula_or_code": ""}],
            "checkpoints": [
                {"id": "cp1", "trigger_s": 300, "review_s": 220, "concept": "Term", "prompt": "What does a Raft term act as?", "options": ["Wall clock", "Logical clock", "MAC address", "Checksum"], "answer_idx": 1, "explanation": "Terms act as a logical clock to detect stale leaders."},
            ],
            "quiz": {
                "mcq": [
                    {"id": "q1", "concept": "Quorum", "review_s": 400, "prompt": "Why does Raft need a majority quorum?", "options": ["Less bandwidth", "Overlap guarantees at least one node has latest committed log", "Faster hashing", "Encryption"], "answer_idx": 1, "explanation": "Any two majorities overlap."},
                ],
                "free_response": [
                    {"id": "fr1", "concept": "Split Vote", "review_s": 250, "prompt": "How does Raft prevent repeated split votes?", "rubric": ["Randomized election timeouts"], "model_answer": "Each server picks a randomized election timeout so one candidate requests votes first."},
                ],
            },
        }
        store.save_study_guide(rid, "raft1", guide)
        store.update_video_meta(rid, "raft1", {"has_study_guide": True, "status": "ready"})

        # Checkpoint answer
        vp = store.record_checkpoint_answer(rid, "raft1", "cp1", 1, True)
        sc = store.video_scores(rid, "raft1", vp=vp, guide=guide)
        assert sc["checkpoint_pct"] == 100

        # MCQ submission
        vp = store.record_quiz_submission(rid, "raft1", mcq_results={"q1": {"selected_idx": 1, "correct": True}}, total_questions=2)
        assert vp["quiz"]["best_pct"] == 50  # 1 of 2 answered so far

        # Local LLM Feynman free-response grading
        feyn_client = FakeLLMClient({
            "score_0_100": 90,
            "verdict": "Strong understanding",
            "feedback": "Great explanation of randomized election timeouts breaking symmetry.",
            "strengths": ["Identified randomized election timeouts"],
            "missing": [],
        })
        out = grade_free_response(store, feyn_client, rid, "raft1", "fr1", "Raft gives each follower a randomized election timeout so they don't all become candidates simultaneously.")
        assert out["result"]["score_0_100"] == 90
        assert out["scores"]["quiz_pct"] == 95  # (100 + 90) / 2
        assert out["summary"]["quiz_avg"] == 95

        # Generate extra practice questions -> appended & saved locally
        gen_client = FakeLLMClient({
            "mcq": [
                {"concept": "Log Matching", "review_s": 600, "prompt": "What does Raft's Log Matching Property guarantee?", "options": ["Same index+term implies identical prefix", "Zero latency", "No disk writes", "Global clocks"], "answer_idx": 0, "explanation": "Inductive guarantee on log prefixes."},
            ]
        })
        gen = generate_extra_practice_questions(store, gen_client, rid, "raft1", focus_concepts=["Log Matching"], count=1)
        assert len(gen["added"]) == 1 and len(store.get_study_guide(rid, "raft1")["quiz"]["mcq"]) == 2


def test_sync_resynth_and_portable_bundle():
    """Verify playlist sync, re-synthesize without re-downloading, and portable export/import bundle."""
    with tempfile.TemporaryDirectory() as td:
        store = CustomRouteStore(td)
        pl = {
            "playlist_id": "PL_SYNC",
            "url": "https://www.youtube.com/playlist?list=PL_SYNC",
            "title": "Operating Systems",
            "channel": "Prof O",
            "videos": [{"id": "os1", "title": "1. Processes", "duration_s": 800}],
        }
        route = store.create_route(pl, {"verdict": "verified_course", "can_create": True})
        rid = route["id"]
        store.save_transcript(rid, "os1", [
            {"start_s": 10, "end_s": 50, "text": "A process is a running program with isolated virtual memory and file descriptors. " * 4}
        ])
        store.save_visuals(rid, "os1", [])
        store.update_video_meta(rid, "os1", {"has_transcript": True, "status": "ready", "transcript_source": "yt_manual"})
        store.record_playback(rid, "os1", current_s=120, interval=[100, 120], duration_s=800)

        # 1. Playlist sync adds only new video without touching os1 status or progress
        added = store.sync_playlist_videos(rid, {
            "videos": [
                {"id": "os1", "title": "1. Processes", "duration_s": 800, "unavailable": False},
                {"id": "os2", "title": "2. Threads", "duration_s": 900, "unavailable": False},
            ]
        })
        assert len(added) == 1 and added[0]["id"] == "os2"
        assert store.get_video_meta(rid, "os1")["status"] == "ready"
        assert store.get_video_progress(rid, "os1")["resume_s"] == 120.0

        # 2. Re-synthesize from cached transcript makes ZERO download calls
        dl_called = []

        def must_not_download(*a, **kw):
            dl_called.append(True)
            raise AssertionError("Downloader must not be called during resynth_only!")

        resynth_guide = {
            "tldr": "Updated deeper summary of OS processes.",
            "learning_objectives": ["Understand process isolation"],
            "prerequisites": [],
            "chapters": [{"id": "ch1", "title": "Processes", "start_s": 0, "end_s": 800, "summary": "Isolation", "visual_highlights": []}],
            "concepts": [{"name": "Process", "summary": "Isolated execution context", "first_seen_s": 10, "timestamps": [10], "formula_or_code": ""}],
            "checkpoints": [],
            "quiz": {"mcq": [], "free_response": []},
        }
        mgr = IngestionManager(store, LlamaServerManager(), FakeLLMClient(resynth_guide), downloader=must_not_download)
        try:
            m = mgr.process_one_video(rid, "os1", force=True, resynth_only=True)
            assert not dl_called and m["status"] == "ready"
            assert store.get_study_guide(rid, "os1")["tldr"].startswith("Updated deeper")
        finally:
            mgr.shutdown()

        # 3. Export & Import portable metadata bundle rebuilds SQLite FTS5 cleanly
        bundle = store.export_route_bundle(rid)
        assert bundle["format"] == "digital-eng-dojo-video-course-v1"
        imported = store.import_route_bundle(bundle)
        assert imported["id"] != rid and store.has_route(imported["id"])
        hits = store.search_chunks(imported["id"], "isolated virtual memory file descriptors")
        assert hits and "virtual memory" in hits[0]["combined_text"]


def test_model_presets_and_settings_patch():
    assert recommend_preset({"vram_gb": None}) == "compact"
    assert recommend_preset({"vram_gb": 8.0}) == "compact"
    assert recommend_preset({"vram_gb": 12.0}) == "balanced"
    assert recommend_preset({"vram_gb": 24.0}) == "pro"
    for name, p in MODEL_PRESETS.items():
        assert p["llm"]["hf_repo"] and p["llm"]["gguf_file"].endswith(".gguf")
        assert p["llm"]["mmproj_file"].endswith(".gguf")

    patch = build_settings_patch("/tmp/m.gguf", "/tmp/mmproj.gguf", 16384, 99, "large-v3-turbo", embed_gguf_path="/tmp/emb.gguf")
    assert patch["llm"]["mode"] == "managed" and patch["vision"]["mode"] == "same_as_llm"
    assert patch["embeddings"]["mode"] == "managed" and patch["asr"]["mode"] == "smart_hybrid"


def test_rate_limit_backoff_and_subtitle_cooldown():
    assert is_rate_limit_error("HTTP Error 429: Too Many Requests")
    assert is_rate_limit_error("rate limit exceeded")
    assert not is_rate_limit_error("HTTP Error 404: Not Found")

    assert compute_backoff_s(1, jitter=False) == 30.0
    assert compute_backoff_s(2, jitter=False) == 90.0
    assert compute_backoff_s(3, jitter=False) == 270.0
    assert compute_backoff_s(4, jitter=False) == 300.0
    assert 30.0 <= compute_backoff_s(1, jitter=True) <= 37.5

    assert _pick_subtitle_lang({"en-US": [], "fr": []}, "en") == "en-US"
    assert _pick_subtitle_lang({"es": [], "en-orig": []}, "en") == "en-orig"
    assert _pick_subtitle_lang({"fr": []}, "en") is None

    with tempfile.TemporaryDirectory() as td:
        mgr = IngestionManager(CustomRouteStore(td), LlamaServerManager(), FakeLLMClient({}))
        try:
            assert not mgr.subtitle_cooldown_active()
            mgr.trigger_subtitle_cooldown(60.0)
            assert mgr.subtitle_cooldown_active()
            # Interruptible wait exits immediately on shutdown
            mgr.shutdown()
            t0 = time.time()
            assert mgr._interruptible_wait(30.0) is False
            assert time.time() - t0 < 1.0
        finally:
            mgr.shutdown()


def main():
    tests = [
        test_url_parsing,
        test_verification_gate,
        test_json_and_thinking_cleanup,
        test_store_intervals_bookmarks_and_fts,
        test_vtt_and_keyframe_dedup,
        test_ingestion_cleanup_and_resumability,
        test_qa_timestamp_window_and_spoiler_free,
        test_checkpoints_quizzes_and_feynman_grading,
        test_sync_resynth_and_portable_bundle,
        test_model_presets_and_settings_patch,
        test_rate_limit_backoff_and_subtitle_cooldown,
        test_http_api_smoke,
    ]
    for fn in tests:
        t0 = time.time()
        fn()
        print(f"PASS  {fn.__name__} ({round(1000 * (time.time() - t0))} ms)")
    print(f"\nAll {len(tests)} video-course checks passed.")


if __name__ == "__main__":
    main()
