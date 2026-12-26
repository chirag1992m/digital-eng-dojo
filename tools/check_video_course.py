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

from engine.video_course.llama_manager import LlamaServerManager
from engine.video_course.providers import extract_json_object, strip_thinking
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


def main():
    tests = [
        test_url_parsing,
        test_verification_gate,
        test_json_and_thinking_cleanup,
        test_store_intervals_bookmarks_and_fts,
        test_http_api_smoke,
    ]
    for fn in tests:
        t0 = time.time()
        fn()
        print(f"PASS  {fn.__name__} ({round(1000 * (time.time() - t0))} ms)")
    print(f"\nAll {len(tests)} video-course checks passed.")


if __name__ == "__main__":
    main()
