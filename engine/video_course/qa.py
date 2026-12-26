"""Timestamp-aware grounded Q&A ("Ask the Video" & "Ask the Course") over local metadata.

Retrieves:
1. Immediate playback window (`[current_s - 120s, current_s + 20s]` speech + visual slide notes)
   so questions like "what did he just mean?" or "explain this slide" have exact context.
2. Hybrid SQLite FTS5 (+ optional embeddings) chunks scoped to:
   - `up_to_now`: spoiler-free (only chunks/concepts up to `current_s`)
   - `video`: full current video
   - `course`: across all processed videos in the playlist
"""
import time

from .store import fmt_ts


def _format_chunk(ch, include_video_tag=False):
    ts = fmt_ts(ch.get("start_s", 0))
    prefix = f"[V{int(ch.get('video_idx', 0)) + 1} {ts}]" if include_video_tag else f"[{ts}]"
    title = f" ({ch['video_title']})" if include_video_tag and ch.get("video_title") else ""
    parts = [f"{prefix}{title}"]
    if ch.get("visual_text"):
        parts.append("On screen: " + ch["visual_text"][:700])
    if ch.get("speech_text"):
        parts.append("Speech: " + ch["speech_text"][:900])
    return "\n".join(parts)


def build_qa_messages(
    store,
    rid,
    question,
    video_id=None,
    current_s=0.0,
    scope="up_to_now",
    history=None,
    query_embedding=None,
):
    """Build grounded prompt messages + source citations list for local LLM streaming."""
    route = store.get_route(rid)
    if not route:
        raise ValueError("Course route not found.")

    scope = (scope or "up_to_now").strip().lower()
    if scope not in ("up_to_now", "video", "course"):
        scope = "up_to_now"
    if not video_id:
        scope = "course"

    cur_s = max(0.0, float(current_s or 0.0))
    meta = store.get_video_meta(rid, video_id) if video_id else None
    guide = store.get_study_guide(rid, video_id) if video_id else None
    videos = store.list_videos(rid)

    context_blocks = []
    sources = []
    seen_chunk_ids = set()

    # 1. Study guide high-level summary / concepts (spoiler-filtered if up_to_now)
    if guide and scope != "course":
        if scope == "video":
            if guide.get("tldr"):
                context_blocks.append(f"Lecture Overview:\n{guide['tldr']}")
            chs = guide.get("chapters") or []
            if chs:
                context_blocks.append(
                    "Chapters:\n"
                    + "\n".join(f"- [{fmt_ts(c.get('start_s', 0))}] {c.get('title')}: {c.get('summary', '')}" for c in chs[:12])
                )
            concepts = guide.get("concepts") or []
        else:
            # Spoiler-free: only concepts & chapters that started on or before current_s + 20s
            cutoff = cur_s + 20.0
            chs = [c for c in (guide.get("chapters") or []) if float(c.get("start_s", 0)) <= cutoff]
            if chs:
                context_blocks.append(
                    f"Chapters Covered So Far (up to {fmt_ts(cur_s)}):\n"
                    + "\n".join(f"- [{fmt_ts(c.get('start_s', 0))}] {c.get('title')}: {c.get('summary', '')}" for c in chs[:10])
                )
            concepts = [c for c in (guide.get("concepts") or []) if float(c.get("first_seen_s", 0)) <= cutoff]

        if concepts:
            c_lines = []
            for c in concepts[:14]:
                line = f"- {c['name']} [{fmt_ts(c.get('first_seen_s', 0))}]: {c.get('summary', '')}"
                if c.get("formula_or_code"):
                    line += f" | Formula/Code: {c['formula_or_code'][:200]}"
                c_lines.append(line)
            context_blocks.append("Key Concepts:\n" + "\n".join(c_lines))
    elif scope == "course":
        # Compact course map across all ready videos
        map_lines = []
        for v in videos[:30]:
            g = store.get_study_guide(rid, v["id"]) if v.get("has_study_guide") else None
            tldr = (g or {}).get("tldr", "")[:180]
            cprev = ", ".join((v.get("concepts_preview") or [])[:5])
            if tldr or cprev:
                map_lines.append(f"- V{v['index'] + 1} ({v['title']}): {tldr} {f'[Concepts: {cprev}]' if cprev else ''}")
        if map_lines:
            context_blocks.append("Course Map:\n" + "\n".join(map_lines))

    # 2. Immediate playback window (exact speech + what's on screen right now!)
    if video_id and scope in ("up_to_now", "video"):
        win = store.get_window_chunks(rid, video_id, center_s=cur_s, before_s=120.0, after_s=20.0)
        if win:
            win_lines = []
            for ch in win[-3:]:
                seen_chunk_ids.add(ch["id"])
                win_lines.append(_format_chunk(ch, include_video_tag=False))
                sources.append({
                    "video_id": ch["video_id"],
                    "video_idx": ch["video_idx"],
                    "video_title": ch["video_title"],
                    "start_s": ch["start_s"],
                    "label": fmt_ts(ch["start_s"]),
                    "kind": "window",
                })
            context_blocks.append(f"Immediate Playback Window (student is currently at {fmt_ts(cur_s)}):\n" + "\n---\n".join(win_lines))

    # 3. Hybrid FTS5 + optional vector search chunks
    search_kwargs = {
        "rid": rid,
        "query": question,
        "query_embedding": query_embedding,
        "limit": 6 if scope == "course" else 5,
    }
    if scope == "up_to_now":
        search_kwargs["video_id"] = video_id
        search_kwargs["max_time_s"] = cur_s + 20.0
    elif scope == "video":
        search_kwargs["video_id"] = video_id

    hits = store.search_chunks(**search_kwargs)
    extra = [ch for ch in hits if ch["id"] not in seen_chunk_ids][:5]
    if extra:
        inc_v = scope == "course"
        context_blocks.append(
            "Relevant Excerpts:\n" + "\n---\n".join(_format_chunk(ch, include_video_tag=inc_v) for ch in extra)
        )
        for ch in extra:
            sources.append({
                "video_id": ch["video_id"],
                "video_idx": ch["video_idx"],
                "video_title": ch["video_title"],
                "start_s": ch["start_s"],
                "label": f"V{int(ch['video_idx']) + 1} {fmt_ts(ch['start_s'])}" if inc_v else fmt_ts(ch["start_s"]),
                "kind": "search",
            })

    if scope == "course":
        cite_rule = (
            "Cite exact course moments inline using `[V<lesson_number> MM:SS]` (for example `[V2 14:30]`), "
            "using the 1-based lesson number from the excerpts above."
        )
        scope_note = f"Course-wide Q&A across '{route.get('title')}'."
    elif scope == "up_to_now":
        cite_rule = "Cite exact video timestamps inline using `[MM:SS]` (for example `[04:15]`)."
        scope_note = (
            f"Lecture: '{(meta or {}).get('title', '')}' in course '{route.get('title')}'. "
            f"The student is paused at {fmt_ts(cur_s)}. DO NOT spoil concepts or events beyond {fmt_ts(cur_s)}."
        )
    else:
        cite_rule = "Cite exact video timestamps inline using `[MM:SS]` (for example `[12:40]`)."
        scope_note = (
            f"Full Lecture: '{(meta or {}).get('title', '')}' in course '{route.get('title')}'. "
            f"The student is currently at {fmt_ts(cur_s)}."
        )

    sys_prompt = (
        "You are an expert, concise technical tutor embedded inside Digital Eng Dojo.\n"
        f"{scope_note}\n"
        "Rules:\n"
        "1. Ground every claim in the provided transcript, visual slide/code notes, and lecture summary. "
        "If something is not covered in the provided context, say so plainly instead of guessing.\n"
        f"2. {cite_rule}\n"
        "3. When explaining formulas, code, or diagrams, be crisp and intuitive; use short bullet points and backticks where helpful.\n"
        "4. If no transcript/study metadata is available yet for this video, tell the student to process the lecture first."
    )

    context_text = "\n\n".join(context_blocks) if context_blocks else "(No processed transcript or visual metadata available yet.)"

    messages = [{"role": "system", "content": sys_prompt + "\n\n=== LECTURE CONTEXT ===\n" + context_text}]
    for m in (history or [])[-6:]:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:1500]})
    messages.append({"role": "user", "content": question.strip()})
    return messages, sources


def stream_answer(store, model_client, rid, question, video_id=None, current_s=0.0, scope="up_to_now"):
    """Generator yielding SSE dicts (`sources`, `delta`, `done`, or `error`) and persisting chat."""
    q = (question or "").strip()
    if not q:
        yield {"t": "error", "error": "Question cannot be empty."}
        return

    settings = store.get_settings()
    q_emb = None
    if ((settings.get("embeddings") or {}).get("mode", "disabled") != "disabled"):
        try:
            vecs = model_client.embed_texts(settings, [q])
            if vecs:
                q_emb = vecs[0]
        except Exception:
            q_emb = None

    hist = store.get_chat(rid, video_id) if video_id else []
    messages, sources = build_qa_messages(
        store,
        rid,
        q,
        video_id=video_id,
        current_s=current_s,
        scope=scope,
        history=hist,
        query_embedding=q_emb,
    )
    yield {"t": "sources", "sources": sources}

    chunks = []
    try:
        for delta in model_client.stream_chat("llm", settings, messages, temperature=0.25, max_tokens=1500):
            chunks.append(delta)
            yield {"t": "delta", "text": delta}
    except Exception as exc:
        yield {"t": "error", "error": str(exc)}
        return

    full = "".join(chunks).strip()
    now = time.time()
    updated_chat = None
    if video_id and full:
        updated_chat = store.append_chat(
            rid,
            video_id,
            [
                {"role": "user", "content": q, "t_s": round(float(current_s or 0), 1), "scope": scope, "at": now},
                {"role": "assistant", "content": full, "t_s": round(float(current_s or 0), 1), "scope": scope, "sources": sources, "at": now},
            ],
        )
    yield {"t": "done", "answer": full, "chat": updated_chat}


def grade_free_response(store, model_client, rid, vid, question_id, student_answer):
    """Grade a student's free-response 'Explain it back' (Feynman) answer using the local LLM."""
    ans = (student_answer or "").strip()
    if len(ans) < 8:
        raise ValueError("Write a couple of sentences explaining the concept before grading.")

    guide = store.get_study_guide(rid, vid)
    if not guide:
        raise ValueError("No study guide found for this lecture.")

    free_qs = (guide.get("quiz") or {}).get("free_response") or []
    qobj = next((q for q in free_qs if q.get("id") == question_id), None)
    if not qobj:
        raise ValueError(f"Unknown free-response question: {question_id}")

    review_s = float(qobj.get("review_s") or 0)
    win = store.get_window_chunks(rid, vid, center_s=review_s, before_s=90.0, after_s=90.0)
    excerpt = "\n".join(c.get("combined_text", "")[:700] for c in win[:2])

    prompt = (
        "You are grading a student's short conceptual explanation ('Feynman check') for an engineering lecture.\n"
        f"Question: {qobj['prompt']}\n"
        f"Concept: {qobj.get('concept', '')}\n"
        f"Key Rubric Points: {qobj.get('rubric', [])}\n"
        f"Reference Model Answer: {qobj.get('model_answer', '')}\n"
        + (f"\nRelevant Lecture Excerpt (around {fmt_ts(review_s)}):\n{excerpt}\n" if excerpt else "")
        + f"\nStudent's Answer:\n{ans}\n\n"
        "Grade fairly on conceptual understanding (not exact wording). Return ONLY valid JSON:\n"
        "{\n"
        '  "score_0_100": 0 to 100 integer,\n'
        '  "verdict": "Strong understanding" | "Partially correct" | "Needs review",\n'
        '  "feedback": "2-3 concise, constructive sentences",\n'
        '  "strengths": ["1-3 things the student explained well"],\n'
        '  "missing": ["0-3 key nuances or misconceptions to revisit"]\n'
        "}"
    )

    settings = store.get_settings()
    res = model_client.chat_json(
        "llm",
        settings,
        [
            {"role": "system", "content": "You are a fair, rigorous engineering tutor grading conceptual answers. Return ONLY valid JSON."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=800,
    )
    score = max(0, min(100, int(res.get("score_0_100") or 0)))
    verdict = str(res.get("verdict") or ("Strong understanding" if score >= 80 else ("Partially correct" if score >= 50 else "Needs review")))
    graded = {
        "answer": ans[:3000],
        "score_0_100": score,
        "verdict": verdict[:80],
        "feedback": str(res.get("feedback") or "").strip()[:800],
        "strengths": [str(x).strip()[:200] for x in (res.get("strengths") or []) if str(x).strip()][:4],
        "missing": [str(x).strip()[:200] for x in (res.get("missing") or []) if str(x).strip()][:4],
        "review_s": review_s,
    }
    total_q = len((guide.get("quiz") or {}).get("mcq") or []) + len(free_qs)
    vp = store.record_quiz_submission(rid, vid, free_results={question_id: graded}, total_questions=total_q)
    return {
        "result": graded,
        "progress": vp,
        "scores": store.video_scores(rid, vid, vp=vp, guide=guide),
        "summary": store.route_summary(rid),
    }


def generate_extra_practice_questions(store, model_client, rid, vid, focus_concepts=None, count=3):
    """Generate fresh conceptual MCQs grounded in saved metadata and append them to `study_guide.json`."""
    meta = store.get_video_meta(rid, vid)
    guide = store.get_study_guide(rid, vid)
    if not meta or not guide:
        raise ValueError("Process this lecture first before generating extra practice questions.")

    existing_mcq = list((guide.get("quiz") or {}).get("mcq") or [])
    existing_prompts = [q.get("prompt", "") for q in existing_mcq]
    concepts = guide.get("concepts") or []
    chapters = guide.get("chapters") or []
    dur = float(meta.get("duration_s") or 0)

    focus_str = ", ".join(focus_concepts[:6]) if focus_concepts else ", ".join(c["name"] for c in concepts[:8])
    prompt = (
        f"Lecture: {meta.get('title')}\n"
        f"TL;DR: {guide.get('tldr', '')}\n"
        f"Focus concepts (prioritize these): {focus_str}\n"
        "Chapters:\n" + "\n".join(f"- [{fmt_ts(c.get('start_s', 0))}] {c.get('title')}: {c.get('summary', '')}" for c in chapters[:10]) + "\n"
        "Existing questions (DO NOT repeat these):\n" + "\n".join(f"- {p}" for p in existing_prompts[-12:]) + "\n\n"
        f"Generate {max(1, min(5, int(count)))} NEW deeper conceptual multiple-choice questions.\n"
        "Return ONLY valid JSON:\n"
        '{"mcq": [{"concept": "...", "review_s": <seconds>, "prompt": "...", "options": ["A","B","C","D"], "answer_idx": 0, "explanation": "..."}]}'
    )

    settings = store.get_settings()
    res = model_client.chat_json(
        "llm",
        settings,
        [
            {"role": "system", "content": "You create fresh, rigorous engineering practice questions. Return ONLY valid JSON."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=1600,
    )

    added = []
    start_idx = len(existing_mcq) + 1
    for q in res.get("mcq") or []:
        if not isinstance(q, dict):
            continue
        pr = str(q.get("prompt") or "").strip()
        opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()][:4]
        if not pr or len(opts) < 2:
            continue
        ans = int(q.get("answer_idx", 0)) if str(q.get("answer_idx", 0)).lstrip("-").isdigit() else 0
        if ans < 0 or ans >= len(opts):
            ans = 0
        rs = max(0.0, float(q.get("review_s") or 0))
        if dur > 0:
            rs = min(dur, rs)
        item = {
            "id": f"q{start_idx + len(added)}",
            "concept": str(q.get("concept") or "").strip()[:100],
            "review_s": round(rs, 1),
            "prompt": pr[:500],
            "options": opts,
            "answer_idx": ans,
            "explanation": str(q.get("explanation") or "").strip()[:600],
        }
        added.append(item)

    if not added:
        raise RuntimeError("Local LLM did not produce valid practice questions.")

    guide.setdefault("quiz", {"mcq": [], "free_response": []})
    guide["quiz"]["mcq"] = existing_mcq + added
    store.save_study_guide(rid, vid, guide)
    return {"added": added, "study_guide": guide}

