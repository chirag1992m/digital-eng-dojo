"""Hierarchical Map-Reduce Local LLM Study Guide Synthesis.

Aligns transcript + visual slide/code/diagram notes + YouTube creator chapters into:
- TL;DR, learning objectives, prerequisites
- Semantic chapters with timestamps & visual highlights
- Main concepts / glossary with timestamps & formulas/code
- In-video Pause & Check checkpoints (at concept/chapter boundaries)
- End-of-video Mastery Quiz (conceptual MCQs + Feynman free-response prompts)
"""
import json

from .store import fmt_ts


def build_aligned_timeline_text(transcript, visuals, start_s=0.0, end_s=1e12, max_chars=14000):
    """Merge speech segments and non-speaker visual annotations sorted chronologically."""
    events = []
    for s in transcript or []:
        t = float(s.get("start_s", 0))
        if start_s <= t <= end_s and (s.get("text") or "").strip():
            events.append((t, 1, f"[{fmt_ts(t)}] {s['text'].strip()}"))
    for v in visuals or []:
        if v.get("kind") == "speaker_only":
            continue
        t = float(v.get("t_s", 0))
        if start_s <= t <= end_s:
            bits = [f"[{fmt_ts(t)} VISUAL:{str(v.get('kind', 'slide')).upper()}]"]
            if v.get("title"):
                bits.append(v["title"])
            if v.get("description"):
                bits.append(v["description"])
            if v.get("code_or_math"):
                bits.append(f"Formula/Code: {v['code_or_math']}")
            if v.get("ocr_text"):
                bits.append(f"Text: {v['ocr_text'][:350]}")
            events.append((t, 0, " | ".join(bits)))

    events.sort(key=lambda x: (x[0], x[1]))
    out = []
    total = 0
    for _, _, line in events:
        if total + len(line) + 1 > max_chars:
            out.append("... [window truncated for context budget]")
            break
        out.append(line)
        total += len(line) + 1
    return "\n".join(out)


def _clamp_ts(val, duration_s):
    try:
        t = float(val or 0)
    except (TypeError, ValueError):
        t = 0.0
    t = max(0.0, t)
    if duration_s and duration_s > 0:
        t = min(float(duration_s), t)
    return round(t, 1)


def _normalize_study_guide(raw, duration_s, yt_chapters=None):
    """Sanitize and strictly validate LLM-generated study guide JSON."""
    dur = float(duration_s or 0)

    chapters = []
    for i, c in enumerate(raw.get("chapters") or []):
        if not isinstance(c, dict) or not (c.get("title") or "").strip():
            continue
        st = _clamp_ts(c.get("start_s", 0), dur)
        en = _clamp_ts(c.get("end_s", dur), dur)
        if en <= st and dur > 0:
            en = dur
        chapters.append({
            "id": str(c.get("id") or f"ch{i + 1}"),
            "title": str(c["title"]).strip()[:140],
            "start_s": st,
            "end_s": en,
            "summary": str(c.get("summary") or "").strip()[:600],
            "visual_highlights": [str(x).strip()[:240] for x in (c.get("visual_highlights") or []) if str(x).strip()][:5],
        })
    chapters.sort(key=lambda x: x["start_s"])
    if not chapters and yt_chapters:
        for i, c in enumerate(yt_chapters):
            chapters.append({
                "id": f"ch{i + 1}",
                "title": str(c.get("title") or f"Section {i + 1}")[:140],
                "start_s": _clamp_ts(c.get("start_time", c.get("start_s", 0)), dur),
                "end_s": _clamp_ts(c.get("end_time", c.get("end_s", dur)), dur),
                "summary": "",
                "visual_highlights": [],
            })
    # Fill contiguous end_s where missing
    for i, ch in enumerate(chapters):
        if i + 1 < len(chapters) and (ch["end_s"] <= ch["start_s"] or ch["end_s"] > chapters[i + 1]["start_s"]):
            ch["end_s"] = chapters[i + 1]["start_s"]
        elif i == len(chapters) - 1 and dur > 0:
            ch["end_s"] = max(ch["end_s"], dur)

    concepts = []
    seen_c = set()
    for c in raw.get("concepts") or []:
        if not isinstance(c, dict):
            continue
        name = str(c.get("name") or "").strip()[:100]
        if not name or name.lower() in seen_c:
            continue
        seen_c.add(name.lower())
        ts_list = sorted({_clamp_ts(x, dur) for x in (c.get("timestamps") or [])})
        first_s = _clamp_ts(c.get("first_seen_s", ts_list[0] if ts_list else 0), dur)
        if first_s not in ts_list:
            ts_list = sorted({first_s, *ts_list})
        concepts.append({
            "name": name,
            "summary": str(c.get("summary") or "").strip()[:500],
            "first_seen_s": first_s,
            "timestamps": ts_list[:8],
            "formula_or_code": str(c.get("formula_or_code") or "").strip()[:500],
        })

    def _clean_mcq_list(items, prefix, is_checkpoint=False):
        out = []
        for i, q in enumerate(items or []):
            if not isinstance(q, dict):
                continue
            prompt = str(q.get("prompt") or "").strip()
            opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
            if not prompt or len(opts) < 2:
                continue
            opts = opts[:4]
            try:
                ans = int(q.get("answer_idx", 0))
            except (TypeError, ValueError):
                ans = 0
            if ans < 0 or ans >= len(opts):
                ans = 0
            item = {
                "id": str(q.get("id") or f"{prefix}{i + 1}"),
                "concept": str(q.get("concept") or "").strip()[:100],
                "review_s": _clamp_ts(q.get("review_s", q.get("trigger_s", 0)), dur),
                "prompt": prompt[:500],
                "options": opts,
                "answer_idx": ans,
                "explanation": str(q.get("explanation") or "").strip()[:600],
            }
            if is_checkpoint:
                trig = _clamp_ts(q.get("trigger_s", item["review_s"]), dur)
                if dur > 30:
                    trig = max(20.0, min(dur - 5.0, trig))
                item["trigger_s"] = trig
            out.append(item)
        if is_checkpoint:
            out.sort(key=lambda x: x["trigger_s"])
            # Ensure checkpoints are at least 60s apart so user isn't bombarded
            spaced = []
            for cp in out:
                if not spaced or (cp["trigger_s"] - spaced[-1]["trigger_s"]) >= 60.0:
                    spaced.append(cp)
            return spaced[:8]
        return out[:8]

    checkpoints = _clean_mcq_list(raw.get("checkpoints"), "cp", is_checkpoint=True)
    quiz_raw = raw.get("quiz") or {}
    if isinstance(quiz_raw, list):
        mcq = _clean_mcq_list(quiz_raw, "q")
        free = []
    else:
        mcq = _clean_mcq_list(quiz_raw.get("mcq"), "q")
        free = []
        for i, f in enumerate(quiz_raw.get("free_response") or []):
            if not isinstance(f, dict) or not (f.get("prompt") or "").strip():
                continue
            free.append({
                "id": str(f.get("id") or f"fr{i + 1}"),
                "concept": str(f.get("concept") or "").strip()[:100],
                "review_s": _clamp_ts(f.get("review_s", 0), dur),
                "prompt": str(f["prompt"]).strip()[:500],
                "rubric": [str(x).strip()[:240] for x in (f.get("rubric") or []) if str(x).strip()][:5],
                "model_answer": str(f.get("model_answer") or "").strip()[:900],
            })
        free = free[:3]

    return {
        "tldr": str(raw.get("tldr") or "").strip()[:900],
        "learning_objectives": [str(x).strip()[:220] for x in (raw.get("learning_objectives") or []) if str(x).strip()][:6],
        "prerequisites": [str(x).strip()[:200] for x in (raw.get("prerequisites") or []) if str(x).strip()][:5],
        "chapters": chapters,
        "concepts": concepts[:18],
        "checkpoints": checkpoints,
        "quiz": {"mcq": mcq, "free_response": free},
    }


def synthesize_study_guide(
    video_meta,
    transcript,
    visuals,
    settings,
    model_client,
    course_title="",
    prior_concepts=None,
    emit_cb=None,
):
    """Run hierarchical map-reduce local LLM synthesis over aligned speech + visual notes."""
    word_count = sum(len((s.get("text") or "").split()) for s in (transcript or []))
    rich_visuals = [v for v in (visuals or []) if v.get("kind") != "speaker_only" and (v.get("description") or v.get("ocr_text"))]
    if word_count < 35 and len(rich_visuals) == 0:
        return {"non_instructional": True, "reason": "Video has almost no spoken or visual instructional content."}

    dur = float(video_meta.get("duration_s") or 0)
    if dur <= 0 and transcript:
        dur = max(float(s.get("end_s", 0)) for s in transcript)
    yt_ch = video_meta.get("yt_chapters") or []

    full_timeline = build_aligned_timeline_text(transcript, visuals, 0.0, max(dur, 1e9), max_chars=26000)

    # Hierarchical Map pass for long lectures (> ~20 min or truncated timeline)
    source_material = full_timeline
    if dur > 1300 or "[window truncated" in full_timeline:
        win_s = 900.0  # 15-minute windows
        windows = []
        t = 0.0
        while t < dur:
            hi = min(dur, t + win_s)
            txt = build_aligned_timeline_text(transcript, visuals, t, hi, max_chars=12000)
            if txt.strip():
                windows.append((t, hi, txt))
            t = hi

        mapped = []
        for i, (w0, w1, wtxt) in enumerate(windows):
            if emit_cb:
                emit_cb("synthesizing", f"Summarizing lecture part {i + 1} of {len(windows)} ({fmt_ts(w0)}–{fmt_ts(w1)})…", (i + 0.3) / (len(windows) + 1))
            mp = (
                f"Course: {course_title}\nLecture: {video_meta.get('title')}\n"
                f"Segment: {fmt_ts(w0)} ({int(w0)}s) to {fmt_ts(w1)} ({int(w1)}s)\n\n"
                f"Aligned Speech & Visual Notes:\n{wtxt}\n\n"
                "Extract structured notes for this segment as JSON:\n"
                '{"section_title": "...", "start_s": <num>, "end_s": <num>, "summary": "2-4 sentences", '
                '"visual_highlights": ["formulas/diagrams/code shown"], '
                '"concepts": [{"name": "...", "summary": "...", "timestamp_s": <num>, "formula_or_code": ""}], '
                '"candidate_checkpoint": {"trigger_s": <num near end>, "review_s": <num>, "concept": "...", '
                '"prompt": "conceptual question testing understanding", "options": ["A","B","C","D"], "answer_idx": 0, "explanation": "..."}}'
            )
            res = model_client.chat_json(
                "llm",
                settings,
                [
                    {"role": "system", "content": "You are an expert technical educator creating concise, accurate lecture notes. Return ONLY valid JSON."},
                    {"role": "user", "content": mp},
                ],
                temperature=0.15,
                max_tokens=1800,
            )
            mapped.append(res)
        source_material = "Windowed Lecture Summaries:\n" + json.dumps(mapped, indent=1)[:22000]

    if emit_cb:
        emit_cb("synthesizing", "Synthesizing chapters, main concepts, checkpoints, and mastery quiz…", 0.85)

    yt_ch_hint = (
        "\nCreator YouTube Chapters (use or refine these boundaries):\n"
        + "\n".join(f"- {fmt_ts(c.get('start_time', c.get('start_s', 0)))}: {c.get('title')}" for c in yt_ch[:25])
        if yt_ch else ""
    )
    prior_hint = (
        f"\nConcepts already introduced in earlier lectures of this course: {', '.join(prior_concepts[:25])}"
        if prior_concepts else ""
    )

    reduce_prompt = (
        f"Course: {course_title}\n"
        f"Lecture Title: {video_meta.get('title')}\n"
        f"Duration: {int(dur)} seconds ({fmt_ts(dur)}){yt_ch_hint}{prior_hint}\n\n"
        f"{source_material}\n\n"
        "Create a complete, grounded study guide for this lecture. Return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "tldr": "3-sentence overview of what this lecture teaches and why it matters",\n'
        '  "learning_objectives": ["3-5 concrete things the student will understand after watching"],\n'
        '  "prerequisites": ["0-3 concepts helpful before watching"],\n'
        '  "chapters": [\n'
        '    {"id": "ch1", "title": "...", "start_s": 0, "end_s": 300, "summary": "2-3 sentences", "visual_highlights": ["key slide/equation/code"]}\n'
        '  ],\n'
        '  "concepts": [\n'
        '    {"name": "Concept Name", "summary": "clear 1-2 sentence explanation", "first_seen_s": 120, "timestamps": [120, 480], "formula_or_code": "optional formula or snippet"}\n'
        '  ],\n'
        '  "checkpoints": [\n'
        '    {"id": "cp1", "trigger_s": 300, "review_s": 210, "concept": "...", "prompt": "Pause & Check conceptual question at a chapter boundary", "options": ["...", "...", "...", "..."], "answer_idx": 1, "explanation": "why right & why distractors miss"}\n'
        '  ],\n'
        '  "quiz": {\n'
        '    "mcq": [\n'
        '      {"id": "q1", "concept": "...", "review_s": 420, "prompt": "deeper end-of-video conceptual question", "options": ["...", "...", "...", "..."], "answer_idx": 2, "explanation": "..."}\n'
        '    ],\n'
        '    "free_response": [\n'
        '      {"id": "fr1", "concept": "...", "review_s": 500, "prompt": "Explain in your own words: ...", "rubric": ["key point 1", "key point 2", "key point 3"], "model_answer": "concise ideal 3-sentence answer"}\n'
        '    ]\n'
        '  }\n'
        "}\n"
        "Strict quality rules:\n"
        "- All timestamps (`start_s`, `end_s`, `first_seen_s`, `trigger_s`, `review_s`) MUST be numbers in seconds within [0, duration].\n"
        "- Generate 3–8 semantic chapters covering the lecture cleanly.\n"
        "- Generate 4–12 main concepts taught in this lecture.\n"
        "- Generate 2–5 in-video `checkpoints` placed at natural concept/chapter boundaries (spaced >= 3 minutes apart when duration allows).\n"
        "- Generate 4–6 end-of-video `mcq` questions testing real understanding (not trivial quote memorization!) plus 1–2 `free_response` Feynman questions.\n"
        "- Ground every question and timestamp strictly in the lecture content above."
    )

    raw = model_client.chat_json(
        "llm",
        settings,
        [
            {"role": "system", "content": "You are a rigorous engineering professor designing interactive study guides and conceptual quizzes. Return ONLY valid JSON."},
            {"role": "user", "content": reduce_prompt},
        ],
        temperature=0.2,
        max_tokens=4096,
        timeout=300,
    )
    return _normalize_study_guide(raw, dur, yt_chapters=yt_ch)
