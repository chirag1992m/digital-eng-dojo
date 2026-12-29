# Design: "Make Your Own Route" — YouTube Playlist Course Builder

Transform any verified YouTube course playlist into a first-class, interactive **Video Course Route** inside **Digital Eng Dojo** — powered entirely by local models, streaming videos via the official YouTube embed (zero raw video retained on disk), and persisting all generated study metadata and progress locally so every lecture is processed only once.

---

## 1. Goals & How It Solves the 3 Core Pain Points

| Pain Point on Raw YouTube | How Digital Eng Dojo Solves It |
|---|---|
| **1. Progress isn't reliably tracked** | Embedded YouTube IFrame Player API tracks **merged watched intervals** (actual % watched, not just max timestamp), auto-resumes at your exact second, saves playback speed & timestamped personal bookmarks/notes, and surfaces a *"Continue Lecture N at MM:SS"* banner on the Course Roadmap and Route Hub. |
| **2. Can't easily ask questions to the video** | Pre-computed **Main Concepts**, **Chapter Summaries**, and **Slide/Equation/Code Notes** answer *"What are the main concepts?"* instantly. A local-LLM **Ask the Video** chat knows your **current playback timestamp** (both speech + what's on screen right now), supports **Up to now (spoiler-free)**, **Full video**, and **Whole course** scopes, and streams answers with **clickable `[MM:SS]` / `[V# MM:SS]` timestamp citations** that seek or jump straight to that moment. |
| **3. No quizzes during or after the video** | **In-Video Pause & Check**: concept-boundary checkpoints on the timeline strip with a saved *"Auto-pause checkpoints"* toggle (reusing the Dojo's `.check` UX). **End-of-Video Mastery Quiz**: conceptual MCQs + local-LLM-graded *"Explain it back"* (Feynman) prompts, where missed answers jump straight to the `[MM:SS]` timestamp that taught the concept, plus on-demand extra practice question generation. |

---

## 2. How It Fits Into `digital-eng-dojo`

Digital Eng Dojo uses a route-agnostic multi-route architecture (`engine/`, `routes/<id>/`, `serve.py`, `web/`, and gitignored `workspace/`). Custom YouTube courses integrate cleanly without modifying existing code-lab routes (`routes/ml_llm/`):

- **First-class route kind**: Built-in code-lab routes are `kind: "lab"` (Game + animated Curriculum). User-generated playlist routes are `kind: "video_course"` and live under gitignored `workspace/custom_routes/<route_id>/`, keeping git history clean.
- **Route Hub (`#`)**: Custom YouTube course cards appear alongside built-in routes with watch %, quiz mastery, rank, and resume button — plus a **`+ Make your own route`** wizard, **Import bundle**, and **Local models** settings modal.
- **Same zero-build stack**: Pure Python stdlib HTTP/SSE server (`serve.py`) + modular `engine/video_course/` backend + Vanilla JS (`web/course.js`, matching `charts.js` and `explain.js`) reusing existing light/dark CSS tokens and components (`.layer`, `.bar`, `.check`, `.tabs`, `.badge`).
- **Hot discovery**: Creating, importing, syncing, or deleting a custom route immediately updates the UI with no server restart.

---

## 3. System Architecture & Sequential Processing Pipeline

```mermaid
flowchart LR
    U["YouTube Playlist URL"] --> D["Stage 0: Playlist Discovery (yt-dlp --flat-playlist)"]
    D --> V{"Stage 0.5: Course Verification Gate (Heuristics + Local LLM Judge)"}
    V -- "Rejected (Music / Vlogs / Random / Single Video)" --> X["Block Creation & Explain Why"]
    V -- "Verified Course (or Confirmed Borderline Series)" --> R["Create Route Skeleton (route.json)"]
    R --> Q["Sequential Video Queue (1 video at a time + polite pacing)"]

    subgraph Ephemeral ["Ephemeral Scratch (.tmp/video_id/ - always deleted in finally:)"]
        DL["Download Single Video (yt-dlp + JS solver + bundled ffmpeg)"] --> FF["Extract 16kHz WAV + Scene-Change Keyframes (ffmpeg -fps_mode vfr)"]
        FF --> ASR["Smart Hybrid ASR (Manual YT Captions else isolated faster-whisper)"]
        FF --> VLM["Local Vision Model (dHash-Deduped Keyframes -> Slide/Code/Diagram Notes)"]
    end

    Q --> DL
    ASR --> ALIGN["Timestamp Alignment (Speech + Visual Timeline)"]
    VLM --> ALIGN
    ALIGN --> LLM["Local Overall LLM (Hierarchical Map-Reduce Synthesis -> JSON)"]
    LLM --> SAVE["Persist Local Metadata (study_guide.json + SQLite FTS5 Index)"]
    SAVE --> CLEAN["Delete .tmp/video_id/ (Zero Video Retained)"]
    CLEAN --> Q
```

### Stage-by-Stage Breakdown

#### Stage 0 — Instant Playlist Discovery (`engine/video_course/verify.py`, zero video downloads)
- Validates the URL is a real YouTube playlist (hard-rejects bare single-video URLs, YouTube Shorts, non-YouTube URLs, and auto-generated Mix/Radio/Watch-Later playlists such as `list=RD...`, `WL`, `LL`, `LM`, `FL`).
- Runs `yt-dlp --flat-playlist` to fetch playlist title, channel(s), description, ordered video IDs, titles, durations, and thumbnails, plus a polite jittered (`1.2–2.2s` spaced) metadata-only sample (`download=False`) on up to 3 representative videos to inspect YouTube categories and descriptions.

#### Stage 0.5 — Two-Layer Course Verification Gate (`engine/video_course/verify.py`)
Enforced server-side on both `/preview` and route creation (`/api/custom-routes`) **before any video is downloaded**:
1. **Layer 1 — Fast Deterministic Heuristics (instant, zero GPU)**:
   - Requires at least 2 playable videos; rejects Shorts-dominated playlists (`>= 60%` under 75s), very brief non-educational lists (`< 8 min` total without educational metadata), and pure non-educational categories (`Music`, `Gaming`, `Comedy`, `Sports`, `Pets & Animals`, `Autos & Vehicles`) without educational signals.
   - Extracts structural signals (single-channel ratio, sequential lecture/lesson numbering ratio, duration stats) and auto-flags obvious trailers/promos (`< 180s` matching trailer/teaser/promo patterns) as `suggested_exclusions`.
2. **Layer 2 — Local LLM Course Classifier (structured JSON)**:
   - Evaluates playlist metadata, video sequence, and sampled categories/descriptions to return `verdict` (`verified_course` | `borderline_learning` | `rejected`), `classification`, `subject_domain`, `coherence_score` (0–100), `pedagogical_signals[]`, `red_flags[]`, `reason`, `suggested_exclusions[]`, and `suggested_acts[]` (auto-grouping videos into sequential Modules/Acts).
   - If the local LLM is unconfigured/unreachable, returns `needs_llm` (`can_create: false`) rather than silently bypassing verification.
3. **Enforcement**:
   - **`verified_course`**: Green badge; ready to create immediately (detected trailers start unchecked).
   - **`borderline_learning`** (e.g., curated technical conference talk series): Amber warning requiring explicit user confirmation checkbox (or hard-blocked when `strict_verification` is enabled in Settings).
   - **`rejected`**: Hard-blocked with explanation and red flags; zero videos downloaded.
   - **Per-video ingestion guard**: Even within an approved course, videos with minimal speech (`< 35` words) and zero non-speaker visual frames are marked `skipped_non_instructional` instead of hallucinating a quiz.

#### Stage 1 — Polite Ephemeral Single-Video Download & Extraction (`engine/video_course/ingest.py`)
- Downloads **one video at a time** into `workspace/custom_routes/<route_id>/.tmp/<video_id>/` inside a `try / finally` block that **always** deletes `.tmp/<video_id>/` on success, failure, or cancellation (plus startup orphan cleanup in `CustomRouteStore.cleanup_orphaned_tmp()`).
- **YouTube Politeness & Resilience**:
  - Passes bundled `imageio-ffmpeg` (or system `ffmpeg`) via `ffmpeg_location` so split DASH `bestvideo+bestaudio` merges work without requiring a system `ffmpeg` install.
  - Auto-detects an installed JS runtime (`deno` / `node` / `bun`) via `ytdlp_js_opts()` and enables `remote_components: ['ejs:github']` so `yt-dlp` solves YouTube's JS `n`-challenge (preventing HTTP 403 Forbidden), with an automatic fallback to progressive single-stream MP4 if a split stream still yields 403.
  - Built-in `yt-dlp` pacing (`sleep_interval_requests: 1.5`, jittered `sleep_interval: 3..8s`, `sleep_interval_subtitles: 4s`, `concurrent_fragment_downloads: 1`, exponential HTTP retry sleep) + interruptible jittered inter-video delay (default `8s` ±30%).
  - **Single-request fast path**: When subtitles aren't needed (or during cooldown), downloads video + duration + chapters in one `yt-dlp` call instead of probing twice.
  - **15-minute Subtitle 429 Cooldown circuit-breaker**: If YouTube rate-limits `/api/timedtext` with HTTP 429, subsequent lectures skip the subtitle endpoint for 15 minutes and transcribe locally with `faster-whisper`.
  - **Adaptive Exponential Backoff on HTTP 429**: On media/metadata 429s, automatically backs off (~30s → ~90s → ~270s with jitter, capped at 300s) and auto-retries up to 2 times (interruptible on pause/cancel).

#### Stage 2 — Local Multimodal Analysis (Audio + Vision)
- **Smart Hybrid Audio Transcription (`engine/video_course/asr.py`)**:
  - **Smart Hybrid (default)**: Uses creator-written manual YouTube VTT captions when present (instant, zero GPU!). Otherwise extracts 16 kHz mono PCM WAV via `ffmpeg` and runs local **`faster-whisper`** in an isolated short-lived subprocess via `uv run --no-project --with faster-whisper`.
  - *Implementation note*: Running `faster-whisper` via isolated `uv` avoids the dependency conflict between `digital-eng-dojo`'s `tokenizers>=1.0` (needed by `b6_qwen3` `Tokenizer.compile()`) and `faster-whisper`'s `tokenizers<1` constraint, AND guarantees 100% GPU VRAM reclamation on subprocess exit.
  - *Implementation note*: The ASR subprocess reads the 16 kHz PCM WAV directly via Python stdlib `wave` + `numpy` into a `float32` array passed to `model.transcribe(audio, ...)`, avoiding PyAV >= 19's removal of `metadata_errors` in `faster-whisper`'s internal `decode_audio()`.
  - Also supports *Always `faster-whisper`*, *External OpenAI `/v1/audio/transcriptions`*, and *YouTube Captions Only* (with automatic local Whisper fallback if YouTube 429-blocks captions).
- **Scene-Change Keyframes, `dHash` Deduplication & VLM (`engine/video_course/keyframes.py`)**:
  - Extracts scene-change + periodic keyframes via `ffmpeg` using `-fps_mode vfr` (compatible with FFmpeg 5.1–9+, with automatic `-vsync vfr` fallback for older FFmpeg 4.x) and parses exact `pts_time` from `showinfo`.
  - Computes 64-bit perceptual `dHash` via Pillow + numpy to drop repeated speaker/slide cuts (Hamming distance `<= 5` against recent frames) and caps frame count evenly.
  - Sends unique keyframes to the local Vision slot; `speaker_only` frames are skipped cheaply while slides, code, diagrams, equations, whiteboards, and demos yield structured OCR/code/math notes.
  - Text-only metadata by default; optional per-route toggle saves tiny compressed WebP previews (`~10–18 KB` each, `~0.5 MB/lecture`) under `videos/<vid>/thumbs/`.

#### Stage 3 — Multimodal Alignment & Hierarchical Local LLM Synthesis (`engine/video_course/synthesize.py`)
- Merges speech segments + non-speaker visual annotations + creator YouTube chapters into a chronological **Aligned Timeline**.
- Uses **Hierarchical Map-Reduce** for long lectures (`> ~20 min` or context-truncated timelines): 15-minute Map windows feed a Reduce pass producing validated structured JSON (`study_guide.json`):
  - `tldr`, `learning_objectives[]`, `prerequisites[]`
  - `chapters[]`: `{id, title, start_s, end_s, summary, visual_highlights[]}`
  - `concepts[]`: `{name, summary, first_seen_s, timestamps[], formula_or_code}`
  - `checkpoints[]`: concept-boundary Pause & Check MCQs (`trigger_s`, `review_s`, spaced `>= 60s` apart)
  - `quiz`: `{mcq[], free_response[]}` (conceptual MCQs + Feynman *"Explain in your own words"* prompts with rubric & model answer)
- Strips `<think>...</think>` reasoning blocks emitted by local reasoning LLMs (`providers.py`) and runs a one-shot JSON repair retry if malformed JSON is ever returned.
- **Re-synthesizable without re-downloading**: Because `transcript.json` and `visuals.json` are persisted separately, users can re-synthesize `study_guide.json` with a different LLM at zero download cost.

#### Stage 4 — Local Indexing & Guaranteed Cleanup (`engine/video_course/store.py`)
- Chunks the aligned timeline into ~75s overlapping multimodal windows (15s overlap) and indexes them into per-course `course_index.sqlite` (**SQLite FTS5** with automatic content-sync triggers + optional normalized `float32` dense embeddings scored via Reciprocal Rank Fusion).
- Immediately deletes `.tmp/<video_id>/`.

---

## 4. Local Model Strategy, Managed `llama-server` & Setup CLI

### A. Configurable Model Slots (`workspace/custom_routes/settings.json`)
1. **Overall LLM**: Managed `llama-server` (local `.gguf` + optional `--mmproj`, or `--hf-repo`) OR External OpenAI-compatible URL (`Ollama`, `vLLM`, `LM Studio`, existing `llama-server`).
2. **Vision (VLM)**: `same_as_llm` (single unified multimodal server — zero reload!), separate Managed `llama-server`, External Vision URL, or `disabled`.
3. **ASR**: `smart_hybrid`, `faster_whisper`, `openai_audio`, or `youtube_captions`.
4. **Embeddings (optional)**: `disabled` (SQLite FTS5 always active), Managed `llama-server --embedding`, or External `/v1/embeddings`.

### B. Managed `llama-server` Lifecycle (`engine/video_course/llama_manager.py`)
- **On-demand auto-start**: Spawns `llama-server --host 127.0.0.1 --port <port> --model <gguf> [--mmproj <mmproj>] --ctx-size <N> --n-gpu-layers <N> --flash-attn auto`, polls `/health`, and reference-counts active requests via `lease()`.
- **Single-GPU VRAM coordination**:
  - Unified multimodal mode shares one server across Vision, Synthesis, Q&A, and Quiz grading.
  - Split-model mode guarantees at most **one** heavy GPU `llama-server` runs at a time, cleanly stopping the previous model before loading the other.
  - Idle auto-stop daemon terminates unused managed servers after `idle_timeout_s` (default 600s).
  - Releases managed GPU `llama-server` before local GPU `faster-whisper` runs and before Dojo PyTorch Game experiments (`engine/runner.py` `on_before_gpu_job` hook).
  - Clean `atexit` + server `finally:` shutdown leaves zero orphan processes.
- **Local GGUF scanner**: Discovers `.gguf` and `mmproj*.gguf` files under `models_dir`, the Hugging Face cache (`HF_HUB_CACHE`, `~/.cache/huggingface/hub`), `~/.cache/llama.cpp`, `~/models`, and user-configured directories.

### C. Upfront Model Setup & Pre-Download CLI (`tools/setup_models.py`, `engine/video_course/model_presets.py`)
Models are **never tracked in git**. Users can either let `--hf-repo` / external servers handle models on first use, or run `uv run python tools/setup_models.py` upfront:
- Auto-detects GPU VRAM (`probe_device("torch")`) and recommends an ungated multimodal preset:
  - `compact` (~3.9 GB, 6–8 GB VRAM / CPU): `unsloth/Qwen3.5-4B-GGUF` (Q4_K_M + `mmproj-F16.gguf`) + Whisper `small`
  - `balanced` (~7.1 GB, 10–16 GB VRAM): `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF` (Q4_K_M + `mmproj-Q8_0`) + Whisper `large-v3-turbo`
  - `pro` (~17.2 GB, 20–24 GB VRAM, e.g. RTX 3090 / 4090): `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (MoE 4B active + `mmproj`) + Whisper `large-v3-turbo`
  - Optional `--with-embeddings`: `ggml-org/embeddinggemma-300m-GGUF` (~0.33 GB)
- Downloads into `models_dir` if set, else the Hugging Face cache (or `--dir <path>`), pre-warms the isolated `faster-whisper` cache, and automatically writes the resolved paths into `workspace/custom_routes/settings.json`.

---

## 5. Persistent Local Storage Schema (Process Once, Reuse Forever)

```text
~/.cache/huggingface/hub/              # (or `models_dir` / `HF_HUB_CACHE`) Downloaded local GGUF / mmproj / Whisper weights (never in git)
~/.cache/uv/                           # Isolated faster-whisper Python runtime cache

workspace/                             # Gitignored local user workspace (overrideable via DOJO_WORKSPACE)
  custom_routes/
    settings.json                      # Model slots, managed llama-server config, pacing & verification defaults
    <route_id>/                        # e.g., yt_neural_networks_a1b2c3d4
      route.json                       # Route manifest: id, kind="video_course", title, playlist_url, acts[], video_ids[], verification
      course_index.sqlite              # SQLite FTS5 + aligned chunks + optional float32 embeddings
      progress.json                    # Per-video: watched_ranges[], resume_s, playback_rate, completed, auto_pause_checkpoints, checkpoints{}, quiz{}, bookmarks[]
      videos/
        <video_id>/
          meta.json                    # Title, duration_s, channel, status, stage_detail, error, transcript_source, keyframes_count, concepts_preview[]
          transcript.json              # [{start_s, end_s, text, source}]
          visuals.json                 # [{t_s, end_s, kind, title, description, ocr_text, code_or_math, thumb_file?}]
          study_guide.json             # {tldr, learning_objectives[], prerequisites[], chapters[], concepts[], checkpoints[], quiz{mcq[], free_response[]}}
          chat.json                    # Saved per-video Ask-the-Video Q&A history
          thumbs/                      # (Optional toggle) Tiny compressed WebP slide previews (~0.5 MB/lecture)
      .tmp/                            # Strictly ephemeral single-video scratch; ALWAYS deleted in finally:
```

---

## 6. UI & User Experience Architecture

Reuses Digital Eng Dojo's CSS theme tokens ([web/style.css](../../web/style.css)) and hash router ([web/app.js](../../web/app.js)), implemented in [web/course.js](../../web/course.js):

### A. Route Hub (`#`)
- Built-in code-lab route cards + custom YouTube Course cards (showing `YouTube Course` badge, watched %, quiz avg, processed count, rank, Resume button, and Course Roadmap link).
- **Make your own route** card with **+ Add YouTube Course**, **Import bundle (.json)**, and **Local models** buttons.
- **Course Creation Wizard**: Paste playlist URL → runs Course Verification Gate → displays green Verified / amber Borderline (requires checkbox confirmation) / red Rejected / Needs Local LLM card, auto-unchecks detected trailers, lets you pick preset & optional slide thumbnails, and launches live ingestion.

### B. Course Roadmap (`#course/<rid>`)
- Header with rank, watched % & processed count, Local Models, Reset Progress, Delete Route, Light/Dark toggle.
- Action row: **Continue at MM:SS**, **Ask the course** (course-wide RAG modal with `[V# MM:SS]` jump links), **Sync playlist** (appends newly added YouTube lectures without touching processed ones), **Export bundle** (lightweight `.json` with zero video files).
- Live SSE **Processing Queue Banner** with progress bar, Pause/Resume/Start controls, and per-video **Process now** / **Retry** buttons.
- Acts/Modules sections listing each lecture as a Dojo `.layer` bar with 3-segment progress bar (watch / checkpoints / quiz).

### C. Interactive Video Dojo (`#course/<rid>/v/<vid>[?t=SEC]`)
- **Left Pane**:
  1. Official **YouTube IFrame Player** (`YT.Player`, `enablejsapi=1`), auto-resuming at `resume_s` (or `?t=`), tracking merged watched intervals every 2s while playing & visible, flushing with `keepalive: true` on leave, and displaying a clean fallback card on embed-blocked videos (`onError` 101/150).
  2. **Chapter + Watched + Checkpoint Timeline Strip**: interactive chapter segments, shaded watched intervals, playhead, and color-coded checkpoint dots.
  3. **Inline Pause & Check Card**: appears smoothly beneath the timeline when playback hits an unanswered checkpoint (auto-pausing if **Auto-pause checkpoints** is on), with instant grading, explanation, *Re-watch `[MM:SS]`*, *Ask tutor why*, and *Continue video ▶*.
  4. **Controls Bar**: live timestamp, `+ Bookmark`, `Auto-pause checkpoints` toggle, `Re-process`, `Re-synthesize notes` (zero re-download), `Prev` / `Next` lesson. Keyboard shortcuts: `Space` (play/pause), `[` / `]` (±10s), `B` (add bookmark).
  5. **TL;DR, Learning Objectives & Clickable Main Concepts**: clicking a concept expands its summary, formula/code snippet, `[MM:SS]` jump buttons, and *Ask deeper →*.
- **Right Pane (5 Tabs)**:
  1. **Ask the Video**: scope selector (`Up to now` / `Full video` / `Whole course`), starter chips, streaming markdown answers with clickable `[MM:SS]` / `[V# MM:SS]` jump pills, `Pin to notes`, and persisted history.
  2. **Quiz**: In-video checkpoints + End-of-video conceptual MCQs + **Explain it back (Feynman check)** graded locally by the LLM (score, verdict, strengths, missing nuances, reference answer, review timestamp) + **+ Generate extra practice questions**.
  3. **Chapters & Visuals**: semantic chapters, visual highlights, and extracted slide/code/equation/diagram cards (with optional WebP previews).
  4. **Transcript**: live-filtered searchable transcript highlighting the active spoken line; click any line to seek.
  5. **Notes**: timestamped personal bookmarks & pinned tutor answers.

---

## 7. Codebase Map

| File | Responsibility |
|---|---|
| [serve.py](../../serve.py) | Updated CSP for official YouTube embed & IFrame API; localhost + `X-Lab: 1` guarded `/api/custom-routes/*` REST & SSE endpoints; clean shutdown of `INGEST` & `LLAMA_MGR`. |
| [engine/runner.py](../../engine/runner.py) | `on_before_gpu_job` callback pausing ingestion and releasing managed GPU `llama-server` before PyTorch lab experiments run. |
| [engine/video_course/store.py](../../engine/video_course/store.py) | Settings, route/video persistence, watch-interval merging, bookmarks, quiz scoring, SQLite FTS5 + optional vector index, orphan `.tmp/` cleanup, playlist sync, and portable bundle export/import. |
| [engine/video_course/llama_manager.py](../../engine/video_course/llama_manager.py) | Managed `llama-server` auto-start/stop, single-GPU slot exclusivity, `lease()` ref-counting, idle auto-stop, and local GGUF/`mmproj` scanner. |
| [engine/video_course/providers.py](../../engine/video_course/providers.py) | Stdlib OpenAI-compatible LLM/VLM/Embed HTTP client (streaming SSE + `<think>` stripping + JSON repair), `find_ffmpeg()`, `ytdlp_js_opts()`, and prerequisite health checks. |
| [engine/video_course/verify.py](../../engine/video_course/verify.py) | Stage 0 YouTube playlist discovery + Stage 0.5 two-layer Course Verification Gate. |
| [engine/video_course/asr.py](../../engine/video_course/asr.py) | VTT parser, 16 kHz WAV extraction, Smart Hybrid ASR, isolated `uv` `faster-whisper` WAV→numpy runner, and OpenAI audio endpoint client. |
| [engine/video_course/keyframes.py](../../engine/video_course/keyframes.py) | FFmpeg `-fps_mode vfr` keyframe extraction, `dHash` deduplication, VLM frame analysis, and optional WebP thumbnails. |
| [engine/video_course/synthesize.py](../../engine/video_course/synthesize.py) | Aligned multimodal timeline builder, hierarchical map-reduce local LLM synthesis, and strict JSON normalizer. |
| [engine/video_course/ingest.py](../../engine/video_course/ingest.py) | `IngestionManager` sequential queue, polite YouTube pacing, 15-min subtitle 429 cooldown, exponential 429 backoff, guaranteed `.tmp/` cleanup, and live SSE event streams. |
| [engine/video_course/qa.py](../../engine/video_course/qa.py) | Timestamp-aware hybrid RAG (`stream_answer`), local-LLM Feynman free-response quiz grader (`grade_free_response`), and on-demand extra practice question generator. |
| [engine/video_course/model_presets.py](../../engine/video_course/model_presets.py) | Hardware-tiered ungated Hugging Face presets (`compact` / `balanced` / `pro`) and download/pre-warm helpers. |
| [tools/setup_models.py](../../tools/setup_models.py) | Upfront local model download & `settings.json` auto-configuration CLI (`--list`, `--status`, `--preset`, `--with-embeddings`, `--dir`). |
| [tools/check_video_course.py](../../tools/check_video_course.py) | 12 automated tests covering URL parsing, verification gate, JSON/`<think>` cleanup, watch intervals, FTS5 spoiler filtering, VTT/dHash + real `ffmpeg` keyframes, `.tmp/` cleanup & resumability, Q&A, quizzes/Feynman grading, sync/resynth/bundle export-import, presets, 429 backoff/cooldown, and live HTTP API smoke checks. |
| [web/course.js](../../web/course.js), [web/app.js](../../web/app.js), [web/index.html](../../web/index.html), [web/style.css](../../web/style.css) | Frontend Route Hub cards, Local Models modal, Verification Wizard, Course Roadmap, and Interactive Video Dojo. |
| [pyproject.toml](../../pyproject.toml) | Optional `video = ["yt-dlp>=2025.1", "Pillow>=10.0", "imageio-ffmpeg>=0.5"]` dependency group keeping core dojo lightweight and `tokenizers>=1.0` intact. |

---

## 8. Stacked Delivery Phases

Implemented as 6 cleanly stacked PRs:
1. **Phase 1 (PR #3)** — Foundation, local store, managed `llama-server`, Course Verification Gate, YouTube CSP, Route Hub wizard, Settings modal, Course Roadmap & progress-tracked YouTube player.
2. **Phase 2 (PR #4)** — Sequential local multimodal ingestion pipeline (Smart Hybrid ASR with isolated `faster-whisper`, FFmpeg `-fps_mode vfr` + `dHash` keyframes + VLM, map-reduce LLM synthesis, polite YouTube pacing + 429 backoff/cooldown + JS challenge solver, guaranteed `.tmp/` cleanup, live SSE queue, Chapters/Visuals/Transcript UI).
3. **Phase 3 (PR #5)** — Grounded timestamp-aware Ask the Video & Ask the Course Q&A with streaming SSE, spoiler-free/video/course scopes, clickable `[MM:SS]` citations, and Pin-to-Notes.
4. **Phase 4 (PR #6)** — Interactive Chapter + Watched + Checkpoint timeline strip, optional auto-pause Pause & Check cards, End-of-Video Mastery Quizzes (MCQs + LLM-graded Feynman checks), and extra practice question generation.
5. **Phase 5 (PR #7)** — Playlist Sync, zero-download Re-synthesis, portable metadata bundle Export/Import, keyboard shortcuts, and README docs.
6. **Phase 6 (PR #8)** — Hardware-tiered local model setup & pre-download CLI (`tools/setup_models.py`), exact storage directory docs, and this as-built design doc.
