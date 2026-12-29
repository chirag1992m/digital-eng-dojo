# Digital Eng Dojo

A local, hands-on engineering lab and animated curriculum. For every topic you watch the internals animate step by step,
write the missing implementation from scratch, commit to predictions, and run a real experiment or benchmark on your own
machine to settle it. Incident missions hand you realistic broken code to diagnose from real metrics and curves, then fix.

    uv run serve.py

Then open http://127.0.0.1:8765. The server listens on this machine only. It runs the Python you write, with your user's rights.

There are two modes, with a switch at the top of every page:

- **Game:** write the code, pass the tests, predict, run, and compare ablation knobs across saved runs. Incident missions let
  you run the broken file first, inspect the curves, then commit your diagnosis. This is the scored part.
- **Curriculum:** the same topics as interactive animated lessons. Each plays the computation step by step with real numbers
  next to the finished code (or hidden in no-spoiler mode when opened from an unfinished game mission). Click any mapped code
  line to jump straight to its step, test your intuition with ungraded pause-and-check prompts, and run the real experiment or
  view a sample GPU run. Nothing in this mode changes the game score.

## Preview

### Interactive Curriculum Mode
Step through real computations next to synced PyTorch code (or hide the code for spoiler-free intuition), manipulate live controls, click any mapped code line to jump to its step, and test yourself with ungraded pause-and-check prompts.

![Interactive Curriculum Mode — RoPE animated clocks next to highlighted PyTorch code](docs/curriculum.png)

### Game Mode: Build, Predict, and Ablate on Your GPU
Write the missing implementation, pass tensor tests, commit to quantitative predictions, and run real experiments on your own machine—comparing ablation knobs across saved runs.

![Game Mode — Gated Attention and NoPE predictions, metrics, and RTX 3090 training curves](docs/ablation.png)

### Debugging Incidents
Every act includes a realistic incident with silent bugs that crash nothing: run the broken code first, read the diagnostic curves, commit to a root cause, then fix the file.

![Debugging Incident — Tabular label leakage showing 100% offline vs 51% production accuracy](docs/incident.png)

## Routes

### Route 1: Modern ML & LLMs (6 acts, 36 missions)
The first five acts cover language models—from BPE and GPT-2 through Llama 3, Qwen3, MLA, MoE, Gated DeltaNet, Muon, Gated
Attention & NoPE, Multi-Token Prediction, LoRA, DPO, GRPO, distillation, sampling, speculative decoding, quantisation, and
the 40-second architecture race. The sixth act, "Beyond text", covers images (ViT), vision-language models, time series,
tables (TabPFN), 3D point clouds and weather forecasting. Every act includes a realistic debugging incident mission.

### Route 2: Statistics & Probability (6 acts, 36 missions)
A pure Python & NumPy route (no SciPy required, runs in seconds on CPU) with real public data in every experiment, inspired by Wasserman's *All of Statistics*,
Blitzstein & Hwang's *Introduction to Probability*, Casella & Berger, McElreath's *Statistical Rethinking*, Gelman's
*BDA3*, Efron & Hastie's *Computer Age Statistical Inference*, Kohavi's *Trustworthy Online Controlled Experiments*,
Hernán & Robins, Hyndman's *FPP3*, and classic engineering/stats blogs (Seeing Theory, Chris Olah, Evan Miller, Michael
Betancourt, David Robinson, Matheus Facure, Bzarg, Lil'Log). Covers probability, Bayes & log-odds, robust streaming moments,
CLT & concentration bounds, entropy/KL/MI, copulas & tail dependence, MLE & Fisher information, bootstrap & jackknife,
KDE, James-Stein & empirical Bayes, EM for GMMs, Welch/permutation/Mann-Whitney tests & Type M/S errors, chi-square & SRM,
FWER/FDR (Holm & Benjamini-Hochberg), sequential testing & mSPRT, CUPED variance reduction, conjugate Bayes,
Metropolis-Hastings & split-R̂, Hamiltonian Monte Carlo, hierarchical Eight Schools, mean-field VI, OLS leverage & HC3
sandwich SEs, IRLS for GLMs, DAGs/IPW/Doubly Robust AIPW, Difference-in-Differences & 2SLS IV, Kaplan-Meier & Cox survival,
Markov mixing times, ACF/PACF/AR(p), Kalman filter & RTS smoother, CUSUM & BOCPD, and UCB1/Thompson bandits—with a
realistic debugging incident in every act.

### Route 3: Classical Machine Learning (6 acts, 36 missions)
A pure Python & NumPy route (no scikit-learn, runs in seconds on CPU) inspired by Hastie, Tibshirani & Friedman's *ESL*,
*ISLP*, Bishop's *PRML*, Murphy's *PML*, Rasmussen & Williams' *GPML*, Molnar's *Interpretable Machine Learning*, Google's
*ML Crash Course* and *Rules of ML*, Distill, explained.ai, MLU-Explain, and Chip Huyen. Covers gradient descent & conditioning,
Ridge/Lasso/Elastic Net, logistic & softmax, LDA/QDA/Naive Bayes, splines & feature crosses, bias-variance & double descent,
nested & group cross-validation, ROC/PR/MCC, calibration, cost-sensitive learning, CART & pruning, Random Forests, AdaBoost,
gradient boosting & XGBoost, k-NN & the curse of dimensionality, linear & kernel SVMs, Random Fourier Features, Gaussian
processes, k-Means++, DBSCAN/Ward/spectral clustering, PCA & whitening, MDS & t-SNE, NMF & matrix factorization, permutation &
Shapley importance, Isolation Forest & LOF, stacking, NDCG & LambdaRank, and drift detection, with a realistic debugging
incident in every act.

Every experiment includes **real public data**, shipped with the route (1.7 MB): breast cancer diagnoses, Portuguese wines,
handwritten digits, Parkinson's voice recordings, Washington DC bike rentals, Taiwanese company bankruptcies, and restaurant
ratings. Many missions pair it with simulated data, where the true answer is known and one factor can be varied at a time.

### Make Your Own Route (YouTube Course Playlists)
Turn any verified YouTube course playlist into a local, interactive course route right from the homepage (**+ Make your own route**):

    uv sync --extra video
    uv run python tools/setup_models.py          # downloads local GGUF + mmproj + Whisper for your GPU & writes settings.json
    uv run serve.py

Use `uv run python tools/setup_models.py --list` to inspect the hardware-tiered presets (`compact` / `balanced` / `pro`) or `--status` to check readiness. Models are never tracked in git: `setup_models.py` downloads GGUF/`mmproj`/Whisper weights into your model directory if you set one (see [Model directory](#model-directory)), else your Hugging Face cache (`HF_HUB_CACHE`, by default `~/.cache/huggingface/hub`), or a custom folder via `--dir <path>`, and writes the resolved paths to `workspace/custom_routes/settings.json`. You can also skip `setup_models.py` and point **Local models** at an existing `Ollama` / `vLLM` / `llama-server` endpoint or an `--hf-repo` (cached by `llama-server` in `~/.cache/llama.cpp` on first use).

- **Course Verification Gate**: validates the playlist is a genuine multi-lecture educational course (blocking random videos, Shorts, music playlists, and vlogs, while auto-flagging trailers/promos before downloading anything).
- **Sequential Local Multimodal Processing (Zero Video Retention)**: downloads one video at a time to `workspace/custom_routes/<route_id>/.tmp/<video_id>/`, transcribes via Smart Hybrid ASR (creator manual captions when available, otherwise isolated local `faster-whisper`), analyzes deduplicated scene-change keyframes with a local Vision-Language Model, synthesizes chapters/concepts/checkpoints/quizzes with a local LLM (managed `llama-server` auto-start/stop or external Ollama/vLLM/OpenAI-compatible server), indexes into local SQLite FTS5, and immediately deletes `.tmp/<video_id>/` (raw video/audio).
- **Interactive Embedded YouTube Player**: tracks merged watched intervals, exact resume timestamps, timestamped bookmarks, inline **Pause & Check** checkpoints (with auto-pause toggle), grounded **Ask the Video / Ask the Course** chat with clickable `[MM:SS]` citations, and end-of-video **Mastery Quizzes** (MCQs + local-LLM-graded Feynman free-response checks).
- **Local-First & Portable**: all generated metadata lives under gitignored `workspace/custom_routes/` (processed once, reused forever), supports **Sync playlist**, **Re-synthesize notes** (without re-downloading), and **Export / Import** lightweight metadata bundles.

### Planned routes
Future routes will apply the same *watch → build → predict → benchmark → debug* loop to **distributed computing**, **data
structures & algorithms (DSA)**, **operating systems**, and **system design**.

## Model directory

Model weights are downloaded to `workspace/cache/` by default. To keep them elsewhere, copy `dojo.example.toml` to `dojo.toml`
(git-ignored) and set `models_dir`, or set the `DOJO_MODELS_DIR` environment variable, which takes priority. Each model is stored
as `<org>--<name>/`, for example `Qwen--Qwen3-0.6B-Base/`. Datasets and checkpoints trained by the experiments stay in
`workspace/cache/`.

## Layout

The game/curriculum engine and progress store are route-agnostic and live outside any individual route, so new routes drop in
under `routes/<id>/` without touching the server or frontend:

- `engine/`: route-agnostic core (`routes.py` discovery registry, `progress.py` scoring/workspace/curriculum state, `runner.py`
  job & warm-worker pool, `worker.py` universal test/experiment runner, `harness.py` runtime-agnostic `Lab` & metrics) plus
  `engine/video_course/` (YouTube course verification gate, managed `llama-server` coordinator, sequential multimodal ingestion,
  SQLite FTS5 store, and timestamp-aware Q&A / quiz grader).
- `serve.py`: thin local HTTP/SSE server wired to `engine/`.
- `routes/<id>/`: self-contained route plugin:
  - `route.py`: `ROUTE` metadata (id, title, acts, ranks, concept names, runtime profile `"torch"` or `"python"`, lesson bundles).
  - `missions/<mid>/`: `mission.py` (text), `starter.py`, `solution.py`, `tests.py`, `experiment.py`
  - `lessons/*.js`: animated lesson bundles loaded on demand for that route.
  - `data/`: optional `refs.json`, `gallery.json`, `snapshots.json`.
  - `lab/`: route-specific helper libraries (e.g. `routes/ml_llm/lab/` for GPT host, training loop, Act 6, and race helpers).
- `web/`: route hub homepage (`#`), game & curriculum views (`app.js`), custom YouTube course dojo (`course.js`), animation engine (`explain.js`), charts (`charts.js`).
- `workspace/`: your files, progress (`progress.json`, `curriculum.json`), saved experiment runs (`runs/`), custom YouTube course metadata & settings (`custom_routes/`), and downloads.
  Delete `<id>.py` or use **Start over** to reset a mission, or use **Reset progress** on a route's Curriculum page to clear
  watched lessons.
- `tools/setup_models.py`: downloads recommended local GGUF/`mmproj`/Whisper models into `models_dir`, else the Hugging Face cache (or `--dir`) and writes `workspace/custom_routes/settings.json`.
- `tools/check_video_course.py`: automated verification suite for YouTube course routes (verification gate, ingestion cleanup, Q&A, quizzes, sync, export/import, and model presets).
- `tools/check_lessons.mjs`: for authors. Checks every route's lessons compute and draw for all settings and match highlighted code.
- `tools/check.py`: for authors. Verifies starters fail, solutions pass, and experiments answer every prediction (supports `--route <id>`).
- `tools/build_snapshots.py`: for authors. Captures reference run snapshots into `routes/<id>/data/snapshots.json`.
- `tools/build_real_data.py`: rebuilds `routes/classical_ml/data/real.npz` from the original UCI archives.
- `tools/build_data.py <clones> <slugs.txt>`: rebuilds `routes/ml_llm/data/` code excerpts and gallery data.

### Adding a new route

Create `routes/<new_id>/` with a `route.py` exporting a `ROUTE` dict (see `routes/ml_llm/route.py`), add mission directories
under `routes/<new_id>/missions/`, and add any animated lesson bundles under `routes/<new_id>/lessons/`. Pure-Python routes
(`"runtime": "python"`) run without importing PyTorch. On restart, the new route automatically appears as a card on the homepage.

Code references in Acts 1–5 come from Sebastian Raschka's repositories. His repositories do not cover act 6 or some newer
missions, which link to the papers and public code instead. See `THIRD_PARTY.md` and `LICENSE`.
