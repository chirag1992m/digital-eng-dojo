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

### Planned routes
Future routes will apply the same *watch → build → predict → benchmark → debug* loop to **distributed computing**, **data
structures & algorithms (DSA)**, **operating systems**, and **system design**.

## Layout

- `missions/<id>/`: `mission.py` (text), `starter.py`, `solution.py`, `tests.py`, `experiment.py`
- `workspace/`: your files, progress, saved experiment runs (`runs/`), and downloads. Delete `<id>.py` or use Start over to reset a mission.
- `lab/`: the small GPT host, training loop and data (`lab/beyond.py` for act 6, `lab/race.py` for the race). `web/`: the page.
- `web/explain.js`: the animation engine. `web/lessons-*.js`: one animated lesson per mission.
- `tools/check_lessons.mjs`: for authors. Every lesson must compute and draw for all settings, and match the code it highlights.
- `tools/check.py`: for authors. Starters must fail, solutions must pass, experiments must answer every prediction.
- `tools/build_snapshots.py`: for authors. Captures reference GPU run snapshots into `data/snapshots.json` for Curriculum mode.
- `tools/build_data.py <clones> <slugs.txt>`: rebuilds the code excerpts and the gallery data.

Code references in Acts 1–5 come from Sebastian Raschka's repositories. His repositories do not cover act 6 or some newer
missions, which link to the papers and public code instead. See `THIRD_PARTY.md` and `LICENSE`.
