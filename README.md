# LLM Ablation

A local lab for people who already know some ML. In each mission you write the missing PyTorch code, commit to predictions,
and then run a real experiment on your own GPU with your code. Incident missions hand you broken code to debug.

    uv run serve.py

Then open http://127.0.0.1:8765. The server listens on this machine only. It runs the Python you write, with your user's rights.

There are two modes, with a switch at the top of every page:

- **Game:** write the code, pass the tests, predict, run. This is the scored part.
- **Curriculum:** the same 31 topics as lessons. An animation plays the computation step by step with real numbers, next to
  the finished code. You can run the experiment there too. Nothing in this mode changes the game score.

There are six acts. The first five are about language models. The sixth, "Beyond text", covers images, image and text together,
time series, tables, 3D point clouds and weather.


- `missions/<id>/`: `mission.py` (text), `starter.py`, `solution.py`, `tests.py`, `experiment.py`
- `workspace/`: your files, progress and downloads. Delete `<id>.py` or use Reset to start a mission again.
- `lab/`: the small GPT host, training loop and data (`lab/beyond.py` for act 6). `web/`: the page.
- `web/explain.js`: the animation engine. `web/lessons-*.js`: one animated lesson per mission.
- `tools/check_lessons.mjs`: for authors. Every lesson must compute and draw for all settings, and match the code it highlights.
- `tools/check.py`: for authors. Starters must fail, solutions must pass, experiments must answer every prediction.
- `tools/build_data.py <clones> <slugs.txt>`: rebuilds the code excerpts and the gallery data.

Code references come from Sebastian Raschka's repositories. His repositories do not cover act 6, which links to the papers and
public code instead. See `THIRD_PARTY.md`.
