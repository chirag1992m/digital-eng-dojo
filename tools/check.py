"""Author check across all routes. Starter must fail its tests, solution must pass, and the experiment must answer every prediction.
    uv run python tools/check.py            all levels across all routes
    uv run python tools/check.py ml_llm -x  one route, tests only
    uv run python tools/check.py b4_gqa -x  one level, tests only"""
import json, os, pathlib, shutil, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.routes import RouteRegistry

REG = RouteRegistry(ROOT)


def job(ws, mid, **spec):
    route = REG.level_route(mid)
    full = {
        **spec,
        "id": mid,
        "route": route["id"],
        "runtime": route.get("runtime", "python"),
        "route_dir": str(REG.route_dir(route["id"])),
        "level_dir": str(REG.level_dir(mid)),
    }
    r = subprocess.run(
        [sys.executable, "-m", "engine.worker", full["runtime"]],
        input=json.dumps(full) + "\n",
        text=True, capture_output=True, cwd=ROOT,
        env={**os.environ, "DOJO_WORKSPACE": ws, "ABLATION_WORKSPACE": ws},
    )
    ev = [json.loads(l) for l in r.stdout.splitlines()]
    if r.returncode or r.stderr.strip():
        print(r.stderr[-1500:])
    return ev


args = [a for a in sys.argv[1:] if not a.startswith("-")]
if not args:
    ids = [m["id"] for m in REG.levels()]
else:
    ids = []
    for a in args:
        if REG.has_route(a):
            ids.extend(m["id"] for m in REG.levels(a))
        else:
            ids.append(a)

bad = 0
for mid in ids:
    M = REG.level(mid)
    ldir = REG.level_dir(mid)
    with tempfile.TemporaryDirectory() as ws:
        shutil.copy(ldir / "starter.py", f"{ws}/{mid}.py")
        a = [e for e in job(ws, mid, kind="test") if e["t"] in ("test", "error")]
        b = [e for e in job(ws, mid, kind="test", reference=True) if e["t"] in ("test", "error")]
        sf = any(not e.get("ok") for e in a)
        so = bool(b) and all(e.get("ok") for e in b)
        print(f"{M['route']}/{mid}: starter fails {sum(not e.get('ok') for e in a)}/{len(a)}, solution passes {sum(bool(e.get('ok')) for e in b)}/{len(b)}")
        for e in b:
            if not e.get("ok"):
                print("   ", e)
        bad += not (sf and so)
        if "-x" in sys.argv:
            continue
        t = time.time()
        ev = job(ws, mid, kind="experiment", reference=True, knobs={k["id"]: k["default"] for k in M.get("knobs", [])})
        ans = {e["pred"]: e["value"] for e in ev if e["t"] == "answer"}
        for e in ev:
            if e["t"] in ("metric", "goal", "error"):
                print("   ", {k: v for k, v in e.items() if k != "t" and v not in ("", None)})
        want = {p["id"] for p in M.get("predict", [])}
        ok = set(ans) == want and any(e["t"] == "experiment_done" for e in ev)
        if M.get("goal"):
            ok &= any(e["t"] == "goal" and e["ok"] for e in ev)
        print(f"    answers {ans}  {time.time() - t:.0f}s  {'ok' if ok else 'PROBLEM'}")
        bad += not ok
print("all good" if not bad else f"{bad} problems")
sys.exit(bool(bad))
