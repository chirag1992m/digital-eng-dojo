"""Author check. Starter must fail its tests, solution must pass, and the experiment must run and answer every prediction.
    python tools/check.py            all missions
    python tools/check.py b4_gqa -x  one mission, tests only"""
import json, pathlib, subprocess, sys, tempfile, os, shutil, time
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def job(ws, **spec):
    r = subprocess.run([sys.executable, "-m", "lab.worker"], input=json.dumps(spec) + "\n", text=True, capture_output=True, cwd=ROOT, env={**os.environ, "ABLATION_WORKSPACE": ws})
    ev = [json.loads(l) for l in r.stdout.splitlines()]
    if r.returncode or r.stderr.strip():
        print(r.stderr[-1500:])
    return ev


ids = [a for a in sys.argv[1:] if not a.startswith("-")] or sorted(p.parent.name for p in (ROOT / "missions").glob("*/mission.py"))
bad = 0
for mid in ids:
    ns = {}
    exec((ROOT / "missions" / mid / "mission.py").read_text(), ns)
    M = ns["META"]
    with tempfile.TemporaryDirectory() as ws:
        shutil.copy(ROOT / "missions" / mid / "starter.py", f"{ws}/{mid}.py")
        a = [e for e in job(ws, id=mid, kind="test") if e["t"] in ("test", "error")]
        b = [e for e in job(ws, id=mid, kind="test", reference=True) if e["t"] in ("test", "error")]
        sf = any(not e.get("ok") for e in a)
        so = bool(b) and all(e.get("ok") for e in b)
        print(f"{mid}: starter fails {sum(not e.get('ok') for e in a)}/{len(a)}, solution passes {sum(bool(e.get('ok')) for e in b)}/{len(b)}")
        for e in b:
            if not e.get("ok"):
                print("   ", e)
        bad += not (sf and so)
        if "-x" in sys.argv:
            continue
        t = time.time()
        ev = job(ws, id=mid, kind="experiment", reference=True, knobs={k["id"]: k["default"] for k in M.get("knobs", [])})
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
