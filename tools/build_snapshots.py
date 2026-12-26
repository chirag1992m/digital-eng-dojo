"""Author tool. Captures compact reference experiment snapshots into routes/<route>/data/snapshots.json
so Curriculum mode can display real benchmark/GPU curves immediately alongside the live runner.

    uv run python tools/build_snapshots.py c8_gated_nope c9_mtp ...
    uv run python tools/build_snapshots.py ml_llm     # all missing levels in a route
"""
import json, os, pathlib, shutil, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.routes import RouteRegistry

REG = RouteRegistry(ROOT)


def capture(mid):
    M = REG.level(mid)
    route = REG.level_route(mid)
    ldir = REG.level_dir(mid)
    knobs = {k["id"]: k["default"] for k in M.get("knobs", [])}
    broken = M.get("kind") == "incident"
    spec = {
        "id": mid, "route": route["id"], "runtime": route.get("runtime", "python"),
        "route_dir": str(REG.route_dir(route["id"])), "level_dir": str(ldir),
        "kind": "experiment", "knobs": knobs, "reference": not broken, "broken": broken, "lesson": True,
    }
    with tempfile.TemporaryDirectory() as ws:
        cache = ROOT / "workspace" / "cache"
        if cache.exists():
            os.symlink(cache, pathlib.Path(ws) / "cache")
        shutil.copy(ldir / "starter.py", f"{ws}/{mid}.py")
        t0 = time.time()
        r = subprocess.run(
            [sys.executable, "-m", "engine.worker", spec["runtime"]],
            input=json.dumps(spec) + "\n", text=True, capture_output=True, cwd=ROOT,
            env={**os.environ, "DOJO_WORKSPACE": ws, "ABLATION_WORKSPACE": ws},
        )
        if r.returncode:
            raise RuntimeError(f"{mid} failed:\n{r.stderr[-1000:]}")
        rec = {"device": "reference run", "knobs": knobs, "reference": not broken, "broken": broken,
               "metrics": [], "charts": [], "texts": [], "goals": [], "used": [], "seconds": round(time.time() - t0, 1)}
        cmap = {}
        for line in r.stdout.splitlines():
            e = json.loads(line)
            et = e["t"]
            if et == "start":
                rec["device"] = e.get("device", rec["device"])
            elif et == "chart":
                c = {k: e[k] for k in ("id", "title", "x", "y", "kind", "logx", "logy", "ref", "note") if k in e}
                c["series"] = {}
                cmap[e["id"]] = c
                rec["charts"].append(c)
            elif et == "heat":
                if e["id"] in cmap:
                    cmap[e["id"]]["rows"] = e["rows"]
                else:
                    c = {k: e[k] for k in ("id", "title", "x", "y", "note", "rows") if k in e}
                    c["kind"] = "heat"
                    cmap[e["id"]] = c
                    rec["charts"].append(c)
            elif et == "point" and e["chart"] in cmap:
                cmap[e["chart"]]["series"].setdefault(e["series"], []).append([e["x"], e["y"]])
            elif et == "bar" and e["chart"] in cmap:
                cmap[e["chart"]]["series"].setdefault(e["series"], []).append([e["label"], e["value"]])
            elif et == "metric":
                rec["metrics"].append({k: e.get(k, "") for k in ("name", "value", "unit", "note")})
            elif et == "text":
                rec["texts"].append({"title": e["title"], "body": e["body"][:1200]})
            elif et == "goal":
                rec["goals"].append({"ok": e["ok"], "text": e["text"]})
            elif et == "experiment_done":
                rec["seconds"] = e.get("seconds", rec["seconds"])
        return rec


if __name__ == "__main__":
    args = sys.argv[1:]
    ids = []
    if not args:
        ids = [m["id"] for m in REG.levels()]
    else:
        for a in args:
            if REG.has_route(a):
                ids.extend(m["id"] for m in REG.levels(a))
            else:
                ids.append(a)
    for mid in ids:
        rid = REG.level(mid)["route"]
        out = REG.route_dir(rid) / "data" / "snapshots.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(out.read_text()) if out.exists() else {}
        if not args and mid in data:
            continue
        print(f"Capturing {rid}/{mid}...", flush=True)
        data[mid] = capture(mid)
        out.write_text(json.dumps(data, indent=1))
        print(f"  done in {data[mid]['seconds']}s ({len(data[mid]['charts'])} charts, {len(data[mid]['metrics'])} metrics)", flush=True)
