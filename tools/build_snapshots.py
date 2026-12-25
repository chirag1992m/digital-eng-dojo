"""Author tool. Captures compact reference experiment snapshots into data/snapshots.json
so Curriculum mode can display real GPU curves immediately alongside the live runner.

    uv run python tools/build_snapshots.py c8_gated_nope c9_mtp ...
    uv run python tools/build_snapshots.py            # all missions not yet in snapshots.json
"""
import json, os, pathlib, shutil, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "snapshots.json"


def capture(mid):
    ns = {}
    exec((ROOT / "missions" / mid / "mission.py").read_text(), ns)
    M = ns["META"]
    knobs = {k["id"]: k["default"] for k in M.get("knobs", [])}
    broken = M.get("kind") == "incident"
    spec = {"id": mid, "kind": "experiment", "knobs": knobs, "reference": not broken, "broken": broken, "lesson": True}
    with tempfile.TemporaryDirectory() as ws:
        cache = ROOT / "workspace" / "cache"
        if cache.exists():
            os.symlink(cache, pathlib.Path(ws) / "cache")
        shutil.copy(ROOT / "missions" / mid / "starter.py", f"{ws}/{mid}.py")
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "lab.worker"], input=json.dumps(spec) + "\n", text=True,
                           capture_output=True, cwd=ROOT, env={**os.environ, "ABLATION_WORKSPACE": ws})
        if r.returncode:
            raise RuntimeError(f"{mid} failed:\n{r.stderr[-1000:]}")
        rec = {"device": "reference GPU", "knobs": knobs, "reference": not broken, "broken": broken,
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
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    all_ids = sorted(p.parent.name for p in (ROOT / "missions").glob("*/mission.py"))
    ids = sys.argv[1:] or [m for m in all_ids if m not in data]
    for mid in ids:
        print(f"Capturing {mid}...", flush=True)
        data[mid] = capture(mid)
        OUT.write_text(json.dumps(data, indent=1))
        print(f"  done in {data[mid]['seconds']}s ({len(data[mid]['charts'])} charts, {len(data[mid]['metrics'])} metrics)", flush=True)
