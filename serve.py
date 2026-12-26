"""Local server for Digital Eng Dojo. Run:  uv run serve.py   then open http://127.0.0.1:8765

It runs the Python you write in the editor, with your user's rights. So it listens on this machine only,
and refuses requests that come from other websites or other host names.
"""
import argparse, hashlib, http.server, json, math, mimetypes, os, pathlib, shutil, subprocess, sys, threading, time, urllib.parse
import importlib.util

ROOT = pathlib.Path(__file__).resolve().parent
WORK = pathlib.Path(os.environ.get("DOJO_WORKSPACE") or os.environ.get("ABLATION_WORKSPACE") or (ROOT / "workspace"))
WORK.mkdir(parents=True, exist_ok=True)
LOCK = threading.RLock()
TIMEOUT = 420


def load_meta():
    out = []
    for d in sorted((ROOT / "missions").iterdir()):
        f = d / "mission.py"
        if f.exists():
            spec = importlib.util.spec_from_file_location("meta_" + d.name, f)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            out.append({**m.META, "id": d.name})
    return out


def read_json(p, default):
    try:
        return json.loads(pathlib.Path(p).read_text())
    except (OSError, ValueError):
        return default


def write_json(p, x):
    p = pathlib.Path(p)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=1))
    t.replace(p)


META = load_meta()
BY = {m["id"]: m for m in META}
REFS = read_json(ROOT / "data" / "refs.json", {})
GALLERY = read_json(ROOT / "data" / "gallery.json", [])
SNAPSHOTS = read_json(ROOT / "data" / "snapshots.json", {})
PROG = read_json(WORK / "progress.json", {})
WATCHED = set(read_json(WORK / "curriculum.json", {}).get("watched", []))
_DEV_ENV = os.environ.get("DOJO_DEVICE") or os.environ.get("ABLATION_DEVICE")
DEVICE = {"type": _DEV_ENV or "cpu", "label": _DEV_ENV or "machine"}
RUNS_DIR = WORK / "runs"


def probe_device():
    code = (
        "import json, os, torch\n"
        "d = os.environ.get('DOJO_DEVICE') or os.environ.get('ABLATION_DEVICE') or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')\n"
        "lbl = torch.cuda.get_device_name(0) if d.startswith('cuda') and torch.cuda.is_available() else ('Apple MPS' if d == 'mps' else 'CPU')\n"
        "print(json.dumps({'type': d, 'label': lbl}))\n"
    )
    try:
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=15)
        if r.returncode == 0 and r.stdout.strip():
            info = json.loads(r.stdout.strip().splitlines()[-1])
            with LOCK:
                DEVICE.update(info)
    except Exception:
        pass


def code_path(mid):
    p = WORK / f"{mid}.py"
    if not p.exists():
        shutil.copy(ROOT / "missions" / mid / "starter.py", p)
    return p


def digest(mid):
    return hashlib.sha256(code_path(mid).read_bytes()).hexdigest()


def runs_path(mid):
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return RUNS_DIR / f"{mid}.json"


def load_runs(mid):
    return read_json(runs_path(mid), [])


def save_run(mid, rec):
    rows = load_runs(mid)
    rows.append(rec)
    write_json(runs_path(mid), rows[-8:])


# ---- scoring: code 50, predictions 30, goal 20; a missing part goes to code ----
def pred_points(spec, guess, value):
    if guess is None or value is None:
        return 0.0
    if spec.get("options"):
        return float(str(guess) == str(value))
    a, b, tol = float(guess), float(value), float(spec["tol"])
    if spec.get("log"):
        a, b = math.log(max(a, 1e-9)), math.log(max(b, 1e-9))
        tol = math.log(tol)
    return max(0.0, 1 - abs(a - b) / tol)


def score(m, p):
    w_pred, w_goal = (30 if m.get("predict") else 0), (20 if m.get("goal") else 0)
    w_code = 100 - w_pred - w_goal
    code = 0
    if p.get("passed") and not p.get("peeked"):
        code = w_code * max(0.4, 1 - 0.2 * p.get("hints", 0))
    pr = 0
    if w_pred and p.get("answers"):
        g = p.get("guesses", {})
        pr = w_pred * sum(pred_points(s, g.get(s["id"]), p["answers"].get(s["id"])) for s in m["predict"]) / len(m["predict"])
    return {"code": round(code), "predict": round(pr), "goal": w_goal if p.get("goal") else 0,
            "max": {"code": w_code, "predict": w_pred, "goal": w_goal}}


def progress(mid):
    p = PROG.setdefault(mid, {})
    pub = {k: v for k, v in p.items() if not k.startswith("_")}
    return {**pub, "score": score(BY[mid], p)}


def save_progress():
    write_json(WORK / "progress.json", PROG)


def save_watched():
    write_json(WORK / "curriculum.json", {"watched": sorted(WATCHED)})


# ---- jobs: one at a time, with a warm spare process ----
class Job:
    n = 0

    def __init__(self, proc, spec):
        Job.n += 1
        self.id, self.proc, self.spec = Job.n, proc, spec
        self.events, self.done, self.cond = [], False, threading.Condition()
        self.killed = None

    def push(self, e):
        with self.cond:
            self.events.append(e)
            self.cond.notify_all()


SPARE = None
JOB = None


def spawn():
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "DOJO_WORKSPACE": str(WORK), "ABLATION_WORKSPACE": str(WORK)}
    return subprocess.Popen([sys.executable, "-m", "lab.worker"], cwd=ROOT, env=env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")


def stop(job, why):
    if job and not job.done:
        job.killed = why
        job.proc.kill()


def start(spec):
    global SPARE, JOB
    with LOCK:
        stop(JOB, "Stopped, because a new run started.")
        if SPARE is None or SPARE.poll() is not None:
            SPARE = spawn()
        proc, SPARE = SPARE, None
        job = JOB = Job(proc, spec)
        proc.stdin.write(json.dumps(spec) + "\n")
        proc.stdin.flush()
        SPARE = spawn()
    threading.Thread(target=pump, args=(job,), daemon=True).start()
    timer = threading.Timer(TIMEOUT, lambda: stop(job, f"Stopped after {TIMEOUT} seconds."))
    timer.daemon = True
    timer.start()
    return job


def pump(job):
    err = []
    t = threading.Thread(target=lambda: err.extend(job.proc.stderr), daemon=True)
    t.start()
    s = job.spec
    is_inc = BY[s["id"]].get("kind") == "incident"
    answers, goal = {}, None
    rec = None
    if s.get("kind") == "experiment" and not s.get("lesson"):
        rec = {"at": time.time(), "knobs": s.get("knobs", {}), "reference": bool(s.get("reference")),
               "device": DEVICE["label"], "metrics": [], "charts": [], "texts": [], "goals": [], "used": []}
        cmap = {}
    for line in job.proc.stdout:
        try:
            e = json.loads(line)
        except ValueError:
            e = {"t": "log", "text": line}
        if e["t"] == "start":
            with LOCK:
                if DEVICE["label"] == "machine":
                    DEVICE["type"] = e.get("device", DEVICE["type"])
                    DEVICE["label"] = e.get("device", DEVICE["label"])
                if rec is not None:
                    rec["device"] = DEVICE["label"]
        if s.get("lesson"):  # curriculum runs never touch the game's progress
            job.push(e)
            continue
        if rec is not None:
            et = e["t"]
            if et == "chart":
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
                rec["texts"].append({"title": e["title"], "body": e["body"]})
            elif et == "goal":
                rec["goals"].append({"ok": e["ok"], "text": e["text"]})
            elif et == "used":
                u = {"mission": e["mission"], "mine": bool(e["mine"])}
                if u not in rec["used"]:
                    rec["used"].append(u)
            elif et == "experiment_done":
                rec["seconds"] = e.get("seconds")
        suppress = False
        with LOCK:
            p = PROG.setdefault(s["id"], {})
            if e["t"] == "tests_done" and not s.get("reference"):
                if e["ok"] == e["total"]:
                    if not p.get("passed"):
                        p["passed_at"] = time.time()
                    p["passed"], p["hash"] = True, s["hash"]
                save_progress()
            elif e["t"] == "answer":
                answers[e["pred"]] = e["value"]
                if is_inc and "answers" not in p:
                    suppress = True
            elif e["t"] == "goal":
                goal = e["ok"]
            elif e["t"] == "experiment_done":
                p["runs"] = p.get("runs", 0) + 1
                if is_inc:
                    if answers and "answers" not in p:
                        p["_truth"] = answers
                        p["observed"] = True
                elif answers and s.get("guesses") is not None and "answers" not in p:
                    p["answers"], p["guesses"] = answers, s["guesses"]
                if goal and not s.get("reference"):
                    p["goal"] = True
                save_progress()
                if rec is not None:
                    save_run(s["id"], rec)
            elif e["t"] == "race":
                rows = read_json(WORK / "race.json", [])
                rows.append({**e["row"], "at": time.time()})
                write_json(WORK / "race.json", rows[-300:])
        if not suppress:
            job.push(e)
    job.proc.wait()
    t.join(1)
    if job.killed:
        job.push({"t": "stopped", "text": job.killed})
    elif job.proc.returncode:
        job.push({"t": "error", "text": "The run crashed.", "trace": "".join(err)[-1800:]})
    with LOCK:
        job.push({"t": "end", "progress": progress(job.spec["id"])})
        job.done = True
    with job.cond:
        job.cond.notify_all()


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def allowed(self):
        host = (self.headers.get("Host") or "").lower()
        ok = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        origin = self.headers.get("Origin")
        return host in ok and (origin is None or origin.lower() in {"http://" + h for h in ok})

    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.allowed():
            return self.send(403, {"error": "local requests only"})
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        if u.path == "/api/state":
            with LOCK:
                return self.send(200, {"missions": META, "refs": REFS, "gallery": GALLERY,
                                       "progress": {m["id"]: progress(m["id"]) for m in META},
                                       "watched": sorted(WATCHED), "snapshots": sorted(SNAPSHOTS.keys()),
                                       "device": DEVICE["label"], "device_type": DEVICE["type"],
                                       "race": read_json(WORK / "race.json", []), "workspace": str(WORK)})
        if u.path == "/api/code" and q.get("id") in BY:
            p = code_path(q["id"])
            return self.send(200, {"code": p.read_text(), "path": str(p), "hash": digest(q["id"]),
                                   "starter": (ROOT / "missions" / q["id"] / "starter.py").read_text()})
        if u.path == "/api/lesson" and q.get("id") in BY:
            d = ROOT / "missions" / q["id"]
            return self.send(200, {"solution": (d / "solution.py").read_text(), "starter": (d / "starter.py").read_text()})
        if u.path == "/api/runs" and q.get("id") in BY:
            with LOCK:
                return self.send(200, {"runs": load_runs(q["id"])})
        if u.path == "/api/snapshot" and q.get("id") in SNAPSHOTS:
            return self.send(200, SNAPSHOTS[q["id"]])
        if u.path == "/api/events":
            return self.stream(int(q.get("job", 0)))
        name = "index.html" if u.path == "/" else u.path.lstrip("/")
        f = (ROOT / "web" / name).resolve()
        if (ROOT / "web") in f.parents and f.is_file():
            return self.send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        self.send(404, {"error": "not found"})

    def stream(self, jid):
        job = JOB
        if not job or job.id != jid:
            return self.send(404, {"error": "no such run"})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        i = 0
        try:
            while True:
                with job.cond:
                    if i >= len(job.events) and not job.done:
                        job.cond.wait(10)
                    new = job.events[i:]
                i += len(new)
                self.wfile.write(("".join(f"data: {json.dumps(e)}\n\n" for e in new) or ": ping\n\n").encode())
                self.wfile.flush()
                if new and new[-1]["t"] == "end":
                    return
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        # A custom header cannot be sent cross-site without a CORS preflight, which this server never answers.
        if not self.allowed() or self.headers.get("X-Lab") != "1":
            return self.send(403, {"error": "local requests only"})
        n = int(self.headers.get("Content-Length") or 0)
        if n > 2_000_000:
            return self.send(413, {"error": "too large"})
        b = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/api/stop":
            stop(JOB, "Stopped by you.")
            return self.send(200, {})
        if self.path == "/api/watched":
            with LOCK:
                if "ids" in b:
                    for x in b["ids"]:
                        if x in BY:
                            WATCHED.add(x)
                elif b.get("id") in BY:
                    if b.get("watched", True):
                        WATCHED.add(b["id"])
                    else:
                        WATCHED.discard(b["id"])
                save_watched()
                return self.send(200, {"watched": sorted(WATCHED)})
        mid = b.get("id")
        if mid not in BY:
            return self.send(404, {"error": "no such mission"})
        m = BY[mid]
        with LOCK:
            p = PROG.setdefault(mid, {})
            if self.path == "/api/code":
                code_path(mid).write_text(b["code"])
                return self.send(200, {"hash": digest(mid)})
            if self.path == "/api/hint":
                p["hints"] = min(len(m.get("hints", [])), p.get("hints", 0) + 1)
                save_progress()
                return self.send(200, progress(mid))
            if self.path == "/api/solution":
                if not p.get("passed"):
                    p["peeked"] = True
                save_progress()
                return self.send(200, {"code": (ROOT / "missions" / mid / "solution.py").read_text(), "progress": progress(mid)})
            if self.path == "/api/diagnose":
                if m.get("kind") != "incident":
                    return self.send(400, {"error": "not an incident mission"})
                if "answers" in p:
                    return self.send(200, progress(mid))
                if not p.get("_truth"):
                    return self.send(409, {"error": "Run the experiment first to see the curves, then commit your diagnosis."})
                guesses = b.get("guesses") or {}
                for s in m.get("predict", []):
                    if not guesses.get(s["id"]):
                        return self.send(400, {"error": "Pick an answer first."})
                p["guesses"] = guesses
                p["answers"] = p.pop("_truth")
                save_progress()
                return self.send(200, progress(mid))
            if self.path == "/api/reset":
                PROG[mid] = {}
                save_progress()
                shutil.copy(ROOT / "missions" / mid / "starter.py", WORK / f"{mid}.py")
                rp = runs_path(mid)
                if rp.exists():
                    rp.unlink()
                return self.send(200, progress(mid))
            if self.path == "/api/run":
                known = {k["id"]: k for k in m.get("knobs", [])}
                knobs = {k: v for k, v in b.get("knobs", {}).items() if k in known}
                if b.get("lesson"):
                    broken = bool(b.get("broken")) and bool(m.get("run_any"))
                    job = start({"id": mid, "kind": "experiment", "knobs": knobs, "reference": not broken, "broken": broken, "lesson": True})
                    return self.send(200, {"job": job.id})
                h = digest(mid)
                ref = bool(b.get("reference"))
                if b["kind"] == "experiment" and not ref and not m.get("run_any") and p.get("hash") != h:
                    return self.send(409, {"error": "Run the tests first. The experiment uses your code, and this version has not passed."})
                guesses = b.get("guesses")
                if b["kind"] == "experiment" and m.get("kind") != "incident" and m.get("predict") and "answers" not in p and guesses is not None:
                    knobs = {k["id"]: k["default"] for k in m.get("knobs", [])}
                job = start({"id": mid, "kind": b["kind"], "knobs": knobs, "guesses": guesses, "reference": ref, "hash": h})
                return self.send(200, {"job": job.id})
        self.send(404, {"error": "not found"})


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    PORT = ap.parse_args().port
    srv = Server(("127.0.0.1", PORT), H)
    threading.Thread(target=probe_device, daemon=True).start()
    SPARE = spawn()
    print(f"Digital Eng Dojo: http://127.0.0.1:{PORT}   (your code: {WORK})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for x in (SPARE, JOB.proc if JOB else None):
            if x and x.poll() is None:
                x.kill()
