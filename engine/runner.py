"""Background job runner, warm worker pool per runtime, device probe, and SSE event pump."""
import json, os, subprocess, sys, threading, time

TIMEOUT = 420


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


class Runner:
    """Runs one job at a time with per-runtime warm spare worker processes."""

    def __init__(self, root, work, registry, store, on_before_gpu_job=None):
        self.root = root
        self.work = work
        self.reg = registry
        self.store = store
        self.on_before_gpu_job = on_before_gpu_job
        self.lock = threading.RLock()
        self.spares = {}
        self.job = None
        dev_env = os.environ.get("DOJO_DEVICE") or os.environ.get("ABLATION_DEVICE")
        self.device = {"type": dev_env or "cpu", "label": dev_env or "machine"}

    def boot(self):
        if self.reg.uses_torch():
            threading.Thread(target=self._probe_device, daemon=True).start()
            with self.lock:
                self.spares["torch"] = self._spawn("torch")
        else:
            self.device = {"type": "cpu", "label": "CPU"}
            with self.lock:
                self.spares["python"] = self._spawn("python")

    def shutdown(self):
        with self.lock:
            procs = list(self.spares.values()) + ([self.job.proc] if self.job else [])
            for p in procs:
                if p and p.poll() is None:
                    p.kill()

    def _probe_device(self):
        code = "import json; from engine.harness import probe_device; print(json.dumps(probe_device('torch')))"
        try:
            r = subprocess.run([sys.executable, "-c", code], cwd=self.root, capture_output=True, text=True, timeout=15)
            if r.returncode == 0 and r.stdout.strip():
                info = json.loads(r.stdout.strip().splitlines()[-1])
                with self.lock:
                    self.device.update(info)
        except Exception:
            pass

    def _spawn(self, runtime):
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "DOJO_WORKSPACE": str(self.work), "ABLATION_WORKSPACE": str(self.work)}
        return subprocess.Popen(
            [sys.executable, "-m", "engine.worker", runtime],
            cwd=self.root, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8",
        )

    def stop(self, why="Stopped by you."):
        with self.lock:
            job = self.job
            if job and not job.done:
                job.killed = why
                job.proc.kill()

    def start(self, spec):
        lid = spec["id"]
        route = self.reg.level_route(lid)
        runtime = route.get("runtime", "python")
        if runtime == "torch" and callable(self.on_before_gpu_job):
            try:
                self.on_before_gpu_job()
            except Exception:
                pass
        full_spec = {
            **spec,
            "route": route["id"],
            "runtime": runtime,
            "route_dir": str(self.reg.route_dir(route["id"])),
            "level_dir": str(self.reg.level_dir(lid)),
        }
        with self.lock:
            self.stop("Stopped, because a new run started.")
            spare = self.spares.get(runtime)
            if spare is None or spare.poll() is not None:
                spare = self._spawn(runtime)
            self.spares[runtime] = None
            job = self.job = Job(spare, full_spec)
            spare.stdin.write(json.dumps(full_spec) + "\n")
            spare.stdin.flush()
            self.spares[runtime] = self._spawn(runtime)
        threading.Thread(target=self._pump, args=(job,), daemon=True).start()
        timer = threading.Timer(TIMEOUT, lambda: self._stop_if(job, f"Stopped after {TIMEOUT} seconds."))
        timer.daemon = True
        timer.start()
        return job

    def _stop_if(self, job, why):
        with self.lock:
            if self.job is job and not job.done:
                job.killed = why
                job.proc.kill()

    def _pump(self, job):
        err = []
        t = threading.Thread(target=lambda: err.extend(job.proc.stderr), daemon=True)
        t.start()
        s = job.spec
        lid = s["id"]
        is_inc = self.reg.level(lid).get("kind") == "incident"
        answers, goal = {}, None
        rec, cmap = None, {}
        if s.get("kind") == "experiment" and not s.get("lesson"):
            rec = {
                "at": time.time(), "knobs": s.get("knobs", {}), "reference": bool(s.get("reference")),
                "device": self.device["label"], "metrics": [], "charts": [], "texts": [], "goals": [], "used": [],
            }

        for line in job.proc.stdout:
            try:
                e = json.loads(line)
            except ValueError:
                e = {"t": "log", "text": line}

            if e["t"] == "start":
                with self.lock:
                    if self.device["label"] == "machine":
                        self.device["type"] = e.get("device", self.device["type"])
                        self.device["label"] = e.get("device", self.device["label"])
                    if rec is not None:
                        rec["device"] = self.device["label"]

            if s.get("lesson"):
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
            et = e["t"]
            if et == "tests_done":
                self.store.record_tests_done(lid, e["ok"], e["total"], s.get("hash"), reference=bool(s.get("reference")))
            elif et == "answer":
                answers[e["pred"]] = e["value"]
                if is_inc and not self.store.has_answers(lid):
                    suppress = True
            elif et == "goal":
                goal = e["ok"]
            elif et == "experiment_done":
                self.store.record_experiment_done(
                    lid, answers, goal, s.get("guesses"), reference=bool(s.get("reference")), run_record=rec
                )
            elif et == "race":
                self.store.append_race(e["row"])

            if not suppress:
                job.push(e)

        job.proc.wait()
        t.join(1)
        if job.killed:
            job.push({"t": "stopped", "text": job.killed})
        elif job.proc.returncode:
            job.push({"t": "error", "text": "The run crashed.", "trace": "".join(err)[-1800:]})
        job.push({"t": "end", "progress": self.store.progress(lid)})
        with job.cond:
            job.done = True
            job.cond.notify_all()
