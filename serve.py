"""Local HTTP server for Digital Eng Dojo. Run:  uv run serve.py   then open http://127.0.0.1:8765

Routes, levels, progress, scoring, and job execution live in `engine/` and `routes/<id>/`.
This server listens on localhost only and rejects cross-site requests.
"""
import argparse, http.server, json, mimetypes, pathlib, urllib.parse
from engine.harness import ROOT, WORK
from engine.progress import ProgressStore
from engine.routes import RouteRegistry
from engine.runner import Runner

REG = RouteRegistry(ROOT)
STORE = ProgressStore(WORK, REG)
RUNNER = Runner(ROOT, WORK, REG, STORE)
PORT = 8765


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
            routes = [
                {**r, "summary": STORE.route_summary(r["id"]), "gallery": REG.gallery(r["id"])}
                for r in REG.routes
            ]
            return self.send(200, {
                "routes": routes,
                "missions": REG.levels(),
                "refs": REG.refs(),
                "progress": STORE.all_progress(),
                "watched": STORE.watched(),
                "snapshots": REG.snapshot_ids(),
                "device": RUNNER.device["label"],
                "device_type": RUNNER.device["type"],
                "device_info": RUNNER.device,
                "race": STORE.load_race(),
            })

        if u.path == "/api/code" and REG.has_level(q.get("id", "")):
            return self.send(200, STORE.read_code(q["id"]))

        if u.path == "/api/lesson" and REG.has_level(q.get("id", "")):
            d = REG.level_dir(q["id"])
            return self.send(200, {"solution": (d / "solution.py").read_text(), "starter": (d / "starter.py").read_text()})

        if u.path == "/api/runs" and REG.has_level(q.get("id", "")):
            return self.send(200, {"runs": STORE.load_runs(q["id"])})

        if u.path == "/api/snapshot" and REG.snapshot(q.get("id", "")) is not None:
            return self.send(200, REG.snapshot(q["id"]))

        if u.path == "/api/events":
            return self.stream(int(q.get("job", 0)))

        # Route-scoped lesson scripts: /routes/<rid>/lessons/<file>.js
        parts = [p for p in u.path.split("/") if p]
        if len(parts) == 4 and parts[0] == "routes" and parts[2] == "lessons":
            lf = REG.lesson_file(parts[1], parts[3])
            if lf:
                return self.send(200, lf.read_bytes(), mimetypes.guess_type(lf.name)[0] or "application/javascript")
            return self.send(404, {"error": "not found"})

        # Static web shell
        name = "index.html" if u.path == "/" else u.path.lstrip("/")
        f = (ROOT / "web" / name).resolve()
        if (ROOT / "web") in f.parents and f.is_file():
            return self.send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        self.send(404, {"error": "not found"})

    def stream(self, jid):
        job = RUNNER.job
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
            RUNNER.stop("Stopped by you.")
            return self.send(200, {})

        if self.path == "/api/watched":
            if "ids" in b:
                return self.send(200, {"watched": STORE.add_watched_batch(b["ids"])})
            return self.send(200, {"watched": STORE.set_watched(b.get("id", ""), bool(b.get("watched", True)))})

        if self.path == "/api/reset-curriculum":
            rid = b.get("route")
            if rid is not None and not REG.has_route(rid):
                return self.send(404, {"error": "no such route"})
            return self.send(200, {"watched": STORE.reset_curriculum(rid)})

        mid = b.get("id", "")
        if not REG.has_level(mid):
            return self.send(404, {"error": "no such mission"})
        m = REG.level(mid)

        if self.path == "/api/code":
            return self.send(200, {"hash": STORE.write_code(mid, b["code"])})
        if self.path == "/api/hint":
            return self.send(200, STORE.reveal_hint(mid))
        if self.path == "/api/solution":
            return self.send(200, STORE.peek_solution(mid))
        if self.path == "/api/diagnose":
            code, payload = STORE.commit_diagnosis(mid, b.get("guesses"))
            return self.send(code, payload)
        if self.path == "/api/reset":
            return self.send(200, STORE.reset_level(mid))
        if self.path == "/api/run":
            known = {k["id"]: k for k in m.get("knobs", [])}
            knobs = {k: v for k, v in b.get("knobs", {}).items() if k in known}
            if b.get("lesson"):
                broken = bool(b.get("broken")) and bool(m.get("run_any"))
                job = RUNNER.start({"id": mid, "kind": "experiment", "knobs": knobs, "reference": not broken, "broken": broken, "lesson": True})
                return self.send(200, {"job": job.id})
            h = STORE.digest(mid)
            ref = bool(b.get("reference"))
            if b["kind"] == "experiment" and not ref and not m.get("run_any") and STORE.passed_hash(mid) != h:
                return self.send(409, {"error": "Run the tests first. The experiment uses your code, and this version has not passed."})
            guesses = b.get("guesses")
            if b["kind"] == "experiment" and m.get("kind") != "incident" and m.get("predict") and not STORE.has_answers(mid) and guesses is not None:
                knobs = {k["id"]: k["default"] for k in m.get("knobs", [])}
            job = RUNNER.start({"id": mid, "kind": b["kind"], "knobs": knobs, "guesses": guesses, "reference": ref, "hash": h})
            return self.send(200, {"job": job.id})
        self.send(404, {"error": "not found"})


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    PORT = ap.parse_args().port
    srv = Server(("127.0.0.1", PORT), H)
    RUNNER.boot()
    print(f"Digital Eng Dojo: http://127.0.0.1:{PORT}   (your code: {WORK})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        RUNNER.shutdown()
