"""Level progress, scoring, calibration, run history, and curriculum watched-state management."""
import hashlib, json, math, pathlib, shutil, threading, time


def read_json(p, default):
    try:
        return json.loads(pathlib.Path(p).read_text())
    except (OSError, ValueError):
        return default


def write_json(p, x):
    p = pathlib.Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=1))
    t.replace(p)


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


def score_level(level, p):
    w_pred = 30 if level.get("predict") else 0
    w_goal = 20 if level.get("goal") else 0
    w_code = 100 - w_pred - w_goal
    code = 0
    if p.get("passed") and not p.get("peeked"):
        code = w_code * max(0.4, 1 - 0.2 * p.get("hints", 0))
    pr = 0
    if w_pred and p.get("answers"):
        g = p.get("guesses", {})
        pr = w_pred * sum(pred_points(s, g.get(s["id"]), p["answers"].get(s["id"])) for s in level["predict"]) / len(level["predict"])
    return {
        "code": round(code),
        "predict": round(pr),
        "goal": w_goal if p.get("goal") else 0,
        "max": {"code": w_code, "predict": w_pred, "goal": w_goal},
    }


class ProgressStore:
    """Thread-safe store for game progress, workspace code, saved runs, leaderboards, and curriculum watched state."""

    def __init__(self, work_dir, registry):
        self.work = pathlib.Path(work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.runs_dir = self.work / "runs"
        self.reg = registry
        self.lock = threading.RLock()
        self._prog = read_json(self.work / "progress.json", {})
        self._watched = set(read_json(self.work / "curriculum.json", {}).get("watched", []))

    def _save_prog(self):
        write_json(self.work / "progress.json", self._prog)

    def _save_watched(self):
        write_json(self.work / "curriculum.json", {"watched": sorted(self._watched)})

    # -- workspace code -----------------------------------------------------
    def code_path(self, lid):
        p = self.work / f"{lid}.py"
        if not p.exists():
            shutil.copy(self.reg.level_dir(lid) / "starter.py", p)
        return p

    def read_code(self, lid):
        p = self.code_path(lid)
        return {
            "code": p.read_text(),
            "hash": self.digest(lid),
            "starter": (self.reg.level_dir(lid) / "starter.py").read_text(),
        }

    def write_code(self, lid, code):
        with self.lock:
            self.code_path(lid).write_text(code)
            return self.digest(lid)

    def digest(self, lid):
        return hashlib.sha256(self.code_path(lid).read_bytes()).hexdigest()

    # -- per-level progress -------------------------------------------------
    def progress(self, lid):
        with self.lock:
            p = self._prog.setdefault(lid, {})
            pub = {k: v for k, v in p.items() if not k.startswith("_")}
            return {**pub, "score": score_level(self.reg.level(lid), p)}

    def all_progress(self, rid=None):
        with self.lock:
            return {m["id"]: self.progress(m["id"]) for m in self.reg.levels(rid)}

    def has_answers(self, lid):
        with self.lock:
            return "answers" in self._prog.get(lid, {})

    def passed_hash(self, lid):
        with self.lock:
            return self._prog.get(lid, {}).get("hash")

    def record_tests_done(self, lid, ok, total, code_hash, reference=False):
        if reference:
            return
        with self.lock:
            p = self._prog.setdefault(lid, {})
            if ok == total:
                if not p.get("passed"):
                    p["passed_at"] = time.time()
                p["passed"], p["hash"] = True, code_hash
            self._save_prog()

    def record_experiment_done(self, lid, answers, goal, guesses, reference=False, run_record=None):
        lvl = self.reg.level(lid)
        is_inc = lvl.get("kind") == "incident"
        with self.lock:
            p = self._prog.setdefault(lid, {})
            p["runs"] = p.get("runs", 0) + 1
            if is_inc:
                if answers and "answers" not in p:
                    p["_truth"] = answers
                    p["observed"] = True
            elif answers and guesses is not None and "answers" not in p:
                p["answers"], p["guesses"] = answers, guesses
            if goal and not reference:
                p["goal"] = True
            self._save_prog()
            if run_record is not None:
                self.save_run(lid, run_record)

    def reveal_hint(self, lid):
        lvl = self.reg.level(lid)
        with self.lock:
            p = self._prog.setdefault(lid, {})
            p["hints"] = min(len(lvl.get("hints", [])), p.get("hints", 0) + 1)
            self._save_prog()
            return self.progress(lid)

    def peek_solution(self, lid):
        with self.lock:
            p = self._prog.setdefault(lid, {})
            if not p.get("passed"):
                p["peeked"] = True
            self._save_prog()
            return {
                "code": (self.reg.level_dir(lid) / "solution.py").read_text(),
                "progress": self.progress(lid),
            }

    def commit_diagnosis(self, lid, guesses):
        lvl = self.reg.level(lid)
        if lvl.get("kind") != "incident":
            return 400, {"error": "not an incident mission"}
        with self.lock:
            p = self._prog.setdefault(lid, {})
            if "answers" in p:
                return 200, self.progress(lid)
            if not p.get("_truth"):
                return 409, {"error": "Run the experiment first to see the curves, then commit your diagnosis."}
            guesses = guesses or {}
            for s in lvl.get("predict", []):
                if not guesses.get(s["id"]):
                    return 400, {"error": "Pick an answer first."}
            p["guesses"] = guesses
            p["answers"] = p.pop("_truth")
            self._save_prog()
            return 200, self.progress(lid)

    def reset_level(self, lid):
        with self.lock:
            self._prog[lid] = {}
            self._save_prog()
            shutil.copy(self.reg.level_dir(lid) / "starter.py", self.work / f"{lid}.py")
            rp = self._runs_path(lid)
            if rp.exists():
                rp.unlink()
            return self.progress(lid)

    # -- saved runs & race leaderboard --------------------------------------
    def _runs_path(self, lid):
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        return self.runs_dir / f"{lid}.json"

    def load_runs(self, lid):
        with self.lock:
            return read_json(self._runs_path(lid), [])

    def save_run(self, lid, rec):
        with self.lock:
            rows = self.load_runs(lid)
            rows.append(rec)
            write_json(self._runs_path(lid), rows[-8:])

    def load_race(self):
        with self.lock:
            return read_json(self.work / "race.json", [])

    def append_race(self, row):
        with self.lock:
            rows = read_json(self.work / "race.json", [])
            rows.append({**row, "at": time.time()})
            write_json(self.work / "race.json", rows[-300:])

    # -- curriculum watched state -------------------------------------------
    def watched(self, rid=None):
        with self.lock:
            if rid is None:
                return sorted(self._watched)
            ids = {m["id"] for m in self.reg.levels(rid)}
            return sorted(x for x in self._watched if x in ids)

    def set_watched(self, lid, on=True):
        with self.lock:
            if self.reg.has_level(lid):
                if on:
                    self._watched.add(lid)
                else:
                    self._watched.discard(lid)
                self._save_watched()
            return sorted(self._watched)

    def add_watched_batch(self, ids):
        with self.lock:
            for x in ids:
                if self.reg.has_level(x):
                    self._watched.add(x)
            self._save_watched()
            return sorted(self._watched)

    def reset_curriculum(self, rid=None):
        with self.lock:
            if rid is None:
                self._watched.clear()
            else:
                ids = {m["id"] for m in self.reg.levels(rid)}
                self._watched -= ids
            self._save_watched()
            return sorted(self._watched)

    # -- route-level summary stats for the Route Hub ------------------------
    def route_summary(self, rid):
        with self.lock:
            route = self.reg.route(rid)
            levels = self.reg.levels(rid)
            total_levels = len(levels)
            max_pts = total_levels * 100
            pts = passed = watched = 0
            cal_n = cal_sum = 0.0
            for m in levels:
                p = self.progress(m["id"])
                s = p["score"]
                pts += s["code"] + s["predict"] + s["goal"]
                if p.get("passed"):
                    passed += 1
                if m["id"] in self._watched:
                    watched += 1
                if p.get("answers") and m.get("predict"):
                    cal_n += len(m["predict"])
                    cal_sum += len(m["predict"]) * s["predict"] / max(1, s["max"]["predict"])
            frac = (pts / max_pts) if max_pts else 0.0
            ranks = route.get("ranks") or [[0.0, "Apprentice"]]
            rank = [r[1] for r in ranks if frac >= r[0]][-1]
            return {
                "total_levels": total_levels,
                "acts_count": len(route.get("acts") or []),
                "passed": passed,
                "watched": watched,
                "points": pts,
                "max_points": max_pts,
                "rank": rank,
                "calibration": [round(100 * cal_sum / cal_n), int(cal_n)] if cal_n else None,
            }
