"""One job per process. Pre-warms runtime (e.g., torch for ML routes) while idle, then runs one job from stdin."""
import io, json, pathlib, sys, time, traceback

RUNTIME = sys.argv[1] if len(sys.argv) > 1 else "torch"
if RUNTIME == "torch":
    import torch  # noqa: F401  (slow import done while idle)
    torch.set_float32_matmul_precision("high")

from .harness import Lab, WORK, emit, find_level_dir, load_module


class Tee(io.TextIOBase):
    """print() in the player's code shows up in the console."""
    n = 0

    def write(self, s):
        if s and self.n < 60_000:
            self.n += len(s)
            emit("log", text=s)
        return len(s)


def trim(path):
    """Last traceback lines that belong to the player's file."""
    et, ev, tb = sys.exc_info()
    fr = [f for f in traceback.extract_tb(tb) if pathlib.Path(f.filename) == pathlib.Path(path)]
    line = fr[-1].lineno if fr else getattr(ev, "lineno", None)
    if et is NotImplementedError and not str(ev):
        return "Not written yet.", line
    return f"{et.__name__}: {ev}", line


def main():
    job = json.loads(sys.stdin.readline())
    t0 = time.time()
    sys.stdout = Tee()

    mid, kind = job["id"], job["kind"]
    d = pathlib.Path(job["level_dir"]) if job.get("level_dir") else find_level_dir(mid)
    route_dir = pathlib.Path(job["route_dir"]) if job.get("route_dir") else d.parent.parent
    if str(route_dir) not in sys.path:
        sys.path.insert(0, str(route_dir))

    runtime = job.get("runtime", RUNTIME)
    lab = Lab(runtime=runtime)
    path = d / "starter.py" if job.get("broken") else d / "solution.py" if job.get("reference") else WORK / f"{mid}.py"
    emit("start", kind=kind, device=lab.device)

    try:
        m = load_module(path, "player")
    except BaseException:
        msg, line = trim(path)
        emit("error", text="Your file does not import. " + msg, line=line)
        return

    if kind == "test":
        T = load_module(d / "tests.py", "tests")
        ok = 0
        names = [n for n in vars(T) if n.startswith("test_")]
        for n in names:
            f, t = getattr(T, n), time.time()
            lab.seed(0)
            try:
                f(m)
                ok += 1
                emit("test", name=(f.__doc__ or n).strip().split("\n")[0], ok=True, ms=round(1000 * (time.time() - t)))
            except BaseException as e:
                msg, line = trim(path)
                emit("test", name=(f.__doc__ or n).strip().split("\n")[0], ok=False, line=line,
                     msg=str(e) if isinstance(e, AssertionError) and str(e) else msg)
        emit("tests_done", ok=ok, total=len(names))
    else:
        try:
            E = load_module(d / "experiment.py", "experiment")
            E.run(m, lab, **job.get("knobs", {}))
            emit("experiment_done", seconds=round(time.time() - t0, 1))
        except BaseException:
            msg, line = trim(path)
            emit("error", text=msg, line=line, trace=traceback.format_exc()[-1800:])


if __name__ == "__main__":
    main()
