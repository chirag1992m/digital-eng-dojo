"""What an experiment uses to talk to the browser. Every call prints one JSON line on the real stdout."""
import json, os, sys, time, importlib.util, pathlib, random
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(os.environ.get("DOJO_WORKSPACE") or os.environ.get("ABLATION_WORKSPACE") or (ROOT / "workspace"))
_out = sys.__stdout__


def emit(t, **kw):
    def clean(v):
        if isinstance(v, torch.Tensor):
            v = v.item() if v.numel() == 1 else v.tolist()
        if isinstance(v, float) and v != v:
            return None
        if isinstance(v, float) and v in (float("inf"), float("-inf")):
            return None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v
    _out.write(json.dumps({"t": t, **clean(kw)}) + "\n")
    _out.flush()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def pick_device():
    dev = os.environ.get("DOJO_DEVICE") or os.environ.get("ABLATION_DEVICE")
    if dev:
        return dev
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Lab:
    """Handed to experiment.run(m, lab, **knobs)."""

    def __init__(self):
        self.device = pick_device()
        self.t0 = time.time()

    # -- sizing -------------------------------------------------------------
    def steps(self, n, floor=20):
        """Training steps. Cut on slow devices so that a mission still ends in a minute or two."""
        return max(floor, int(n * {"cuda": 1.0, "mps": 0.4}.get(self.device, 0.12)))

    def seed(self, s=0):
        random.seed(s)
        torch.manual_seed(s)

    # -- charts -------------------------------------------------------------
    def chart(self, id, title, x="", y="", kind="line", logx=False, logy=False, ref=None, note=""):
        """kind: line | scatter | bar. ref = {"y": value, "label": "text"} draws a dashed reference line."""
        emit("chart", id=id, title=title, x=x, y=y, kind=kind, logx=logx, logy=logy, ref=ref, note=note)

    def point(self, chart, series, x, y):
        emit("point", chart=chart, series=str(series), x=x, y=y)

    def bar(self, chart, label, value, series=""):
        emit("bar", chart=chart, label=str(label), value=value, series=str(series))

    def heat(self, id, title, rows, x="", y="", note=""):
        """rows: 2-D list or tensor of numbers, drawn as a one-hue heat map."""
        emit("heat", id=id, title=title, rows=rows, x=x, y=y, note=note)

    # -- text and numbers ---------------------------------------------------
    def status(self, text, frac=None):
        emit("status", text=text, frac=frac)

    def metric(self, name, value, unit="", note=""):
        emit("metric", name=name, value=value, unit=unit, note=note)

    def text(self, title, body):
        emit("text", title=title, body=str(body)[:4000])

    def answer(self, pred, value):
        """The measured value for prediction `pred` in META['predict']."""
        emit("answer", pred=pred, value=value)

    def goal(self, ok, text):
        emit("goal", ok=bool(ok), text=text)

    # -- code from other missions -------------------------------------------
    def load(self, mission):
        """The player's module for `mission` if its tests have passed, otherwise the reference solution."""
        d = ROOT / "missions" / mission
        try:
            prog = json.loads((WORK / "progress.json").read_text())
            if prog.get(mission, {}).get("passed"):
                mod = load_module(WORK / f"{mission}.py", f"mine_{mission}")
                emit("used", mission=mission, mine=True)
                return mod, True
        except Exception:
            pass
        mod = load_module(d / "solution.py", f"ref_{mission}")
        emit("used", mission=mission, mine=False)
        return mod, False
