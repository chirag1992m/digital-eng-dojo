"""What an experiment uses to talk to the browser. Every call prints one JSON line on real stdout.
Route-agnostic: avoids importing torch unless the active runtime/process uses it.
"""
import importlib.util, json, os, pathlib, random, sys, time, tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = pathlib.Path(os.environ.get("DOJO_WORKSPACE") or os.environ.get("ABLATION_WORKSPACE") or (ROOT / "workspace"))
_out = sys.__stdout__


def models_dir():
    """Where model weights live: DOJO_MODELS_DIR, else `models_dir` in dojo.toml, else <workspace>/cache."""
    d, conf = os.environ.get("DOJO_MODELS_DIR"), ROOT / "dojo.toml"
    if not d and conf.exists():
        d = tomllib.loads(conf.read_text(encoding="utf-8")).get("models_dir")
    return ROOT / pathlib.Path(d).expanduser() if d else WORK / "cache"


def emit(t, **kw):
    def clean(v):
        if hasattr(v, "item") and hasattr(v, "numel"):
            v = v.item() if v.numel() == 1 else v.tolist()
        elif hasattr(v, "tolist") and not isinstance(v, (list, tuple, dict, str, bytes)):
            v = v.tolist()
        if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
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


def pick_device(runtime="torch"):
    dev = os.environ.get("DOJO_DEVICE") or os.environ.get("ABLATION_DEVICE")
    if dev:
        return dev
    if runtime != "torch" and "torch" not in sys.modules:
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
    except ImportError:
        pass
    return "cpu"


def probe_device(runtime="torch"):
    """Detect active accelerator, VRAM, precision support, and adaptive step budget."""
    dev = pick_device(runtime)
    fam = dev.split(":")[0]
    info = {"type": dev, "family": fam, "label": "CPU", "vram_gb": None, "bf16": False, "step_scale": 1.0}
    if runtime != "torch" and "torch" not in sys.modules:
        return info

    try:
        import torch
        if fam == "cuda" and torch.cuda.is_available():
            idx = int(dev.split(":")[1]) if ":" in dev else torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            vram = round(props.total_memory / (1024 ** 3), 1)
            bf16 = bool(torch.cuda.is_bf16_supported())
            scale = 1.0 if vram >= 10 else (0.65 if vram >= 6 else 0.45)
            info.update(label=props.name, vram_gb=vram, bf16=bf16, step_scale=scale)
        elif fam == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            bf16 = False
            try:
                _ = torch.zeros(1, device="mps", dtype=torch.bfloat16)
                bf16 = True
            except Exception:
                pass
            info.update(label="Apple MPS", bf16=bf16, step_scale=0.4)
        elif fam == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            idx = int(dev.split(":")[1]) if ":" in dev else 0
            props = torch.xpu.get_device_properties(idx)
            vram = round(props.total_memory / (1024 ** 3), 1)
            scale = 1.0 if vram >= 10 else (0.65 if vram >= 6 else 0.45)
            info.update(label=props.name, vram_gb=vram, bf16=True, step_scale=scale)
        else:
            info.update(type="cpu", family="cpu", label="CPU", step_scale=0.12)
    except ImportError:
        info.update(type="cpu", family="cpu", label="CPU", step_scale=0.12)

    override = os.environ.get("DOJO_STEP_SCALE")
    if override:
        try:
            info["step_scale"] = max(0.05, min(2.0, float(override)))
        except ValueError:
            pass
    return info


def find_level_dir(level_id):
    """Locate a level directory across routes/*/missions/<id> (or legacy missions/<id>)."""
    routes_dir = ROOT / "routes"
    if routes_dir.is_dir():
        for r in sorted(routes_dir.iterdir()):
            cand = r / "missions" / level_id
            if (cand / "mission.py").exists():
                return cand
    legacy = ROOT / "missions" / level_id
    if (legacy / "mission.py").exists():
        return legacy
    raise FileNotFoundError(f"No such level: {level_id}")


class Lab:
    """Handed to experiment.run(m, lab, **knobs)."""

    def __init__(self, runtime="torch"):
        self.runtime = runtime
        self.device_info = probe_device(runtime)
        self.device = self.device_info["type"]
        self.vram_gb = self.device_info["vram_gb"]
        self.is_cuda = self.device_info["family"] == "cuda"
        self.t0 = time.time()

    # -- sizing -------------------------------------------------------------
    def steps(self, n, floor=20):
        """Iteration/step budget scaled to the detected hardware so runs finish in a minute or two."""
        if self.runtime != "torch":
            return max(floor, int(n))
        return max(floor, int(n * self.device_info["step_scale"]))

    def seed(self, s=0):
        random.seed(s)
        if "torch" in sys.modules:
            sys.modules["torch"].manual_seed(s)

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

    # -- code from other levels ---------------------------------------------
    def load(self, level_id):
        """The player's module for `level_id` if its tests have passed, otherwise the reference solution."""
        d = find_level_dir(level_id)
        try:
            prog = json.loads((WORK / "progress.json").read_text())
            if prog.get(level_id, {}).get("passed"):
                mod = load_module(WORK / f"{level_id}.py", f"mine_{level_id}")
                emit("used", mission=level_id, mine=True)
                return mod, True
        except Exception:
            pass
        mod = load_module(d / "solution.py", f"ref_{level_id}")
        emit("used", mission=level_id, mine=False)
        return mod, False
