"""Real checkpoints, without the transformers library. Files go to the models directory (see engine.harness.models_dir)."""
import json, urllib.request
import torch
from .harness import models_dir

DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}


def fetch(repo, name, lab=None):
    out = models_dir() / repo.replace("/", "--") / name
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/main/{name}") as r, open(tmp, "wb") as f:
        n, got = int(r.headers.get("Content-Length") or 0), 0
        while chunk := r.read(1 << 22):
            f.write(chunk)
            got += len(chunk)
            if lab and n:
                lab.status(f"Downloading {name} from Hugging Face, {got >> 20} of {n >> 20} MB (first run only)", got / n)
    tmp.replace(out)
    return out


def read_safetensors(path):
    raw = torch.from_file(str(path), shared=False, size=path.stat().st_size, dtype=torch.uint8)
    n = int.from_bytes(bytes(raw[:8].tolist()), "little")
    head = json.loads(bytes(raw[8:8 + n].numpy()))
    out = {}
    for k, v in head.items():
        if k != "__metadata__":
            a, b = v["data_offsets"]
            out[k] = raw[8 + n + a:8 + n + b].clone().view(DT[v["dtype"]]).view(v["shape"])
    return out
