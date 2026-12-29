"""Curated local model presets and Hugging Face downloader for Digital Eng Dojo video courses.

Models are NEVER committed to git. They are downloaded locally into `models_dir` if set, else the
Hugging Face cache (or a custom `--dir`) and automatically wired into `workspace/custom_routes/settings.json`.
"""
import pathlib
import shutil
import subprocess
import sys

from engine.harness import probe_device
from .providers import hf_env, hf_hub_cache


MODEL_PRESETS = {
    "compact": {
        "label": "Compact (6–8 GB VRAM / CPU)",
        "min_vram_gb": 6,
        "download_gb": 3.9,
        "description": "Fast 4B unified multimodal VLM+LLM (Qwen3.5-4B Q4_K_M + mmproj) + Whisper small.",
        "llm": {
            "hf_repo": "unsloth/Qwen3.5-4B-GGUF",
            "gguf_file": "Qwen3.5-4B-Q4_K_M.gguf",
            "mmproj_file": "mmproj-F16.gguf",
            "ctx_size": 12288,
            "gpu_layers": 99,
        },
        "whisper_model": "small",
        "embeddings": {
            "hf_repo": "ggml-org/embeddinggemma-300m-GGUF",
            "gguf_file": "embeddinggemma-300M-Q8_0.gguf",
        },
    },
    "balanced": {
        "label": "Balanced (10–16 GB VRAM)",
        "min_vram_gb": 10,
        "download_gb": 7.1,
        "description": "Strong slide/code vision & course synthesis (Qwen2.5-VL-7B Q4_K_M + mmproj) + Whisper large-v3-turbo.",
        "llm": {
            "hf_repo": "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
            "gguf_file": "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            "mmproj_file": "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
            "ctx_size": 16384,
            "gpu_layers": 99,
        },
        "whisper_model": "large-v3-turbo",
        "embeddings": {
            "hf_repo": "ggml-org/embeddinggemma-300m-GGUF",
            "gguf_file": "embeddinggemma-300M-Q8_0.gguf",
        },
    },
    "pro": {
        "label": "Pro (20–24 GB VRAM, e.g. RTX 3090 / 4090)",
        "min_vram_gb": 20,
        "download_gb": 17.2,
        "description": "High-capability MoE multimodal VLM+LLM (Gemma 4 26B-A4B QAT Q4_0 + mmproj, 4B active params) + Whisper large-v3-turbo.",
        "llm": {
            "hf_repo": "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
            "gguf_file": "gemma-4-26B_q4_0-it.gguf",
            "mmproj_file": "gemma-4-26B-it-mmproj.gguf",
            "ctx_size": 16384,
            "gpu_layers": 99,
        },
        "whisper_model": "large-v3-turbo",
        "embeddings": {
            "hf_repo": "ggml-org/embeddinggemma-300m-GGUF",
            "gguf_file": "embeddinggemma-300M-Q8_0.gguf",
        },
    },
}


def recommend_preset(device_info=None):
    """Pick the best preset for the detected hardware VRAM."""
    info = device_info if device_info is not None else probe_device("torch")
    vram = info.get("vram_gb")
    if vram is None:
        return "compact"
    if float(vram) >= 20.0:
        return "pro"
    if float(vram) >= 10.0:
        return "balanced"
    return "compact"


def download_hf_file(repo_id, filename, local_dir=None):
    """Download a single GGUF file from Hugging Face Hub into the local cache (or `local_dir`)."""
    from huggingface_hub import hf_hub_download

    kwargs = {"repo_id": repo_id, "filename": filename, "cache_dir": str(hf_hub_cache())}
    if local_dir:
        kwargs["local_dir"] = str(pathlib.Path(local_dir).expanduser())
    return str(pathlib.Path(hf_hub_download(**kwargs)).resolve())


def prewarm_faster_whisper(model_name):
    """Download & cache the faster-whisper CTranslate2 model locally so first transcription is instant."""
    script = (
        "import sys; from faster_whisper.utils import download_model; "
        "p = download_model(sys.argv[1]); print(p)"
    )
    try:
        import faster_whisper  # noqa: F401
        cmd = [sys.executable, "-c", script, model_name]
    except ImportError:
        uv = shutil.which("uv")
        if not uv:
            raise RuntimeError("`uv` not found in PATH to pre-warm faster-whisper.")
        cmd = [uv, "run", "--no-project", "--with", "faster-whisper", "python", "-c", script, model_name]

    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=hf_env())
    if r.returncode != 0:
        raise RuntimeError(f"Failed to download faster-whisper `{model_name}`:\n{r.stderr.strip()[-600:]}")
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    return lines[-1] if lines else model_name


def build_settings_patch(gguf_path, mmproj_path, ctx_size, gpu_layers, whisper_model, embed_gguf_path=None):
    """Build a `settings.json` patch wiring downloaded local models for managed `llama-server`."""
    patch = {
        "llm": {
            "mode": "managed",
            "gguf_path": str(gguf_path),
            "mmproj_path": str(mmproj_path or ""),
            "hf_repo": "",
            "ctx_size": int(ctx_size),
            "gpu_layers": int(gpu_layers),
        },
        "vision": {
            "mode": "same_as_llm" if mmproj_path else "disabled",
        },
        "asr": {
            "mode": "smart_hybrid",
            "whisper_model": str(whisper_model),
        },
    }
    if embed_gguf_path:
        patch["embeddings"] = {
            "mode": "managed",
            "gguf_path": str(embed_gguf_path),
            "hf_repo": "",
        }
    return patch
