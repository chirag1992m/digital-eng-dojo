"""Download and auto-configure local models for Digital Eng Dojo's "Make Your Own Route" feature.

Models are downloaded to `models_dir` if set, else your Hugging Face cache (never tracked in git) and wired into
`workspace/custom_routes/settings.json` so managed `llama-server` and `faster-whisper` work
out of the box with zero manual path setup.

Examples:
    uv run python tools/setup_models.py --list
    uv run python tools/setup_models.py                  # auto-picks preset for your GPU VRAM
    uv run python tools/setup_models.py --preset pro     # Gemma 4 26B-A4B multimodal + Whisper turbo
    uv run python tools/setup_models.py --preset compact --with-embeddings
    uv run python tools/setup_models.py --status
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.harness import WORK, probe_device
from engine.video_course.llama_manager import LlamaServerManager
from engine.video_course.model_presets import (
    MODEL_PRESETS,
    build_settings_patch,
    download_hf_file,
    prewarm_faster_whisper,
    recommend_preset,
)
from engine.video_course.providers import check_prerequisites
from engine.video_course.store import CustomRouteStore


def print_presets(dev):
    rec = recommend_preset(dev)
    vram_str = f"{dev['vram_gb']} GB VRAM" if dev.get("vram_gb") else "no CUDA VRAM detected"
    print(f"Detected hardware: {dev.get('label', 'CPU')} ({vram_str})")
    print(f"Recommended preset: {rec}\n")
    for name, p in MODEL_PRESETS.items():
        tag = "  <-- recommended" if name == rec else ""
        print(f"  {name:10s}  {p['label']}  (~{p['download_gb']} GB){tag}")
        print(f"              {p['description']}")
        print(f"              LLM+VLM : {p['llm']['hf_repo']} ({p['llm']['gguf_file']} + {p['llm']['mmproj_file']})")
        print(f"              ASR     : faster-whisper `{p['whisper_model']}` (Smart Hybrid fallback)")
        print(f"              Embed   : {p['embeddings']['hf_repo']} (optional via --with-embeddings)\n")


def print_status(store):
    settings = store.get_settings()
    mgr = LlamaServerManager()
    try:
        h = check_prerequisites(settings, mgr)
    finally:
        mgr.shutdown()
    print(f"Settings file : {store.settings_path}")
    print(f"yt-dlp        : {'OK' if h['yt_dlp'] else 'MISSING (run: uv sync --extra video)'}")
    print(f"ffmpeg        : {h['ffmpeg_path'] or 'MISSING (run: uv sync --extra video)'}")
    print(f"llama-server  : {h['llama_server_bin'] or 'NOT IN PATH (install llama.cpp or use External URL)'}")
    print(f"faster-whisper: {h['faster_whisper'] or 'MISSING'}")
    for slot in ("llm", "vision", "embeddings"):
        cfg = settings.get(slot) or {}
        st = (h["server"]["slots"] or {}).get(slot, {})
        mode = cfg.get("mode")
        if mode == "managed":
            target = cfg.get("gguf_path") or cfg.get("hf_repo") or "(not configured)"
        elif mode == "external":
            target = cfg.get("endpoint") or "(not configured)"
        elif mode == "same_as_llm":
            target = "(shared with llm)"
        else:
            target = "(disabled)"
        print(f"  {slot:11s} : mode={mode}  state={st.get('state')}  target={target}")
        if cfg.get("mmproj_path"):
            print(f"                mmproj={cfg['mmproj_path']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download & configure local models for YouTube Course Routes.")
    ap.add_argument("--preset", choices=["auto", *MODEL_PRESETS.keys()], default="auto", help="Hardware preset to download (default: auto)")
    ap.add_argument("--list", action="store_true", help="List available presets and recommended choice for this machine")
    ap.add_argument("--status", action="store_true", help="Show current local model configuration and prerequisite status")
    ap.add_argument("--hf-repo", default="", help="Custom Hugging Face GGUF repo ID (overrides preset LLM/VLM)")
    ap.add_argument("--gguf", default="", help="GGUF filename inside --hf-repo")
    ap.add_argument("--mmproj", default="", help="Optional mmproj filename inside --hf-repo for Vision")
    ap.add_argument("--whisper", default="", help="Override faster-whisper model name (e.g. small, medium, large-v3-turbo)")
    ap.add_argument("--with-embeddings", action="store_true", help="Also download the lightweight embedding GGUF (~0.33 GB)")
    ap.add_argument("--skip-whisper", action="store_true", help="Skip pre-warming the faster-whisper ASR model")
    ap.add_argument("--dir", default="", help="Optional local directory to download GGUFs into instead of HF cache")
    ap.add_argument("--no-config", action="store_true", help="Download models without modifying workspace/custom_routes/settings.json")
    args = ap.parse_args(argv)

    store = CustomRouteStore(WORK)
    if args.status:
        print_status(store)
        return 0

    dev = probe_device("torch")
    if args.list:
        print_presets(dev)
        return 0

    preset_name = recommend_preset(dev) if args.preset == "auto" else args.preset
    preset = MODEL_PRESETS[preset_name]
    local_dir = args.dir.strip() or None

    if args.hf_repo:
        if not args.gguf:
            ap.error("--gguf filename is required when using --hf-repo.")
        repo_id, gguf_file, mmproj_file = args.hf_repo.strip(), args.gguf.strip(), args.mmproj.strip()
        ctx_size, gpu_layers = 16384, 99
    else:
        repo_id = preset["llm"]["hf_repo"]
        gguf_file = preset["llm"]["gguf_file"]
        mmproj_file = preset["llm"]["mmproj_file"]
        ctx_size = preset["llm"]["ctx_size"]
        gpu_layers = preset["llm"]["gpu_layers"]
        print(f"Using preset `{preset_name}` ({preset['label']}) for {dev.get('label', 'CPU')}.")

    whisper_model = args.whisper.strip() or preset["whisper_model"]

    print(f"\n[1/3] Downloading LLM+VLM GGUF: {repo_id} / {gguf_file}")
    gguf_path = download_hf_file(repo_id, gguf_file, local_dir=local_dir)
    print(f"      Saved: {gguf_path}")

    mmproj_path = ""
    if mmproj_file:
        print(f"[1b/3] Downloading Vision projector: {repo_id} / {mmproj_file}")
        mmproj_path = download_hf_file(repo_id, mmproj_file, local_dir=local_dir)
        print(f"      Saved: {mmproj_path}")

    embed_path = None
    if args.with_embeddings:
        emb = preset["embeddings"]
        print(f"\n[2/3] Downloading Embeddings GGUF: {emb['hf_repo']} / {emb['gguf_file']}")
        embed_path = download_hf_file(emb["hf_repo"], emb["gguf_file"], local_dir=local_dir)
        print(f"      Saved: {embed_path}")
    else:
        print("\n[2/3] Skipping optional embeddings GGUF (SQLite FTS5 search is always enabled; pass --with-embeddings to add hybrid vectors).")

    if args.skip_whisper:
        print("\n[3/3] Skipping faster-whisper pre-warm (--skip-whisper).")
    else:
        print(f"\n[3/3] Pre-warming local faster-whisper `{whisper_model}` (isolated uv cache)…")
        wpath = prewarm_faster_whisper(whisper_model)
        print(f"      Cached: {wpath}")

    if not args.no_config:
        patch = build_settings_patch(gguf_path, mmproj_path, ctx_size, gpu_layers, whisper_model, embed_gguf_path=embed_path)
        store.update_settings(patch)
        print(f"\nUpdated {store.settings_path} — ready to run `uv run serve.py`!")
    else:
        print("\nDownloads complete (--no-config set, settings.json untouched).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
