"""Route-local shim over engine.harness so ML/LLM missions can resolve routes/ml_llm/{data,missions} via ROOT."""
import pathlib
from engine.harness import Lab, WORK, emit, find_level_dir, load_module, models_dir, pick_device, probe_device

ROOT = pathlib.Path(__file__).resolve().parent.parent

__all__ = ["Lab", "ROOT", "WORK", "emit", "find_level_dir", "load_module", "models_dir", "pick_device", "probe_device"]
