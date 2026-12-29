"""Managed local `llama-server` lifecycle manager with single-GPU VRAM coordination.

Supports:
- External OpenAI-compatible servers (Ollama, vLLM, LM Studio, or user-run llama-server).
- Managed `llama-server` subprocesses auto-started on demand from local GGUF + mmproj paths
  (or `--hf-repo`), automatically swapped so at most ONE heavy GPU server runs at a time,
  auto-stopped after idle timeout, and cleanly terminated on app shutdown or Dojo PyTorch runs.
"""
import atexit
from contextlib import contextmanager
import json
import os
import pathlib
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

from engine.harness import models_dir
from .providers import hf_env, hf_hub_cache


def _normalize_v1_url(url):
    u = (url or "").strip().rstrip("/")
    if not u:
        return ""
    if not u.endswith("/v1"):
        u = u + "/v1"
    return u


def _probe_http(url, timeout=2.0):
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(4096).decode("utf-8", errors="replace")
            return resp.status, body
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception:
        return 0, ""


def scan_local_ggufs(extra_dirs=None):
    """Discover local `.gguf` and `mmproj*.gguf` files in common cache/model directories."""
    home = pathlib.Path.home()
    roots = [
        models_dir(),
        hf_hub_cache(),
        home / ".cache" / "huggingface" / "hub",
        home / ".cache" / "llama.cpp",
        home / "models",
        home / "Models",
    ]
    for d in extra_dirs or []:
        if d and str(d).strip():
            roots.append(pathlib.Path(str(d).strip()).expanduser())

    seen_real = set()
    models = []
    mmprojs = []
    for root in roots:
        if not root.is_dir():
            continue
        try:
            for dirpath, _dirnames, filenames in os.walk(root, followlinks=True):
                # Avoid deep traversal into unrelated trees
                rel_depth = len(pathlib.Path(dirpath).relative_to(root).parts)
                if rel_depth > 5:
                    continue
                for fn in filenames:
                    if not fn.lower().endswith(".gguf"):
                        continue
                    p = pathlib.Path(dirpath) / fn
                    try:
                        rp = p.resolve()
                        if not rp.is_file() or str(rp) in seen_real:
                            continue
                        size_b = rp.stat().st_size
                        if size_b < 1_000_000:
                            continue
                        seen_real.add(str(rp))
                    except OSError:
                        continue
                    entry = {
                        "path": str(p),
                        "name": fn,
                        "size_gb": round(size_b / (1024 ** 3), 2),
                        "parent": p.parent.name,
                    }
                    if "mmproj" in fn.lower():
                        mmprojs.append(entry)
                    else:
                        models.append(entry)
        except OSError:
            continue

    models.sort(key=lambda x: (x["name"].lower(), -x["size_gb"]))
    mmprojs.sort(key=lambda x: x["name"].lower())
    return {"models": models[:200], "mmprojs": mmprojs[:100]}


class _ManagedInstance:
    def __init__(self, slot, fingerprint, port, proc, cmd, idle_timeout_s):
        self.slot = slot
        self.fingerprint = fingerprint
        self.port = port
        self.proc = proc
        self.cmd = cmd
        self.idle_timeout_s = max(60, int(idle_timeout_s or 600))
        self.started_at = time.time()
        self.last_used = time.time()
        self.in_use = 0
        self.logs = []
        self.ready = False


class LlamaServerManager:
    """Coordinates external and managed `llama-server` instances with single-GPU exclusivity."""

    def __init__(self):
        self.lock = threading.RLock()
        self._active = None  # single active GPU managed instance (LLM or Vision)
        self._embed = None   # optional tiny managed embedding instance
        self._stop_ev = threading.Event()
        self._watcher = threading.Thread(target=self._idle_loop, daemon=True)
        self._watcher.start()
        atexit.register(self.shutdown)

    @staticmethod
    def binary():
        return shutil.which("llama-server")

    def resolve_slot_config(self, slot, settings):
        """Return effective config dict for `slot` ('llm' | 'vision' | 'embeddings')."""
        cfg = dict((settings or {}).get(slot) or {})
        if slot == "vision" and cfg.get("mode") == "same_as_llm":
            base = dict((settings or {}).get("llm") or {})
            base["_shared_with"] = "llm"
            return base
        return cfg

    def _fingerprint(self, slot, cfg):
        return (
            "embeddings" if slot == "embeddings" else "chat",
            (cfg.get("gguf_path") or "").strip(),
            (cfg.get("mmproj_path") or "").strip(),
            (cfg.get("hf_repo") or "").strip(),
            int(cfg.get("ctx_size") or 8192),
            int(cfg.get("gpu_layers") if cfg.get("gpu_layers") is not None else 99),
            int(cfg.get("port") or (18082 if slot == "embeddings" else 18080)),
        )

    def _get_inst(self, is_embed):
        return self._embed if is_embed else self._active

    def _set_inst(self, is_embed, inst):
        if is_embed:
            self._embed = inst
        else:
            self._active = inst

    def _kill_inst(self, inst):
        if not inst:
            return
        proc = inst.proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass

    def _pump_logs(self, inst):
        try:
            for line in inst.proc.stderr:
                inst.logs.append(line.rstrip())
                if len(inst.logs) > 80:
                    del inst.logs[:-80]
        except Exception:
            pass

    def _start_managed(self, slot, cfg):
        bin_path = self.binary()
        if not bin_path:
            raise RuntimeError(
                "Managed llama-server requested, but `llama-server` was not found in PATH. "
                "Install llama.cpp or switch the model slot to External endpoint."
            )
        gguf = (cfg.get("gguf_path") or "").strip()
        mmproj = (cfg.get("mmproj_path") or "").strip()
        hf_repo = (cfg.get("hf_repo") or "").strip()
        if not gguf and not hf_repo:
            raise RuntimeError(
                f"No GGUF path or Hugging Face repo configured for managed `{slot}` slot. "
                "Configure it in Settings -> Local Models."
            )
        if gguf and not pathlib.Path(gguf).expanduser().is_file():
            raise RuntimeError(f"Configured GGUF model file not found: {gguf}")
        if mmproj and not pathlib.Path(mmproj).expanduser().is_file():
            raise RuntimeError(f"Configured mmproj file not found: {mmproj}")

        is_embed = slot == "embeddings"
        port = int(cfg.get("port") or (18082 if is_embed else (18081 if slot == "vision" else 18080)))
        ctx = int(cfg.get("ctx_size") or (4096 if is_embed else 16384))
        ngl = int(cfg.get("gpu_layers") if cfg.get("gpu_layers") is not None else 99)

        cmd = [
            bin_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--ctx-size", str(ctx),
            "--n-gpu-layers", str(ngl),
            "--flash-attn", "auto",
        ]
        if gguf:
            cmd.extend(["--model", str(pathlib.Path(gguf).expanduser())])
        else:
            cmd.extend(["--hf-repo", hf_repo])
        if mmproj:
            cmd.extend(["--mmproj", str(pathlib.Path(mmproj).expanduser())])
        if is_embed:
            cmd.append("--embedding")

        proc = subprocess.Popen(
            cmd,
            env=hf_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        fp = self._fingerprint(slot, cfg)
        inst = _ManagedInstance(slot, fp, port, proc, cmd, cfg.get("idle_timeout_s", 600))
        threading.Thread(target=self._pump_logs, args=(inst,), daemon=True).start()
        self._set_inst(is_embed, inst)

        # Wait until /health returns 200 (loading model can take 5-90s depending on size / HF download)
        deadline = time.time() + 240.0
        health_url = f"http://127.0.0.1:{port}/health"
        while time.time() < deadline:
            if proc.poll() is not None:
                tail = "\n".join(inst.logs[-12:])
                self._set_inst(is_embed, None)
                raise RuntimeError(f"llama-server exited early (code {proc.returncode}).\n{tail}")
            code, body = _probe_http(health_url, timeout=1.5)
            if code == 200:
                try:
                    j = json.loads(body) if body else {}
                    if j.get("status", "ok") == "ok":
                        inst.ready = True
                        inst.last_used = time.time()
                        return inst
                except ValueError:
                    inst.ready = True
                    inst.last_used = time.time()
                    return inst
            time.sleep(0.5)

        self._kill_inst(inst)
        self._set_inst(is_embed, None)
        raise RuntimeError(f"Timed out waiting for llama-server on port {port} to become ready.")

    def ensure_slot(self, slot, settings):
        """Ensure the requested slot is ready and return endpoint info dict (or None if disabled)."""
        cfg = self.resolve_slot_config(slot, settings)
        mode = cfg.get("mode", "external")
        if mode == "disabled":
            return None
        if mode == "external":
            url = _normalize_v1_url(cfg.get("endpoint"))
            if not url:
                raise RuntimeError(f"No external endpoint URL configured for `{slot}`.")
            return {
                "base_url": url,
                "api_key": cfg.get("api_key", ""),
                "model": cfg.get("model", "") or "local-model",
                "managed": False,
                "has_mmproj": True,
            }

        is_embed = slot == "embeddings"
        fp = self._fingerprint(slot, cfg)
        with self.lock:
            cur = self._get_inst(is_embed)
            if cur and cur.proc.poll() is None and cur.fingerprint == fp and cur.ready:
                cur.last_used = time.time()
                inst = cur
            else:
                # Single-GPU exclusivity: stop prior model in this lane before booting a different one
                if cur is not None:
                    self._kill_inst(cur)
                    self._set_inst(is_embed, None)
                inst = self._start_managed(slot, cfg)

            model_label = (
                pathlib.Path(cfg["gguf_path"]).name
                if (cfg.get("gguf_path") or "").strip()
                else (cfg.get("hf_repo") or "local-gguf")
            )
            return {
                "base_url": f"http://127.0.0.1:{inst.port}/v1",
                "api_key": "",
                "model": model_label,
                "managed": True,
                "port": inst.port,
                "has_mmproj": bool((cfg.get("mmproj_path") or "").strip() or (cfg.get("hf_repo") or "").strip()),
            }

    @contextmanager
    def lease(self, slot, settings):
        """Acquire a ready endpoint and hold an active reference so idle auto-stop won't interrupt it."""
        info = self.ensure_slot(slot, settings)
        is_embed = slot == "embeddings"
        inst = None
        if info and info.get("managed"):
            with self.lock:
                inst = self._get_inst(is_embed)
                if inst:
                    inst.in_use += 1
                    inst.last_used = time.time()
        try:
            yield info
        finally:
            if inst is not None:
                with self.lock:
                    inst.in_use = max(0, inst.in_use - 1)
                    inst.last_used = time.time()

    def stop_slot(self, slot=None):
        """Stop managed server for a specific slot or all managed servers."""
        with self.lock:
            if slot in (None, "all", "llm", "vision"):
                if self._active is not None:
                    self._kill_inst(self._active)
                    self._active = None
            if slot in (None, "all", "embeddings"):
                if self._embed is not None:
                    self._kill_inst(self._embed)
                    self._embed = None

    def release_gpu_for_other_work(self):
        """Called before Dojo PyTorch experiments or GPU faster-whisper ASR runs to avoid CUDA OOM."""
        with self.lock:
            if self._active is not None and self._active.in_use == 0:
                self._kill_inst(self._active)
                self._active = None

    def status(self, settings=None):
        """Return live status of managed and external slots for the UI."""
        with self.lock:
            out = {
                "llama_server_bin": self.binary(),
                "active_gpu": None,
                "active_embed": None,
                "slots": {},
            }
            for key, inst in (("active_gpu", self._active), ("active_embed", self._embed)):
                if inst and inst.proc.poll() is None:
                    out[key] = {
                        "slot": inst.slot,
                        "port": inst.port,
                        "ready": inst.ready,
                        "in_use": inst.in_use,
                        "idle_s": round(time.time() - inst.last_used),
                        "idle_timeout_s": inst.idle_timeout_s,
                        "logs_tail": inst.logs[-8:],
                    }
            if settings:
                for slot in ("llm", "vision", "embeddings"):
                    cfg = self.resolve_slot_config(slot, settings)
                    mode = cfg.get("mode", "external")
                    if mode == "disabled":
                        out["slots"][slot] = {"mode": "disabled", "ready": False, "state": "disabled"}
                    elif mode == "external":
                        u = _normalize_v1_url(cfg.get("endpoint"))
                        code, _ = _probe_http(u + "/models", timeout=1.5) if u else (0, "")
                        ok = 200 <= code < 300
                        out["slots"][slot] = {
                            "mode": "external",
                            "endpoint": u,
                            "ready": ok,
                            "state": "ready" if ok else "unreachable",
                            "shared_with": cfg.get("_shared_with"),
                        }
                    else:
                        is_embed = slot == "embeddings"
                        inst = self._get_inst(is_embed)
                        fp = self._fingerprint(slot, cfg)
                        running = bool(inst and inst.proc.poll() is None and inst.fingerprint == fp)
                        configured = bool((cfg.get("gguf_path") or "").strip() or (cfg.get("hf_repo") or "").strip())
                        state = "ready" if (running and inst.ready) else ("starting" if running else ("stopped" if configured else "unconfigured"))
                        out["slots"][slot] = {
                            "mode": "managed",
                            "configured": configured,
                            "running": running,
                            "ready": bool(running and inst.ready),
                            "state": state,
                            "port": inst.port if running else cfg.get("port"),
                            "shared_with": cfg.get("_shared_with"),
                        }
            return out

    def _idle_loop(self):
        while not self._stop_ev.wait(20.0):
            now = time.time()
            with self.lock:
                for is_embed in (False, True):
                    inst = self._get_inst(is_embed)
                    if inst is None:
                        continue
                    if inst.proc.poll() is not None:
                        self._set_inst(is_embed, None)
                        continue
                    if inst.in_use == 0 and (now - inst.last_used) > inst.idle_timeout_s:
                        self._kill_inst(inst)
                        self._set_inst(is_embed, None)

    def shutdown(self):
        self._stop_ev.set()
        self.stop_slot("all")
