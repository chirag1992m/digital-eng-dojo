"""Local OpenAI-compatible LLM/VLM/Embedding client, JSON repair, and tool prerequisite checks."""
import base64
import json
import os
import pathlib
import re
import shutil
import urllib.error
import urllib.request

from engine.harness import WORK, models_dir


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def hf_hub_cache():
    """Hugging Face cache for GGUF/Whisper weights: a configured models directory, else HF's own HF_HUB_CACHE/HF_HOME rules."""
    d = models_dir()
    if d != WORK / "cache":
        return d
    if os.environ.get("HF_HUB_CACHE"):
        return pathlib.Path(os.environ["HF_HUB_CACHE"]).expanduser()
    return pathlib.Path(os.environ.get("HF_HOME") or "~/.cache/huggingface").expanduser() / "hub"


def hf_env():
    """Environment for subprocesses that download or load Hugging Face models."""
    return {**os.environ, "HF_HUB_CACHE": str(hf_hub_cache())}


def find_ffmpeg():
    """Return path to system ffmpeg or bundled imageio-ffmpeg binary (or None)."""
    sys_bin = shutil.which("ffmpeg")
    if sys_bin:
        return sys_bin
    try:
        import imageio_ffmpeg
        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and pathlib.Path(p).is_file():
            return p
    except Exception:
        pass
    return None


def has_yt_dlp():
    try:
        import yt_dlp  # noqa: F401
        return True
    except ImportError:
        return bool(shutil.which("yt-dlp"))


def has_faster_whisper():
    try:
        import faster_whisper  # noqa: F401
        return "direct"
    except ImportError:
        if shutil.which("uv"):
            return "uv_isolated"
        return None


def ytdlp_js_opts():
    """Detect an installed JS runtime (deno/node/bun) so yt-dlp solves YouTube JS challenges (prevents HTTP 403)."""
    runtimes = {}
    for name in ("deno", "node", "bun"):
        p = shutil.which(name)
        if p:
            runtimes[name] = {"path": p}
            break
    if not runtimes:
        return {}
    return {"js_runtimes": runtimes, "remote_components": ["ejs:github"]}


def strip_thinking(text):
    """Remove `<think>...</think>` reasoning blocks emitted by local reasoning LLMs."""
    if not text:
        return ""
    cleaned = _THINK_RE.sub("", text)
    # Handle unclosed <think> if model hit max_tokens inside thinking
    if "<think>" in cleaned.lower():
        idx = cleaned.lower().rfind("</think>")
        if idx != -1:
            cleaned = cleaned[idx + 8:]
    return cleaned.strip()


def extract_json_object(text):
    """Robustly parse a JSON object or array from local LLM text output."""
    cleaned = strip_thinking(text)
    if not cleaned:
        raise ValueError("Empty LLM response")

    # 1. Direct parse
    try:
        return json.loads(cleaned)
    except ValueError:
        pass

    # 2. Markdown code fence
    m = _FENCE_RE.search(cleaned)
    if m:
        try:
            return json.loads(m.group(1))
        except ValueError:
            pass

    # 3. Outermost balanced {...} or [...]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        if start == -1:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(cleaned)):
            c = cleaned[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == open_ch:
                    depth += 1
                elif c == close_ch:
                    depth -= 1
                    if depth == 0:
                        cand = cleaned[start : i + 1]
                        try:
                            return json.loads(cand)
                        except ValueError:
                            # Minor cleanup: trailing commas before } or ]
                            fixed = re.sub(r",\s*([}\]])", r"\1", cand)
                            try:
                                return json.loads(fixed)
                            except ValueError:
                                break
    raise ValueError(f"Could not parse JSON from model output: {cleaned[:280]}")


class LocalModelClient:
    """Thin stdlib OpenAI-compatible client wired to `LlamaServerManager`."""

    def __init__(self, llama_mgr):
        self.llama_mgr = llama_mgr

    def _headers(self, api_key):
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            h["Authorization"] = f"Bearer {api_key}"
        return h

    def _post_json(self, url, payload, api_key="", timeout=180):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=self._headers(api_key), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read(1500).decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(f"Local model HTTP {e.code} at {url}: {err_body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Could not reach local model at {url}: {e.reason}") from e

    def chat_text(
        self,
        slot,
        settings,
        messages,
        temperature=0.2,
        max_tokens=2048,
        json_mode=False,
        timeout=240,
    ):
        with self.llama_mgr.lease(slot, settings) as ep:
            if not ep:
                raise RuntimeError(f"Model slot `{slot}` is disabled.")
            payload = {
                "model": ep["model"],
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                res = self._post_json(ep["base_url"] + "/chat/completions", payload, ep.get("api_key", ""), timeout=timeout)
            except RuntimeError as e:
                # Some servers reject response_format; retry once without it
                if json_mode and "400" in str(e):
                    payload.pop("response_format", None)
                    res = self._post_json(ep["base_url"] + "/chat/completions", payload, ep.get("api_key", ""), timeout=timeout)
                else:
                    raise
            choices = res.get("choices") or []
            if not choices:
                raise RuntimeError("Local model returned no choices.")
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            return strip_thinking(content)

    def chat_json(self, slot, settings, messages, temperature=0.15, max_tokens=3072, timeout=240):
        """Request strict JSON from local LLM with automatic parse & one-shot repair retry."""
        raw = self.chat_text(
            slot, settings, messages, temperature=temperature, max_tokens=max_tokens, json_mode=True, timeout=timeout
        )
        try:
            return extract_json_object(raw)
        except ValueError as err:
            repair_msgs = [
                {"role": "system", "content": "You fix malformed JSON. Return ONLY valid JSON with no commentary or markdown fences."},
                {"role": "user", "content": f"Fix this into strictly valid JSON (error: {err}):\n\n{raw[:6000]}"},
            ]
            repaired = self.chat_text(
                slot, settings, repair_msgs, temperature=0.0, max_tokens=max_tokens, json_mode=True, timeout=180
            )
            return extract_json_object(repaired)

    def stream_chat(self, slot, settings, messages, temperature=0.3, max_tokens=1600, timeout=240):
        """Yield incremental text deltas from OpenAI-compatible SSE `/chat/completions`."""
        with self.llama_mgr.lease(slot, settings) as ep:
            if not ep:
                raise RuntimeError(f"Model slot `{slot}` is disabled.")
            payload = {
                "model": ep["model"],
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                ep["base_url"] + "/chat/completions",
                data=data,
                headers={**self._headers(ep.get("api_key", "")), "Accept": "text/event-stream"},
                method="POST",
            )
            in_think = False
            buf = ""
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        chunk = line[5:].strip()
                        if chunk == "[DONE]":
                            break
                        try:
                            obj = json.loads(chunk)
                        except ValueError:
                            continue
                        choices = obj.get("choices") or []
                        if not choices:
                            continue
                        delta = (choices[0].get("delta") or {}).get("content") or ""
                        if not delta:
                            continue
                        # Filter out <think>...</think> blocks cleanly while streaming
                        buf += delta
                        while buf:
                            if in_think:
                                end_i = buf.lower().find("</think>")
                                if end_i == -1:
                                    if len(buf) > 16:
                                        buf = buf[-16:]
                                    break
                                buf = buf[end_i + 8:]
                                in_think = False
                            else:
                                start_i = buf.lower().find("<think>")
                                if start_i != -1:
                                    before = buf[:start_i]
                                    if before:
                                        yield before
                                    buf = buf[start_i + 7:]
                                    in_think = True
                                else:
                                    # Keep tail up to 7 chars in case `<think>` straddles chunk boundary
                                    if len(buf) > 8:
                                        yield buf[:-8]
                                        buf = buf[-8:]
                                    break
                    if buf and not in_think:
                        yield buf
            except urllib.error.HTTPError as e:
                err_body = e.read(1000).decode("utf-8", errors="replace")
                raise RuntimeError(f"Local model HTTP {e.code}: {err_body}") from e
            except urllib.error.URLError as e:
                raise RuntimeError(f"Could not reach local model: {e.reason}") from e

    def describe_image(self, settings, image_path, prompt, max_tokens=600, timeout=180):
        """Send a local image file as base64 data URI to the Vision slot and parse JSON."""
        raw_bytes = pathlib.Path(image_path).read_bytes()
        ext = pathlib.Path(image_path).suffix.lower().lstrip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else ("image/webp" if ext == "webp" else "image/png")
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ]
        return self.chat_json("vision", settings, messages, temperature=0.1, max_tokens=max_tokens, timeout=timeout)

    def embed_texts(self, settings, texts, timeout=120):
        """Embed a batch of strings if the embeddings slot is enabled; returns list of vectors or None."""
        cfg = (settings or {}).get("embeddings") or {}
        if cfg.get("mode", "disabled") == "disabled" or not texts:
            return None
        with self.llama_mgr.lease("embeddings", settings) as ep:
            if not ep:
                return None
            payload = {"model": ep["model"], "input": list(texts)}
            res = self._post_json(ep["base_url"] + "/embeddings", payload, ep.get("api_key", ""), timeout=timeout)
            data = sorted(res.get("data") or [], key=lambda x: x.get("index", 0))
            return [d["embedding"] for d in data if "embedding" in d]


def check_prerequisites(settings, llama_mgr):
    """Return full pre-flight readiness status for the Settings & Wizard UI."""
    ff = find_ffmpeg()
    ytdlp = has_yt_dlp()
    fw = has_faster_whisper()
    srv = llama_mgr.status(settings)
    asr_mode = ((settings or {}).get("asr") or {}).get("mode", "smart_hybrid")
    llm_slot = srv["slots"].get("llm", {})
    vis_slot = srv["slots"].get("vision", {})

    llm_ok = bool(llm_slot.get("ready") or (llm_slot.get("mode") == "managed" and llm_slot.get("configured") and srv["llama_server_bin"]))
    vis_ok = bool(
        vis_slot.get("mode") == "disabled"
        or vis_slot.get("ready")
        or (vis_slot.get("mode") == "managed" and vis_slot.get("configured") and srv["llama_server_bin"])
    )
    return {
        "yt_dlp": ytdlp,
        "ffmpeg": bool(ff),
        "ffmpeg_path": ff,
        "faster_whisper": fw,
        "llama_server_bin": srv["llama_server_bin"],
        "asr_mode": asr_mode,
        "llm_ready_or_configured": llm_ok,
        "vision_ready_or_configured": vis_ok,
        "server": srv,
    }
