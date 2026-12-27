#!/usr/bin/env python3
"""Capture Digital Eng Dojo screenshots across Atlassian breakpoints using headless Chrome.

Exit codes:
  0: Screenshots captured successfully.
  2: Headless Chrome/Chromium or local server unavailable (trigger static fallback in SKILL.md).
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[4]

# Official Atlassian breakpoint test viewports: xxs (mobile), s (tablet), m (desktop), l (wide)
DEFAULT_VIEWPORTS = [
    ("xxs-375", 375, 812),
    ("s-768", 768, 1024),
    ("m-1280", 1280, 800),
    ("l-1440", 1440, 900),
]


def find_browser() -> str | None:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def server_ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def pick_free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def resolve_python(explicit: str | None) -> str | None:
    candidates: list[pathlib.Path] = []
    if explicit:
        candidates.append(pathlib.Path(explicit))
    candidates.append(ROOT / ".venv" / "bin" / "python")
    candidates.append(pathlib.Path(sys.executable))
    for py in candidates:
        if not py.exists():
            continue
        check = subprocess.run(
            [str(py), "-c", "import numpy"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if check.returncode == 0:
            return str(py)
    return None


def start_temp_server(port: int, python_bin: str | None) -> subprocess.Popen[bytes] | None:
    py = resolve_python(python_bin)
    if not py:
        return None
    cmd = [py, str(ROOT / "serve.py"), "--port", str(port)]
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.time() + 15
    while time.time() < deadline:
        if proc.poll() is not None:
            return None
        if server_ready(port):
            return proc
        time.sleep(0.3)
    proc.terminate()
    return None


def slugify(route: str) -> str:
    return "hub" if not route else route.replace("/", "_").replace("?", "_").replace("=", "_")


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Dojo UI screenshots across breakpoints.")
    parser.add_argument("--routes", nargs="+", default=[""], help="Hash routes without leading # (empty string = hub).")
    parser.add_argument("--out", default="/tmp/dojo-ui-audit", help="Output directory for PNG screenshots.")
    parser.add_argument("--port", type=int, default=8765, help="Server port (reuses running server if live).")
    parser.add_argument("--python", default=None, help="Optional Python interpreter with project deps installed.")
    parser.add_argument("--dark", action="store_true", help="Also capture forced dark-mode screenshots.")
    args = parser.parse_args()

    browser = find_browser()
    if not browser:
        print("FALLBACK: No headless Chrome/Chromium found in PATH.", file=sys.stderr)
        return 2

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    proc: subprocess.Popen[bytes] | None = None
    port = args.port
    if not server_ready(port):
        port = pick_free_port(port)
        proc = start_temp_server(port, args.python)
        if proc is None:
            print("FALLBACK: Could not start local Digital Eng Dojo server (run `uv sync` or pass `--python`).", file=sys.stderr)
            return 2

    themes = [("light", [])]
    if args.dark:
        themes.append(("dark", ["--force-dark-mode"]))

    try:
        captured: list[str] = []
        for theme_name, extra_flags in themes:
            for route in args.routes:
                url = f"http://127.0.0.1:{port}/" + (f"#{route}" if route else "")
                rslug = slugify(route)
                for vp_name, w, h in DEFAULT_VIEWPORTS:
                    png = out_dir / f"{rslug}__{vp_name}__{theme_name}.png"
                    cmd = [
                        browser,
                        "--headless=new",
                        "--disable-gpu",
                        "--hide-scrollbars",
                        "--virtual-time-budget=3000",
                        f"--window-size={w},{h}",
                        f"--screenshot={png}",
                        *extra_flags,
                        url,
                    ]
                    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=30)
                    if res.returncode != 0 or not png.exists():
                        print(f"WARN: Failed capturing {url} at {vp_name}: {res.stderr.decode('utf-8', 'ignore')[:200]}", file=sys.stderr)
                    else:
                        captured.append(str(png))
        for p in captured:
            print(p)
        return 0 if captured else 2
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
