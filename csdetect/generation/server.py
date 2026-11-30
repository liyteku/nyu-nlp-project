"""Start and stop llama.cpp's llama-server for one model at a time.

A 6 GB GPU holds one model, so each generation pass starts the server with
that pass's GGUF file, waits until it answers on /health, and stops it at
the end. The server listens on 127.0.0.1 only. Its command line and output
are kept in data/raw/generation/server_logs/ (outside git), so that every
batch can be traced to an exact build, file and setting.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import secrets
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = REPO_ROOT / "data" / "raw" / "generation" / "server_logs"
KEY_ENV = "CSDETECT_LLAMA_KEY"  # the per-run API key; read by csdetect.generation.generate.LocalClient


class LlamaServer:
    def __init__(self, server: dict, log_dir: Path = LOG_DIR):
        self.cfg = server
        self.log_dir = log_dir
        self.proc: subprocess.Popen | None = None
        self.model: str | None = None
        self.root = f"http://{server['host']}:{server['port']}"

    # ----------------------------------------------------------------- state

    def _get(self, path: str, timeout: float = 5.0):
        headers = {"Authorization": f"Bearer {os.environ[KEY_ENV]}"} if os.environ.get(KEY_ENV) else {}
        req = urllib.request.Request(self.root + path, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)

    def serving(self) -> str | None:
        """The alias of the model the server on our port serves, or None."""
        try:
            status, body = self._get("/v1/models")
        except (urllib.error.URLError, OSError, ValueError):
            return None
        data = body.get("data") or []
        return data[0]["id"] if status == 200 and data else None

    # ----------------------------------------------------------------- start/stop

    def start(self, name: str, model: dict, timeout: float = 600) -> None:
        """Serve ``model`` (an entry of configs/generation.json), stopping our previous one."""
        if self.serving() == model["api_model"]:
            self.model = name
            return
        self.stop()
        if self.serving() is not None:
            raise RuntimeError(f"another server already listens on {self.root}; stop it first")
        gguf = Path(model["gguf"]).expanduser()
        if not gguf.exists():
            raise FileNotFoundError(f"{gguf} is missing: run scripts/download_models.py")
        binary = REPO_ROOT / self.cfg["binary"]
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # A fresh API key for every run, passed in a file (not on the command line or in
        # the log), so that no other program or web page on this computer can use the server.
        key = secrets.token_hex(16)
        key_file = self.log_dir / ".api_key"
        key_file.write_text(key + "\n", encoding="utf-8")
        os.environ[KEY_ENV] = key
        cmd = [
            str(binary), "-m", str(gguf), "--alias", model["api_model"],
            "--host", self.cfg["host"], "--port", str(self.cfg["port"]),
            "-ngl", str(model.get("gpu_layers", self.cfg.get("gpu_layers", 99))),
            "-c", str(model.get("context", self.cfg.get("context", 8192))),
            "-np", str(self.cfg.get("parallel", 4)), "--jinja", "--no-webui",
            "--api-key-file", str(key_file), *model.get("server_args", []),
        ]
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = self.log_dir / f"{stamp}_{name}.log"
        log = open(log_path, "w", encoding="utf-8", errors="replace")
        log.write("# " + " ".join(cmd) + "\n")
        log.flush()
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(binary.parent))
        self.model, self.log_path = name, log_path
        started = time.time()
        while time.time() - started < timeout:
            if self.proc.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}:\n{tail}")
            try:
                status, body = self._get("/health", timeout=2)
                if status == 200 and body.get("status") == "ok":
                    print(f"llama-server ready with {name} after {time.time() - started:.0f}s (log: {log_path.name})",
                          flush=True)
                    return
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(2)
        self.stop()
        raise TimeoutError(f"llama-server did not become ready in {timeout:.0f}s; see {log_path}")

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=30)
        self.proc, self.model = None, None
        (self.log_dir / ".api_key").unlink(missing_ok=True)
        os.environ.pop(KEY_ENV, None)

    def __enter__(self) -> LlamaServer:
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
