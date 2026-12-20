"""Token-authenticated HTTP control agent for driving remote GPU jobs.

Uses constant-time token comparison, 1 MiB chunked file streaming, and process-group PID
tracking for background jobs.
"""

from __future__ import annotations

import hmac
import json
import os
import shlex
import signal
import subprocess
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

CHUNK_SIZE = 1 << 20


class ControlAgentServer:
    """Wrapper around ThreadingHTTPServer exposing exec, bg, status, kill, and file transfer."""

    def __init__(
        self,
        token: str,
        *,
        host: str = "127.0.0.1",
        port: int = 7777,
        work_dir: str | Path = "/work",
    ) -> None:
        self.token = token
        self.host = host
        self.port = port
        self.work_dir = Path(work_dir)
        self.log_dir = self.work_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._procs: Dict[str, subprocess.Popen[Any]] = {}
        self._lock = threading.Lock()
        self.httpd = ThreadingHTTPServer((host, port), self._make_handler())
        self.bound_port = int(self.httpd.server_address[1])

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        agent = self

        class Handler(BaseHTTPRequestHandler):
            def _auth(self) -> bool:
                provided = self.headers.get("X-Token", "")
                if not hmac.compare_digest(provided, agent.token):
                    self.send_response(403)
                    self.end_headers()
                    return False
                return True

            def _send_json(self, code: int, obj: Any) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if not self._auth():
                    return
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length) or b"{}")

                if self.path == "/exec":
                    timeout = int(req.get("timeout", 600))
                    try:
                        p = subprocess.run(
                            ["bash", "-lc", req["cmd"]],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            timeout=timeout,
                        )
                        out, rc = p.stdout, p.returncode
                    except subprocess.TimeoutExpired as e:
                        out = (e.stdout or b"") + b"\n[timeout]"
                        rc = -1
                    self._send_json(200, {"rc": rc, "out": out[-200000:].decode("utf-8", errors="replace")})

                elif self.path == "/bg":
                    name = str(req["name"])
                    log_path = agent.log_dir / f"{name}.log"
                    log_f = log_path.open("wb")
                    proc = subprocess.Popen(
                        ["bash", "-lc", req["cmd"]],
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    log_f.close()
                    with agent._lock:
                        agent._procs[name] = proc
                    self._send_json(200, {"name": name, "pid": proc.pid, "log": str(log_path)})

                elif self.path == "/kill":
                    name = str(req["name"])
                    with agent._lock:
                        proc = agent._procs.get(name)
                    if proc is None:
                        self._send_json(404, {"error": f"unknown job {name}"})
                        return
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    self._send_json(200, {"ok": True, "name": name, "pid": proc.pid})

                else:
                    self._send_json(404, {"error": "not found"})

            def do_GET(self) -> None:
                if not self._auth():
                    return
                u = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(u.query)
                if u.path == "/health":
                    self._send_json(200, {"ok": True})
                elif u.path == "/jobs":
                    with agent._lock:
                        info = {
                            k: {"pid": p.pid, "running": p.poll() is None, "rc": p.poll()}
                            for k, p in agent._procs.items()
                        }
                    self._send_json(200, info)
                elif u.path == "/file":
                    path = Path(qs.get("path", [""])[0])
                    if not path.is_file():
                        self._send_json(404, {"error": "file not found"})
                        return
                    size = path.stat().st_size
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    with path.open("rb") as f:
                        while chunk := f.read(CHUNK_SIZE):
                            self.wfile.write(chunk)
                else:
                    self._send_json(404, {"error": "not found"})

            def do_PUT(self) -> None:
                if not self._auth():
                    return
                u = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(u.query)
                if u.path != "/file" or "path" not in qs:
                    self._send_json(400, {"error": "missing path"})
                    return
                dst = Path(qs["path"][0])
                dst.parent.mkdir(parents=True, exist_ok=True)
                remaining = int(self.headers.get("Content-Length", 0))
                with dst.open("wb") as f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(CHUNK_SIZE, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
                self._send_json(200, {"ok": True, "path": str(dst)})

            def log_message(self, *args: Any) -> None:
                pass

        return Handler

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def shutdown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
