"""Client SDK for driving a remote Lucid2 ControlAgentServer."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple


class RemoteClient:
    """HTTP client talking to `lucid2.infra.agent.ControlAgentServer`."""

    def __init__(self, url: str, token: str, *, default_timeout: int = 900) -> None:
        self.url = url.rstrip("/")
        self.token = token
        self.default_timeout = default_timeout

    @classmethod
    def from_profile(cls, profile: str = "default", base_dir: str | Path = "~/.config/lucid2") -> "RemoteClient":
        d = Path(base_dir).expanduser() / profile
        url = (d / "url").read_text(encoding="utf-8").strip()
        token = (d / "token").read_text(encoding="utf-8").strip()
        return cls(url, token)

    def _call(self, method: str, path: str, body: bytes | None = None, timeout: int | None = None) -> bytes:
        req = urllib.request.Request(
            self.url + path,
            data=body,
            method=method,
            headers={"X-Token": self.token},
        )
        with urllib.request.urlopen(req, timeout=timeout or self.default_timeout) as resp:
            return resp.read()

    def health(self) -> bool:
        try:
            data = json.loads(self._call("GET", "/health", timeout=10))
            return bool(data.get("ok"))
        except Exception:
            return False

    def exec(self, cmd: str, timeout: int = 600) -> Tuple[int, str]:
        payload = json.dumps({"cmd": cmd, "timeout": timeout}).encode("utf-8")
        res = json.loads(self._call("POST", "/exec", payload, timeout=timeout + 60))
        return int(res["rc"]), str(res["out"])

    def bg(self, name: str, cmd: str) -> Dict[str, Any]:
        payload = json.dumps({"name": name, "cmd": cmd}).encode("utf-8")
        return json.loads(self._call("POST", "/bg", payload))

    def jobs(self) -> Dict[str, Any]:
        return json.loads(self._call("GET", "/jobs"))

    def kill(self, name: str) -> Dict[str, Any]:
        payload = json.dumps({"name": name}).encode("utf-8")
        return json.loads(self._call("POST", "/kill", payload))

    def put_file(self, local_path: str | Path, remote_path: str) -> Dict[str, Any]:
        data = Path(local_path).read_bytes()
        q = urllib.parse.quote(remote_path)
        return json.loads(self._call("PUT", f"/file?path={q}", data))

    def get_file(self, remote_path: str, local_path: str | Path) -> Path:
        q = urllib.parse.quote(remote_path)
        data = self._call("GET", f"/file?path={q}")
        p = Path(local_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def tail_log(self, name: str, lines: int = 40, log_dir: str = "/work/logs") -> str:
        _, out = self.exec(f"tail -n {int(lines)} {log_dir}/{name}.log")
        return out
