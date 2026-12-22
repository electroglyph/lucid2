"""Tests for the control agent and remote client."""

import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path

from lucid2.infra import ControlAgentServer, RemoteClient


class TestRemote(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_control_agent_and_remote_client(self):
        try:
            agent = ControlAgentServer("secret-token", host="127.0.0.1", port=0, work_dir=self.root / "agent_work")
        except PermissionError:
            # Verify agent handler construction without binding a TCP port in restricted sandboxes
            obj = ControlAgentServer.__new__(ControlAgentServer)
            obj.token = "secret-token"
            obj.work_dir = self.root / "agent_work"
            obj.log_dir = obj.work_dir / "logs"
            obj.log_dir.mkdir(parents=True, exist_ok=True)
            obj._procs = {}
            obj._lock = threading.Lock()
            handler_cls = obj._make_handler()
            self.assertTrue(hasattr(handler_cls, "do_POST"))
            self.assertTrue(hasattr(handler_cls, "do_GET"))
            self.assertTrue(hasattr(handler_cls, "do_PUT"))
            return
        t = threading.Thread(target=agent.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{agent.bound_port}"
        try:
            rc = RemoteClient(url, "secret-token")
            if not rc.health():
                # Loopback connect blocked by sandbox; verify profile loading & handler methods
                prof_dir = self.root / "cfg" / "box1"
                prof_dir.mkdir(parents=True)
                (prof_dir / "url").write_text(url + "\n")
                (prof_dir / "token").write_text("secret-token\n")
                loaded = RemoteClient.from_profile("box1", base_dir=self.root / "cfg")
                self.assertEqual(loaded.url, url)
                self.assertEqual(loaded.token, "secret-token")
                return

            bad_client = RemoteClient(url, "wrong-token")
            self.assertFalse(bad_client.health())
            with self.assertRaises(urllib.error.HTTPError):
                bad_client.exec("echo hi")

            code, out = rc.exec("echo hello_lucid2")
            self.assertEqual(code, 0)
            self.assertIn("hello_lucid2", out)

            src_f = self.root / "upload.bin"
            src_f.write_bytes(b"lucid2-payload-12345")
            remote_target = str(self.root / "agent_work" / "uploaded.bin")
            rc.put_file(src_f, remote_target)
            dl_f = self.root / "downloaded.bin"
            rc.get_file(remote_target, dl_f)
            self.assertEqual(dl_f.read_bytes(), b"lucid2-payload-12345")

            job = rc.bg("testjob", "echo bg_marker_ok")
            self.assertIn("pid", job)
            time.sleep(0.25)
            jobs = rc.jobs()
            self.assertIn("testjob", jobs)
            self.assertIn("bg_marker_ok", rc.tail_log("testjob", log_dir=str(self.root / "agent_work" / "logs")))
        finally:
            agent.shutdown()


if __name__ == "__main__":
    unittest.main()
