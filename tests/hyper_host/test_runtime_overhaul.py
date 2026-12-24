"""Ownership, profile isolation, and visible navigation at the real host entry point.

The optional browser test substitutes only the engine wire peer; no synthetic
throughput generated here is a benchmark. Requires playwright + system Chromium.
"""
import contextlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from test_cli import fixture, h, root


class TestOwnedRuntime(unittest.TestCase):
    def test_windows_venv_chain_and_rogue_endpoint(self):
        from serve.owned_ready import owned_port, check_live
        from strata_control import runtime
        ready = {"pid": 300, "bound_host": "127.0.0.1", "bound_port": 8080, "instance_id": "d" * 32}
        tree = {300: 250, 250: 200, 200: 99}
        with patch.object(runtime, "WINDOWS", True), patch.object(runtime.procs, "parent_of", tree.get):
            self.assertEqual(owned_port(ready, 200, 8080), 8080)
            for rec, parent, port in [
                (ready, 199, 8080), (dict(ready, bound_host="127.0.0.2"), 200, 8080),
                (ready, 200, 8000), (dict(ready, bound_port=True), 200, 0),
                (dict(ready, pid=True), 200, 0), (dict(ready, instance_id=""), 200, 0),
            ]:
                with self.assertRaises(RuntimeError): owned_port(rec, parent, port)
        with patch.object(runtime, "WINDOWS", False):
            with self.assertRaises(RuntimeError): owned_port(ready, 200, 8080)
        proof = "1" * 64
        live = {"instance": {"id": ready["instance_id"], "launch_attestation": proof}}
        check_live(ready, live, proof)
        with self.assertRaises(RuntimeError): check_live(ready, live, "2" * 64)
        with self.assertRaises(RuntimeError): check_live(dict(ready, instance_id="e" * 32), live, proof)

    def test_seed_persistence_without_upstream_writes(self):
        with tempfile.TemporaryDirectory() as d:
            w, cf, exe, seed = fixture(d)
            cfg = json.loads(cf.read_text())
            cfg["mtp"] = False
            cfg["args"] += ["--prompt-batch", "2048", "--threads", "15"]
            cfg["args_written"] = list(cfg["args"])
            cfg["user_args"] = ["--expert-profile", str(seed), "--no-draft", "--lookup", "0"]
            def launch(mode):
                with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack, patch.object(h, "default_state", return_value=w/"host-state"):
                    c = h.managed(cfg, w, Path(temp), exe, "fixture", state_mode=mode, stack=stack)
                    p = Path(c["args"][c["args"].index("--expert-profile")+1])
                    assert c["args"] == c["args_written"] and str(p) in c["user_args"]
                    assert c["args"] == [str(p) if v == str(seed) else v for v in cfg["args"]]
                    assert c["mtp"] is False
                    saved = p.read_bytes()
                    if mode == "profile": p.write_bytes(b"learned rows")
                    return saved
            self.assertEqual(launch("profile"), b"test-seed")
            self.assertEqual(launch("profile"), b"learned rows")
            self.assertEqual(launch("isolated"), b"test-seed")
            self.assertEqual(launch("configured"), b"test-seed")
            self.assertEqual(seed.read_bytes(), b"test-seed")
            seed.write_bytes(b"new upstream seed")
            self.assertEqual(launch("profile"), b"new upstream seed")

    def test_trial_does_not_replace_baseline(self):
        import argparse
        with self.assertRaisesRegex(ValueError, "original baseline"):
            h.apply_policy(argparse.Namespace(policy="balanced"), {"perf400_trial": {"qualified": False}})
        h.apply_policy(argparse.Namespace(policy="custom", config="trial.json"), {"perf400_trial": {"qualified": False}})

    @unittest.skipIf(os.name=="nt", "POSIX protocol fixture required")
    def test_live_monitor_and_trace_are_distinct(self):
        try: from playwright.sync_api import sync_playwright
        except ImportError: self.skipTest("playwright unavailable")
        with tempfile.TemporaryDirectory() as d:
            w, cf, exe, seed = fixture(d)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
            with (w/"host.log").open("w+") as log:
                proc=subprocess.Popen([sys.executable,str(root/"hyperstrata.py"),"serve","--config",str(cf),"--exe",str(exe),"--port",str(port),"--allow-concurrent","--startup-timeout","30"],stdout=log,stderr=log,env=dict(os.environ,XDG_DATA_HOME=str(w/"state")))
                try:
                    deadline = time.monotonic()+35
                    while time.monotonic() < deadline:
                        if proc.poll() is not None: self.fail("fixture host exited before READY")
                        if "HyperStrata READY" in (w/"host.log").read_text(): break
                        time.sleep(.1)
                    else: self.fail("fixture host did not report READY")
                    with sync_playwright() as pw:
                        choices = [os.getenv("HYPER_TEST_CHROMIUM"), pw.chromium.executable_path,
                                   shutil.which("chromium"), shutil.which("google-chrome")]
                        executable = next((p for p in choices if p and Path(p).is_file()
                                           and subprocess.run([p,"--version"], capture_output=True, timeout=5).returncode == 0),None)
                        if not executable: self.skipTest("working Chromium binary unavailable")
                        b=pw.chromium.launch(executable_path=executable, args=["--disable-dev-shm-usage"])
                        page=b.new_page()
                        errors=[];page.on("pageerror", lambda e:errors.append(str(e)))
                        url=f"http://127.0.0.1:{port}/"
                        page.goto(url); page.locator("#view-monitor .state-card").wait_for()
                        self.assertEqual(page.locator("#view-chat, #tab-btn-chat, script[src$='hyper-chat.js']").count(),0)
                        self.assertFalse(page.locator("#ttrace").is_visible())
                        page.locator("#tab-btn-ttrace").click()
                        page.locator("#ttrace-body").wait_for(); page.locator("#ttrace-mode").wait_for()
                        self.assertFalse(page.locator("#view-monitor").is_visible())
                        self.assertEqual(page.locator('[role="tabpanel"]:visible').count(),1)
                        self.assertEqual(page.locator("#tab-btn-ttrace").get_attribute("aria-selected"),"true")
                        page.reload();page.locator("#ttrace-body").wait_for()
                        page.locator("#tab-btn-monitor").click();page.locator("#view-monitor").wait_for()
                        self.assertFalse(page.locator("#ttrace").is_visible()); self.assertFalse(errors,errors)
                        b.close()
                finally:
                    if proc.poll() is None:proc.send_signal(signal.SIGTERM)
                    proc.wait(30)


if __name__ == "__main__": unittest.main()
