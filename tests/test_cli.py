"""Black-box CLI and protocol contract tests for `supertonic-tts`.

Model-free tests run everywhere (including CI). Set SUPERTONIC_TEST_CACHE to a folder
containing a cached Supertonic 3 model (`supertonic-tts --cache-folder DIR download-model`)
to also run real ONNX inference, deterministic seeding, batch synthesis, and worker
session-reuse tests.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import wave


ROOT = Path(__file__).resolve().parents[1]
VERSION_LINE = b'{"protocol":1,"version":"0.1.0"}\n'
DEFAULT_MODEL = "hf://Supertone/supertonic-3"
PINNED_REVISION = "3cadd1ee6394adea1bd021217a0e650ede09a323"


def lines(data):
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line]


class RustCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        selected = os.environ.get("TEST_CLI_LANGUAGE")
        if selected not in (None, "none", "go", "rust", "cpp"):
            raise RuntimeError("TEST_CLI_LANGUAGE must be none, go, rust, or cpp")
        if selected == "none":
            raise unittest.SkipTest("CLI toolchains disabled by TEST_CLI_LANGUAGE=none")
        config = json.loads((ROOT / "template.json").read_text(encoding="utf-8"))
        if config.get("language") != "rust":
            raise RuntimeError("template.json must configure the rust CLI")
        if selected not in (None, "rust"):
            raise RuntimeError("TEST_CLI_LANGUAGE selects " + selected + " but template.json configures rust")
        missing = [tool for tool in ("cargo", "rustc") if shutil.which(tool) is None]
        if missing:
            if selected is not None:
                raise RuntimeError("selected rust toolchain unavailable: " + ", ".join(missing))
            raise unittest.SkipTest("unavailable toolchain: " + ", ".join(missing))
        scratch = tempfile.TemporaryDirectory(prefix=".cli-test path ", dir=Path(__file__).parent)
        cls.addClassCleanup(scratch.cleanup)
        cls.root = Path(scratch.name)
        source = cls.root / "source"
        shutil.copytree(ROOT / "cli", source, ignore=shutil.ignore_patterns("target", "build"))
        environment = os.environ.copy()
        environment.pop("CARGO_BUILD_TARGET", None)
        ci_target = os.environ.get("CLI_TARGET")
        target = ROOT / "build" / (ci_target + "/cargo" if ci_target else "test-cli-target")
        environment["CARGO_TARGET_DIR"] = str(target)
        if sys.platform == "darwin":
            environment["MACOSX_DEPLOYMENT_TARGET"] = "11.0"
        name = config["cli"] + (".exe" if os.name == "nt" else "")
        result = subprocess.run(
            ["cargo", "build", "--release", "--locked"],
            cwd=source,
            env=environment,
            capture_output=True,
            timeout=1800,
        )
        if result.returncode:
            raise RuntimeError("build failed:\n" + result.stderr.decode("utf-8", errors="replace"))
        folder = cls.root / "executables with spaces 日本語"
        folder.mkdir()
        cls.executable = folder / name
        shutil.copy2(target / "release" / name, cls.executable)

    def run_cli(self, arguments, stdin=b"", timeout=30, env=None):
        environment = os.environ.copy()
        for key in list(environment):
            if key.startswith("SUPERTONIC_"):
                environment.pop(key, None)
        environment.update(env or {})
        return subprocess.run(
            [os.fspath(self.executable), *arguments],
            input=stdin,
            capture_output=True,
            timeout=timeout,
            env=environment,
        )

    def folder(self, name):
        path = self.root / (name + " 日本語 ' quote" if os.name == "posix" else name + " 日本語")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def error(self, result, status, code):
        self.assertEqual(result.returncode, status, result)
        self.assertEqual(result.stdout, b"")
        payload = json.loads(result.stderr)
        self.assertEqual(payload["protocol"], 1)
        self.assertEqual(payload["error"]["code"], code, payload)
        return payload["error"]

    def test_version_and_metadata(self):
        result = self.run_cli(["--version"])
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, VERSION_LINE, b""))
        describe = self.run_cli(["version"])
        self.assertEqual(describe.returncode, 0, describe.stderr)
        payload = json.loads(describe.stdout)
        version = json.loads((ROOT / "template.json").read_text(encoding="utf-8"))["version"]
        self.assertEqual(payload["protocol"], 1)
        self.assertEqual(payload["version"], version)
        self.assertEqual(payload["engine"], "supertonic")
        self.assertEqual(payload["default_model"], DEFAULT_MODEL)
        self.assertEqual(payload["pinned_revision"], PINNED_REVISION)
        self.assertEqual(payload["license"]["id"], "OpenRAIL-M")

    def test_discovery_commands(self):
        cache = self.folder("discovery-cache")
        langs = json.loads(self.run_cli(["--cache-folder", str(cache), "languages"]).stdout)
        codes = [entry["code"] for entry in langs["languages"]]
        self.assertEqual(len(codes), 32)
        for code in ("en", "ja", "ko", "de", "na"):
            self.assertIn(code, codes)

        models = json.loads(self.run_cli(["--cache-folder", str(cache), "models"]).stdout)
        self.assertEqual(models["models"][0]["model"], DEFAULT_MODEL)
        self.assertEqual(models["models"][0]["revision"], PINNED_REVISION)
        self.assertEqual(models["models"][0]["quantizations"], ["fp32"])
        self.assertFalse(models["models"][0]["cached"])

        voices = json.loads(self.run_cli(["--cache-folder", str(cache), "voices"]).stdout)
        names = [v["name"] for v in voices["voices"]]
        for preset in ("M1", "M5", "F1", "F5"):
            self.assertIn(preset, names)

        devices = json.loads(self.run_cli(["devices"]).stdout)
        self.assertEqual(devices["protocol"], 1)
        self.assertIsInstance(devices["devices"], list)

        doc = json.loads(self.run_cli(["--cache-folder", str(cache), "--offline", "doctor"]).stdout)
        self.assertEqual(doc["protocol"], 1)
        self.assertEqual(doc["pinned_revision"], PINNED_REVISION)
        self.assertFalse(doc["model_cached"])

    def test_dry_run_and_validation(self):
        text = 'Hello "4D" 世界 <laugh>\nLine 2 & $(not-shell)'
        req = {
            "protocol": 1,
            "engine": "supertonic",
            "job_id": "dry-1",
            "text": text,
            "language": "ja",
            "voice": "F1",
            "rate": 1.2,
            "steps": 12,
            "tags": "strip",
            "output": {"mode": "both", "file": str(self.folder("out") / "speech.wav"), "sampleRate": 24000},
        }
        res = self.run_cli(["--request", "-", "synthesize", "--dry-run"], stdin=json.dumps(req).encode())
        self.assertEqual(res.returncode, 0, res.stderr)
        payload = json.loads(res.stdout)
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["job"]["text"], text)
        self.assertEqual(payload["job"]["language"], "ja")
        self.assertEqual(payload["job"]["output"]["sampleRate"], 24000)

        # @file UTF-8 text input
        text_file = self.folder("txt") / "input.txt"
        text_file.write_text("こんにちは、世界。", encoding="utf-8")
        res_file = self.run_cli(["synthesize", "@" + str(text_file), str(self.folder("out") / "f.wav"), "--dry-run"])
        self.assertEqual(res_file.returncode, 0, res_file.stderr)
        self.assertEqual(json.loads(res_file.stdout)["job"]["text"], "こんにちは、世界。")

        # Rejections
        bad_cases = [
            ({"protocol": 2, "text": "Hi", "output": {"mode": "device"}}, "protocol_mismatch"),
            ({"protocol": 1, "engine": "other", "text": "Hi", "output": {"mode": "device"}}, "engine_mismatch"),
            ({"protocol": 1, "text": "Hi", "language": "xx", "output": {"mode": "device"}}, "unsupported_language"),
            ({"protocol": 1, "text": "Hi", "rate": 1.0, "speed": 1.1, "output": {"mode": "device"}}, "invalid_request"),
            ({"protocol": 1, "text": "Hi", "quantization": "fp16", "output": {"mode": "device"}}, "quantization_unavailable"),
            ({"protocol": 1, "text": "   \t\n", "output": {"mode": "device"}}, "empty_text"),
            ({"protocol": 1, "text": "Hi", "steps": 0, "output": {"mode": "device"}}, "invalid_argument"),
            ({"protocol": 1, "text": "Hi", "unknown": 1, "output": {"mode": "device"}}, "invalid_request"),
            ({"protocol": 1, "text": "Hi", "output": {"mode": "file", "file": "/tmp/a.mp3"}}, "unsupported_format"),
        ]
        for body, code in bad_cases:
            with self.subTest(code=code):
                r = self.run_cli(["--request", "-", "synthesize", "--dry-run"], stdin=json.dumps(body).encode())
                self.error(r, 2, code)

    def test_offline_missing_model_fails_without_network(self):
        cache = self.folder("empty-offline")
        out_wav = self.folder("offline-out") / "never.wav"
        res = self.run_cli([
            "--cache-folder", str(cache), "--offline",
            "synthesize", "Offline test.", str(out_wav),
        ])
        self.assertEqual(res.returncode, 1)
        ev = lines(res.stdout)
        self.assertEqual(ev[-1]["event"], "error")
        self.assertEqual(ev[-1]["error"]["code"], "model_not_cached")
        self.assertFalse(out_wav.exists())

        dl = self.run_cli(["--cache-folder", str(cache), "--offline", "download-model"])
        self.error(dl, 1, "model_not_cached")

    def test_serve_control_protocol_and_shutdown_file(self):
        cache = self.folder("serve-cache")
        state = self.folder("serve-state")
        out_wav = self.folder("serve-out") / "miss.wav"
        proc = subprocess.Popen(
            [os.fspath(self.executable), "--cache-folder", str(cache), "--offline", "serve", "--state-dir", str(state)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            proc.stdin.write(b'{"protocol":1,"operation":"ping","token":"t1"}\n')
            proc.stdin.write(b'{"protocol":2,"operation":"ping"}\n')
            proc.stdin.write(
                json.dumps({
                    "protocol": 1,
                    "operation": "synthesize",
                    "job_id": "s1",
                    "text": "Hello offline.",
                    "output": {"mode": "file", "file": str(out_wav)},
                }).encode("utf-8") + b"\n"
            )
            proc.stdin.flush()

            deadline = time.monotonic() + 15
            job_file = state / "jobs" / "s1.json"
            while time.monotonic() < deadline:
                if job_file.exists():
                    status = json.loads(job_file.read_text(encoding="utf-8"))
                    if status.get("finished"):
                        break
                time.sleep(0.05)
            self.assertTrue((state / "server.json").exists())
            (state / "control" / "shutdown").write_text("", encoding="utf-8")
            stdout, stderr = proc.communicate(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

        self.assertEqual(proc.returncode, 0, stderr)
        ev = lines(stdout)
        names = [e["event"] for e in ev]
        self.assertEqual(names[0], "ready")
        self.assertIn("pong", names)
        self.assertEqual(names[-2:], ["shutting_down", "stopped"])
        s1 = json.loads((state / "jobs" / "s1.json").read_text(encoding="utf-8"))
        self.assertEqual((s1["state"], s1["error"]["code"]), ("failed", "model_not_cached"))
        self.assertFalse((state / "server.json").exists())

    @unittest.skipUnless(os.name == "posix", "raw byte arguments require POSIX")
    def test_malformed_utf8(self):
        for raw in (b"\x80", b"\xff", b"valid\xfe"):
            r = subprocess.run([os.fspath(self.executable), b"synthesize", raw, b"out.wav"], capture_output=True, timeout=10)
            self.error(r, 2, "invalid_argument")

    def model_cache(self):
        cache = os.environ.get("SUPERTONIC_TEST_CACHE")
        if not cache:
            self.skipTest("set SUPERTONIC_TEST_CACHE to a cached Supertonic 3 folder to run ONNX inference tests")
        return Path(cache)

    def test_real_synthesis_multilingual_seed_and_resample(self):
        cache = self.model_cache()
        out = self.folder("synth-out")
        w1 = out / "en1.wav"
        w2 = out / "en2.wav"
        for target in (w1, w2):
            res = self.run_cli([
                "--cache-folder", str(cache), "--offline",
                "synthesize", "Hello <laugh> world.", str(target), "--seed", "42", "--overwrite",
            ], timeout=120)
            self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(hashlib.sha256(w1.read_bytes()).hexdigest(), hashlib.sha256(w2.read_bytes()).hexdigest())

        for lang, voice, text, sr in (
            ("ja", "F1", "こんにちは、世界。", 44100),
            ("ko", "M2", "안녕하세요.", 44100),
            ("de", "F2", "Guten Tag.", 24000),
        ):
            wav_path = out / f"{lang}.wav"
            res = self.run_cli([
                "--cache-folder", str(cache), "--offline",
                "synthesize", text, str(wav_path),
                "--language", lang, "--voice", voice,
                "--output-sample-rate", str(sr), "--overwrite",
            ], timeout=120)
            self.assertEqual(res.returncode, 0, res.stderr)
            with wave.open(str(wav_path), "rb") as w:
                self.assertEqual((w.getnchannels(), w.getframerate(), w.getsampwidth()), (1, sr, 2))
                self.assertGreater(w.getnframes(), 0)

    def test_real_worker_reuses_loaded_sessions(self):
        cache = self.model_cache()
        state = self.folder("worker-state")
        out = self.folder("worker-out")
        cmds = "\n".join([
            json.dumps({"protocol": 1, "operation": "synthesize", "job_id": "w1", "text": "First.", "output": {"mode": "file", "file": str(out / "w1.wav"), "overwrite": True}}),
            json.dumps({"protocol": 1, "operation": "synthesize", "job_id": "w2", "text": "Second.", "language": "ja", "voice": "F1", "output": {"mode": "file", "file": str(out / "w2.wav"), "overwrite": True}}),
        ]) + "\n"
        res = self.run_cli(
            ["--cache-folder", str(cache), "--offline", "serve", "--state-dir", str(state)],
            stdin=cmds.encode("utf-8"),
            timeout=180,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        ev = lines(res.stdout)
        self.assertEqual(sum(1 for e in ev if e["event"] == "model_loaded"), 1)
        self.assertEqual(sum(1 for e in ev if e["event"] == "completed"), 2)


if __name__ == "__main__":
    unittest.main()
