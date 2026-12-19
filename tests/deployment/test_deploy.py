"""Tests for the deployment entry point, with no model or VK traffic."""
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "deploy.py"
SPEC = importlib.util.spec_from_file_location("deploy", SCRIPT)
deploy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(deploy)


class DeployTest(unittest.TestCase):
    def invoke(self, *args):
        with patch.object(sys, "argv", [str(SCRIPT), *args]):
            return deploy.main()

    @patch.object(deploy, "check_install")
    @patch.object(deploy, "run")
    @patch.object(deploy, "PYTHON")
    def test_bootstrap_reuses_venv_and_bypasses_pip_cache(self, python, run, install):
        python.is_file.return_value = True
        self.assertEqual(self.invoke("bootstrap"), 0)
        self.assertFalse(any("venv" in call.args for call in run.call_args_list))
        run.assert_any_call(python, "-I", "-m", "pip", "install", "--no-cache-dir", ".")
        install.assert_called_once_with()

    @patch.object(deploy, "check_vk_config")
    @patch.object(deploy, "check_install")
    @patch.object(deploy, "check_model")
    @patch.object(deploy, "run")
    def test_wrong_snapshot_stops_before_live_vk(self, run, model, install, vk_config):
        run.side_effect = subprocess.CalledProcessError(1, ["snapshot.py"])
        with patch.object(sys, "stderr", io.StringIO()):
            self.assertEqual(self.invoke("vk", "--live", "--snapshot"), 1)
        run.assert_called_once()
        self.assertIn("--installed-index", run.call_args.args)
        self.assertFalse(run.call_args.kwargs.get("allow_vk_token"))

    def test_reject_snapshot_without_real_index(self):
        for command in (("doctor", "--fixture"), ("vk",), ("api", "--fixture")):
            with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as exc:
                self.invoke(*command, "--snapshot")
            self.assertEqual(exc.exception.code, 2)

    def test_help_public_entrypoint(self):
        result = subprocess.run([sys.executable, str(SCRIPT), "--help"],
                                check=True, capture_output=True)
        self.assertIn(b"{bootstrap,doctor,index,api,vk}", result.stdout)

    @patch.object(deploy, "check_install")
    @patch.object(deploy, "check_model")
    @patch.object(deploy, "check_index")
    @patch.object(deploy, "run")
    def test_offline_vk_is_default(self, run, index, model, install):
        self.assertEqual(self.invoke("vk"), 0)
        run.assert_called_once_with(deploy.PYTHON, "-I", "-m", "magtuai",
                                    "run-vk", "--offline", "--generator", "ollama", "--fixture")
        index.assert_not_called()

    @patch.object(deploy, "check_vk_config")
    @patch.object(deploy, "check_install")
    @patch.object(deploy, "check_model")
    @patch.object(deploy, "check_index")
    @patch.object(deploy, "run")
    def test_explicit_modes(self, run, index, model, install, vk_config):
        for args, expected in [
            (("api", "--fixture"), ("api", "--mode", "ollama", "--fixture-retrieval")),
            (("api",), ("api", "--mode", "ollama", "--rag")),
            (("vk", "--live"), ("run-vk", "--live", "--generator", "ollama")),
            (("vk", "--live", "--fixture"),
             ("run-vk", "--live", "--generator", "ollama", "--fixture"))
        ]:
            with self.subTest(args=args):
                self.assertEqual(self.invoke(*args), 0)
                kwargs = {"allow_vk_token": True} if "--live" in expected else {}
                run.assert_called_with(deploy.PYTHON, "-I", "-m", "magtuai", *expected, **kwargs)
        self.assertEqual(index.call_count, 2)
        self.assertEqual(vk_config.call_count, 2)

    @patch.object(deploy, "check_install")
    @patch.object(deploy, "check_model")
    @patch.object(deploy.subprocess, "run")
    def test_doctor_vk_token_is_only_passed_for_local_config(self, run, model, install):
        with patch.dict(deploy.os.environ, {"VK_GROUP_TOKEN": "test-only"}):
            self.assertEqual(self.invoke("doctor", "--fixture", "--vk"), 0)
            self.assertIn("VkConfig.from_env()", run.call_args.args[0][-1])
            self.assertEqual(run.call_args.kwargs["env"]["VK_GROUP_TOKEN"], "test-only")
            deploy.run(deploy.PYTHON, "-m", "pip", "--version")
            self.assertNotIn("VK_GROUP_TOKEN", run.call_args.kwargs["env"])

    @patch.object(deploy, "check_install")
    @patch.object(deploy, "check_kb")
    @patch.object(deploy, "check_model")
    @patch.object(deploy, "run")
    def test_index_does_not_need_model(self, run, model, kb, install):
        self.assertEqual(self.invoke("index", "--as-of", "2026-12-18"), 0)
        model.assert_not_called()
        run.assert_called_once_with(deploy.PYTHON, "-I", "-m", "magtuai",
                                    "index", "build", "--as-of", "2026-12-18")

    def test_model_remote_or_secret_not_contacted(self):
        with patch.dict(deploy.os.environ, {"OLLAMA_BASE_URL": "http://secret@localhost"}):
            with patch.object(deploy, "build_opener") as opener:
                with self.assertRaisesRegex(ValueError, "локальным"):
                    deploy.check_model({})
                opener.assert_not_called()

    def test_local_model_probe_uses_tags(self):
        manifest = json.loads(deploy.MANIFEST.read_text(encoding="utf-8"))
        model = manifest["defaults"]["model"]
        with patch.dict(deploy.os.environ, {}, clear=True):
            with patch.object(deploy, "build_opener") as opener:
                opener.return_value.open.return_value = io.BytesIO(
                    json.dumps({"models": [{"name": model}]}).encode("utf-8"))
                deploy.check_model(manifest)
                opener.return_value.open.assert_called_once_with(
                    "http://127.0.0.1:11434/api/tags", timeout=5)

    def test_explicit_cpu_warmup_needs_installed_model(self):
        manifest = json.loads(deploy.MANIFEST.read_text(encoding="utf-8"))
        model = manifest["defaults"]["model"]
        with patch.dict(deploy.os.environ, {}, clear=True), patch.object(deploy, "build_opener") as opener:
            send = opener.return_value.open
            send.side_effect = [
                io.BytesIO(b'{"models":[]}'),
                io.BytesIO(json.dumps({"models": [{"name": model}]}).encode()),
                io.BytesIO(json.dumps({"model": model, "done": True}).encode()),
            ]
            with self.assertRaisesRegex(ValueError, "не найдена"):
                deploy.check_model(manifest, warmup=True)
            self.assertEqual(send.call_count, 1)
            deploy.check_model(manifest, warmup=True)
            request = send.call_args.args[0]
            self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
            payload = json.loads(request.data)
            self.assertEqual(payload["messages"], [])
            self.assertEqual(payload["options"]["num_gpu"], 0)
            self.assertEqual(payload["model"], model)
