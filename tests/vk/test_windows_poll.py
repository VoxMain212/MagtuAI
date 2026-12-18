import subprocess
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from magtuai.vk.client import windows_vk_poll


class WindowsPollTest(unittest.TestCase):
    def setUp(self):
        self.request = Request("https://lp.vk.com/example?key=synthetic-key")
        env = patch.dict("os.environ", {"SystemRoot": "C:/Windows"})
        env.start()
        self.addCleanup(env.stop)

    @patch("magtuai.vk.client.subprocess.run")
    def test_sends_url_through_stdin_and_keeps_tls_verification(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, b'{"ts":"2","updates":[]}\n200')
        self.assertEqual(windows_vk_poll(self.request, 35)["ts"], "2")
        args = run.call_args.args[0]
        self.assertEqual(args[1], "-q")
        self.assertNotIn("--insecure", args)
        self.assertNotIn("--location", args)
        self.assertNotIn("synthetic-key", " ".join(args))
        self.assertIn(b"synthetic-key", run.call_args.kwargs["input"])

    @patch("magtuai.vk.client.subprocess.run")
    def test_rejects_untrusted_host_before_launch(self, run):
        with self.assertRaises(ValueError):
            windows_vk_poll(Request("https://lp.vk.com.example.org/path"), 35)
        run.assert_not_called()

    @patch("magtuai.vk.client.subprocess.run")
    def test_http_error_has_no_request_url_or_body(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, b'synthetic-key\n403')
        with self.assertRaises(HTTPError) as result:
            windows_vk_poll(self.request, 35)
        self.assertEqual(result.exception.code, 403)
        self.addCleanup(result.exception.close)
        self.assertNotIn("synthetic-key", str(result.exception))
