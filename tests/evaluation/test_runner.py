from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
import unittest

from magtuai.api import create_server
from magtuai.evaluation import run_suite
from magtuai.evaluation.generation import compare_generation, run_generation

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads((ROOT / "contracts/example.v1.json").read_text(encoding="utf-8"))


@contextmanager
def serve(server):
    t = Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        t.join()


def http_stub(health, action):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_value(self, status, value):
            data = value if isinstance(value, bytes) else json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            self.send_value(200, health)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_value(*action(payload))

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.suite = self.directory / "suite.jsonl"
        self.metadata = self.directory / "metadata.json"
        self.out = self.directory / "run"
        self.data = deepcopy(FIXTURE["run"])
        self.case = deepcopy(FIXTURE["case"])
        self.write_meta()

    def write_meta(self):
        self.metadata.write_text(json.dumps(self.data), encoding="utf-8")

    def run_rag(self, url, timeout=.5):
        return run_suite(self.suite, self.out, base_url=url, metadata_path=self.metadata,
                         timeout_seconds=timeout)

    def test_real_project_fixture_and_no_overwrite(self):
        write_jsonl(self.suite, [self.case])
        with serve(create_server(ROOT / "contracts", mode="fixture", port=0)) as url:
            self.run_rag(url)
            with self.assertRaises(FileExistsError):
                self.run_rag(url)
        self.assertEqual(self.suite.read_bytes(), (self.out / "cases.jsonl").read_bytes())
        self.assertEqual(json.loads((self.out / "run.json").read_text())["benchmark_digest"],
                         sha256(self.suite.read_bytes()).hexdigest())
        self.assertEqual(rows(self.out / "observations.jsonl")[0]["answer"]["status"], "answered")
        self.assertEqual(len(rows(self.out / "timings.jsonl")), 1)
        self.assertFalse(rows(self.out / "failures.jsonl"))

    def test_http_errors_timeout_invalid_json_wrong_digest_continue(self):
        data = FIXTURE["observation"]
        ok = {k: data[k] for k in ("answer", "rendered_text", "context", "elapsed_ms")}
        ok["mode"] = "fixture"
        wrong = deepcopy(ok)
        wrong["answer"]["trace"]["knowledge_digest"] = "1" * 64
        unavailable = deepcopy(ok)
        unavailable["answer"].update(status="unavailable", citations=[])
        unavailable["answer"]["trace"]["error_code"] = "model_timeout"

        def action(payload):
            case = payload["question"]
            if case == "wait":
                sleep(.25)
            return {"invalid": (200, b"{"), "digest": (200, wrong), "wait": (200, ok),
                    "http": (503, {}), "unavailable": (200, unavailable), "ok": (200, ok)}[case]

        write_jsonl(self.suite, [{**self.case, "case_id": key, "question": key}
                                for key in ("invalid", "digest", "wait", "http", "unavailable", "ok")])
        health = {"contract_version": "1.0.0", "mode": "fixture",
                  "answer_configured": True, "answer_source": "fixture"}
        with serve(http_stub(health, action)) as url:
            self.run_rag(url, .10)
        self.assertEqual([x["error_code"] for x in rows(self.out / "failures.jsonl")],
                         ["invalid_response", "snapshot_mismatch", "transport_timeout", "http_error"])
        self.assertEqual([x["answer"]["status"] for x in rows(self.out / "observations.jsonl")],
                         ["unavailable", "answered"])

    def test_version_mismatch_and_family_leak_create_no_run(self):
        write_jsonl(self.suite, [self.case])
        with serve(http_stub({"contract_version": "2.0.0"}, lambda _: (500, {}))) as url:
            with self.assertRaisesRegex(ValueError, "version"):
                self.run_rag(url)
        self.assertFalse(self.out.exists())
        write_jsonl(self.suite, [self.case, {**self.case, "case_id": "other", "split": "holdout"}])
        with self.assertRaisesRegex(ValueError, "split family"):
            self.run_rag("http://127.0.0.1:1")
        self.assertFalse(self.out.exists())

    def test_synthetic_conflict_preserves_both_sources(self):
        chunks = [
            {"chunk_id": f"example_conflict_{i}", "source_id": f"example_source_{i}",
             "section": "Вымышленный раздел", "locator": "#schedule",
             "text": f"В вымышленном примере приём начинается в {i + 9}:00."}
            for i in (1, 2)
        ]
        case = {**self.case, "case_id": "example_conflict", "category": "conflict",
                "knowledge_status": "insufficient", "expected_status": "conflict",
                "criteria": ["Показать оба времени со ссылкой на каждый источник."],
                "expected_source_ids": [c["source_id"] for c in chunks],
                "relevant_chunk_ids": [c["chunk_id"] for c in chunks],
                "absence_check": "Два вымышленных источника не дают единого времени."}
        write_jsonl(self.suite, [case])
        health = {"contract_version": "1.0.0", "mode": "fixture",
                  "answer_configured": True, "answer_source": "fixture"}
        answer = {"status": "conflict", "text": "В примере источники расходятся.",
                  "citations": [{"source_id": c["source_id"], "title": "Учебный источник",
                                 "url": f"https://example.org/{c['source_id']}",
                                 "evidence": [{"chunk_id": c["chunk_id"], "quote": c["text"]}]}
                                for c in chunks],
                  "trace": {"knowledge_digest": self.data["knowledge_digest"],
                            "hits": [{"chunk_id": c["chunk_id"], "rank": i, "score": 1}
                                     for i, c in enumerate(chunks, 1)],
                            "context_chunk_ids": [c["chunk_id"] for c in chunks], "error_code": None}}
        response = {"mode": "fixture", "elapsed_ms": 1, "answer": answer, "context": chunks,
                    "rendered_text": answer["text"]}
        with serve(http_stub(health, lambda _: (200, response))) as url:
            self.run_rag(url)
        result = rows(self.out / "observations.jsonl")[0]
        self.assertEqual(result["answer"]["status"], "conflict")
        self.assertEqual([x["source_id"] for x in result["answer"]["citations"]],
                         case["expected_source_ids"])

    def test_two_model_adapters_compare_identical_fixed_inputs(self):
        write_jsonl(self.suite, [{"case_id": self.case["case_id"], "question": self.case["question"],
                                "context": [{"chunk_id": "example_schedule_01", "text": "Расписание."}]}])
        seen = []
        dirs = []
        for model in ("mock_qwen", "mock_second"):
            self.data.update(model=model, run_id=model, model_digest="imitation")
            self.write_meta()

            def action(payload):
                seen.append(payload)
                return 200, {"mode": "ollama", "elapsed_ms": 3, "output": {
                    "status": "insufficient", "text": model, "evidence": []}}

            health = {"contract_version": "1.0.0", "mode": "ollama", "model": model,
                      "prompt_version": self.data["prompt_version"]}
            target = self.directory / model
            with serve(http_stub(health, action)) as url:
                run_generation(self.suite, target, base_url=url, metadata_path=self.metadata,
                               timeout_seconds=.5)
            dirs.append(target)
        self.assertEqual(seen[0], seen[1])
        result = compare_generation(dirs)
        self.assertEqual([model["model"] for model in result["models"]], ["mock_qwen", "mock_second"])
        self.assertTrue(result["cases"][0]["different"])
        (dirs[1] / "inputs.jsonl").write_bytes(self.suite.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Fixed inputs"):
            compare_generation(dirs)
