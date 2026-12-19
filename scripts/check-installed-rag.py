"""Smoke test of an installed package, run outside the checkout with KB_DIR set."""

import os
import json
import subprocess
import sys
import threading
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.request import ProxyHandler, Request, build_opener

from magtuai.api import create_server
from magtuai.contracts import default_directory
from magtuai.knowledge import open_retriever

QUESTION = "Каков размер государственной академической стипендии для ВО?"
CHUNK = "u2_grants_01"
URL = "https://magtu.ru/sveden/grants.html"
QUOTE = "Размер государственной академической стипендии: 3 078 ₽ (базовый размер для ВО)."


def main():
    global QUESTION, CHUNK, URL, QUOTE
    if len(sys.argv) == 7:
        QUESTION, CHUNK, URL, QUOTE = sys.argv[3:7]
    elif len(sys.argv) != 3:
        raise SystemExit("usage: check-installed-rag.py INDEX DIGEST [QUESTION CHUNK URL QUOTE]")
    index = Path(sys.argv[1]).resolve()
    digest = sys.argv[2]
    with closing(open_retriever(index)) as retriever:
        assert retriever.knowledge_digest == digest
        assert any(hit["context"]["chunk"]["chunk_id"] == CHUNK and hit["context"]["source"]["url"] == URL
                   for hit in retriever.search(QUESTION, k=5))

    sent = []

    class OllamaStub(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/api/chat"
            sent.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
            message = {"status": "answered", "text": QUOTE,
                       "evidence": [{"chunk_id": CHUNK, "quote": QUOTE}]}
            data = json.dumps({"done": True, "message": {"content": json.dumps(message)}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)


    @contextmanager
    def running(server):
        with server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}"
            finally:
                server.shutdown()
                thread.join()

    def check(result):
        assert result["answer"]["trace"]["knowledge_digest"] == digest, result
        assert result["answer"]["status"] == "answered", result
        assert CHUNK in json.dumps(result, ensure_ascii=False), result
        assert URL in json.dumps(result, ensure_ascii=False), result

    opener = build_opener(ProxyHandler({}))

    def request(url, body=None):
        data = None if body is None else json.dumps(body).encode()
        with opener.open(Request(url, data, {"Content-Type": "application/json"}), timeout=10) as response:
            return json.load(response)

    with running(HTTPServer(("127.0.0.1", 0), OllamaStub)) as ollama:
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": ollama, "NO_PROXY": "127.0.0.1"}):
            check(json.loads(subprocess.check_output(
                [sys.executable, "-m", "magtuai", "ask", QUESTION, "--index", str(index), "--json"],
                timeout=20)))
            with running(create_server(default_directory(), mode="ollama", index=index, port=0)) as api:
                assert request(api + "/healthz")["knowledge_digest"] == digest
                check(request(api + "/v1/answer", {"question": QUESTION}))
                miss = request(api + "/v1/answer", {"question": "зфжцщшхйъыфжц"})
                assert miss["answer"]["status"] == "insufficient", miss
    assert len(sent) == 2, sent
    for payload in sent:
        messages = " ".join(message["content"] for message in json.loads(payload)["messages"])
        assert CHUNK in messages and QUOTE in messages, messages


if __name__ == "__main__":
    main()
