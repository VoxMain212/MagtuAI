"""Optional local-only Ollama observation proxy. It never logs prompts or answers."""

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from time import perf_counter

from ._io import digest, jsonl, parse, record


def payload_digest(payload):
    return digest(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(",", ":")).encode("utf-8"))


class ProbeLog:
    """Read only new complete lines; use one quiet probe per sequential benchmark."""

    def __init__(self, path):
        self.path = path
        with path.open("rb") as stream:
            self.offset = stream.seek(0, 2)

    def evidence(self, payload, model):
        with self.path.open("rb") as stream:
            if stream.seek(0, 2) < self.offset:
                raise ValueError("Ollama probe log was truncated during the run")
            stream.seek(self.offset)
            raw = stream.read()
            complete = raw.rfind(b"\n") + 1
            self.offset += complete
        matches = [event for event in jsonl(raw[:complete])
                   if isinstance(event, dict) and event.get("payload_digest") == payload_digest(payload)
                   and event.get("requested_model") == model]
        if len(matches) != 1:
            return None
        return matches[0]


def confirmed(event, model):
    return (event is not None and event.get("requested_model") == model
            and event.get("response_model") == model and event.get("http_status") == 200
            and event.get("done") is True
            and type(event.get("eval_count")) is int and event["eval_count"] > 0)


def create_probe(port, ollama_port, log, timeout):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            if self.path != "/api/chat":
                self.send_error(404)
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 256 * 1024:
                    raise ValueError("invalid length")
                body = self.rfile.read(n)
                request = parse(body)
                if request["stream"] is not False:
                    raise ValueError("streaming is not supported")
                user_message = request["messages"][-1]
                if user_message["role"] != "user":
                    raise ValueError("missing user message")
                request_hash = payload_digest(parse(user_message["content"]))
                model = request["model"]
                if not isinstance(model, str):
                    raise ValueError("invalid model")
            except (ValueError, KeyError, TypeError, IndexError):
                self.send_error(400)
                return
            start = perf_counter()
            connection = http.client.HTTPConnection("127.0.0.1", ollama_port, timeout=timeout)
            event = {"payload_digest": request_hash, "requested_model": model}
            try:
                connection.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
                upstream = connection.getresponse()
                status = upstream.status
                response = upstream.read(512 * 1024 + 1)
                if len(response) > 512 * 1024:
                    raise ValueError("upstream response too large")
                if status == 200:
                    data = parse(response)
                    event.update(response_model=data.get("model"), done=data.get("done"),
                                 eval_count=data.get("eval_count"), total_duration_ns=data.get("total_duration"),
                                 load_duration_ns=data.get("load_duration"),
                                 prompt_eval_duration_ns=data.get("prompt_eval_duration"),
                                 eval_duration_ns=data.get("eval_duration"))
            except (OSError, http.client.HTTPException, ValueError, AttributeError):
                status, response = 502, b'{"error":"Ollama probe upstream unavailable"}'
            finally:
                connection.close()
            event.update(http_status=status, upstream_elapsed_ms=round((perf_counter() - start) * 1000))
            record(log, event)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            try:
                self.wfile.write(response)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description="Loopback-only Ollama telemetry for MagtuAI U4")
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument("--ollama-port", type=int, default=11434)
    parser.add_argument("--timeout", type=float, default=595)
    parser.add_argument("--log", required=True, type=Path)
    args = parser.parse_args()
    if args.port == args.ollama_port or not 1 <= args.ollama_port <= 65535 or not 0 < args.timeout < 600:
        parser.error("Use a separate loopback port and 0 < timeout < 600")
    try:
        with args.log.open("x", encoding="utf-8") as log, create_probe(
                args.port, args.ollama_port, log, args.timeout) as server:
            print(f"Ollama telemetry proxy: 127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
