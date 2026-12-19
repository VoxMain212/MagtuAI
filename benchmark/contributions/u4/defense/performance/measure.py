"""Fresh local, sequential CPU experiment through the project's real HTTP API."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import median, mean
from subprocess import Popen, STDOUT, check_output, run, TimeoutExpired
from urllib.request import build_opener, ProxyHandler
import csv
import json
import math
import os
import platform
import shutil
import socket
import sqlite3
import sys
import threading
import time
import psutil

from magtuai.evaluation.telemetry import confirmed, payload_digest

MODELS = ("qwen3:4b-instruct-2507-q4_K_M", "qwen2.5:3b", "gemma3:1b")
http = build_opener(ProxyHandler({}))

def request(port, path):
    with http.open(f"http://127.0.0.1:{port}{path}", timeout=2) as res:
        return json.load(res)

def ready(port, path, process):
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError(f"Child exited before {path}; inspect logs")
        try:
            return request(port, path)
        except OSError:
            time.sleep(.25)
    raise RuntimeError(f"Timeout waiting for {path}")

def wait_tcp(port, process):
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError("Probe stopped unexpectedly")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=.25):
                return
        except OSError:
            time.sleep(.25)
    raise RuntimeError("Probe did not bind")

def teardown(process):
    for child in process.children(recursive=True) if process.is_running() else []:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(8)
        except TimeoutExpired:
            process.kill()
            process.wait()

def start(stack, folder, name, args, env):
    fd = stack.enter_context((folder / f"{name}.log").open("xb"))
    p = psutil.Popen(args, env=env, stdout=fd, stderr=STDOUT)
    stack.callback(teardown, p)
    return p

def stats(items):
    values = sorted(items)
    return {"n": len(values), "mean": mean(values), "median": median(values),
            "p95_nearest_rank": values[math.ceil(.95 * len(values)) - 1],
            "min": values[0], "max": values[-1]} if values else {"n": 0}

def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines() if row.strip()]

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def hardware():
    cpu = platform.processor()
    if sys.platform == "linux":
        cpu = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                    if ln.startswith("model name")), cpu)
    elif sys.platform == "win32" and shutil.which("powershell"):
        try:
            cpu = check_output(["powershell", "-NoProfile", "-Command",
                                "(Get-CimInstance Win32_Processor).Name"], text=True, timeout=15).strip() or cpu
        except (OSError, TimeoutExpired):
            pass
    return {"os": platform.platform(), "arch": platform.machine(), "cpu": cpu,
            "logical": psutil.cpu_count(), "physical": psutil.cpu_count(logical=False),
            "affinity": len(psutil.Process().cpu_affinity()), "ram_bytes": psutil.virtual_memory().total}

def collate(folder, mode, tag):
    target = folder / "run"
    res = read_rows(target / ("generation.jsonl" if mode == "generate" else "observations.jsonl"))
    fails = read_rows(target / "failures.jsonl")
    cases = {r["case_id"]: r for r in read_rows(target / ("inputs.jsonl" if mode == "generate" else "cases.jsonl"))}
    times = {r["case_id"]: r["client_elapsed_ms"] for r in read_rows(target / "timings.jsonl")}
    events = defaultdict(list)
    for event in read_rows(folder / "probe.jsonl"):
        events[event["payload_digest"]].append(event)
    buckets = defaultdict(list)
    first, rows = None, []
    if cases and len(cases) != len(res) + len(fails):
        raise ValueError("Incomplete performance output")
    order = {cid: i for i, cid in enumerate(cases)}
    for r in sorted(res + fails, key=lambda row: order[row["case_id"]]):
        cid = r["case_id"]
        failure = "error_code" in r
        status = (r.get("output") or r.get("answer") or {}).get("status")
        elapsed = r.get("client_elapsed_ms", times.get(cid, r.get("elapsed_ms")))
        if mode == "generate":
            event = r.get("ollama_telemetry")
            execution = r.get("execution")
        elif not failure:
            ctx = [{k: c[k] for k in ("chunk_id", "text")} for c in r["context"]]
            digest = payload_digest({"question": cases[cid]["question"].strip(), "context": ctx})
            candidates = events[digest]
            event = candidates[0] if len(candidates) == 1 else None
            execution = ("model_confirmed" if event and confirmed(event, tag) else
                         "program_without_context" if not ctx and not candidates and status in {"insufficient", "clarify"} else
                         "unconfirmed")
        else:
            event, execution = None, "unconfirmed"
        technical = failure or status == "unavailable"
        if event and confirmed(event, tag) and first is None:
            first = {"case_id": cid, "first_confirmed_model_http_ms": elapsed,
                     "model_load_ms": event["load_duration_ns"] / 1e6, "technical": technical}
        kind = ("technical_failure" if technical else "model_confirmed" if execution == "model_confirmed" else
                "program_without_context" if execution in {"program_without_context", "no_model_empty_context"} else "unconfirmed")
        if elapsed is not None:
            buckets[kind].append(elapsed)
            if kind == "model_confirmed" and first and cid != first["case_id"]:
                buckets["model_warm"].append(elapsed)
        rows.append({"case_id": cid, "status": status, "group": kind, "client_ms": elapsed})
    return {"attempts": len(rows), "first_model": first, "first_http_ms": rows[0]["client_ms"] if rows else None,
            "technical_failures": sum(r["group"] == "technical_failure" for r in rows),
            "group_ms": {k: stats(v) for k, v in buckets.items()}, "requests": rows}

def execute(a, tag, folder, hw):
    p1, p2, p3 = a.ports
    env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{p1}", OLLAMA_NO_CLOUD="1", OLLAMA_MAX_LOADED_MODELS="1",
               OLLAMA_NUM_PARALLEL="1", OLLAMA_KEEP_ALIVE="5m", OLLAMA_MODEL=tag,
               OLLAMA_BASE_URL=f"http://127.0.0.1:{p2}", ANSWER_TIMEOUT_SECONDS=str(a.server_timeout))
    if a.models_dir:
        env["OLLAMA_MODELS"] = str(a.models_dir.resolve())
    if a.ollama_lib:
        env["OLLAMA_LIBRARY_PATH"] = str(a.ollama_lib.resolve())
    cli = [sys.executable, "-m", "magtuai"]
    with ExitStack() as stack:
        launched = time.monotonic()
        daemon = start(stack, folder, "ollama", [a.ollama, "serve"], env)
        models = ready(p1, "/api/tags", daemon)
        model = next((r for r in models["models"] if r["name"] == tag), None)
        if model is None:
            raise ValueError(f"Run ollama pull {tag} before measurement")
        probe = start(stack, folder, "probe", [sys.executable, "-m", "magtuai.evaluation.telemetry",
                      "--port", str(p2), "--ollama-port", str(p1), "--log", str(folder / "probe.jsonl")], env)
        wait_tcp(p2, probe)
        api_cmd = cli + ["api", "--mode", "ollama", "--port", str(p3)]
        if a.index:
            api_cmd += ["--index", str(a.index)]
        api = start(stack, folder, "api", api_cmd, env)
        h = ready(p3, "/healthz", api)
        if h["mode"] != "ollama" or h["options"]["num_gpu"] != 0:
            raise ValueError("Expected effective CPU-only Ollama backend")
        if a.index and (h["knowledge_digest"] != a.knowledge_digest or h["answer_source"] != "configured"):
            raise ValueError("RAG index mismatch")
        start_ms = round((time.monotonic() - launched) * 1000)
        if request(p1, "/api/ps")["models"]:
            raise ValueError("Cold test requires no loaded weights")
        expected = getattr(a, "expected_freeze", None)
        if expected is not None:
            runtime = expected["runtime"]
            effective = h["options"] | {"k": 5, "context_max_chars": 4000}
            if (h["prompt_version"] != expected["prompt_version"]
                    or model["digest"] != expected["model_digest"]
                    or effective != expected["options"]
                    or platform.python_version() != runtime["python_version"]
                    or sqlite3.sqlite_version != runtime["sqlite_version"]
                    or request(p1, "/api/version")["version"] != runtime["ollama_version"]
                    or hw["cpu"] != runtime["cpu"] or hw["os"] != runtime["os"]
                    or abs(hw["ram_bytes"] / 2**30 - runtime["ram_gib"]) > .01
                    or runtime["num_parallel"] != 1):
                raise ValueError("Actual environment differs from frozen manifest")
        suite_digest = sha256(a.suite.read_bytes()).hexdigest()
        digest = a.knowledge_digest or sha256(json.dumps(
            {c["chunk_id"]: c["text"] for r in read_rows(a.suite) for c in r["context"]},
            ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        now = datetime.now(timezone.utc)
        opts = h["options"]
        meta = {"run_id": now.strftime("u4_defense_%Y%m%d_%H%M%S_%f"), "contract_version": h["contract_version"],
                "started_at": now.isoformat(), "as_of": a.as_of, "code_commit": a.commit,
                "knowledge_digest": digest, "benchmark_digest": suite_digest,
                "model": tag, "model_digest": model["digest"], "python_version": platform.python_version(),
                "sqlite_version": sqlite3.sqlite_version, "ollama_version": request(p1, "/api/version")["version"],
                "prompt_version": h["prompt_version"], "is_synthetic": not a.index,
                "hardware": json.dumps(hw, ensure_ascii=False), "settings": {
                    "k": 5, "context_max_chars": 4000, "model_context_tokens": opts["num_ctx"],
                    "max_output_tokens": opts["num_predict"], "temperature": opts["temperature"],
                    "timeout_seconds": a.server_timeout}}
        dump(folder / "metadata.json", meta)
        dump(folder / "ollama-tag.json", model)
        root = (daemon, probe, api)
        phase, stop, ram = ["idle_unloaded"], threading.Event(), []
        measure = "PSS" if sys.platform == "linux" else "Working Set (RSS)"
        start_sample = time.monotonic()
        def sampler():
            while not stop.is_set():
                name = phase[0]
                try:
                    children = {c.pid: c for p in root for c in p.children(recursive=True)}
                    processes = list(root) + [children[pid] for pid in sorted(children)]
                    counts = len(processes)
                    size = sum(p.memory_full_info().pss if measure == "PSS" else p.memory_info().rss for p in processes)
                except (psutil.Error, OSError):
                    counts, size = 0, None
                ram.append([round(time.monotonic()-start_sample, 4), name, counts, size])
                stop.wait(a.interval)
        worker = threading.Thread(target=sampler, daemon=True)
        worker.start()
        try:
            time.sleep(5)
            phase[0] = "workload"
            cmd = cli + ["benchmark", "run" if a.index else "generate", "--suite", str(a.suite),
                         "--metadata", str(folder / "metadata.json"), "--output", str(folder / "run"),
                         "--base-url", f"http://127.0.0.1:{p3}", "--timeout", str(a.client_timeout)]
            if not a.index:
                cmd += ["--telemetry", str(folder / "probe.jsonl")]
            run(cmd, env=env, check=True)
            loaded = any(r["name"] == tag for r in request(p1, "/api/ps")["models"])
            phase[0] = "idle_loaded" if loaded else "idle_after_unloaded"
            time.sleep(5)
        finally:
            stop.set()
            worker.join()
            with (folder / "ram.csv").open("x", encoding="utf-8", newline="") as stream:
                out = csv.writer(stream, lineterminator="\n")
                out.writerow(("since_s", "phase", "processes", "bytes"))
                out.writerows(ram)
        timing = collate(folder, "run" if a.index else "generate", tag)
        results = {"machine": a.machine, "hardware": hw, "startup_to_health_ready_ms": start_ms,
                   "model_disk_bytes_ollama": model["size"], "effective_ollama_options": opts,
                   "client_timeout_seconds": a.client_timeout, "sampling_wait_seconds": a.interval,
                   "memory_measure": measure, "memory_scope": "local API + Ollama + probe + descendants",
                   "ram_bytes": {ph: stats([row[3] for row in ram if row[1] == ph and row[3] is not None])
                                 for ph in sorted(set(row[1] for row in ram))}, **timing}
        dump(folder / "summary.json", results)
        print(tag, results["attempts"], results["group_ms"], flush=True)

def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--ollama", default="ollama")
    p.add_argument("--ollama-lib", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--model", action="append", default=[])
    p.add_argument("--ports", type=int, nargs=3, default=(18454, 18455, 18456))
    p.add_argument("--suite", type=Path, default=Path(__file__).resolve().parents[2] / "generation-demo" / "inputs.jsonl")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--machine", choices=("cloud", "defense", "other"), required=True)
    p.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    p.add_argument("--server-timeout", type=int, default=420)
    p.add_argument("--client-timeout", type=int, default=430)
    p.add_argument("--index", type=Path)
    p.add_argument("--knowledge-digest")
    p.add_argument("--interval", type=float, default=.25)
    a = p.parse_args()
    if not .1 <= a.interval <= 1 or a.server_timeout <= 0 or a.client_timeout <= a.server_timeout:
        p.error("Use interval .1–1 s and positive client timeout greater than server timeout")
    if len(set(a.ports)) != 3 or not all(1024 <= x <= 65535 for x in a.ports):
        p.error("Use three distinct, free nonprivileged local ports")
    if bool(a.index) != bool(a.knowledge_digest):
        p.error("Pass both --index and --knowledge-digest for open RAG")
    if sys.platform not in {"linux", "win32"}:
        p.error("Use Linux or Windows")
    suite = read_rows(a.suite)
    if not suite or any(row.get("split") == "holdout" for row in suite):
        p.error("Use fixed synthetic inputs or an open real suite; holdout prohibited here")
    if check_output(["git", "diff", "--name-only", "HEAD", "--", "src", "knowledge", "contracts"], text=True).strip():
        p.error("Revert changes to the measured code and corpus before running")
    a.as_of = a.as_of.isoformat()
    a.commit = check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if Path(a.ollama).is_file():
        a.ollama = str(Path(a.ollama).resolve())
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    for i, tag in enumerate(a.model or (MODELS[:1] if a.index else MODELS), 1):
        folder = a.output / f"{i:02d}"
        folder.mkdir()
        execute(a, tag, folder, hardware())

if __name__ == "__main__":
    main()
