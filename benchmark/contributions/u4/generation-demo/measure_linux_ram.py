"""Reproduce the cloud RAM pilot on Linux, using already downloaded Ollama tags."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
import csv
import json
import os
from pathlib import Path
import platform
import sqlite3
from statistics import median
import subprocess
import sys
import threading
import time
from urllib.request import urlopen


def get(port, endpoint):
    with urlopen(f"http://127.0.0.1:{port}{endpoint}", timeout=3) as response:
        return json.load(response)


def wait_ready(port, endpoint, process):
    for _ in range(90):
        if process.poll() is not None:
            raise RuntimeError(f"Process exited: {endpoint}")
        try:
            return get(port, endpoint)
        except OSError:
            time.sleep(.2)
    raise RuntimeError(f"Local service did not start: {endpoint}")


def positive_interval(value):
    import math
    n = float(value)
    if not math.isfinite(n) or not .1 <= n <= 1:
        raise argparse.ArgumentTypeError("sampling interval must be between 0.1 and 1 second")
    return n


def descendants(roots):
    # Ollama is multithreaded and launches its runner as an OS process. Do not rely
    # on /proc/<pid>/task/<tid>/children, which is not populated in some runtimes.
    found = set(roots)
    identities = []
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            tail = (path / "stat").read_text().rsplit(")", 1)[1].split()
            identities.append((int(path.name), int(tail[1]), int(tail[2])))
        except (OSError, ValueError, IndexError):
            continue
    size = 0
    while size != len(found):
        size = len(found)
        found.update(pid for pid, ppid, group in identities if ppid in found or group in roots)
    return sorted(found)


def sample_values(roots):
    pids = descendants(roots)
    sums = {"Rss": 0, "Pss": 0}
    for pid in pids:
        try:
            raw = Path(f"/proc/{pid}/smaps_rollup").read_text()
            fields = {line.split(":")[0]: int(line.split()[1])
                      for line in raw.splitlines() if line.startswith(("Rss:", "Pss:"))}
        except (OSError, ValueError):
            return len(pids), None, None
        if not sums.keys() <= fields.keys():
            return len(pids), None, None
        for field in sums:
            sums[field] += fields[field]
    return len(pids), sums["Rss"], sums["Pss"]


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(12)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start(stack, name, args, folder, env):
    stream = stack.enter_context((folder / f"{name}.log").open("x", encoding="utf-8"))
    process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    stack.callback(stop, process)
    return process


def round_stats(samples):
    result = {}
    for phase in ("idle_unloaded", "workload", "idle_loaded"):
        entire = [item for item in samples if item[1] == phase]
        values = [item for item in entire if item[3] is not None and item[4] is not None]
        if not values:
            raise RuntimeError(f"No valid samples for {phase}")
        result[phase] = {"samples": len(entire), "valid_samples": len(values),
                         "max_process_count": max(item[2] for item in values),
                         "rss_peak_kib": max(item[3] for item in values),
                         "pss_peak_kib": max(item[4] for item in values),
                         "rss_median_kib": median(item[3] for item in values),
                         "pss_median_kib": median(item[4] for item in values)}
    for phase in ("workload", "idle_loaded"):
        if result[phase]["max_process_count"] < 4:
            raise RuntimeError(f"No Ollama runner visible in {phase}; measurement invalid")
    return result


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def model_run(args, tag, key, suite, commit, hardware):
    folder = args.output / key
    folder.mkdir()
    ollama_port, probe_port, api_port = args.ports
    env = dict(os.environ, PYTHONPATH="src", OLLAMA_MODELS=str(args.models_dir.resolve()),
               OLLAMA_HOST=f"127.0.0.1:{ollama_port}", OLLAMA_NO_CLOUD="1",
               OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NUM_PARALLEL="1",
               OLLAMA_MODEL=tag, ANSWER_TIMEOUT_SECONDS="590",
               OLLAMA_BASE_URL=f"http://127.0.0.1:{probe_port}")
    model_time = datetime.now(timezone.utc)
    with ExitStack() as stack:
        daemon = start(stack, "ollama", [str(args.ollama_bin.resolve()), "serve"], folder, env)
        models = wait_ready(ollama_port, "/api/tags", daemon)
        model = next((item for item in models["models"] if item["name"] == tag), None)
        if model is None:
            raise ValueError(f"Ollama tag not downloaded: {tag}")
        probe_log = folder / "ollama-probe.jsonl"
        probe = start(stack, "probe", [sys.executable, "-m", "magtuai.evaluation.telemetry",
                                       "--port", str(probe_port), "--ollama-port", str(ollama_port),
                                       "--log", str(probe_log)], folder, env)
        api = start(stack, "api", [sys.executable, "-m", "magtuai.api", "--mode", "ollama",
                                   "--port", str(api_port)], folder, env)
        health = wait_ready(api_port, "/healthz", api)
        for _ in range(50):
            if probe_log.exists():
                break
            if probe.poll() is not None:
                raise RuntimeError("Telemetry process exited")
            time.sleep(.1)
        if get(ollama_port, "/api/ps")["models"]:
            raise RuntimeError("Expected new Ollama daemon without a loaded model")
        opts = health["options"]
        raw = suite.read_bytes()
        chunks = {c["chunk_id"]: c["text"] for line in raw.split(b"\n") if line
                  for c in json.loads(line)["context"]}
        corpus = sha256(json.dumps(chunks, sort_keys=True, ensure_ascii=False,
                                   separators=(",", ":")).encode()).hexdigest()
        inputs_sha = sha256(raw).hexdigest()
        raw_meta = {"run_id": f"u4_ram_{key}", "contract_version": health["contract_version"],
                    "started_at": model_time.isoformat(timespec="seconds"), "code_commit": commit,
                    "as_of": model_time.date().isoformat(), "knowledge_digest": corpus,
                    "benchmark_digest": inputs_sha, "model": model["name"],
                    "model_digest": model["digest"], "python_version": platform.python_version(),
                    "sqlite_version": sqlite3.sqlite_version,
                    "ollama_version": get(ollama_port, "/api/version")["version"],
                    "prompt_version": health["prompt_version"], "is_synthetic": True,
                    "settings": {"k": 5, "context_max_chars": 4000,
                                 "model_context_tokens": opts["num_ctx"],
                                 "max_output_tokens": opts["num_predict"], "temperature": opts["temperature"],
                                 "timeout_seconds": 590}, "hardware": hardware}
        dump(folder / "metadata.json", raw_meta)
        roots = (daemon.pid, probe.pid, api.pid)
        phases = ["idle_unloaded"]
        rows = []
        end = threading.Event()
        begin = time.monotonic()

        def sample():
            while not end.is_set():
                phase = phases[0]
                stamp = time.monotonic() - begin
                rows.append((round(stamp, 3), phase, *sample_values(roots)))
                end.wait(args.interval)

        worker = threading.Thread(target=sample, daemon=True)
        worker.start()
        try:
            time.sleep(5)
            phases[0] = "workload"
            subprocess.run([sys.executable, "-m", "magtuai.evaluation", "generate", "--suite", str(suite),
                            "--metadata", str(folder / "metadata.json"), "--output", str(folder / "run"),
                            "--base-url", f"http://127.0.0.1:{api_port}", "--timeout", "595",
                            "--telemetry", str(probe_log)], env=env, check=True)
            loaded = get(ollama_port, "/api/ps")["models"]
            if not any(item["name"] == tag for item in loaded):
                raise RuntimeError("Measured workload did not leave the model loaded")
            phases[0] = "idle_loaded"
            time.sleep(5)
        finally:
            end.set()
            worker.join()
            with (folder / "ram.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(("elapsed_s", "phase", "process_count", "rss_kib", "pss_kib"))
                writer.writerows(rows)

        results = [json.loads(line) for line in (folder / "run/generation.jsonl").read_text().splitlines()]
        failures = [json.loads(line) for line in (folder / "run/failures.jsonl").read_text().splitlines()]
        attempts = 0
        for item in results + failures:
            event = item.get("ollama_telemetry") or {}
            attempts += bool(event.get("done") is True and event.get("response_model") == tag
                             and event.get("eval_count", 0) > 0)
        if attempts != 7:
            raise RuntimeError(f"Expected seven proven model calls, got {attempts}")
        report = {"run": raw_meta, "num_gpu": opts["num_gpu"], "settle_seconds_per_idle_phase": 5,
                  "sampling_wait_seconds": args.interval, "measurement": "Linux smaps_rollup",
                  "process_group": "MagtuAI API, telemetry, Ollama daemon and descendants",
                  "confirmed_model_calls": attempts, "endpoint_failures": len(failures),
                  "phases": round_stats(rows)}
        dump(folder / "summary.json", report)
        print(tag, json.dumps(report["phases"], ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama-bin", required=True, type=Path)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ports", type=int, nargs=3, default=(18454, 18455, 18456))
    parser.add_argument("--interval", type=positive_interval, default=.25)
    args = parser.parse_args()
    if sys.platform != "linux" or len(set(args.ports)) != 3 or not all(1024 <= p <= 65535 for p in args.ports):
        parser.error("Linux and three distinct ports >= 1024 required")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        parser.error("Use a checkout without tracked edits so the recorded benchmark commit is exact")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cpu = next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
               if l.startswith("model name"))
    ram = Path("/proc/meminfo").read_text().splitlines()[0].split(":", 1)[1].strip()
    hardware = f"Linux {platform.machine()}; CPU only; {cpu}; {len(os.sched_getaffinity(0))} visible CPUs; RAM {ram}"
    suite = Path(__file__).with_name("inputs.jsonl")
    args.output.mkdir(parents=True, exist_ok=False)
    for tag, key in (("qwen3:4b-instruct-2507-q4_K_M", "qwen3"), ("qwen2.5:3b", "qwen2")):
        print(f"START {tag}", flush=True)
        model_run(args, tag, key, suite, commit, hardware)


if __name__ == "__main__":
    main()
