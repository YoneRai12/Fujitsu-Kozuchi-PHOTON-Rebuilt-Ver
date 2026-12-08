"""Compare two already-built HierGen workers with exactly the same .photon bundle.

Run from a PHOTON checkout, with psutil (and nvidia-ml-py for CUDA) installed.
No builds, downloads, model conversion, or repository changes are performed.
Use UTF-8 prompt files rendered with the model's chat template.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import statistics
import subprocess
import sys
import threading
import time


TELEMETRY = {"coarse_session_allocated", "coarse_evaluated_positions"}
TIMES = ("prefill_seconds", "first_seconds", "decode_seconds", "total_seconds")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(a, b, expected):
    """Validate semantics before reporting performance; ignore only known telemetry."""
    clean = lambda x: {k: v for k, v in x.items() if k not in TELEMETRY and k not in TIMES}
    for x in (a, b):
        if x.get("mode") != "hiergen" or not x.get("tokens"):
            raise ValueError("worker did not generate a HierGen result")
        if any(not isinstance(x.get(k), (int, float)) or not math.isfinite(x[k]) or x[k] < 0 for k in TIMES):
            raise ValueError("invalid timing telemetry")
    if b.get("coarse_session_allocated") is not expected or type(b.get("coarse_evaluated_positions")) is not int:
        raise ValueError("candidate did not report the expected coarse-session mode")
    if b["coarse_evaluated_positions"] != (b["global_positions"] if expected else 0):
        raise ValueError("inconsistent candidate coarse positions")
    if TELEMETRY & a.keys():
        raise ValueError("baseline already has the new telemetry; use the unmodified worker")
    return clean(a) == clean(b)


class Worker:
    def __init__(self, command, env, log, timeout):
        self.timeout = timeout
        self.q = queue.Queue()
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=log, encoding="utf-8", bufsize=1, env=env)
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        try:
            for line in self.proc.stdout:
                self.q.put(line)
        finally:
            self.q.put(None)

    def request(self, obj):
        start = time.perf_counter()
        self.proc.stdin.write(json.dumps(obj, ensure_ascii=True, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        try:
            line = self.q.get(timeout=self.timeout)
        except queue.Empty as exc:
            raise TimeoutError("worker response timeout; see stderr log") from exc
        if line is None:
            raise RuntimeError("worker exited; see stderr log")
        result = json.loads(line)
        if not isinstance(result, dict) or "error" in result:
            raise RuntimeError(f"worker error: {result}")
        return result, time.perf_counter() - start

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        self.reader.join(timeout=2)
        self.proc.stdout.close()


class Monitor:
    """Sample process RSS and, when requested, device-wide VRAM (not process VRAM)."""
    def __init__(self, pid, gpu, interval=0.1):
        import psutil
        self.process = psutil.Process(pid)
        self.gpu = gpu
        self.interval = interval
        self.stop = threading.Event()
        self.samples = []
        self.error = None

    def sample(self):
        rss = self.process.memory_info().rss
        vram = self.gpu.memory() if self.gpu else None
        self.samples.append((rss, vram))

    def loop(self):
        while not self.stop.wait(self.interval):
            try:
                self.sample()
            except Exception as exc:
                self.error = str(exc)
                return

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        if not exc[0] and not self.error:
            self.sample()

    def summary(self):
        values = list(zip(*self.samples))
        return {"interval_seconds": self.interval, "samples": len(self.samples),
                "sample_error": self.error,
                "rss_before_bytes": values[0][0], "rss_sampled_peak_bytes": max(values[0]),
                "device_vram_before_bytes": values[1][0],
                "device_vram_sampled_peak_bytes": max(values[1]) if self.gpu else None}


class GPU:
    def __init__(self):
        import pynvml as nv
        self.nv = nv
        nv.nvmlInit()
        try:
            handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
            def string(x):
                return x.decode() if isinstance(x, bytes) else x
            matches = [h for h in handles if string(nv.nvmlDeviceGetName(h)).endswith("RTX 5090")]
            if len(matches) != 1:
                raise ValueError("expected exactly one RTX 5090")
            self.handle = matches[0]
            self.uuid = string(nv.nvmlDeviceGetUUID(self.handle))
            self.info = {"name": string(nv.nvmlDeviceGetName(self.handle)), "uuid": self.uuid,
                         "driver": string(nv.nvmlSystemGetDriverVersion()),
                         "total_bytes": nv.nvmlDeviceGetMemoryInfo(self.handle).total}
        except BaseException:
            nv.nvmlShutdown()
            raise

    def memory(self):
        return self.nv.nvmlDeviceGetMemoryInfo(self.handle).used

    def close(self):
        self.nv.nvmlShutdown()


def run_variant(args, label, executable, config, requests, env, gpu, output, round_no):
    command = [str(executable.resolve()), "serve-internal", str(args.context), str(args.threads), args.device]
    if gpu:
        command += ["--gpu-layers", "-1", "--split-mode", "none", "--main-gpu", "0"]
    with (output / f"{round_no}-{label}.stderr.log").open("w", encoding="utf-8") as log:
        worker = Worker(command, env, log, args.timeout)
        try:
            ready, startup = worker.request(config)
            if ready.get("ready") is not True or ready.get("device") != args.device:
                raise ValueError(f"unexpected worker readiness: {ready}")
            # Warm each prompt once. Warmups are excluded from every comparison.
            for request in requests:
                worker.request(request)
            rows = []
            for request in requests:
                with Monitor(worker.proc.pid, gpu) as mem:
                    result, wall = worker.request(request)
                rows.append({"result": result, "wall_seconds": wall, "memory": mem.summary()})
            return {"startup_seconds": startup, "rows": rows}
        finally:
            worker.close()


def summarize(pairs, min_tokens):
    exact = all(p["exact"] for p in pairs)
    # Fail closed across the entire workload, rather than cherry-picking matches.
    if not exact:
        return {"all_exact": False, "speedups": None}
    def ratio(metric, before, after):
        return before / after if before > 0 and after > 0 else None
    speedups = {}
    for key in ("wall_seconds", "first_seconds", "prefill_seconds", "decode_seconds"):
        values = []
        for p in pairs:
            a, b = p["baseline"], p["candidate"]
            if key == "decode_seconds" and len(a["result"]["tokens"]) < min_tokens:
                continue
            x, y = ((a[key], b[key]) if key == "wall_seconds" else (a["result"][key], b["result"][key]))
            value = ratio(key, x, y)
            if value is not None:
                values.append(value)
        speedups[key] = {"median_ratio": statistics.median(values) if values else None, "pairs": len(values)}
    return {"all_exact": True, "speedups": speedups}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "baseline-worker", "candidate-worker", "bundle", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--prompt-file", type=Path, action="append", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--expect-coarse", choices=("skipped", "retained"), default="skipped")
    p.add_argument("--context", type=int, default=65536)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--budget", type=int, default=256)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--min-decode-tokens", type=int, default=32)
    p.add_argument("--timeout", type=float, default=300)
    args = p.parse_args()
    if not (2 <= args.context <= 1048576 and 1 <= args.budget < args.context and 1 <= args.threads <= 256
            and 2 <= args.rounds <= 20 and 2 <= args.min_decode_tokens <= args.budget and args.timeout > 0):
        p.error("invalid context, budget, threads, rounds, minimum decode length, or timeout")
    workers = {"baseline": args.baseline_worker, "candidate": args.candidate_worker}
    hashes = {k: sha256(v) for k, v in workers.items()}
    if hashes["baseline"] == hashes["candidate"]:
        p.error("workers are byte-identical")
    sys.path.insert(0, str(args.repo.resolve()))
    from bundle import resolve
    args.output.mkdir(parents=True, exist_ok=False)
    config = resolve(args.bundle, args.output / "bundle-cache")
    prompts = [x.read_text(encoding="utf-8") for x in args.prompt_file]
    requests = [{"prompt": x, "budget": args.budget, "stream": False,
                 "temperature": 0, "top_p": 1, "seed": 42} for x in prompts]
    if any(not x or len(x.encode("utf-8")) > 4 * 1024 * 1024 for x in prompts):
        p.error("empty or oversized prompt")
    gpu = GPU() if args.device == "cuda" else None
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu.uuid if gpu else "")
    report = {"device": args.device, "gpu": gpu.info if gpu else None, "workers_sha256": hashes,
              "base_sha256": config["hierarchy"]["source_sha256"],
              "hierarchy_sha256": config["hierarchy"]["weights_sha256"],
              "context": args.context, "threads": args.threads, "budget": args.budget,
              "prompt_sha256": [hashlib.sha256(x.encode("utf-8")).hexdigest() for x in prompts],
              "rounds": [], "memory_scope": "sampled process RSS and device-wide VRAM; not allocation peaks",
              "complete": False}
    try:
        for i in range(args.rounds):
            order = ["baseline", "candidate"] if i % 2 == 0 else ["candidate", "baseline"]
            runs = {k: run_variant(args, k, workers[k], config, requests, env, gpu, args.output, i) for k in order}
            pairs = []
            for j, (a, b) in enumerate(zip(runs["baseline"]["rows"], runs["candidate"]["rows"], strict=True)):
                for row in (a, b):
                    result = row["result"]
                    if not 1 <= len(result["tokens"]) <= args.budget or result["prompt_tokens"] + args.budget > min(args.context, config["compatibility"]["context"]):
                        raise ValueError("generation budget was clipped or invalid")
                exact = compare(a["result"], b["result"], args.expect_coarse == "retained")
                pairs.append({"prompt_index": j, "baseline": a, "candidate": b, "exact": exact})
            report["rounds"].append({"order": order, "pairs": pairs,
                                     "startup_seconds": {k: runs[k]["startup_seconds"] for k in order}})
        report["complete"] = True
        report["summary"] = {str(j): summarize([r["pairs"][j] for r in report["rounds"]], args.min_decode_tokens)
                             for j in range(len(prompts))}
        # A single mismatch anywhere invalidates the headline performance comparison.
        report["all_exact"] = all(x["all_exact"] for x in report["summary"].values())
        if not report["all_exact"]:
            for x in report["summary"].values():
                x["speedups"] = None
        return 0 if report["all_exact"] else 1
    finally:
        if gpu:
            gpu.close()
        (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
