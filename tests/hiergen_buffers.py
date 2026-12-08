"""Reproduce the CPU graph buffer reduction and check greedy output against a baseline.

Build both workers against the pinned llama.cpp revision. For Qwen2.5-0.5B
with a 64-token chunk, the following prompt spans three coarse prefill batches:

  python -c "print(' red' * 16401, end='')" | python tests/hiergen_buffers.py model.photon --baseline-worker ./before
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bundle import resolve
from converter import DEFAULT_WORKER


def measure(worker, inputs, budget):
    run = subprocess.run([worker.resolve(), "run-internal", str(budget), "1", "cpu"],
                         input=inputs, capture_output=True, encoding="utf-8")
    if run.returncode:
        raise RuntimeError(run.stderr)
    # llama.cpp reports each scheduler's actual buffer size at destruction.
    sizes = re.findall(r"^~llama_context:\s+CPU compute buffer size (?:is|of)\s+([\d.]+) MiB",
                       run.stderr, re.MULTILINE)
    result = json.loads(run.stdout)
    # Older workers always allocate both sessions; newer workers explicitly
    # report whether the coarse session was needed. Check the exact count.
    allocated = result.get("coarse_session_allocated", True)
    if not isinstance(allocated, bool):
        raise ValueError("invalid coarse session allocation telemetry")
    if "coarse_session_allocated" in result or "coarse_evaluated_positions" in result:
        evaluated = result.get("coarse_evaluated_positions")
        if ("coarse_session_allocated" not in result or type(evaluated) is not int or
                evaluated != (result["global_positions"] if allocated else 0)):
            raise ValueError("inconsistent coarse session telemetry")
    expected = 2 if allocated else 1
    if len(sizes) != expected:
        raise ValueError(f"expected CPU compute buffer sizes for {expected} HierGen sessions")
    telemetry = {"coarse_session_allocated", "coarse_evaluated_positions"}
    return {k: v for k, v in result.items() if not k.endswith("_seconds") and k not in telemetry}, sum(map(float, sizes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--baseline-worker", required=True, type=Path)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--bundle-cache", type=Path, default=Path(".photon/bundles"))
    parser.add_argument("--max-tokens", type=int, default=8)
    args = parser.parse_args()
    config = resolve(args.bundle, args.bundle_cache)
    inputs = json.dumps(config) + "\n" + sys.stdin.read()
    before, old_size = measure(args.baseline_worker, inputs, args.max_tokens)
    after, new_size = measure(args.worker, inputs, args.max_tokens)
    if before != after:
        raise ValueError("HierGen output differs between workers")
    print(json.dumps({"prompt_tokens": after["prompt_tokens"], "prefill_chunks": after["prefill_chunks"],
                      "tokens": after["tokens"], "before_compute_mib": old_size, "after_compute_mib": new_size}))
    if new_size >= old_size:
        raise ValueError("no reduction in CPU compute buffer size for this bundle and prompt")


if __name__ == "__main__":
    main()
