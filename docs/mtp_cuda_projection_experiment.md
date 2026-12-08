# Experimental CUDA projection for MTP

Status: fork-only experiment, not a validated speedup or an upstream PR.
Base: b0895da4b9aba6304582d095901956013238352d. llama.cpp pin: 527b67126edabbaec810786ef4ffa98046f6e7b0.

## Scope

The existing MTP draft projection always initializes a CPU ggml backend, even when
the target model runs on CUDA. The new explicit `--mtp-projection cuda` option
selects a separate CUDA backend for that matrix multiplication. The target
verification, sampling, hierarchy and model format are unchanged. Without the
option the projection remains on CPU. The experimental option rejects CPU,
generic GPU mode, zero GPU layers, multiple visible CUDA devices, and models
without an MTP-enabled learned hierarchy.

This is NOT zero-copy: the output matrix (and optional bias) is duplicated in
GPU memory. Hidden-state upload and logit readback remain. No private llama.cpp
model-tensor API is used. A free-memory precheck covers the raw weight payload
only; CUDA context, alignment and scratch buffers may need more memory.
Unsupported CUDA ops and allocation failures are errors, not silent CPU fallback.

## Measure before proposing adoption

Build the worker with the repository's existing CUDA instructions and the pinned
llama.cpp revision. Use a model bundle you are permitted to use, with MTP enabled.
Hide all but the intended GPU (on Windows PowerShell:
`$env:CUDA_VISIBLE_DEVICES = "<GPU UUID>"`, obtainable with `nvidia-smi -L`).

Compare the same worker, same bundle, same prompt, same context, same threads,
greedy sampling and budget. Start the worker twice (separate processes), with
`--device cuda` in both cases, and additionally `--mtp-projection cuda` for
the experimental run. Both paths need a warm-up request that actually drafts
tokens. Keep cold initialization separate. Alternate measurement order. Require
matching tokens and text, and reject trials where no MTP tokens were drafted.
Do not compare speculative acceptance counts as though they were target tokens.

The MTP result now reports:
- mtp_prediction_seconds: includes normalized embedding and predictor work.
- mtp_projection_seconds: projection, transfers and lazy allocation if first use.
- mtp_verify_seconds: target verification call including logit readout.
- mtp_projection_backend: actual backend for a drafted request; unused otherwise.
- mtp_projection_weight_buffer_bytes: retained output-weight buffer bytes,
  not total GPU usage or scratch allocation.
- Existing mtp_drafted, mtp_accepted, mtp_verify_batches, decode_seconds and
  total_seconds remain available.

Run the CLI test with `python tests/test_mtp_projection_options.py`.

## Evidence boundary

8 Python CLI tests passed in an isolated local environment. An extracted
instrumented hiergen function was compiled with a mock Session/Weights backend:
3316 successful upstream cases matched, including 704 with drafted tokens;
140 pre-existing mock empty-input errors remained unchanged. This tests
instrumentation and control-flow parity, not CUDA numerical correctness.
Native full compilation, CUDA execution, model parity, actual VRAM peaks and
speed remain unverified. Do not merge or open an upstream PR on this evidence.
