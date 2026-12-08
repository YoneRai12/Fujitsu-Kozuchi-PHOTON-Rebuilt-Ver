"""Native integration regression for an empty exact tail without a latent prefix.
Requires the normal CPU worker and gguf/numpy. No model downloads.
Run: python tests/hiergen_empty_context.py
"""
import json
from pathlib import Path
import tempfile

from test_mtp_lossless import (
    DEFAULT_WORKER, converter_cmd, make_synthetic_model, make_sidecar,
)
from calibration_data import encode_examples


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "base.gguf"
        width, _ = make_synthetic_model(source, context=256, ascii_output_bias=True)
        # Locate exact boundary inputs using the pinned native tokenizer,
        # rather than assuming a character corresponds to one token.
        rows = [{"prompt": "a" * n + "\n", "response": "b"} for n in range(1, 40)]
        encoded = encode_examples(DEFAULT_WORKER, source, rows)
        prompts = {x["prompt_tokens"]: r["prompt"] for r, x in zip(rows, encoded, strict=True)}
        for n in (7, 8, 16):
            assert n in prompts, (n, sorted(prompts))
        outputs = {}
        for mtp in (0, 2):
            sidecar = root / f"sidecar-{mtp}.gguf"
            bundle = root / f"model-{mtp}.photon"
            make_sidecar(source, sidecar, width=width, chunk=8, tail=0,
                         mtp_steps=mtp)
            converter_cmd("convert", source, bundle, "--sidecar", sidecar,
                          "--retrieval-tokens", "0")
            for length, budget in ((8, 1), (16, 1), (7, 20), (8, 20), (16, 20)):
                result = json.loads(converter_cmd(
                    "run", bundle, "--bundle-cache", root / f"cache-{mtp}",
                    "--threads", "2", "--max-tokens", str(budget),
                    input=prompts[length],
                ).stdout)
                assert result["prompt_tokens"] == length, result
                assert result["max_local_positions"] >= 1, result
                assert result["tokens"], result
                outputs[mtp, length, budget] = result
        for length, budget in ((8, 1), (16, 1), (7, 20), (8, 20), (16, 20)):
            baseline = outputs[0, length, budget]
            mtp = outputs[2, length, budget]
            assert baseline["tokens"] == mtp["tokens"], (length, budget, baseline, mtp)
            assert baseline["global_positions"] == mtp["global_positions"]
    print("PASS: empty-local-context native boundary and MTP parity fixtures")


if __name__ == "__main__":
    main()
