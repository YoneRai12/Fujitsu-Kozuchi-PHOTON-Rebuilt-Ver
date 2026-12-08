"""Test the shared CLI without loading models or native libraries."""
import argparse
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gpu import add_arguments, arguments, require_gpu


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse(*argv):
    p = Parser()
    p.add_argument("--device", choices=("cpu", "cuda", "gpu"), default="cpu")
    add_arguments(p)
    args = p.parse_args(argv)
    require_gpu(p, args)
    return arguments(args)


class MTPProjectionOptions(unittest.TestCase):
    def test_default(self):
        self.assertEqual(parse(), [])
        self.assertEqual(parse("--device", "cuda"), [])

    def test_cuda(self):
        self.assertEqual(parse("--device", "cuda", "--mtp-projection", "cuda"),
                         ["--mtp-projection", "cuda"])
        self.assertEqual(parse("--device", "cuda", "--gpu-layers", "-1", "--mtp-projection", "cuda"),
                         ["--gpu-layers", "-1", "--mtp-projection", "cuda"])

    def test_cpu_rejected(self):
        with self.assertRaises(ValueError):
            parse("--device", "cpu", "--mtp-projection", "cuda")

    def test_generic_gpu_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires --device cuda"):
            parse("--device", "gpu", "--mtp-projection", "cuda")

    def test_zero_layers_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonzero GPU layers"):
            parse("--device", "cuda", "--gpu-layers", "0", "--mtp-projection", "cuda")

    def test_other_backend_rejected(self):
        with self.assertRaises(ValueError):
            parse("--device", "cuda", "--mtp-projection", "metal")

    def test_existing_options(self):
        self.assertEqual(parse("--device", "cuda", "--gpu-layers", "0", "--split-mode", "layer"),
                         ["--gpu-layers", "0", "--split-mode", "layer"])
        with self.assertRaises(ValueError):
            parse("--device", "cuda", "--tensor-split", "0,0")

    def test_legacy_namespace(self):
        self.assertEqual(arguments(SimpleNamespace(gpu_layers=None, split_mode=None,
                                                  main_gpu=None, tensor_split=None)), [])


if __name__ == "__main__":
    unittest.main()
