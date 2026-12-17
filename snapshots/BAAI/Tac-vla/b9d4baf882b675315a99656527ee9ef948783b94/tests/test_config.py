import json
import tempfile
import unittest
from contextlib import chdir
from dataclasses import asdict
from pathlib import Path

from tac_vla import TacVLAConfig
from tac_vla.cli import parse_args
from tac_vla.demo import demo


class ConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "config.json"
        self.defaults = TacVLAConfig.load()

    def write(self, **options):
        self.path.write_text(
            json.dumps({**asdict(self.defaults), **options}), encoding="utf-8"
        )
        return self.path

    def test_default_path_is_independent_of_working_directory(self):
        self.path.write_text("{}", encoding="utf-8")
        with chdir(self.root):
            self.assertEqual(TacVLAConfig.load(), self.defaults)
            with self.assertRaises(ValueError):
                TacVLAConfig.load("config.json")

    def test_invalid_fields(self):
        for options in (
            {"tactile_input": "rgb"},
            {"fusion_mode": "unknown"},
            {"max_age_ms": -1},
            {"max_age_ms": float("nan")},
            {"max_age_ms": float("inf")},
            {"max_age_ms": True},
            {"num_steps": 0},
            {"num_steps": 1.5},
            {"num_steps": True},
            {"seed": "47"},
            {"unknown": 123},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                TacVLAConfig.load(self.write(**options))

    def test_reject_duplicate_fields(self):
        self.path.write_text('{"max_age_ms": 0, "max_age_ms": 100}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate field: max_age_ms"):
            TacVLAConfig.load(self.path)

    def test_cli_precedence(self):
        self.write(max_age_ms=40, num_steps=3, seed=9, fusion_mode="add")
        command = [
            "train",
            "--config",
            str(self.path),
            "--base",
            "base.safetensors",
            "--data",
            str(self.root),
            "--output",
            str(self.root / "out.safetensors"),
        ]
        _, args = parse_args(command)
        self.assertEqual(args.settings, TacVLAConfig.load(self.path))
        self.assertIsNone(args.mode)
        _, args = parse_args(
            command
            + ["--steps", "2", "--max-age-ms", "0", "--seed", "0", "--mode", "gated"]
        )
        cfg = args.settings
        self.assertEqual(
            (cfg.num_steps, cfg.max_age_ms, cfg.seed, args.mode), (2, 0, 0, "gated")
        )

    def test_demo_uses_configured_mode_and_threshold(self):
        for age in (0, 300):
            with self.subTest(age=age):
                outputs = {}
                for mode in ("gated", "add"):
                    result = demo(self.write(max_age_ms=age, fusion_mode=mode, seed=17))
                    self.assertEqual(result["seed"], 17)
                    self.assertEqual(result["fusion_mode"], mode)
                    self.assertEqual(result["max_age_ms"], age)
                    self.assertLessEqual(result["age_ms"][0], age)
                    self.assertGreater(result["age_ms"][1], age)
                    self.assertEqual(result["modes"][mode]["stale_max_change"], 0)
                    outputs[mode] = result["readout_delta"]
                self.assertNotEqual(outputs["gated"], outputs["add"])
