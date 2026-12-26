"""Check that monitoring preserves the original training algorithm."""

import contextlib
import csv
import io
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from analyze_scaling import check_curve, export_csv, reduce_runs
from gpt_baseline import data
from gpt_baseline.experiment import RunConfig, load_checkpoint, train
from gpt_baseline.model import ModelConfig
from run_scaling import schedule, train_curve, write_once


class ScalingTests(unittest.TestCase):
    def test_matched_grid(self):
        manifest, configs = schedule()
        pairs = [(c.model.layers, c.seed) for c in configs]
        self.assertCountEqual(pairs, [(d, s) for d in (2, 4, 6, 8) for s in (42, 43, 44)])
        for cfg in configs:
            values = asdict(cfg)
            values["seed"] = 42
            values["model"]["layers"] = 6
            self.assertEqual(values, manifest["base"])
            self.assertEqual(cfg.batch_size * cfg.steps * cfg.model.context, 204800)

    def test_monitoring_does_not_change_weights(self):
        cfg = RunConfig(ModelConfig(8, 16, 2, 2, 0.2), 43, 1, 4, 2, 0.001, 0.1, 1.0)
        tokens = torch.arange(100), torch.arange(100, 123)
        plan = {"eval_steps": [0, 2, 4], "train_probe_targets": 16}
        manifest = {"scaling": plan, "study": {"validation_targets": 22}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            data, "load_data", return_value=tokens
        ), contextlib.redirect_stdout(io.StringIO()):
            run = Path(tmp) / "original"
            train(cfg, run)
            baseline, _, before = load_checkpoint(run / "model.pt")
            current, after = train_curve(cfg, *tokens, plan)
            for a, b in zip(baseline.parameters(), current.parameters(), strict=True):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(before["validation_final"], after["validation_final"])
            curve = after["curve"]
            self.assertEqual([p["training_tokens"] for p in curve], [0, 32, 64])
            self.assertIsNone(curve[0]["train_interval_loss"])
            check_curve(curve, cfg, manifest)
            with self.assertRaises(ValueError):
                check_curve(curve[1:], cfg, manifest)
            curve[1]["validation"]["perplexity"] *= 2
            with self.assertRaises(ValueError):
                check_curve(curve, cfg, manifest)

    def test_matched_seeds_and_paired_differences(self):
        fields = ("train_probe_loss", "validation_loss", "train_wall_s", "train_cpu_s",
                  "train_tokens_s", "forward_median_ms", "greedy_tokens_s",
                  "peak_working_set_mib", "perplexity")
        rows = [{"depth": depth, "seed": s, "parameters": depth * 10,
                 "bits_per_byte": bpb, "target_stream_sha256": str(s), **dict.fromkeys(fields, 1)}
                for depth, scores in ((2, (1, 3, 5)), (6, (2, 3, 4)))
                for s, bpb in zip((42, 43, 44), scores, strict=True)]
        args = ([2, 6], [42, 43, 44])
        summary = reduce_runs(rows[::-1], *args)
        self.assertEqual(summary["2"]["delta_bpb_vs_6"],
                         {"mean": 0, "sample_sd": 1, "paired": [-1, 0, 1]})
        for invalid in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                reduce_runs(invalid, *args)
        rows[0]["target_stream_sha256"] = "unexpected"
        with self.assertRaises(ValueError):
            reduce_runs(rows, *args)

    def test_artifacts_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            rows = [{"seed": 42, "score": 3.5}]
            export_csv(path, rows)
            export_csv(path, rows)
            with self.assertRaises(ValueError):
                export_csv(path, [{"seed": 42, "score": 8}])
            with path.open() as stream:
                self.assertEqual(next(csv.DictReader(stream))["score"], "3.5")
            target = path.with_suffix(".json")
            write_once(target, rows)
            with self.assertRaises(FileExistsError):
                write_once(target, [])
