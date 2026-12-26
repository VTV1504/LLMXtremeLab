"""Regression checks for the three-seed protocol and its statistics."""

import unittest
from pathlib import Path

from run_phase1_study import PLAN, study_configs
from summarize_phase1 import aggregate, audit_windows, verify_timings
from verify_reference import read


class PhaseOneStudyTests(unittest.TestCase):
    def setUp(self):
        self.plan = read(PLAN)
        self.reference = read(Path(self.plan["reference_config"]))

    def test_only_seed_changes(self):
        configs = study_configs(self.plan, self.reference)
        self.assertEqual([c["seed"] for c in configs], [42, 43, 44])
        for config in configs:
            self.assertEqual({**config, "seed": 42}, self.reference)
        self.assertEqual(self.plan["training_tokens_per_seed"], 204800)

    def test_rejects_replay_or_protocol_drift(self):
        for override in ({"seeds": [42, 42, 43]}, {"seeds": [42, 43]},
                         {"protocol": "other"}, {"corpus_sha256": "changed"},
                         {"training_tokens_per_seed": 102400}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                study_configs({**self.plan, **override}, self.reference)

    def test_sample_standard_deviation_and_budget(self):
        rows = [{"seed": seed, "bits_per_byte": value, "train_wall_s": 1, "train_cpu_s": 3}
                for seed, value in zip([42, 43, 44], [2, 3, 4], strict=True)]
        result = aggregate(rows, self.plan)
        self.assertEqual(result["statistics"]["bits_per_byte"],
                         {"mean": 3, "sample_sd": 1, "min": 2, "max": 4})
        self.assertEqual(result["total_training_tokens"], 614400)
        self.assertEqual(result["total_train_wall_s"], 3)
        self.assertEqual(result["total_train_cpu_s"], 9)
        for invalid in (rows[:-1], rows + rows[:1], [rows[0], rows[0], rows[2]]):
            with self.assertRaises(ValueError):
                aggregate(invalid, self.plan)
        rows[-1]["bits_per_byte"] = float("nan")
        with self.assertRaises(ValueError):
            aggregate(rows, self.plan)

    def test_audit_includes_targets_and_tail(self):
        self.assertEqual(audit_windows(b"abcd_gh", b"abcdefgh", 3),
                         {"validation_windows": 3, "exact_matches_in_train": 2})
        self.assertEqual(audit_windows(b"abc", b"abcd", 3)["exact_matches_in_train"], 0)

    def test_rejects_tampered_timings(self):
        result = {"samples_ms": [1.0, 3.0], "warmup": 1, "repeats": 2, "tokens_per_call": 1,
                  "median_ms": 2, "p95_ms": 3, "tokens_s": 500}
        verify_timings(result, 1, 2, 1)
        for override in ({"samples_ms": [1.0]}, {"p95_ms": 1}, {"median_ms": 1},
                         {"tokens_s": 1000}, {"warmup": 0}):
            with self.assertRaises(ValueError):
                verify_timings({**result, **override}, 1, 2, 1)
