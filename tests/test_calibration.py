"""Phase I.5 recovery and protocol regression checks on synthetic tensors."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import torch

from gpt_baseline.experiment import RunConfig
from gpt_baseline.model import ModelConfig
from phase1_5.engine import Trainer, checked
from phase1_5.protocol import PLAN, flops, load, matches, matrix, write
from run_scaling import train_curve


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = RunConfig(ModelConfig(8, 16, 2, 2, .2), 42, 1, 6, 2, .001, .1, 1.)
        self.data = torch.arange(150), torch.arange(150, 182)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)/"step.pt"

    def new(self, diag=True):
        return Trainer(self.cfg, *self.data, diagnostics=diag)

    def test_resume_exact(self):
        a = self.new()
        a.advance(3)
        a.save(self.path)
        saved_rng = torch.get_rng_state()
        a.advance(6)
        final_rng = torch.get_rng_state()
        b = self.new()
        b.restore(self.path, 3)
        self.assertTrue(torch.equal(torch.get_rng_state(), saved_rng))
        b.advance(6)
        self.assertTrue(torch.equal(torch.get_rng_state(), final_rng))
        self.assertTrue(torch.equal(a.sampler.get_state(), b.sampler.get_state()))
        self.assertEqual(a.history, b.history)
        self.assertEqual(a.hashes(), b.hashes())
        torch.testing.assert_close(a.model.state_dict(), b.model.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(a.opt.state_dict(), b.opt.state_dict(), atol=0, rtol=0)

    def test_diagnostics_and_original(self):
        a = self.new()
        a.advance(3)
        rng = torch.get_rng_state()
        result = a.measure(True, 0)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertTrue(a.model.training)
        self.assertEqual(len(result["activations"]), 2)
        self.assertEqual(len(a.history[-1]), 5)
        self.assertTrue(all(not b._forward_hooks for b in a.model.blocks))
        a.advance(6)
        b = self.new(False)
        b.advance(6)
        self.assertEqual(a.hashes(), b.hashes())
        self.assertEqual([r[:3] for r in a.history], b.history)
        with contextlib.redirect_stdout(io.StringIO()):
            original, _ = train_curve(self.cfg, *self.data,
                                      {"eval_steps": [0, 3, 6], "train_probe_targets": 32})
        for model in [original, b.model]:
            torch.testing.assert_close(a.model.state_dict(), model.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(a.opt.state_dict(), b.opt.state_dict(), atol=0, rtol=0)

    def test_checksum_and_exclusive(self):
        a = self.new()
        a.save(self.path)
        self.new().restore(self.path, 0)
        with self.assertRaises(FileExistsError):
            a.save(self.path)
        with self.path.open("ab") as file:
            file.write(b"damaged")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            checked(self.path, self.cfg, 0)

    def test_metadata(self):
        self.new().save(self.path)
        with self.assertRaisesRegex(ValueError, "Metadata"):
            checked(self.path, self.cfg, 4)
        side = self.path.with_suffix(".json")
        obj = load(side)
        obj["step"] = 4
        side.unlink()
        write(side, obj)
        with self.assertRaisesRegex(ValueError, "Metadata"):
            checked(self.path, self.cfg, 0)

    def test_compute_and_budget(self):
        jobs = matrix()
        self.assertEqual(len(jobs), 16)
        self.assertEqual(sum(c.steps*512 for c in jobs.values()), 26624000)
        self.assertEqual([flops(n) for n in [2,4,6,8]], [2949120,5701632,8454144,11206656])
        for n in (2,4,6,8):
            self.assertEqual(len(matches(n)), 3)
            for step, target in matches(n).items():
                self.assertLessEqual(step, 4000)
                self.assertLessEqual(abs(step*flops(n) - target*flops(6)), flops(n)/2)
        self.assertEqual(PLAN["C"]["seed"],42)
