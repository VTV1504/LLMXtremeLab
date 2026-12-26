"""Synthetic checks for T1 optimizer, sampling and observation."""

import unittest

import torch

from gpt_baseline.data import sample_batch
from t1.adapter import Adapter, synthetic


class AdapterTests(unittest.TestCase):
    def test_overfit(self):
        a = synthetic()
        initial = a.evaluate()
        for _ in range(20):
            a.update()
        self.assertLess(a.evaluate()["validation"]["bits_per_byte"],
                        initial["validation"]["bits_per_byte"]/2)
        self.assertEqual(a.history[-1]["labels"], 10240)

    def test_stream(self):
        train = torch.arange(1200) % 256
        a = Adapter(train, train[:513], 43, fixture=True)
        gen = torch.Generator().manual_seed(43)
        for _ in range(8):
            torch.testing.assert_close(a.stream.draw(), sample_batch(train, 4, 128, gen), rtol=0, atol=0)

    def test_probe_is_read_only(self):
        a = synthetic()
        a.update()
        rng = torch.get_rng_state()
        gen = a.stream.rng.get_state()
        grad = [p.grad.clone() for p in a.model.parameters()]
        probe = a.probe(gradient=True)
        self.assertEqual(len(probe["rounds"]), 3)
        self.assertTrue(a.model.training)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(gen, a.stream.rng.get_state()))
        for p, ref in zip(a.model.parameters(), grad, strict=True):
            self.assertTrue(torch.equal(p.grad, ref))
        a.update()
        b = synthetic()
        b.update()
        b.update()
        self.assertEqual(a.stream.hashes(), b.stream.hashes())
        self.assertEqual(a.history[-1]["loss"], b.history[-1]["loss"])
        for target in ("model","opt"):
            torch.testing.assert_close(getattr(a,target).state_dict(),getattr(b,target).state_dict(),
                                       rtol=0,atol=0)
