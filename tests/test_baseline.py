import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from gpt_baseline import data
from gpt_baseline.experiment import RunConfig, digest, evaluate, load_checkpoint, train
from gpt_baseline.model import GPT, ModelConfig


SMALL = ModelConfig(context=8, width=16, heads=2, layers=2, dropout=0.2)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.model = GPT(SMALL).eval()
        self.ids = torch.randint(0, 256, (2, 8))

    def test_causal_prefix(self):
        altered = self.ids.clone()
        altered[:, 4:] = (altered[:, 4:] + 1) % 256
        torch.testing.assert_close(self.model(self.ids)[:, :4], self.model(altered)[:, :4])
        torch.testing.assert_close(self.model(self.ids)[:, :4], self.model(self.ids[:, :4]))

    def test_independent_samples_and_calls(self):
        single = self.model(self.ids[:1])
        altered = self.ids.clone()
        altered[1] = 0
        torch.testing.assert_close(single, self.model(altered)[:1])
        torch.testing.assert_close(single, self.model(self.ids)[:1])

    def test_independent_blocks_and_tied_classifier(self):
        first, second = self.model.blocks
        self.assertTrue({p.data_ptr() for p in first.parameters()}.isdisjoint(
            {p.data_ptr() for p in second.parameters()}))
        # A byte absent from the input still receives output-side gradients.
        self.model(torch.zeros((1, 4), dtype=torch.long)).sum().backward()
        self.assertGreater(self.model.token.weight.grad[255].abs().sum().item(), 0)
        for p in self.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_locked_reference_size(self):
        values = json.loads(Path("configs/phase1.json").read_text(encoding="utf-8"))
        config = RunConfig.parse(values)
        self.assertEqual(sum(p.numel() for p in GPT(config.model).parameters()), 1_232_128)

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            ModelConfig(8, 15, 2, 1, 0.1)
        for length in (0, 9):
            with self.assertRaises(ValueError):
                self.model(torch.zeros((1, length), dtype=torch.long))

    def test_generation_slides_context(self):
        first = self.model.generate(self.ids, 10, temperature=0)
        self.assertEqual(tuple(first.shape), (2, 18))
        torch.testing.assert_close(first[:, :8], self.ids)
        torch.testing.assert_close(first[:, 8], self.model(self.ids)[:, -1].argmax(-1))
        torch.testing.assert_close(first, self.model.generate(self.ids, 10, temperature=0))


class DataTests(unittest.TestCase):
    def test_split_before_sampling(self):
        training, validation = data.partitions(bytes(range(200)))
        self.assertEqual(training.tolist(), list(range(180)))
        self.assertEqual(validation.tolist(), list(range(180, 190)))
        x, y = data.sample_batch(training, 64, 8, torch.Generator().manual_seed(5))
        self.assertEqual(x.shape, (64, 8))
        torch.testing.assert_close(x + 1, y)
        self.assertLess(y.max().item(), 180)

    def test_validation_targets_once(self):
        for length in (2, 8, 9, 10, 25, 32):
            tokens = torch.arange(length)
            pairs = list(data.validation_batches(tokens, batch_size=2, context=8))
            for index, expected in enumerate((tokens[:-1], tokens[1:])):
                torch.testing.assert_close(torch.cat([p[index].flatten() for p in pairs]), expected)

    def test_checksum_rejection(self):
        with self.assertRaises(ValueError):
            data.verify(b"changed")

    def test_validation_weighting_and_mode(self):
        model = GPT(SMALL).eval()
        tokens = torch.arange(19)
        # Compute a separate one-window-at-a-time reference with no padding.
        losses = []
        for start in (0, 8, 16):
            window = tokens[start:start+9]
            losses.append(F.cross_entropy(model(window[None, :-1])[0], window[1:], reduction="none"))
        model.train()
        scores = evaluate(model, tokens, 2)
        self.assertTrue(model.training)
        self.assertEqual(scores["targets"], 18)
        self.assertAlmostEqual(scores["nats_per_byte"], torch.cat(losses).mean().item(), places=5)
        self.assertAlmostEqual(math.log(scores["perplexity"]), scores["nats_per_byte"])


class ExperimentTests(unittest.TestCase):
    def test_reproducibility_reload_and_no_overwrite(self):
        config = RunConfig(SMALL, 7, 1, 3, 2, 0.001, 0.1, 1.0)
        small_data = (torch.arange(100), torch.arange(100, 123))
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            data, "load_data", return_value=small_data
        ), contextlib.redirect_stdout(io.StringIO()):
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            train(config, a)
            train(config, b)
            first, restored, info = load_checkpoint(a / "model.pt")
            second, _, _ = load_checkpoint(b / "model.pt")
            self.assertEqual(restored, config)
            self.assertEqual(info["training_tokens"], 48)
            self.assertEqual(evaluate(first, small_data[1], 2), info["validation_final"])
            for left, right in zip(first.parameters(), second.parameters(), strict=True):
                torch.testing.assert_close(left, right, atol=0, rtol=0)
            original = digest(a / "model.pt")
            with self.assertRaises(FileExistsError):
                train(config, a)
            self.assertEqual(original, digest(a / "model.pt"))
