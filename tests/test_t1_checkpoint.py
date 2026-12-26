"""Fault injection only in disposable synthetic bundles."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from t1.adapter import Adapter
from t1.checkpoint import Writer, checked, restore
from t1.study import read, sha, write


def fresh():
    tokens = torch.arange(888) % 251
    return Adapter(tokens, tokens[:513], 42, fixture=True)


class BundleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.w = Writer(self.root/"run")
        self.a = fresh()
        self.a.update()
        self.a.points.append(self.a.evaluate())
        self.dest = self.w.path/"step-1"

    def test_exact_resume(self):
        receipt = self.w.publish(self.a)
        for _ in range(3):
            self.a.update()
        rng = torch.get_rng_state()
        b = fresh()
        restore(self.dest,b,1)
        branch = Writer(self.root/"resume", b.parent)
        self.assertEqual(b.parent,receipt["sha256"])
        for _ in range(3):
            b.update()
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(torch.equal(self.a.stream.rng.get_state(),b.stream.rng.get_state()))
        self.assertEqual(self.a.stream.offsets,b.stream.offsets)
        self.assertEqual(self.a.stream.hashes(),b.stream.hashes())
        self.assertEqual(self.a.points,b.points)
        for r,s in zip(self.a.history,b.history,strict=True):
            self.assertEqual({k:v for k,v in r.items() if k!="seconds"},
                             {k:v for k,v in s.items() if k!="seconds"})
        for attr in ("model","opt"):
            torch.testing.assert_close(getattr(self.a,attr).state_dict(),
                                       getattr(b,attr).state_dict(),atol=0,rtol=0)
        branch.publish(b)
        self.assertEqual(checked(branch.path/"step-4",b,4)["next_step"],5)

    def test_corrupt_or_incomplete(self):
        self.w.publish(self.a)
        with (self.dest/"state.pt").open("ab") as f:
            f.write(b"invalid")
        with self.assertRaisesRegex(ValueError,"checksum"):
            checked(self.dest,self.a,1)
        (self.dest/"receipt.json").unlink()
        with self.assertRaises(FileNotFoundError):
            checked(self.dest,self.a,1)

    def test_forged_metadata(self):
        self.w.publish(self.a)
        state = self.dest/"state.pt"
        receipt = self.dest/"receipt.json"
        original = state.read_bytes()
        for error in ("config","rounds","optimizer","counter","step","offset"):
            with self.subTest(error=error):
                state.write_bytes(original)
                bundle = torch.load(state,weights_only=True)
                if error=="config":
                    bundle["signature"]["config"]["seed"] += 1
                elif error=="rounds":
                    bundle["signature"]["schedule"]["rounds"] -= 1
                elif error=="optimizer":
                    bundle["optimizer"]["param_groups"][0]["params"].reverse()
                elif error=="counter":
                    bundle["optimizer"]["state"][0]["step"].zero_()
                elif error=="step":
                    bundle["next_step"] = 3
                else:
                    bundle["offsets"][0][0] += 1
                torch.save(bundle,state)
                metadata = dict(read(receipt),sha256=sha(state))
                receipt.unlink()
                write(receipt,metadata)
                with self.assertRaises(ValueError):
                    restore(self.dest,fresh(),1)

    def test_exclusive_and_interrupted(self):
        with self.assertRaises(FileExistsError):
            Writer(self.w.path)
        with patch("t1.checkpoint.torch.save",side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.w.publish(self.a)
        self.assertFalse(self.dest.exists())
        temp = next(self.w.path.glob(".pending-*"))
        with self.assertRaises(ValueError):
            checked(temp,self.a,1)
        self.w.publish(self.a)
        with self.assertRaises(FileExistsError):
            self.w.publish(self.a)
        with self.assertRaises(ValueError):
            checked(self.dest,self.a,2)
