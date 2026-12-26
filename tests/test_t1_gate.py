"""Test CLI, lock and safety margins without touching the corpus."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from t1.run import Budget, estimate, main
from t1.protocol import validate
from t1.study import write


class GateTests(unittest.TestCase):
    def test_cli_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"new"
            args=["t1.run","--fixture-guard","--output",str(out)]
            with patch("sys.argv",args):
                self.assertEqual(main(),0)
                with self.assertRaises(FileExistsError):
                    main()
            with patch("sys.argv",["t1.run","--output",str(out)]):
                with self.assertRaises(ValueError):
                    main()

    def test_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.json"
            write(path,dict(validate(),seeds=[42],effective=2))
            with self.assertRaises(ValueError):
                validate(path)

    def test_time_and_resource_guards(self):
        budget=Budget(time.monotonic())
        budget.check(estimate(.08,.01,.05,12000,27,3))
        with self.assertRaises(ValueError):
            budget.check(estimate(.18,.01,.05,12000,27,3))
        with self.assertRaises(ValueError):
            Budget(time.monotonic()-1981).check(0)
        for ram,disk in [(0,2**32),(2**32,0)]:
            with patch("t1.run.resources",return_value=dict(ram=ram,disk=disk)):
                with self.assertRaises(ValueError):
                    budget.monitor()
