"""Integrity checks for matched comparisons and inference summaries."""

import unittest

from phase1_5.analysis import paired, frontier
from phase1_5.verify import verify_point
from phase1_5.protocol import flops


class AnalysisTests(unittest.TestCase):
    def test_frontier(self):
        rows = [{"flops": cost, "bpb": loss} for cost,loss in
                [(3, 2), (2, 3), (3, 3), (3, 2), (4, 4), (4, 1)]]
        self.assertEqual(frontier(rows, "flops"), [rows[i] for i in [0, 1, 3, 5]])

    def test_pairing(self):
        data = [{"group":"B", "depth":d, "seed":s, "bpb":s+d, "step":1000, "match":None, "main":True}
                for d in (2,4,6,8) for s in (42,43,44)]
        diff = paired(data[::-1])
        self.assertEqual(len(diff), 6)
        self.assertEqual([r["mean"] for r in diff if r["reference"]==6], [-4,-2,2])
        with self.assertRaises(ValueError):
            paired(data[:-1])
        direct = [{**p,"main":False,"step":p["depth"]*100,"match":400} for p in data]
        self.assertEqual(paired(direct)[0]["basis"],"compute")

    def test_invalid_metric_and_cost(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(model=SimpleNamespace(layers=6),learning_rate=.001)
        row = {"tokens":204800,"lr":.001,"parameters":1232128,"flops":204800*flops(6),
               "step":400,"main":True,"target_gpt6_step":400,"target_flops":204800*flops(6),
               "flops_error_pct":0,
               "validation":{"targets":55769,"nats_per_byte":0.,"bits_per_byte":0.,"perplexity":1.}}
        verify_point(row,cfg,400,True,400)
        for change in ({"tokens":0},{"flops":0},{"flops_error_pct":1.},
                       {"validation":{**row["validation"],"perplexity":float("inf")}}):
            with self.assertRaises(ValueError):
                verify_point({**row,**change},cfg,400,True,400)
