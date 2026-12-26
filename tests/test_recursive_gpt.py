"""Stage II.1 small deterministic fixtures. No optimizer updates or corpus reads."""

import unittest
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F

from gpt_baseline.experiment import evaluate
from gpt_baseline.model import GPT, ModelConfig
from phase1_5.engine import checked
from phase1_5.protocol import matrix
from recursive_gpt import Recurrence, RecursiveGPT
from recursive_gpt.diagnostics import Trace, interference, transition

CONFIG = ModelConfig(128, 128, 4, 2, 0.1)
JOB = "B-d2-s42-lr10"
CHECKPOINT = Path("runs/phase1_5/calibration") / JOB / "step-4000.pt"
RESULTS = {}


def inputs(batch=2, length=16):
    values = (torch.arange(batch * (length + 1)).view(batch, length + 1) * 17 + 3) % 251
    return values[:, :-1], values[:, 1:]


def ce(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1))


@contextmanager
def capture(model):
    calls = []
    handles = []
    try:
        def record(block, args, output):
            calls.append((block, output.detach().clone()))
        for module in model.blocks:
            handles.append(module.register_forward_hook(record))
        yield calls
    finally:
        for handle in handles:
            handle.remove()


def flat_control(model):
    """Independent copies, indexed in execution order, only for p=q=0."""
    plan = model.recurrence
    assert plan.prelude == plan.coda == 0
    cfg = model.config
    flat = GPT(ModelConfig(cfg.context, cfg.width, cfg.heads, plan.effective, cfg.dropout))
    for name in ("token", "position", "norm"):
        getattr(flat, name).load_state_dict(getattr(model, name).state_dict(), strict=True)
    for i, block in enumerate(flat.blocks):
        block.load_state_dict(model.blocks[i % plan.core].state_dict(), strict=True)
    return flat.eval()


def group_stats(blocks):
    result = {}
    for prefix in ("", "attn.", "mlp."):
        vectors = [torch.cat([p.grad.flatten() for name, p in b.named_parameters()
                              if name.startswith(prefix)]) for b in blocks]
        result[prefix.rstrip(".") or "all"] = interference(vectors)
    return result


class RecursiveTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.set_num_threads, threads)
        self.addCleanup(torch.use_deterministic_algorithms, deterministic)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(42)
        self.record = RESULTS[self._testMethodName] = {"comparisons": {}}

    @torch.no_grad()
    def compare(self, x, y, label, mode="exact"):
        self.assertEqual(x.shape, y.shape, label)
        self.assertEqual(x.dtype, y.dtype, label)
        self.assertTrue(torch.isfinite(x).all() and torch.isfinite(y).all(), label)
        diff = (x - y).abs()
        rel = diff / y.abs().clamp_min(1e-12)
        result = self.record["comparisons"].setdefault(mode, {"count": 0})
        result["count"] += 1
        for name, values in (("absolute", diff), ("relative", rel)):
            maximum = values.max().item()
            if name not in result or maximum > result[name]["max"]:
                index = (list(map(int, torch.unravel_index(values.argmax(), values.shape)))
                         if maximum and values.ndim else None)
                result[name] = {"max": maximum, "index": index, "fixture": label}
        if mode == "exact":
            self.assertTrue(torch.equal(x, y), label)
        else:
            atol = {"kernel": 1e-5, "sum": 1e-6}[mode]
            torch.testing.assert_close(x, y, atol=atol, rtol=1e-5,
                                       msg=lambda m: f"{label}: {m}")

    @torch.no_grad()
    def test_reference(self):
        state = checked(CHECKPOINT, matrix()[JOB], 4000)
        base, model = GPT(CONFIG).eval(), RecursiveGPT(CONFIG, Recurrence(1)).eval()
        for module in (base, model):
            module.load_state_dict(state["model"], strict=True)
        x, y = inputs()
        with capture(base) as left, capture(model) as right:
            ref, candidate = base(x), model(x)
        self.assertEqual(len(right), 2)
        for i, ((_, a), (_, b)) in enumerate(zip(left, right, strict=True)):
            self.compare(b, a, f"block {i+1}")
        self.compare(candidate, ref, "logits")
        self.compare(ce(candidate, y), ce(ref, y), "CE")
        fixture = torch.arange(146) % 256
        self.assertEqual(evaluate(model, fixture, 2), evaluate(base, fixture, 2))
        prompt = inputs(1, 127)[0]
        greedy = model.generate(prompt, 4, temperature=0)
        self.assertTrue(torch.equal(greedy, base.generate(prompt, 4, temperature=0)))
        self.record.update(checkpoint=CHECKPOINT.as_posix(), loss=ce(ref, y).item(),
                           greedy=greedy[0, -4:].tolist(), evaluation_targets=145)

    def test_contract(self):
        model = RecursiveGPT(CONFIG)
        for shape in ((1, 0), (1, 129), (1,), (1, 2, 3)):
            with self.assertRaises(ValueError):
                model(torch.zeros(shape, dtype=torch.long))
        with self.assertRaises(TypeError):
            model(*inputs())
        for r in (0, 5, -1, True, 1.5):
            with self.assertRaises(ValueError):
                Recurrence(r)
        with self.assertRaises(ValueError):
            RecursiveGPT(CONFIG, Recurrence(core=1))
        with self.assertRaises(ValueError):
            Recurrence(core=0)

    def test_registration(self):
        x, _ = inputs()
        for r in range(1, 5):
            model = RecursiveGPT(CONFIG, Recurrence(r)).eval()
            params = [p for _, p in model.named_parameters(remove_duplicate=False)]
            self.assertEqual(len(params), 20)
            self.assertEqual(len({p.data_ptr() for p in params}), 20)
            self.assertEqual(sum(p.numel() for p in params if p.requires_grad), 443648)
            self.assertEqual(len(model.state_dict()), 20)
            self.assertEqual(len(model.blocks), 2)
            self.assertIsNot(model.blocks[0], model.blocks[1])
            optimizer = torch.optim.AdamW([
                {"params": [p for p in params if p.ndim >= 2], "weight_decay": 0.1},
                {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}],
                lr=0.001, betas=(0.9, 0.95))
            self.assertCountEqual([id(p) for p in params],
                                  [id(p) for group in optimizer.param_groups for p in group["params"]])
            with capture(model) as calls:
                out = model(x)
            self.assertEqual(len(calls), 2 * r)
            for i, (block, _) in enumerate(calls):
                self.assertIs(block, model.blocks[i % 2])
            self.compare(out, F.linear(model.norm(calls[-1][1]), model.token.weight), f"head R{r}")
            out[..., 255].sum().backward()
            self.assertGreater(model.token.weight.grad[255].norm().item(), 0.)
            self.record[str(r)] = {"parameters": 443648, "calls": len(calls),
                                   "optimizer_entries": len(params)}

    @torch.no_grad()
    def test_causality(self):
        model = RecursiveGPT(CONFIG).eval()
        x, _ = inputs(2, 128)

        def run(ids):
            with capture(model) as calls:
                logits = model(ids)
            self.assertEqual(len(calls), 6)
            self.assertEqual(tuple(logits.shape), (*ids.shape, 256))
            return [h for _, h in calls] + [logits]

        ref = run(x)

        def check(ids, label, positions=128, rows=slice(None), expected=slice(None), mode="exact"):
            states = run(ids)
            for i, (a, b) in enumerate(zip(states, ref, strict=True)):
                name = f"block {i+1}" if i < 6 else "logits"
                self.compare(a[rows, :positions], b[expected, :positions], f"{label} {name}", mode)

        for n in (1, 2, 64, 127, 128):
            check(x[:, :n], f"prefix {n}", n, mode="kernel" if n < 128 else "exact")
            if n < 128:
                altered = x.clone()
                altered[:, n:] = (altered[:, n:] + 91) % 256
                check(altered, f"suffix {n}", n)
        check(x.flip(0), "permutation", expected=[1, 0])
        altered = x.clone()
        altered[1].zero_()
        check(altered, "other row changed", rows=0, expected=0)
        check(x[:1], "single A", expected=slice(0, 1), mode="kernel")
        run(x[1:])
        check(x[:1], "A after B", expected=slice(0, 1), mode="kernel")
        check(x, "repeat")

    def flat_check(self, model, label):
        x, y = inputs()
        control = flat_control(model)
        pointers = {p.data_ptr() for p in control.parameters()}
        self.assertEqual(len(pointers), 4 + 8 * len(control.blocks))
        self.assertTrue(pointers.isdisjoint(p.data_ptr() for p in model.parameters()))
        trace = Trace()
        shared = model(x, trace=trace)
        flat = control(x)
        self.compare(shared, flat, label + " logits")
        loss, ref = ce(shared, y), ce(flat, y)
        self.compare(loss, ref, label + " CE")
        loss.backward()
        ref.backward()
        outside = dict(control.named_parameters())
        for name, p in model.named_parameters():
            if name.startswith("blocks."):
                _, index, key = name.split(".", 2)
                gradients = [b.get_parameter(key).grad for b in list(control.blocks)[int(index)::2]]
                reference = torch.stack(gradients).sum(0)
                self.compare(p.grad, reference, label + " " + name,
                             "sum" if len(gradients) > 1 else "exact")
            else:
                self.compare(p.grad, outside[name].grad, label + " " + name)
        stats = [group_stats(list(control.blocks)[i::2]) for i in range(2)]
        self.assertTrue(all(v["finite"] for v in trace.blocks + trace.rounds))
        norm = torch.cat([p.grad.flatten() for p in model.parameters()]).norm()
        self.assertTrue(torch.isfinite(norm))
        return dict(blocks=trace.blocks, rounds=trace.rounds, interference=stats,
                    gradient_norm=norm.item(), loss=loss.item())

    def test_gradient_sum(self):
        for r in range(1, 5):
            torch.manual_seed(42)
            model = RecursiveGPT(CONFIG, Recurrence(r)).eval()
            self.record[str(r)] = self.flat_check(model, f"R{r}")

    def test_initialization(self):
        base = GPT(CONFIG)
        torch.manual_seed(42)
        model = RecursiveGPT(CONFIG).eval()
        for k, v in model.state_dict().items():
            self.compare(v, base.state_dict()[k], k)
        self.record["physical"] = self.flat_check(model, "P")
        torch.manual_seed(42)
        alternate = RecursiveGPT(CONFIG).eval()
        scale = (alternate.recurrence.physical / alternate.recurrence.effective) ** 0.5
        with torch.no_grad():
            for block in alternate.blocks:
                for projection in (block.attn.proj, block.mlp[-1]):
                    projection.weight.mul_(scale)
        stdev = {}
        for k, v in alternate.state_dict().items():
            projection = k.endswith(("attn.proj.weight", "mlp.2.weight"))
            original = base.state_dict()[k]
            self.compare(v, original * scale if projection else original, k)
            if projection:
                stdev[k] = [original.std().item(), v.std().item()]
        self.assertEqual(len(stdev), 4)
        self.record["projection_std"] = stdev
        self.record["effective"] = self.flat_check(alternate, "L")

    def test_trace(self):
        model = RecursiveGPT(CONFIG).train()
        x, y = inputs()
        rng = torch.get_rng_state()
        out = model(x)
        ce(out, y).backward()
        after = torch.get_rng_state()
        grads = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
        trace = Trace(per_token=True)
        traced = model(x, trace=trace)
        ce(traced, y).backward()
        self.assertTrue(torch.equal(torch.get_rng_state(), after))
        self.compare(traced, out, "train logits")
        for (name, p), grad in zip(model.named_parameters(), grads, strict=True):
            self.compare(p.grad, grad, name)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 443648)
        self.assertEqual([(s["round"], s["physical"], s["effective"]) for s in trace.blocks],
                         [(i // 2 + 1, i % 2 + 1, i + 1) for i in range(6)])
        self.assertEqual([s["round"] for s in trace.rounds], [1, 2, 3])
        self.assertEqual(len(trace.rounds[0]["tokens"]["ratio"][1]), 16)
        self.assertTrue(all(s["finite"] for s in trace.blocks + trace.rounds))

        def fail(*args):
            raise RuntimeError("observer failed")
        with self.assertRaisesRegex(RuntimeError, "observer failed"), capture(model):
            model(x, trace=fail)
        self.assertTrue(all(not b._forward_hooks for b in model.blocks))

    def test_zero_and_nonfinite(self):
        z = torch.zeros(2, 3, 4)
        stats = transition(z, z, True)
        self.assertIsNone(stats["cosine"])
        self.assertIsNone(stats["tokens"]["cosine"][1][2])
        self.assertEqual(stats["zero_input"], 6)
        self.assertFalse(transition(z, z + float("nan"))["finite"])
        self.assertFalse(transition(z, z + float("inf"))["finite"])
        null = interference([z, z])
        self.assertEqual(null["alignment"], 0)
        self.assertIsNone(null["cosines"]["1,2"])
        self.assertEqual(null["zero_norms"], 2)
        one = torch.ones_like(z)
        self.assertAlmostEqual(interference([one, -one])["cosines"]["1,2"], -1., places=5)
        self.assertEqual(interference([one, -one])["alignment"], 0)
        with self.assertRaises(ValueError):
            interference([z + float("inf")])
