"""Exclusive immutable bundles. No in-place restart of a previous study."""

import os
import platform
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch

from gpt_baseline.data import SHA256
from .adapter import Stream
from .audit import require
from .protocol import LOCK, STEPS
from .study import read, sha, write


def sources():
    return {p.as_posix(): sha(p) for d in ("t1", "recursive_gpt", "gpt_baseline")
            for p in sorted(Path(d).glob("*.py"))}


def signature(a):
    return dict(format="m1-t1-v1", config=asdict(a.cfg), schedule=asdict(a.model.recurrence),
                P=a.model.recurrence.physical, L=a.model.recurrence.effective,
                initialization="physical", runtime=[platform.python_version(), str(torch.__version__),
                                                    platform.platform(), torch.get_num_threads()],
                groups=a.groups, source=sources(), protocol=sha(LOCK),
                corpus="synthetic" if a.fixture else SHA256, scheduler=None)


def state(a):
    return dict(signature=signature(a), model=a.model.state_dict(), optimizer=a.opt.state_dict(),
                rng=torch.get_rng_state(), sampler=a.stream.rng.get_state(), offsets=a.stream.offsets,
                hashes=a.stream.hashes(), completed_step=a.step, next_step=a.step+1,
                labels=a.step*512, points=a.points, history=a.history, times=a.times, parent=a.parent)


def checked(path, a, step):
    require(path.name == f"step-{step}" and path.is_dir(), "Missing or temporary bundle")
    receipt = read(path / "receipt.json")
    f = path / "state.pt"
    require(receipt == dict(sha256=sha(f), step=step, seed=a.cfg.seed, protocol=sha(LOCK)),
            "Checkpoint checksum or receipt")
    saved = torch.load(f, map_location="cpu", weights_only=True)
    require(saved["signature"] == signature(a), "Config or source mismatch")
    require(saved["completed_step"] == step == len(saved["history"]) == len(saved["offsets"])
            and saved["next_step"] == step+1 and saved["labels"] == step*512, "Step mismatch")
    require(all(r["step"] == i and r["labels"] == i*512 and r["lr"] == a.cfg.learning_rate
                for i,r in enumerate(saved["history"],1)), "History mismatch")
    if not a.fixture:
        require([p["step"] for p in saved["points"]] == [i for i in STEPS if i <= step],
                "Missing milestone")
        require(saved["points"][-1]["stream"] == saved["hashes"], "Point stream mismatch")
    params = list(a.model.state_dict().items())
    require(list(saved["model"]) == [k for k,_ in params], "Wrong state keys")
    for k,p in params:
        v = saved["model"][k]
        require(p.shape == v.shape and p.dtype == v.dtype and torch.isfinite(v).all(), "Invalid model")
    opt = saved["optimizer"]
    require(opt["param_groups"] == a.opt.state_dict()["param_groups"], "Optimizer groups")
    require(len(opt["state"]) == (len(params) if step else 0), "Optimizer size")
    if step:
        for names, group in zip(a.groups,opt["param_groups"],strict=True):
            for name, index in zip(names,group["params"],strict=True):
                entry = opt["state"][index]
                require(entry["step"].item()==step, "Optimizer counter")
                for moment in ("exp_avg","exp_avg_sq"):
                    v = entry[moment]
                    require(v.shape==a.model.get_parameter(name).shape and v.dtype==torch.float32
                            and torch.isfinite(v).all(), "Invalid moment")
    return saved


def replay(saved, a):
    stream = Stream(a.train, a.cfg)
    for starts in saved["offsets"]:
        stream.draw()
        require(stream.offsets[-1] == starts, "Offset mismatch")
    require(stream.hashes() == saved["hashes"] and torch.equal(stream.rng.get_state(),saved["sampler"]),
            "Sampler mismatch")
    return stream


def restore(path, a, step):
    require(a.step==0 and not a.points, "Fresh adapter required")
    bundle = checked(path, a, step)
    stream = replay(bundle, a)
    a.model.load_state_dict(bundle["model"], strict=True)
    a.opt.load_state_dict(bundle["optimizer"])
    a.stream, a.times, a.points, a.history = stream, bundle["times"], bundle["points"], bundle["history"]
    a.parent = read(path / "receipt.json")["sha256"]
    torch.set_rng_state(bundle["rng"])


class Writer:
    """Exclusive run directory doubles as a permanent writer lock."""

    def __init__(self, path, parent=None):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.parent = parent
        write(self.path/"writer.json",dict(pid=os.getpid(),parent=parent))

    def publish(self,a):
        start = time.monotonic()
        require(a.parent == self.parent, "Wrong parent")
        dst = self.path / f"step-{a.step}"
        if dst.exists():
            raise FileExistsError(dst)
        tmp = Path(tempfile.mkdtemp(prefix=".pending-",dir=self.path))
        file = tmp/"state.pt"
        with file.open("xb") as f:
            torch.save(state(a), f)
            f.flush()
            os.fsync(f.fileno())
        receipt = dict(sha256=sha(file), step=a.step, seed=a.cfg.seed, protocol=sha(LOCK))
        write(tmp/"receipt.json",receipt)
        with file.open("rb") as f:
            check = torch.load(f, map_location="cpu", weights_only=True)
        require(check["signature"]==signature(a) and check["completed_step"]==a.step and
                read(tmp/"receipt.json")==receipt and sha(file)==receipt["sha256"], "Readback")
        tmp.rename(dst)
        checked(dst, a, a.step)
        a.times["checkpoint"] += time.monotonic()-start
        return receipt
