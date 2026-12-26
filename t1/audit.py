"""Hash protected research files and check historical provenance."""

import csv
import json
import platform
import shutil
import sys
import zipfile
from hashlib import sha256
from pathlib import Path

import psutil
import torch

from recursive_gpt import RecursiveGPT
from gpt_baseline.model import ModelConfig
from .study import DOC, read, sha, write

SNAP = DOC / "snapshot_II1.json"
PROMPT = Path("prompts/phase_2/2-2.md")


def resources():
    return dict(ram=psutil.virtual_memory().available, disk=shutil.disk_usage(".").free,
                peak=getattr(psutil.Process().memory_info(),"peak_wset",None))


def require(ok, what):
    if not ok:
        raise ValueError(what)


def verify():
    locked = read(SNAP)
    for f, digest in locked["files"].items():
        require(sha(f)==digest, "Protected file changed: "+f)
    return len(locked["files"])


def snapshot():
    base = read("baseline_manifest.json")
    old = read("docs/phase1_5/experiment_manifest.json")
    last = read("docs/stage2/stage2_1_manifest.json")
    frozen = Path("runs/phase1_5/phase1-frozen")
    saved = read(frozen/"checksums.json")
    files = {}
    for folder in ("gpt_baseline","recursive_gpt","phase1_5","tests","configs","docs","reports","runs","data","prompts","output"):
        for p in Path(folder).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and DOC not in p.parents:
                files[p.as_posix()] = sha(p)
    files.update({p.name: sha(p) for p in Path(".").iterdir() if p.is_file()})

    def check(mapping):
        for f, h in mapping.items():
            require(files[f]==h, "Checksum mismatch: "+f)
        return len(mapping)

    for mapping in (base["sha256"],old["artifacts_sha256"],old["execution_code"],
                    last["source_sha256"],last["artifacts_sha256"]):
        print("Matched",check(mapping))
    check({"baseline_manifest.json":last["baseline_manifest_sha256"],
           base["data"]["path"]:base["data"]["sha256"],
           (frozen/"snapshot.zip").as_posix():saved["archive_sha256"]})
    with open(base["checkpoints"]["index"],encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    require(check({r["path"]:r["sha256"] for r in rows})==len(rows)==136,"Checkpoint index")
    with zipfile.ZipFile(frozen/"snapshot.zip") as z:
        for p,h in saved["files"].items():
            require(sha256(z.read(p)).hexdigest()==h,"Archive: "+p)
    diff = {p:[h,files[p]] for p,h in saved["files"].items() if files[p]!=h}
    print("Historical changes",diff)
    require(all(p.startswith("prompts/") or p=="docs/phase1_5/experiment_manifest.json" for p in diff),"Unexplained change")
    model=RecursiveGPT(ModelConfig(128,128,4,2,.1))
    require((model.recurrence.physical,model.recurrence.effective,sum(p.numel() for p in model.parameters()))==(2,6,443648),"M1 config")
    print("P=2 L=6 N=443648. Checkpoints 136. All protected",len(files))
    runtime=dict(os=platform.platform(),python=platform.python_version(),torch=str(torch.__version__),
                 threads=torch.get_num_threads(),resources=resources(),
                 processes=[p.info for p in psutil.process_iter(["name","pid"]) if "python" in (p.info["name"] or "").lower()])
    print(runtime)
    write(SNAP,dict(files=files,history_changes=diff,request=files[PROMPT.as_posix()],runtime=runtime))


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1]=="snapshot":
        snapshot()
    else:
        print("Verified",verify(),resources())
