"""Progress ledger and immutable per-task reports for II.2."""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from hashlib import file_digest
from pathlib import Path

ID = "t1-20261226-1801"
DOC = Path("docs/stage2/stage2_2") / ID
RUN = Path("runs/stage2_2") / ID
MAN = DOC / "experiment_manifest.json"
TASKS = dict(zip("A1 A2 A3 A4 A5 B1 B2 B3 B4 C1 C2 C3 C4".split(),
                 "audit protocol adapter resume technical_gate preflight seed42 seed43 seed44 result_audit matched_comparisons recursive_dynamics handover".split()))


def sha(path):
    with open(path, "rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(data if isinstance(data, str) else json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def update(path, data):
    tmp = path.with_suffix(".pending")
    write(tmp, data)
    os.replace(tmp, path)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sync(m):
    lines = ["# Tiến độ II.2 · " + ID, "", "| Bước | Trạng thái | Bắt đầu | Kết thúc | Báo cáo | Gate |",
             "|---|---|---|---|---|---|"]
    for k, r in m["tasks"].items():
        link = f"[{k}]({r['report']})" if "report" in r else "—"
        lines.append(f"| {k} | {r['status']} | {r.get('start','')} | {r.get('end','')} | {link} | {r.get('gate','')} |")
    update(DOC / "progress.md", "\n".join(lines))
    m["sha256"] = {p.as_posix(): sha(p) for root in (DOC, Path("t1"), RUN)
                   for p in sorted(root.rglob("*")) if p.is_file() and p != MAN and "__pycache__" not in p.parts}
    for p in Path("tests").glob("test_t1*.py"):
        m["sha256"][p.as_posix()] = sha(p)
    update(MAN, m)


def begin(k, plan=None):
    if MAN.exists():
        m = read(MAN)
    else:
        m = dict(run_id=ID, parent_checkpoint=None, training="from_scratch", tasks={a:dict(status="PENDING") for a in TASKS})
    row = m["tasks"][k]
    assert row["status"] == "PENDING"
    path = DOC / "logs" / (k+"_plan.md")
    if plan:
        write(path, "# " + k + " · " + now() + "\n" + plan)
    row.update(status="RUNNING", start=now(), clock=time.monotonic(), plan=path.relative_to(DOC).as_posix(), commands=[])
    sync(m)


def execute(k, args):
    m = read(MAN)
    r = m["tasks"][k]
    assert r["status"] == "RUNNING"
    log = DOC / "logs" / f"{k}_{len(r['commands'])+1}.log"
    with log.open("xb") as f:
        p = subprocess.run([sys.executable, *args], stdout=f, stderr=subprocess.STDOUT)
    r["commands"].append(dict(command="python "+" ".join(args), exit=p.returncode, log=log.relative_to(DOC).as_posix()))
    sync(m)
    print(log.read_text(encoding="utf8")[-1600:])
    return p.returncode


def finish(k, note, status="PASS", gate="PASS", budget=None):
    m = read(MAN)
    r = m["tasks"][k]
    assert r["status"] == "RUNNING"
    r.update(status=status, gate=gate, end=now(), seconds=round(time.monotonic()-r["clock"],3),
             report=k+"_"+TASKS[k]+".md")
    cmds = "\n".join(f"- `{v['command']}` · exit {v['exit']} · [log]({v['log']})" for v in r["commands"])
    if budget is not None:
        r["budget_elapsed_s"] = budget
    used = f"T1 đã dùng {budget:.2f} s, còn {2100-budget:.2f} s." if budget is not None else "Ngoài đồng hồ huấn luyện T1."
    write(DOC/r["report"],f"""# II.2 · {k} · {status}

{r['start']} → {r['end']} · {r['seconds']} s. {used}

## Mục tiêu, đầu vào, tiêu chí, lệnh dự kiến và rủi ro

{(DOC/r["plan"]).read_text(encoding="utf8").split(chr(10),1)[-1]}

## Thực hiện và bằng chứng

{cmds}

Cập nhật [tiến độ](progress.md), báo cáo này và [manifest kèm SHA-256](experiment_manifest.json).

{note}

**Gate {k} · {gate}**""")
    sync(m)
