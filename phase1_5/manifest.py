"""Refresh the approved manifest from receipts, without touching frozen Phase I files."""

import argparse
import json
import os
import time
from pathlib import Path
from zipfile import ZipFile

from .protocol import MANIFEST, SNAPSHOT, PLAN, load, require, digest


def refresh(root, report=None):
    with ZipFile(SNAPSHOT/"snapshot.zip") as z:
        doc = json.loads(z.read(MANIFEST.as_posix()))
    doc.pop("proposed_only")
    study = load(root/"study.json")
    require(study["plan"] == PLAN, "Plan drift")
    done, started, saved, tokens = [], [], 0, 0
    for key in study["jobs"]:
        directory = root/key
        if not directory.exists():
            continue
        started.append(key)
        points = [load(p) for p in directory.glob("point-*.json")]
        saved += sum(p["main"] for p in points)
        tokens += max((p["tokens"] for p in points), default=0)
        if (directory/"inference.json").is_file():
            done.append(key)
    failure = root/"failure.json"
    status = "stopped" if failure.exists() else ("awaiting_analysis" if len(done)==16 else "running")
    doc.update({"schema_version":2, "request":"prompts/phase_1/1-final_b.md", "status":status,
                "approval_granted_for_B_to_F":True, "experiments_launched":len(started),
                "phase_II_authorized":False, "snapshot":load(SNAPSHOT/"checksums.json")["archive_sha256"],
                "approved_plan":PLAN, "root":root.as_posix(), "execution_code":study["code"],
                "completed_jobs":done, "launched_jobs":started,
                "tokens_at_saved_points":tokens, "full_checkpoints":saved,
                "pilot_reuse":load(root/"reuse.json") if (root/"reuse.json").exists() else [],
                "failure":load(failure) if failure.exists() else None,
                "execution_elapsed_s":load(root/"complete.json")["elapsed_s"]
                if (root/"complete.json").exists() else time.time()-study["started"],
                "updated":time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    if report:
        summary = load(report/"summary.json")
        require(len(done)==16 and saved==120 and tokens==26624000 and not failure.exists()
                and summary["verified"]["checkpoints_rescored"]==120, "Incomplete study")
        doc.update({"status":"completed_awaiting_researcher_review",
                    "tasks":{"B":"completed","C":"completed_single_seed","D":"completed",
                             "E":"completed","F":"design_only"},
                    "summary":summary,
                    "artifacts_sha256": {p.as_posix(): digest(p) for p in sorted(report.rglob("*"))
                                         if p.is_file()}})
        for path in (Path("docs/phase1_5/stage2_design_proposal.md"),
                     Path("output/pdf/phase1_5.pdf"),Path("docs/phase1_5/local_freeze.md")):
            doc["artifacts_sha256"][path.as_posix()] = digest(path)
    tmp = MANIFEST.with_suffix(".tmp")
    with tmp.open("x",encoding="utf-8",newline="\n") as out:
        json.dump(doc,out,indent=2,ensure_ascii=False,allow_nan=False)
        out.write("\n")
    os.replace(tmp, MANIFEST)
    print(doc["status"],len(started),len(done),tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--report",type=Path)
    args = parser.parse_args()
    refresh(args.root,args.report)
