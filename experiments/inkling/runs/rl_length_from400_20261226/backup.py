"""Preserve progress and evaluation summaries on S3, then archive complete evidence."""
import os
import json
from pathlib import Path
import subprocess
import tarfile
import time

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/"results"
PREFIX=os.environ["INKLING_BACKUP_PREFIX"].rstrip("/")
if not PREFIX.startswith("s3://") or "/" not in PREFIX[5:]:
    raise ValueError("Set a dedicated S3 bucket and prefix")
RECEIPT=RESULTS/"s3-backup-receipt.json"


def upload(path,name):
    subprocess.run(["aws","s3","cp",str(path),f"{PREFIX}/{name}","--region","us-east-1","--only-show-errors"],check=True)


def main():
    progress=RESULTS/"progress.json"
    if not progress.exists():return
    state=RESULTS/"resume.json"
    saved=json.loads(state.read_text()) if state.exists() else dict(updates=0,checkpoint=None)
    complete=(RESULTS/"report.json").exists()
    summaries=list((RESULTS/"evaluation").glob("**/summary.json"))
    marker=dict(updates=saved["updates"],complete=complete,evaluation_summaries=len(summaries))
    receipt=json.loads(RECEIPT.read_text()) if RECEIPT.exists() else {}
    if all(receipt.get(k)==v for k,v in marker.items()):return
    for name in ("progress.json","resume.json","selection.json","runtime-plan.json"):
        candidate=RESULTS/name
        if candidate.exists():upload(candidate,name)
    upload(ROOT.parent/"rl_multitarget20_ppo400_20261223/panel-plan.json","panel-plan.json")
    for name in ("plan.json","verified.json","continue_training.py","length_cost.py","origin.json","verify_reward.py","replay-sources.json"):
        upload(ROOT/name,name)
    if (ROOT/"worker.log").exists():upload(ROOT/"worker.log","worker.log")
    subprocess.run(["aws","s3","sync",str(RESULTS/"evaluation"),f"{PREFIX}/evaluation/",
                   "--exclude","*","--include","summary.json","--include","*/summary.json","--region","us-east-1","--only-show-errors"],check=True)
    if complete:
        archive=ROOT/"completed-results.tar.gz"
        with tarfile.open(archive,"w:gz",compresslevel=1) as tar:
            tar.add(RESULTS,arcname="results",filter=lambda x:x if not x.name.endswith("/run.lock") else None)
        upload(archive,archive.name)
        upload(RESULTS/"report.json","report.json")
        archive.unlink()
    temp=RECEIPT.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(marker,checkpoint=saved["checkpoint"],at=time.time(),prefix=PREFIX),indent=2))
    temp.replace(RECEIPT)
    if complete:subprocess.run(["systemctl","--user","stop","medchem-length-from400-backup.timer"],check=True)


if __name__=="__main__":main()
