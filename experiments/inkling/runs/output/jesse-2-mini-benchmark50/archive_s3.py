"""Archive completed 50-suite evidence to a private, checksum-verified S3 prefix."""
import argparse
import base64
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OWNER = os.environ["INKLING_BACKUP_OWNER"]
BUCKET = os.environ["INKLING_BACKUP_BUCKET"]
PREFIX = os.environ["INKLING_BACKUP_KEY_PREFIX"]
CANON = ROOT / "medchem-rl/output/canonical-frontier30-largest50-20261208"
BASE = ROOT / "medchem-rl/output/canonical-frontier30-final-20261207"
PROTOCOL = ROOT / "medchem-rl/output/canonical-frontier30-prompt-preview-20261207-v2/source/inkling"


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    temp.replace(path)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def aws(action, *extra):
    return subprocess.run(["aws","s3api",action,"--bucket",BUCKET,"--expected-bucket-owner",OWNER,
                           "--region","us-east-1","--no-cli-pager","--cli-connect-timeout","15",
                           "--cli-read-timeout","90","--output","json",*extra],
                          capture_output=True,text=True,timeout=180)


def confirm(key, checksum, size):
    check = aws("head-object","--key",key,"--checksum-mode","ENABLED")
    if check.returncode:
        if "(404)" in check.stderr or "(NotFound)" in check.stderr:
            return False
        raise RuntimeError(check.stderr.strip())
    observed = json.loads(check.stdout)
    if observed["ContentLength"] != size or observed.get("ChecksumSHA256") != checksum:
        raise RuntimeError(f"S3 checksum or size mismatch for {key}")
    if observed.get("ServerSideEncryption") != "AES256":
        raise RuntimeError(f"Unexpected encryption status for {key}")
    return True


def archive(label, members):
    records = []
    with tempfile.TemporaryDirectory(prefix="jesse-bench50-s3-",dir=OUT) as temporary:
        path = Path(temporary)/"evidence.tar.gz"
        with path.open("wb") as raw, gzip.GzipFile(fileobj=raw,mode="wb",mtime=0,compresslevel=4) as zipped:
            with tarfile.open(fileobj=zipped,mode="w|") as bundle:
                for member in sorted(members):
                    if not member.is_file() or member.is_symlink():
                        raise ValueError(f"Invalid archive member {member.name}")
                    name = member.relative_to(ROOT).as_posix()
                    payload = member.read_bytes()
                    sha = hashlib.sha256(payload).hexdigest()
                    info = tarfile.TarInfo(name)
                    info.size, info.mode = len(payload), 0o600
                    bundle.addfile(info,io.BytesIO(payload))
                    records.append(dict(path=name,bytes=len(payload),sha256=sha))
                data = json.dumps(records,ensure_ascii=False,separators=(",",":")).encode()
                info = tarfile.TarInfo("archive-manifest.json")
                info.size, info.mode = len(data), 0o600
                bundle.addfile(info,io.BytesIO(data))
        with tarfile.open(path,mode="r:gz") as bundle:
            for record in records:
                with bundle.extractfile(record["path"]) as stream:
                    assert hashlib.file_digest(stream,"sha256").hexdigest() == record["sha256"]
        sha = sha256(path)
        checksum = base64.b64encode(bytes.fromhex(sha)).decode()
        size = path.stat().st_size
        key = f"{PREFIX}/{label}/{sha}.tar.gz"
        if not confirm(key,checksum,size):
            put = aws("put-object","--key",key,"--body",str(path),"--if-none-match","*",
                      "--checksum-algorithm","SHA256","--checksum-sha256",checksum,
                      "--server-side-encryption","AES256")
            if put.returncode and not confirm(key,checksum,size):
                raise RuntimeError(put.stderr.strip())
        assert confirm(key,checksum,size)
    return dict(s3_uri=f"s3://{BUCKET}/{key}",sha256=sha,compressed_bytes=size,verified_members=len(records))


def frozen_members():
    panel_path = CANON/"panel.private.json"
    verified_path = CANON/"verified-replicates.private.json"
    verified = read(verified_path)
    members = {panel_path,verified_path,OUT/"preflight.json",OUT/"evaluate.py",OUT/"resume_compact.py"}
    members.update(PROTOCOL/f for f in ("environment.py","parent_environment.py","run.py","worker.py"))
    for e in read(panel_path)["environments"]:
        for path_key, sha_key in (("approved_input","input_sha256"),("graph_path","graph_sha256")):
            f = ROOT/e[path_key]
            assert sha256(f) == e[sha_key]
            members.add(f)
        rel = f"episodes/seed-1/inkling/{e['environment_id']}/result.private.json"
        f = BASE/rel
        assert sha256(f) == verified["sha256_by_result"][rel]
        members.add(f)
    return members


def archive_pass(state, receipt_path):
    if "frozen_inputs" not in state:
        state["frozen_inputs"] = archive("inputs",frozen_members())
        save(receipt_path,state)
    for f in sorted(OUT.glob("episodes/*/result.json")):
        eid = f.parent.name
        if eid in state["episodes"]:
            continue
        result = read(f)
        leaves = set((f.parent/"turns").glob("*.json.gz"))
        assert result["status"] == "complete" and len(leaves) == result["calls"]
        state["episodes"][eid] = archive(f"episodes/{eid}",leaves | {f,f.parent/"initial-prompt.json.gz"})
        save(receipt_path,state)
    final = OUT/"report.json"
    if final.exists() and len(state["episodes"]) == 50 and "final_report" not in state:
        state["final_report"] = archive("report",{final})
        save(receipt_path,state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow",action="store_true")
    args = parser.parse_args()
    receipt_path = OUT/"s3-receipt.json"
    with (OUT/"s3.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read(receipt_path) if receipt_path.exists() else dict(prefix=f"s3://{BUCKET}/{PREFIX}",episodes={})
        while True:
            archive_pass(state,receipt_path)
            print(f"Verified upload of {len(state['episodes'])}/50 completed episodes",flush=True)
            status = read(OUT/"progress.json")["phase"]
            if not args.follow or status=="interrupted" or "final_report" in state:
                break
            time.sleep(30)
