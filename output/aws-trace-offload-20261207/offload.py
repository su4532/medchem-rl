"""Archive replay-verified, closed benchmark SQLite traces to the private S3 bucket."""

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tarfile


OUTPUT = Path(__file__).resolve().parent
REPO = OUTPUT.parents[1]
STATE = REPO / ".benchmark-codex-state"
BUCKET = "claude-gpu-jobs-262325793786-us-east-1"
PREFIX = "jobs/medchem-rl-trace-offload-20261207"
AWS = ["aws", "s3api"]
OWNER = "262325793786"
ZSTD = "/opt/homebrew/bin/zstd"
RUNS = (
    "astra-high-multihop-20261205", "astra-low-budget-20261204-v3", "astra-low-scrambled-20261205",
    "astra-frontier-low-20261205", "astra-high-frontier-20261205", "astra-multihop-fill-20261205",
    "luna-frontier-low-20261205", "luna-multihop-low-20261205-v2", "catalog-visibility-astra-low-20env-n4-20261206",
)
SQLITE_FILE = re.compile(r"(?:state_\d+|thread_history_\d+)\.sqlite(?:-wal|-shm)?\Z")
CREDENTIAL_PREFIXES = (b"AKIA", b"ASIA", b"ghp_", b"gho_", b"ghu_", b"ghs_", b"ghr_", b"github_pat_",
                       b"sk-proj-", b"sk-svcacct-", b"sk-admin-", b"-----BEGIN ", b"eyJ")
CREDENTIAL = re.compile(rb"(?:AKIA|ASIA)[A-Z0-9]{16}|(?:gh[pousr]_|github_pat_)[a-zA-Z0-9_]{30,}|"
                        rb"sk-(?:proj|svcacct|admin)-[a-zA-Z0-9_-]{20,}|"
                        rb"-----BEGIN (?:RSA |OPENSSH |EC |ENCRYPTED )?PRIVATE KEY-----|"
                        rb"eyJ[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]{20,}\.[a-zA-Z0-9_-]{20,}")


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


class ScreenedFile:
    def __init__(self, stream):
        self.stream = stream
        self.sha = hashlib.sha256()
        self.tail = b""

    def read(self, size):
        data = self.stream.read(size)
        chunk = self.tail + data
        if any(prefix in chunk for prefix in CREDENTIAL_PREFIXES) and CREDENTIAL.search(chunk):
            raise ValueError("Archive source contains a possible credential pattern")
        self.tail = chunk[-4096:]
        self.sha.update(data)
        return data


def aws(action, key, *options):
    return subprocess.run(
        [*AWS, action, "--bucket", BUCKET, "--key", key, "--expected-bucket-owner", OWNER,
         "--profile", "default", "--region", "us-east-1", "--cli-connect-timeout", "15",
         "--cli-read-timeout", "180", "--no-cli-pager", "--output", "json", *options],
        capture_output=True, text=True, timeout=900,
    )


def b64sha(value):
    return base64.b64encode(bytes.fromhex(value)).decode()


def confirm_object(key, checksum, size):
    result = aws("head-object", key, "--checksum-mode", "ENABLED")
    if result.returncode:
        if "(404)" in result.stderr or "(NotFound)" in result.stderr:
            return False
        raise RuntimeError(result.stderr.strip())
    observed = json.loads(result.stdout)
    if (observed.get("ChecksumSHA256") != b64sha(checksum) or observed.get("ContentLength") != size
            or observed.get("ServerSideEncryption") != "AES256"):
        raise ValueError(f"S3 object checksum, size, or encryption varies: {key}")
    return True


def upload(path, key, checksum, size):
    if confirm_object(key, checksum, size):
        return
    if digest(path) != checksum or path.stat().st_size != size:
        raise ValueError(f"Local upload source failed its checksum: {path.name}")
    result = aws("put-object", key, "--body", str(path), "--if-none-match", "*",
                 "--checksum-algorithm", "SHA256", "--checksum-sha256", b64sha(checksum),
                 "--server-side-encryption", "AES256")
    if not confirm_object(key, checksum, size):
        raise RuntimeError(result.stderr.strip() or f"S3 upload could not be verified: {key}")


def check_closed(paths):
    if not paths:
        return
    probe = subprocess.run(["/usr/sbin/lsof", "-t", *(str(p) for p in paths)],
                           capture_output=True, text=True, timeout=35)
    if probe.stdout.strip() or probe.returncode != 1:
        raise RuntimeError("One or more SQLite sources may still be open")
    if probe.stderr.strip():
        raise RuntimeError("Could not establish that the SQLite sources are closed")


def verify_archive(archive, records):
    with subprocess.Popen([ZSTD, "-dc", str(archive)], stdout=subprocess.PIPE) as process:
        with tarfile.open(fileobj=process.stdout, mode="r|") as bundle:
            for member, item in zip(bundle, records, strict=True):
                if member.name != item["path"] or member.size != item["size"] or not member.isfile():
                    raise ValueError(f"Unexpected archive member: {member.name}")
                with bundle.extractfile(member) as reader:
                    if hashlib.file_digest(reader, "sha256").hexdigest() != item["sha256"]:
                        raise ValueError(f"Archive member checksum failed: {member.name}")
        if process.wait() != 0:
            raise ValueError("Archive decompression failed")


def create_archive(archive, sources):
    temporary = archive.with_suffix(".partial")
    records = []
    try:
        with temporary.open("wb") as compressed, subprocess.Popen(
            [ZSTD, "-q", "-T2", "-3", "-c"], stdin=subprocess.PIPE, stdout=compressed
        ) as process:
            with tarfile.open(fileobj=process.stdin, mode="w|", copybufsize=256 * 1024) as bundle:
                for path, release in sources:
                    relative = path.relative_to(REPO).as_posix()
                    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
                        before = os.fstat(stream.fileno())
                        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                            raise ValueError(f"Archive source must be a regular, unlinked file: {path.name}")
                        info = tarfile.TarInfo(relative)
                        info.size = before.st_size
                        info.mtime = before.st_mtime_ns // 10**9
                        info.mode = stat.S_IMODE(before.st_mode)
                        reader = ScreenedFile(stream)
                        try:
                            bundle.addfile(info, reader)
                        except ValueError as error:
                            raise ValueError(f"{path.name}: {error}") from error
                        if signature(before) != signature(os.fstat(stream.fileno())):
                            raise ValueError(f"Archive source changed: {path.name}")
                    records.append({"path": relative, "size": before.st_size, "sha256": reader.sha.hexdigest(),
                                    "signature": signature(before), "release_local": release,
                                    "allocated_bytes": before.st_blocks * 512})
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("Archive compression failed")
        verify_archive(temporary, records)
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    return records


def offload(run):
    run_dir = REPO / "output" / run
    summary_path = run_dir / "summary.json"
    audit_path = run_dir / "replay-audit.json"
    summary, audit = read(summary_path), read(audit_path)
    if (summary["status"] != "complete" or audit["status"] != "PASS"
            or audit["independently_replayed_terminal_episodes"] != audit["expected_episodes"]):
        raise ValueError("Run is not complete and independently replay-verified")
    local = STATE / run / "sqlite"
    if local.resolve() != local:
        raise ValueError("SQLite directory resolves outside the expected state path")
    archive = OUTPUT / f"{run}.tar.zst"
    manifest_path = OUTPUT / f"{run}.manifest.json"
    receipt_path = OUTPUT / f"{run}.receipt.json"
    if receipt_path.is_file():
        return read(receipt_path)
    if manifest_path.is_file():
        manifest = read(manifest_path)
    else:
        paths = sorted(p for p in local.iterdir() if SQLITE_FILE.fullmatch(p.name))
        if not paths or not all(p.is_file() and not p.is_symlink() for p in paths):
            raise ValueError("No complete allow-listed SQLite file set")
        check_closed(paths)
        print(f"Packing {run} ({sum(p.stat().st_blocks*512 for p in paths)/2**30:.2f} GiB)", flush=True)
        records = create_archive(archive, [(p, True) for p in paths] + [(summary_path, False), (audit_path, False)])
        checksum = digest(archive)
        manifest = {"run": run, "bucket": BUCKET, "key": f"{PREFIX}/{run}/{checksum}.tar.zst",
                    "sha256": checksum, "archive_bytes": archive.stat().st_size, "files": records}
        save(manifest_path, manifest)

    print(f"Uploading {run} ({manifest['archive_bytes']/2**20:.0f} MiB)", flush=True)
    upload(archive, manifest["key"], manifest["sha256"], manifest["archive_bytes"])
    manifest_sha = digest(manifest_path)
    manifest_key = f"{PREFIX}/{run}/{manifest_sha}.manifest.json"
    upload(manifest_path, manifest_key, manifest_sha, manifest_path.stat().st_size)

    targets = [(REPO / item["path"], item) for item in manifest["files"] if item["release_local"]]
    remaining = [(path, item) for path, item in targets if path.exists()]
    check_closed([path for path, _ in remaining])
    for path, item in remaining:
        if path.parent != local or not SQLITE_FILE.fullmatch(path.name) or signature(path.lstat()) != item["signature"]:
            raise ValueError(f"Local source changed and was retained: {path.name}")
    for path, _ in remaining:
        path.unlink()
    reclaimed = sum(item["allocated_bytes"] for _, item in targets)
    receipt = {"run": run, "archive": f"s3://{BUCKET}/{manifest['key']}",
               "manifest": f"s3://{BUCKET}/{manifest_key}", "archive_sha256": manifest["sha256"],
               "archive_bytes": manifest["archive_bytes"], "local_allocated_bytes_released": reclaimed,
               "local_files_released": len(targets), "verified_archive_members": len(manifest["files"])}
    save(receipt_path, receipt)
    archive.unlink(missing_ok=True)
    print(f"Verified on S3 and released {reclaimed/2**30:.2f} GiB from {run}", flush=True)
    return receipt


if __name__ == "__main__":
    before = shutil.disk_usage(REPO).free
    successes, errors = [], {}
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = {workers.submit(offload, run): run for run in RUNS}
        for job in as_completed(jobs):
            run = jobs[job]
            try:
                successes.append(job.result())
            except Exception as error:
                errors[run] = str(error)
                print(f"Held {run}: {error}", flush=True)
    result = {"bucket": BUCKET, "prefix": PREFIX, "archives": sorted(successes, key=lambda r: r["run"]),
              "held_runs": errors, "free_before_bytes": before, "free_after_bytes": shutil.disk_usage(REPO).free}
    save(OUTPUT / "summary.json", result)
    print(f"Archived {len(successes)} runs. {len(errors)} held. Free space: {result['free_after_bytes']/2**30:.2f} GiB.")
