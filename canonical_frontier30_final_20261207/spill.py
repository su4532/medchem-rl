"""Release verified trace copies from completed seeds if local space becomes tight."""

import importlib.util
from pathlib import Path
import shutil

from panel import ARMS, OUT, REPO, RUN_ID, read, save
from run import complete, key

ARCHIVE_TRIGGER = 20 * 1024 ** 3


def archive_helpers():
    source = REPO / "output/aws-trace-offload-20261207/offload.py"
    spec = importlib.util.spec_from_file_location("verified_s3_archive", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.REPO = OUT
    return module


def archive_arm(helpers, value, seed, arm):
    ids = value["canonical_included"]
    if not all(complete(seed, arm, eid) for eid in ids):
        raise ValueError("An incomplete arm cannot be archived")

    staging = OUT / "trace-archives" / f"seed-{seed}" / arm
    staging.mkdir(parents=True, exist_ok=True, mode=0o700)
    archive = staging / "traces.tar.zst"
    manifest_path = staging / "manifest.private.json"
    receipt = staging / "receipt.private.json"
    if receipt.exists():
        return

    folders = [path for eid in ids for path in sorted(key(seed, arm, eid).glob("turn-*"))]
    if not manifest_path.exists():
        files = []
        for folder in folders:
            if folder.is_symlink() or (folder / "pending.json").exists():
                raise ValueError(f"Cannot archive a pending or redirected turn: {folder}")
            for path in sorted(folder.rglob("*")):
                if path.is_symlink():
                    raise ValueError(f"Trace contains a symlink: {path}")
                if path.is_file():
                    files.append(path)
        if not files:
            return
        records = helpers.create_archive(archive, [(p, True) for p in files])
        checksum = helpers.digest(archive)
        prefix = f"jobs/medchem-rl-{RUN_ID}/trace-archive/seed-{seed}/{arm}"
        save(manifest_path, dict(seed=seed, arm=arm, sha256=checksum,
                                 object_key=f"{prefix}/{checksum}.tar.zst",
                                 archive_bytes=archive.stat().st_size, files=records))

    manifest = read(manifest_path)
    if (manifest["seed"], manifest["arm"]) != (seed, arm):
        raise ValueError("Trace manifest does not match this arm")
    helpers.upload(archive, manifest["object_key"], manifest["sha256"], manifest["archive_bytes"])
    manifest_sha = helpers.digest(manifest_path)
    manifest_key = str(Path(manifest["object_key"]).parent / f"{manifest_sha}.manifest.json")
    helpers.upload(manifest_path, manifest_key, manifest_sha, manifest_path.stat().st_size)

    records = {OUT / item["path"]: item for item in manifest["files"]}
    for folder in folders:
        if folder.is_symlink() or (folder / "pending.json").exists():
            raise ValueError(f"Turn changed during archive: {folder}")
        for path in folder.rglob("*"):
            if path.is_symlink() or (path.is_file() and (
                path not in records or helpers.signature(path.lstat()) != records[path]["signature"]
            )):
                raise ValueError(f"Trace source changed during archive: {path}")
    for folder in folders:
        shutil.rmtree(folder)
    save(receipt, dict(seed=seed, arm=arm, archive=f"s3://{helpers.BUCKET}/{manifest['object_key']}",
                       manifest=f"s3://{helpers.BUCKET}/{manifest_key}", sha256=manifest["sha256"],
                       files=len(records)))
    archive.unlink(missing_ok=True)


def reclaim_if_needed(value, completed_seeds):
    if not completed_seeds or shutil.disk_usage(OUT).free >= ARCHIVE_TRIGGER:
        return
    helpers = archive_helpers()
    for seed in completed_seeds:
        for arm in ARMS:
            try:
                archive_arm(helpers, value, seed, arm)
            except (RuntimeError, ValueError, OSError) as error:
                print(f"Trace archive deferred for seed {seed}, {arm}: {error}", flush=True)
                return
            if shutil.disk_usage(OUT).free >= ARCHIVE_TRIGGER:
                return
