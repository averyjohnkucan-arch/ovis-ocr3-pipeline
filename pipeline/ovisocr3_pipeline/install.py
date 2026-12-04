"""Install the release model from GitHub and verify every upstream model file."""

import fcntl
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
from urllib.parse import quote
import urllib.request

MANIFEST = json.loads(Path(__file__).with_name("model-assets.json").read_bytes())
RELEASE = f"https://github.com/{MANIFEST['repo']}/releases/download/{MANIFEST['tag']}"
DEFAULT = Path(
    os.environ.get("OVIS_OCR3_MODEL_DIR", Path.home() / ".cache/ovisocr3" / MANIFEST["revision"])
)


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def valid(path, spec):
    return path.is_file() and path.stat().st_size == spec["bytes"] and digest(path) == spec["sha256"]


def download(spec, destination, offset, event):
    """Append one verified release asset. Retain only complete parts after an interruption."""
    for attempt in range(4):
        destination.seek(offset)
        destination.truncate(offset)
        sha = hashlib.sha256()
        received = 0
        try:
            req = urllib.request.Request(
                f"{RELEASE}/{quote(spec['name'])}?download=1&attempt={attempt}",
                headers={"User-Agent": "ovisocr3-pipeline/0.1"},
            )
            with urllib.request.urlopen(req, timeout=120) as response:
                while chunk := response.read(128 * 1024):
                    destination.write(chunk)
                    sha.update(chunk)
                    if received == 0:
                        destination.flush()
                        event(f"Received payload bytes for {spec['name']}")
                    received += len(chunk)
                    if received > spec["bytes"]:
                        raise ValueError(f"Too many bytes for {spec['name']}")
            if received != spec["bytes"] or sha.hexdigest() != spec["sha256"]:
                raise ValueError(f"Checksum mismatch for {spec['name']}")
            return
        except (OSError, EOFError, HTTPException, ValueError):
            destination.seek(offset)
            destination.truncate(offset)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def install_support(root, event):
    spec = MANIFEST["support"]
    if all(valid(root / f["path"], f) for f in spec["files"]):
        return
    expected = {r["path"]: r for r in spec["files"]}
    with tempfile.TemporaryDirectory(dir=root, prefix=".support-") as tmp:
        scratch = Path(tmp)
        archive = scratch / "support.tar.gz"
        with archive.open("w+b") as dst:
            download(spec, dst, 0, event)
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            if len(members) != len(expected) or {m.name for m in members} != set(expected):
                raise ValueError("Unexpected model-support members")
            for member in members:
                row = expected[member.name]
                if not member.isfile() or member.size != row["bytes"]:
                    raise ValueError(f"Invalid support file: {member.name}")
                path = scratch / "files" / member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, path.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                if not valid(path, row):
                    raise ValueError(f"Support file checksum differs: {member.name}")
            for row in expected.values():
                path = root / row["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                (scratch / "files" / row["path"]).replace(path)


def install(root=DEFAULT, event=print):
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    weight = MANIFEST["weight"]
    target = root / weight["path"]
    partial = root / (weight["path"] + "." + weight["sha256"][:16] + ".partial")
    with (root / ".install.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            if not valid(target, weight):
                raise ValueError(f"An existing model has a different checksum: {target}")
            event("Verified existing model.safetensors; skipped weight downloads")
            partial.unlink(missing_ok=True)
        else:
            with partial.open("r+b" if partial.exists() else "w+b") as file:
                for part in weight["parts"]:
                    offset = part["offset"]
                    file.seek(offset)
                    cached = file.read(part["bytes"])
                    if (
                        len(cached) == part["bytes"]
                        and hashlib.sha256(cached).hexdigest() == part["sha256"]
                    ):
                        continue
                    del cached
                    download(part, file, offset, event)
                    file.flush()
                file.truncate(weight["bytes"])
                os.fsync(file.fileno())
            if not valid(partial, weight):
                raise ValueError("The assembled model failed its upstream SHA-256")
            partial.replace(target)
        install_support(root, event)
        receipt = {
            "revision": MANIFEST["revision"],
            "model_sha256": weight["sha256"],
            "model_md5_local": digest(target, "md5"),
            "model_bytes": weight["bytes"],
            "release": MANIFEST["tag"],
        }
        with tempfile.NamedTemporaryFile(dir=root, mode="w", delete=False) as f:
            json.dump(receipt, f, indent=2)
            receipt_name = f.name
        os.replace(receipt_name, root / "ovisocr3-installed.json")
        return receipt
