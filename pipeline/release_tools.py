"""Reproduce registered GitHub model assets and the worker's immutable install contract."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parent
REGISTRATION = ROOT / "ovisocr3_pipeline/model-assets.json"


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset(path, base):
    return {
        "name": path.name,
        "url": base + path.name,
        "bytes": path.stat().st_size,
        "sha256": file_digest(path),
    }


def verify(path, row):
    if path.stat().st_size != row["bytes"] or file_digest(path) != row["sha256"]:
        raise ValueError(f"Registered file differs: {path}")


def model_assets(directory, destination, write_parts):
    model = json.loads(REGISTRATION.read_bytes())
    destination.mkdir(parents=True, exist_ok=True)
    weight = model["weight"]
    source = directory / weight["path"]
    verify(source, weight)
    with source.open("rb") as f:
        for row in weight["parts"]:
            if f.tell() != row["offset"]:
                raise ValueError("Model parts do not have contiguous offsets")
            data = f.read(row["bytes"])
            if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("Weight range differs: " + row["name"])
            if write_parts:
                (destination / row["name"]).write_bytes(data)
        if f.read(1):
            raise ValueError("The registered parts end before the weight does")
    support = model["support"]
    archive = destination / support["name"]
    with (
        archive.open("wb") as f,
        gzip.GzipFile(fileobj=f, filename="", mode="wb", mtime=0, compresslevel=9) as gz,
    ):
        with tarfile.open(fileobj=gz, mode="w|") as tar:
            for row in support["files"]:
                path = directory / row["path"]
                verify(path, row)
                entry = tarfile.TarInfo(row["path"])
                entry.mode = 0o644
                entry.size = row["bytes"]
                with path.open("rb") as data:
                    tar.addfile(entry, data)
    verify(archive, support)
    shutil.copyfile(REGISTRATION, destination / "model-assets.json")
    print(f"Verified {len(weight['parts'])} weight ranges and rebuilt {archive.name}.")


def contract(wheel, requirements, destination):
    model = json.loads(REGISTRATION.read_bytes())
    with zipfile.ZipFile(wheel) as package:
        if package.read("ovisocr3_pipeline/model-assets.json") != REGISTRATION.read_bytes():
            raise ValueError("Wheel and release trees register different model files")
        if not any(name.endswith("/licenses/LICENSE") for name in package.namelist()):
            raise ValueError("Wheel lacks the license")
    version = model["tag"].removeprefix("v")
    if wheel.name != f"ovisocr3_pipeline-{version}-py3-none-any.whl":
        raise ValueError("Wheel filename does not match this release")
    if requirements.name != "requirements-linux-x86_64.txt":
        raise ValueError("Use the released Linux inference lock")
    destination.mkdir(parents=True, exist_ok=True)
    for src in (REGISTRATION, requirements, wheel):
        dst = destination / src.name
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
    support = destination / model["support"]["name"]
    verify(support, model["support"])
    base = f"https://github.com/{model['repo']}/releases/download/{model['tag']}/"
    weight = model["weight"]
    reg = {
        "schema_version": 1,
        "name": "OvisOCR3 pipeline",
        "version": version,
        "repository": model["repo"],
        "tag": model["tag"],
        "platform": {
            "os": "linux",
            "arch": "x86_64",
            "python": "3.12",
            "accelerator": "NVIDIA CUDA",
            "tested_gpu": "RTX PRO 5000 Blackwell Laptop GPU (24 GB)",
        },
        "wheel": asset(destination / wheel.name, base),
        "requirements": asset(destination / requirements.name, base),
        "model_manifest": asset(destination / REGISTRATION.name, base),
        "support": asset(support, base),
        "model": {
            "repository": model["source"],
            "revision": model["revision"],
            "path": weight["path"],
            "bytes": weight["bytes"],
            "sha256": weight["sha256"],
            "md5": weight["md5"],
            "md5_origin": weight["md5_origin"],
            "parts": [dict(row, url=base + row["name"]) for row in weight["parts"]],
        },
        "commands": {
            cmd: ["python", "-m", "ovisocr3_pipeline", cmd, "--model-dir", "{model_dir}"]
            for cmd in ("install", "doctor", "worker")
        },
        "protocol": {"version": 1, "transport": "jsonl-stdio", "backend": "ovis3-bf16", "port": None},
        "documentation": f"https://github.com/{model['repo']}/blob/{model['tag']}/pipeline/WORKER.md",
    }
    path = destination / "install-manifest.json"
    path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    rows = [
        asset(path, base),
        reg["wheel"],
        reg["requirements"],
        reg["model_manifest"],
        reg["support"],
        *weight["parts"],
    ]
    sums = "".join(f"{row['sha256']}  {row['name']}\n" for row in sorted(rows, key=lambda r: r["name"]))
    (destination / "SHA256SUMS").write_text(sums, encoding="utf-8")
    print(f"{path.name} SHA-256 {file_digest(path)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    m = sub.add_parser("model")
    m.add_argument("model_dir", type=Path)
    m.add_argument("destination", type=Path)
    m.add_argument("--write-weight-parts", action="store_true")
    c = sub.add_parser("contract")
    c.add_argument("wheel", type=Path)
    c.add_argument("lock", type=Path)
    c.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.operation == "model":
        model_assets(args.model_dir, args.destination, args.write_weight_parts)
    else:
        contract(args.wheel, args.lock, args.destination)
