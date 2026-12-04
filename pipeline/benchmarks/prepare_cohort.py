"""Fetch the exact 100 benchmark page images and rebuild their registered annotations."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
SOURCE = "https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec/"
GT_SHA256 = "a45cd84b04ad8b793e775089640e6b681209abea33ead54c1828ddca35fae496"
SUBSET_SHA256 = "8f27d1d4e62c905836d0a3b2133db4d59ae840b2e8b459c8c7579bf67701a8b3"


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def get(root, name, expected):
    path = root / name
    if path.is_file():
        if sha(path) != expected:
            raise ValueError(f"Existing benchmark file differs: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        SOURCE + quote(name, safe="/"), headers={"User-Agent": "ovisocr3-benchmark"}
    )
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, tmp)
            tmp.flush()
            if sha(temporary) != expected:
                raise ValueError("Upstream checksum mismatch: " + name)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def prepare(root, output):
    root.mkdir(parents=True, exist_ok=True)
    roster = json.loads((HERE / "frozen-100-pages.json").read_bytes())["files"]
    checks = json.loads((HERE / "image-sha256.json").read_bytes())
    for name in roster:
        get(root, name, checks[name])
    all_gt = json.loads(get(root, "OmniDocBench.json", GT_SHA256).read_bytes())
    names = {Path(n).name for n in roster}
    subset = [row for row in all_gt if row["page_info"]["image_path"] in names]
    data = (json.dumps(subset, ensure_ascii=False) + "\n").encode()
    if len(subset) != 100 or hashlib.sha256(data).hexdigest() != SUBSET_SHA256:
        raise ValueError("Registered annotation subset differs")
    if output.exists() and output.read_bytes() != data:
        raise ValueError(f"Choose a new annotation output path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    print(f"Verified {len(subset)} images and annotation SHA-256 {SUBSET_SHA256}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset_directory", type=Path)
    p.add_argument("annotation_output", type=Path)
    args = p.parse_args()
    prepare(args.dataset_directory, args.annotation_output)
