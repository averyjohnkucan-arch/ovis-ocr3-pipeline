"""Command-line converter and persistent JSON Lines version 1 worker."""

import argparse
import json
import os
from pathlib import Path
import sys

from .install import DEFAULT, install
from .inference import TASKS
from .serving import ManagedRecognizer
from .documents import convert

FIELDS = {
    "version",
    "id",
    "input",
    "output",
    "dpi",
    "force",
    "resume",
    "ocr_only",
    "evidence_dir",
    "password_file",
    "task",
    "keep_image_tags",
}


def worker(model_dir):
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with replies, ManagedRecognizer(model_dir) as model:
        for line in sys.stdin.buffer:
            reply = {"version": 1, "id": None, "backend": "ovis3-bf16"}
            try:
                req = json.loads(line)
                if (
                    not isinstance(req, dict)
                    or type(req.get("version")) is not int
                    or req["version"] != 1
                ):
                    raise ValueError("Expected a version 1 JSON request")
                if type(req.get("id")) not in (int, str) or not isinstance(req.get("input"), str):
                    raise ValueError("Provide an id and an absolute input path")
                reply["id"] = req["id"]
                if set(req) - FIELDS:
                    raise ValueError("Unknown request fields: " + ", ".join(sorted(set(req) - FIELDS)))
                for k in ("input", "output", "password_file", "evidence_dir"):
                    if k in req and (not isinstance(req[k], str) or not Path(req[k]).is_absolute()):
                        raise ValueError(f"{k} must be an absolute path")
                for k in ("ocr_only", "force", "resume", "keep_image_tags"):
                    if k in req and type(req[k]) is not bool:
                        raise ValueError(f"{k} must be a boolean")
                reply.update(convert(req, model))
            except Exception as exc:
                reply.update(status="error", error={"type": type(exc).__name__, "message": str(exc)})
            print(json.dumps(reply, ensure_ascii=False), file=replies, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("install", "doctor", "worker", "convert"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--model-dir", type=Path, default=DEFAULT)
        if name == "convert":
            cmd.add_argument("input")
            cmd.add_argument("-o", "--output")
            cmd.add_argument("--task", choices=TASKS, default="document_markdown")
            cmd.add_argument("--dpi", type=int, default=200)
            cmd.add_argument("--ocr-only", action="store_true")
            cmd.add_argument("--keep-image-tags", action="store_true")
            cmd.add_argument("--force", action="store_true")
            cmd.add_argument("--resume", action="store_true")
            cmd.add_argument("--password-file")
            cmd.add_argument("--evidence-dir")
    args = p.parse_args()
    if args.command == "install":
        print(json.dumps(install(args.model_dir, event=lambda x: print(x, flush=True)), indent=2))
    elif args.command == "doctor":
        from .install import MANIFEST, valid

        if not all(
            valid(args.model_dir / f["path"], f)
            for f in [MANIFEST["weight"], *MANIFEST["support"]["files"]]
        ):
            p.exit(1, "Model files are absent or differ from this release. Run ovisocr3 install.\n")
        import torch, vllm

        ok = torch.cuda.is_available() and vllm.__version__ == "0.22.1"
        print(
            json.dumps(
                {"model": "verified", "cuda": torch.cuda.is_available(), "vllm": vllm.__version__}
            )
        )
        if not ok:
            p.exit(1)
    elif args.command == "worker":
        worker(args.model_dir)
    else:
        with ManagedRecognizer(args.model_dir) as model:
            if args.output:
                result = convert(vars(args), model)
            else:
                with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as markdown_stream:
                    sys.stdout.flush()
                    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
                    result = convert(vars(args), model)
                    markdown_stream.write(result["markdown"])
        if result["review_required"]:
            p.exit(2, "Some pages require review.\n")
