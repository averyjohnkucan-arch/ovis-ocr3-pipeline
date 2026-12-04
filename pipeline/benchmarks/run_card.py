"""Reproduce the authors' offline OCR3 pass on the registered OmniDocBench images."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from PIL import Image

from ovisocr3_pipeline.inference import Recognizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Dataset directory containing images/")
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--warmup", type=Path, required=True, help="A page outside the cohort")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    roster = json.loads((directory / "frozen-100-pages.json").read_bytes())["files"]
    checks = json.loads((directory / "image-sha256.json").read_bytes())
    for name in roster:
        with (args.dataset / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != checks[name]:
                raise ValueError(f"Image differs from the frozen benchmark: {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    model = Recognizer(args.model_dir)
    with Image.open(args.warmup) as warmup:
        model.generate([warmup])
    for run in (1, 2):
        dest = args.output / str(run)
        predictions = dest / "predictions"
        predictions.mkdir(parents=True)
        rows = []
        started = time.monotonic()
        for i in range(0, len(roster), 16):
            batch = roster[i : i + 16]
            images = []
            for name in batch:
                with Image.open(args.dataset / name) as image:
                    images.append(image.convert("RGB"))
            for name, row in zip(batch, model.generate(images), strict=True):
                (predictions / (Path(name).stem + ".md")).write_text(row["text"], encoding="utf-8")
                rows.append(dict(image=Path(name).name, **row))
        elapsed = time.monotonic() - started
        (dest / "pages.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
        (dest / "timing.json").write_text(
            json.dumps(
                {
                    "elapsed_seconds": elapsed,
                    "startup_seconds": model.startup_seconds,
                    "pages": len(rows),
                    "completed": sum(r["finish_reason"] == "stop" for r in rows),
                    "batch_size": 16,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
