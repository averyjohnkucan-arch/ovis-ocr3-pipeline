"""Time a registered rolling 16-client recipe using the historical converter as the common IO boundary."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tarfile
import time
import urllib.request


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(archive, work, recipe):
    config = read(HERE / "legacy-configuration.json")
    if sha256(archive) != config["input_application_sha256"]:
        raise ValueError("The portable source archive differs from the frozen baseline.")
    with tarfile.open(archive) as tar:
        tar.extractall(work, filter="data")
    project = work / "deepseek-ocr2"
    subprocess.run(
        ["patch", "--batch", "--fuzz=0", "-p1", "-i", HERE / "legacy-ocr3.patch"], cwd=project, check=True
    )
    for change in config["changes"]:
        if sha256(project / change["path"]) != change["after"]:
            raise ValueError(f"The compatibility patch did not reproduce {change['path']}")
    if recipe == "A":
        modules = project / "document_ocr"
        shutil.copy2(HERE / "card_transport.py", modules / "card_transport.py")
        shutil.copy2(HERE.parent / "ovisocr3_pipeline/postprocess.py", modules / "card_postprocess.py")
        with (modules / "ovis.py").open("a", encoding="utf-8") as f:
            f.write("\nfrom .card_transport import recognize\n")
    return project / "ocr"


@contextmanager
def serve(binary, model, recipe, destination, env):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    card = read(HERE / "frozen-configuration.json")["LLM"]
    args = (
        read(HERE / "legacy-configuration.json")["server_options"]
        if recipe == "B"
        else [
            "--tensor-parallel-size",
            str(card["tensor_parallel_size"]),
            "--gpu-memory-utilization",
            str(card["gpu_memory_utilization"]),
            "--gdn-prefill-backend",
            card["gdn_prefill_backend"],
            "--limit-mm-per-prompt",
            json.dumps(card["limit_mm_per_prompt"]),
        ]
    )
    started = time.monotonic()
    with (destination / "server.log").open("w") as log:
        proc = subprocess.Popen(
            [
                binary,
                "serve",
                model,
                "--served-model-name",
                "OvisOCR3",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                *args,
            ],
            env=env,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"The model server exited with {proc.returncode}. See server.log")
                try:
                    with urllib.request.urlopen(endpoint + "/v1/models", timeout=2) as response:
                        models = json.load(response)["data"]
                    if any(x["id"] == "OvisOCR3" for x in models):
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Model server startup")
            (destination / "startup.json").write_text(
                json.dumps({"seconds_until_model_list": time.monotonic() - started}) + "\n"
            )
            yield endpoint
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(35)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", choices=["A", "B"])
    p.add_argument("--legacy-archive", required=True, type=Path)
    p.add_argument("--legacy-ocr-runtime", required=True, type=Path)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--warmup", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--vllm", default="vllm")
    args = p.parse_args()
    from ovisocr3_pipeline.inference import activate_local_toolchain

    activate_local_toolchain()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    roster = read(HERE / "frozen-100-pages.json")["files"]
    checks = read(HERE / "image-sha256.json")
    model = args.model_dir.resolve()
    if sha256(model / "model.safetensors") != read(HERE / "frozen-configuration.json")["weight_sha256"]:
        raise ValueError("BF16 weight differs from the registered OCR3 model.")
    images = []
    for name in roster:
        path = (args.dataset / name).resolve()
        if sha256(path) != checks[name]:
            raise ValueError(f"File differs from the frozen cohort: {name}")
        images.append(path)
    app = prepare(args.legacy_archive, dest, args.recipe)
    env = dict(
        os.environ,
        OCR2_RUNTIME=str(args.legacy_ocr_runtime.resolve()),
        OCR2_WEIGHTS=str(model),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    with serve(args.vllm, model, args.recipe, dest, env) as endpoint:
        subprocess.run(
            [app, args.warmup.resolve(), "--endpoint", endpoint, "-o", dest / "warmup.md", "--force"],
            check=True,
            env=env,
        )
        for run in (1, 2):
            path = dest / str(run)
            path.mkdir()
            with (path / "run.log").open("w") as log:
                result = subprocess.run(
                    [
                        app,
                        *images,
                        "--endpoint",
                        endpoint,
                        "--ocr-only",
                        "--profile",
                        "adaptive",
                        "--workers",
                        "16",
                        "--output-dir",
                        path / "predictions",
                        "--evidence-dir",
                        path / "audit",
                        "--report",
                        path / "timing.json",
                    ],
                    env=env,
                    stdout=log,
                    stderr=log,
                )
            if not (path / "timing.json").is_file():
                raise RuntimeError(f"Pass {run} exited with {result.returncode}. See its run.log.")


if __name__ == "__main__":
    main()
