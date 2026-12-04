"""Manage the pinned vLLM process and send independent pages over a private Unix socket."""

import base64
import ctypes
from http import HTTPStatus
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from .inference import SETTINGS, activate_local_toolchain
from .postprocess import markdown

MODEL_NAME = "OvisOCR3"
PAGE_WORKERS = 16
PROFILE = "card-rolling16"


def card_options():
    settings = SETTINGS["LLM"]
    return [
        "--tensor-parallel-size",
        str(settings["tensor_parallel_size"]),
        "--gpu-memory-utilization",
        str(settings["gpu_memory_utilization"]),
        "--gdn-prefill-backend",
        settings["gdn_prefill_backend"],
        "--limit-mm-per-prompt",
        json.dumps(settings["limit_mm_per_prompt"]),
    ]


def child_main():
    # The host may terminate a busy worker, including with SIGKILL. Arrange for
    # its model server to receive SIGTERM even when Python cleanup cannot run.
    parent = int(sys.argv.pop(1))
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot register parent-death signal")
    if os.getppid() != parent:
        return
    from vllm.entrypoints.cli.main import main

    main()


class ManagedRecognizer:
    def __init__(self, model_dir):
        self.root = Path(model_dir).expanduser().resolve()
        self.process = None
        self.client = None
        self.socket_dir = None
        self.startup_seconds = 0.0
        self.prompts = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None
        if self.process is not None:
            if self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(30)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.process.wait()
            self.process = None
        if self.socket_dir is not None:
            self.socket_dir.cleanup()
            self.socket_dir = None

    def start(self):
        """Called on the document thread before dispatch, only for a page needing a model."""
        if self.process is not None:
            if self.process.poll() is None:
                return
            self.close()
        import httpx

        if version("vllm") != SETTINGS["vllm"]:
            raise RuntimeError(f"This release requires vLLM {SETTINGS['vllm']}.")
        activate_local_toolchain()
        from .inference import TASKS

        self.prompts = {
            t: (self.root / "prompts" / (t + ".txt")).read_text(encoding="utf-8") for t in TASKS
        }
        self.socket_dir = tempfile.TemporaryDirectory(prefix="ovisocr3-", dir="/tmp")
        sock = Path(self.socket_dir.name) / "model.sock"
        started = time.monotonic()
        try:
            self.client = httpx.Client(
                base_url="http://localhost",
                transport=httpx.HTTPTransport(uds=str(sock)),
                timeout=600.0,
                trust_env=False,
            )
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    __package__ + ".serving",
                    str(os.getpid()),
                    "serve",
                    str(self.root),
                    "--served-model-name",
                    MODEL_NAME,
                    "--uds",
                    str(sock),
                    *card_options(),
                ],
                stdin=subprocess.DEVNULL,
                stdout=sys.stderr,
                stderr=sys.stderr,
                start_new_session=True,
            )
            while time.monotonic() - started < 1200:
                if self.process.poll() is not None:
                    raise RuntimeError(
                        f"vLLM exited with status {self.process.returncode} during startup"
                    )
                if sock.exists():
                    try:
                        response = self.client.get("/v1/models", timeout=2)
                        if response.is_success and any(
                            r["id"] == MODEL_NAME for r in response.json()["data"]
                        ):
                            self.startup_seconds = time.monotonic() - started
                            return
                    except (httpx.TransportError, ValueError, KeyError):
                        pass
                time.sleep(0.4)
            raise TimeoutError("Timed out starting the local OCR3 engine")
        except BaseException:
            self.close()
            raise

    def recognize_file(self, path, task, filter_imgtags=True):
        mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        content = [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
            {"type": "text", "text": self.prompts[task]},
        ]
        body = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": content}],
            **SETTINGS["sampling"],
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": SETTINGS["chat_template"]["enable_thinking"]},
            "mm_processor_kwargs": SETTINGS["processor"],
        }
        parts = []
        finish = None
        tokens = 0
        error = None
        import httpx

        try:
            with self.client.stream("POST", "/v1/chat/completions", json=body) as response:
                if response.status_code != HTTPStatus.OK:
                    raise ValueError(f"Model service returned HTTP {response.status_code}")
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    event = json.loads(payload)
                    if event.get("error"):
                        raise ValueError(str(event["error"]))
                    tokens = (event.get("usage") or {}).get("completion_tokens", tokens)
                    for choice in event.get("choices", []):
                        parts.append((choice.get("delta") or {}).get("content") or "")
                        finish = choice.get("finish_reason") or finish
        except (httpx.TransportError, ValueError) as exc:
            error = str(exc)
        raw = "".join(parts)
        row = {
            "raw": raw,
            "text": markdown(raw, filter_imgtags) if task == "document_markdown" else raw,
            "finish_reason": "error" if error else (finish or "incomplete"),
            "tokens": tokens,
        }
        if error:
            row["error"] = error
        return row


if __name__ == "__main__":
    child_main()
