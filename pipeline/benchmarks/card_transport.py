"""Model-card HTTP transport for the common rolling-16 benchmark harness."""

import base64
import json
import mimetypes
import time
import urllib.request

from . import runtime

PROMPT = (runtime.WEIGHTS / "prompts/document_markdown.txt").read_text(encoding="utf-8")


def recognize(path, endpoint, *, recover):
    """Exact model-card content on the common 16-worker rolling API timing harness."""
    from .card_postprocess import markdown
    from quality_checks import assess_output

    began = time.monotonic()
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    content = [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
        {"type": "text", "text": PROMPT},
    ]
    msg = {
        "model": runtime.MODEL_ID,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 16384,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "mm_processor_kwargs": {"images_kwargs": {"min_pixels": 448**2, "max_pixels": 2880**2}},
    }
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(msg).encode(),
        headers={"Content-Type": "application/json"},
    )
    pieces = []
    finish = None
    error = None
    try:
        with urllib.request.urlopen(req, timeout=600) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                event = json.loads(payload)
                if event.get("error"):
                    error = str(event["error"])
                    break
                for choice in event.get("choices", []):
                    pieces.append(choice.get("delta", {}).get("content") or "")
                    finish = choice.get("finish_reason") or finish
    except (OSError, ValueError) as exc:
        error = str(exc)
    raw = "".join(pieces)
    text = markdown(raw)
    assessment = assess_output(text, finish, error)
    complete = finish == "stop" and bool(text.strip()) and error is None
    result = {"text": raw, "finish_reason": finish, "error": error, "seconds": time.monotonic() - began}
    return {
        "text": text,
        "complete": complete,
        "attempts": [{"stage": "card_document_markdown", "result": result, "assessment": assessment}],
        "raw_first_pass": raw,
        "selected_attempt": 0,
        "inference_status": "decoded" if complete else "incomplete",
        "review_reasons": [] if complete else ["check_partial_page"],
        "figures": [],
        "repeated_prose": None,
    }
