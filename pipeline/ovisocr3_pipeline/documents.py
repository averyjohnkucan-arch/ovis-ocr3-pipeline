"""Page loading and source-preserving OCR results for the CLI and JSONL worker."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from .inference import SETTINGS, TASKS
from .postprocess import figures


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(data.encode("utf-8"))
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def convert(request, model, default_profile="card"):
    started = time.monotonic()
    source = Path(request["input"]).expanduser().resolve(strict=True)
    task = request.get("task","document_markdown")
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    dpi = request.get("dpi", 200)
    if type(dpi) is not int or not 72 <= dpi <= 600:
        raise ValueError("dpi must be an integer between 72 and 600")
    out = Path(request["output"]).resolve() if request.get("output") else None
    if out == source:
        raise ValueError("Output and input must be different files")
    if request.get("force") and request.get("resume"):
        raise ValueError("Choose one of force or resume")
    if out and out.exists() and not (request.get("force") or request.get("resume")):
        raise FileExistsError(out)
    report = out.with_suffix(out.suffix + ".ocr.json") if out else None
    with source.open("rb") as inp:
        signature = {"input_sha256":hashlib.file_digest(inp,"sha256").hexdigest(),
                     "revision":SETTINGS["revision"],"profile":default_profile,"task":task,
                     "dpi":dpi,"ocr_only":bool(request.get("ocr_only")),"keep_image_tags":bool(request.get("keep_image_tags"))}
    if request.get("resume") and out and out.is_file() and report.is_file():
        previous = json.loads(report.read_bytes())
        current = out.read_text(encoding="utf-8")
        if previous.get("source") == signature and previous.get("status") == "complete" and previous.get("markdown_sha256") == hashlib.sha256(current.encode()).hexdigest():
            return dict(previous, markdown=current, resumed=True)
    password = Path(request["password_file"]).read_text().rstrip("\r\n") if request.get("password_file") else None
    records = []
    texts = []
    detections = []
    from .pages import prepare
    from PIL import Image
    with tempfile.TemporaryDirectory(prefix="ovis-pages-") as tmp:
        for page in prepare(source, Path(tmp), ocr_only=request.get("ocr_only",False) or task != "document_markdown",
                            dpi=dpi, password=password):
            if page.text is not None:
                row = {"raw":page.text, "text":page.text, "finish_reason":"stop", "tokens":0}
            else:
                with Image.open(page.image) as image:
                    row = model.generate([image], task, filter_imgtags=not request.get("keep_image_tags",False))[0]
            records.append(dict(row,page=page.number,method=page.details["method"]))
            texts.append(row["text"])
            if task == "document_markdown":
                detections.extend(figures(row["raw"], page.number))
    if not records:
        raise ValueError("Empty document")
    selected = "\n\n".join(texts)
    review = [r["page"] for r in records if r["finish_reason"] != "stop" or (r["method"] != "native_pdf" and not r["text"].strip())]
    result = {"backend":"ovis3-bf16","profile":default_profile,"task":task,
              "status":"partial" if review else "complete","pages":len(records),"complete_pages":len(records)-len(review),
              "review_required":bool(review),"review_pages":review,"native_pages":sum(row["method"] == "native_pdf" for row in records),"figures":detections,
              "seconds":time.monotonic()-started,"model_startup_seconds":model.startup_seconds,
              "source":signature,"page_results":records,"markdown_sha256":hashlib.sha256(selected.encode()).hexdigest()}
    if out:
        result.update(output=str(out),report=str(report))
        atomic(out,selected)
        atomic(report,json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    if request.get("evidence_dir"):
        name=signature["input_sha256"]+"-"+task+".json"
        atomic(Path(request["evidence_dir"])/name,json.dumps(records,indent=2,ensure_ascii=False)+"\n")
    return dict(result, markdown=selected)
