# Persistent worker for host plugins

A host can install the published Python wheel and its pinned Linux dependencies into an isolated Python 3.12 environment. Run `python -m ovisocr3_pipeline install --model-dir /absolute/model` and wait for exit 0, then `python -m ovisocr3_pipeline doctor --model-dir /absolute/model`. The same installer supports a fresh directory, a partial download and a verified existing weight. The command writes its receipt in the model directory as `ovisocr3-installed.json`. The release install manifest identifies the wheel, lock, model and asset hashes. [Release asset manifest](https://github.com/averyjohnkucan-arch/ovis-ocr3-pipeline/releases/download/v0.1.0/install-manifest.json)

Launch `python -m ovisocr3_pipeline worker --model-dir /absolute/model`. Send one UTF-8 JSON request per line to standard input. Read one JSON response per line from standard output. The worker sends diagnostics to standard error and exits at EOF. Requests are served in order. Its recognizer is lazy and persists until the process exits. Reserve time for first-start compilation and model loading.

```json
{"version":1,"id":"doc-17","input":"/data/scans/receipt.pdf","ocr_only":true}
```

Each response echoes `version` and `id`. On a successful conversion the response contains `backend` (`ovis3-bf16`), `source.revision`, `profile`, `task`, `markdown`, `pages`, `complete_pages`, `review_required`, `review_pages`, `page_results`, `figures` and timing. Page numbers start at 1. Figure boxes are [left, top, right, bottom] in 0–1000 page coordinates. Errors have `status: "error"` and an `error` object with a type and message. A length stop or an empty recognized page returns `status: "partial"`. The host can retain the available text and flag the page for review. Use the returned Markdown for the host's ordinary chunking and indexing.

Optional keys include `output`, `evidence_dir`, `password_file`, `task`, `keep_image_tags`, `dpi` (72–600, default 200), `ocr_only`, `force` and `resume`. All supplied paths must be absolute. `force` and `resume` are mutually exclusive. When `output` is provided, the companion file is named with an appended `.ocr.json`. Resume reuses a complete output only when the source hash, model revision, configuration and Markdown hash match. Requests without an output path return text directly. The worker processes trusted local filesystem paths on the host's behalf. The host owns user authorization and document access checks.
