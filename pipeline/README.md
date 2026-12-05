# OvisOCR3 pipeline

Convert a local PDF or image to Markdown with a persistent worker or a command-line tool. This fork packages ATH-MaaS's OvisOCR3 BF16 model, task prompts, tokenizer and processor at revision `5b252386ba615bd464a5a26597560eaba87dae5c`. Each model file has a checksum. The model installer fetches the registered files from this fork's GitHub release. [Release assets](https://github.com/averyjohnkucan-arch/ovis-ocr3-pipeline/releases/tag/v0.1.0) · [Original model card](https://huggingface.co/ATH-MaaS/OvisOCR3/tree/5b252386ba615bd464a5a26597560eaba87dae5c) · [Notices](NOTICE)

Version 0.1.0 is a working baseline release. It uses the authors’ document prompt and decoding settings with a rolling queue of up to 16 pages. The full comparison against the custom pipeline is still in progress. On the bundled chart, the model read the three category values and missed the printed horizontal-axis title. [Worker protocol](WORKER.md) · [Maintainer handoff](HANDOFF.md)

## Install and convert

Use Linux x86-64, Python 3.12 with venv, a C and C++ build toolchain, a CUDA-compatible NVIDIA GPU and driver, and an internet connection for first setup. The reference machine has a 24 GB RTX PRO 5000 Blackwell Laptop GPU. The Linux lock pins the CUDA 13.0 compiler, runtime headers, CRT and NVVM used by FlashInfer's first-start build. The worker locates the compiler and Ninja in its own virtual environment. The model file alone is 1,706,030,528 bytes. The PyTorch, CUDA and vLLM packages require additional disk space and may take longer to download than the weights.

```sh
git clone --branch v0.1.0 https://github.com/averyjohnkucan-arch/ovis-ocr3-pipeline.git
cd ovis-ocr3-pipeline
./pipeline/install.sh
ocr="$HOME/.local/share/ovisocr3/venv/bin/ovisocr3"
"$ocr" convert pipeline/examples/juniper-scan.pdf -o receipt.md
```

The bundled scan should produce “Juniper Library”, “4071”, “32” and “128.50”. A successful conversion writes Markdown and a JSON sidecar with per-page raw output, completion and figure boxes. Exit code 2 indicates that a page needs review. The worker can also accept multiple requests over the same process. [Worker contract](WORKER.md)

The default model location is `~/.cache/ovisocr3/5b252386ba615bd464a5a26597560eaba87dae5c/`. Set `OVIS_OCR3_PREFIX` to choose the virtual environment location and `OVIS_OCR3_MODEL_DIR` to move model storage. You can also pass `--model-dir /absolute/directory` to the installer, doctor, worker and converter. A previously downloaded weight can be reused. Place a symlink or hard link named `model.safetensors` in that directory before running the installer. The installer verifies the full SHA-256 before skipping all 26 weight parts, then fetches any missing tokenizer, processor and prompt files. Interruptions preserve complete, verified parts for the next attempt. [Exact asset and file hashes](ovisocr3_pipeline/model-assets.json)

## Documents, charts and figures

Document Markdown uses the upstream task prompt. Simple visible typeset text, conservative ruled tables and blank PDF pages can be handled without loading the GPU. Scans and complex pages use the model. Multi-page PDFs, multi-frame TIFFs and ordinary RGB images retain input order. `--ocr-only` forces recognition for every page. JPEG and PNG files can be passed directly. To read an encrypted PDF, pass a file containing its password with `--password-file`.

```sh
"$ocr" convert chart.png --task chart_parsing -o chart.json
"$ocr" convert chart.png --task figure_captioning -o figure-caption.json
```

Chart parsing asks for data in the upstream chart schema. Figure captioning asks for structured visual descriptions. The chart test checks each numeric value against its category label. Both tasks use the same installed model. Raw model text is available in the sidecar for inspection. `--keep-image-tags` preserves upstream image references in Markdown and the `figures` field exposes their source-page coordinates. The coordinates locate regions in the original page image. [Upstream task definitions](https://huggingface.co/ATH-MaaS/OvisOCR3/tree/5b252386ba615bd464a5a26597560eaba87dae5c/prompts)

## Develop and verify

Run `python -m unittest discover -s tests` from this directory with the release dependencies installed. The tests exercise native/scanned page handling, worker error recovery, resume identity, Markdown cleanup and linked model installation. Use the fixture above for an actual GPU inference check. Compare changes against the registered matched pages and held-out split. [Benchmark handoff](benchmarks/README.md)

The fork and model are Apache-2.0. Runtime dependencies retain their own licenses. PyMuPDF offers AGPL and commercial licensing, which matters when redistributing it in a downstream product. [License](LICENSE) · [PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license)
