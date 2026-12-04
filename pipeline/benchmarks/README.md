# Reproduce the OCR comparison

The frozen OXR roster covers 100 distinct OmniDocBench v1.6 source images. Each system runs two passes on the same 24 GB RTX PRO 5000 Blackwell Laptop GPU. This is a regression and speed comparison on one machine. Scores on this subset use a different denominator from the published full benchmark. [Frozen roster](frozen-100-pages.json) · [Input SHA-256](image-sha256.json) · [Dataset revision](https://huggingface.co/datasets/opendatalab/OmniDocBench/tree/aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec)

**A** uses the authors' OvisOCR3 BF16 inference configuration, exact Markdown prompt, image-tag filter and repeated-tail cleanup. The first run used the literal vLLM Python interface. Its 16-image microbatches contain independent requests. A second pair uses the same prompt, sampler, processor and output handling over the rolling 16-page HTTP/application timing boundary used by B.

**B** runs the historical adaptive OvisOCR2 application against the same OCR3 BF16 file. Its original prompt, streaming checks, retry policy, Markdown rendering and separate model-server settings are preserved. The custom prompt adds one leading newline to the authors’ OCR3 Markdown instruction. The comparison measures all registered method differences together. The compatibility patch applies to the portable source archive with SHA-256 `14c16609852234dc68d8d7085c0c370e956598bcce6f24fe016c1ea8031d6b20`. It changes the BF16 model identity, revision, expected digest and displayed model metadata. Apply it to a disposable extraction using `git apply --unidiff-zero /path/to/legacy-ocr3.patch`. Set `OCR2_WEIGHTS` to the verified OCR3 model directory and use the older application's Ovis BF16 runtime. [A settings](frozen-configuration.json) · [B settings](legacy-configuration.json) · [Compatibility patch](legacy-ocr3.patch)

**OCR2** refers to the two recorded original BF16 runs on this same roster, hardware and evaluator. They used the earlier model at revision `cbdede82e048659b83310476ff807da825f8fe78`. One warmup receipt precedes timing. Cold service startup is reported separately. Throughput divides completed pages by total wall time, including time spent on incomplete pages.

To acquire the data, run `python pipeline/benchmarks/prepare_cohort.py /data/omnidoc subset.json`. It downloads the registered images and source annotations and verifies their SHA-256 values. An existing dataset can be reused. To repeat the literal A control, install the released worker. Use a small independent page for warmup, and start the run with the following command.

```sh
python pipeline/benchmarks/run_card.py /data/omnidoc /data/ovis3 /tmp/ovis-run --warmup /data/warmup.png
```

Select the ground-truth entries whose image basenames appear in the frozen roster. Keep the original annotation order, use every frozen page and write an empty prediction for any missing document. The official scorer computes body text and reading-order edit distance (lower is better), display formula CDM and table content/structure TEDS (higher is better). Report the actual metric-specific page denominators. [Pinned evaluator](https://github.com/opendatalab/OmniDocBench/tree/7ddb8df411ad9bd2fff139acafe0ed16aa1694fe) · [Scoring wrapper](score.py)

```sh
python pipeline/benchmarks/score.py subset.json /tmp/ovis-run/1/predictions /tmp/scored-A1 --evaluator /data/OmniDocBench
python pipeline/benchmarks/compare_runs.py subset.json paired.json --A /tmp/scored-A1 /tmp/scored-A2 --B /tmp/scored-B1 /tmp/scored-B2 --OCR2 /tmp/scored-old1 /tmp/scored-old2
```

The comparison computes the notebook aggregate, components, page-type breakdowns and 2,000 paired source-group bootstrap draws across both passes. Confidence intervals on small categories can be wide. The development and reserve lists exclude source groups on the frozen 100. Use only the development split when investigating an affected capability, then evaluate the fixed change on the reserved split and repeat the frozen comparison. [Split registration](splits.json)

For the matched 16-client application boundary, use the archived portable converter and its separately installed Ovis BF16 runtime. Run each recipe in a new output directory against the same model and dataset. Each invocation starts a local model server, waits for health, warms it with a page, and writes timings, predictions and individual attempt records for both passes. The old application's model-server process is bypassed by supplying the external OCR3 endpoint. [Rolling timing driver](run_rolling.py)

```sh
python pipeline/benchmarks/run_rolling.py A --legacy-archive portable.tar.gz --legacy-ocr-runtime /data/old/.ocr-runtime --dataset /data/omnidoc --model-dir /data/ovis3 --warmup /data/warmup.png --output /data/runs/card
python pipeline/benchmarks/run_rolling.py B --legacy-archive portable.tar.gz --legacy-ocr-runtime /data/old/.ocr-runtime --dataset /data/omnidoc --model-dir /data/ovis3 --warmup /data/warmup.png --output /data/runs/custom
```
