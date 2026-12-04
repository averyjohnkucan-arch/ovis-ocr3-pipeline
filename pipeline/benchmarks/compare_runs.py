"""Compare two official scoring passes per system, including paired source-group uncertainty."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, quantiles

METRICS = {
    "text": "text_block_Edit_dist",
    "formula": "display_formula_CDM",
    "table": "table_TEDS",
    "structure": "table_TEDS_structure_only",
    "order": "reading_order_Edit_dist",
}


def read(path):
    return json.loads(path.read_bytes())


def source_group(name):
    return re.sub(r"(?i)(?:_extracted_page_|_page_|\.pdf_|_)(\d+)$", "", Path(name).stem)


def page_values(folder, kind, required):
    p = "predictions_quick_match_"
    if kind in ("text", "order"):
        return read(
            folder / (p + ("text_block" if kind == "text" else "reading_order") + "_per_page_edit.json")
        )
    backend = "display_formula" if kind == "formula" else "table"
    subkey = {"table": "TEDS", "structure": "TEDS_structure_only", "formula": "CDM"}[kind]
    values = defaultdict(list)
    for sample in read(folder / (p + backend + "_result.json")):
        score = sample.get("metric", {}).get(subkey)
        if score is None:
            continue
        name = sample.get("image_name") or sample["img_id"]
        if not name.endswith((".jpg", ".png")):
            name = name.rsplit("_", 1)[0]
        values[name].append(float(score))
    return {n: mean(values[n]) if values[n] else 0.0 for n in sorted(set(values) | required)}


def compute(gt, systems):
    pages = {x["page_info"]["image_path"]: x for x in read(gt)}
    required = defaultdict(set)
    for n, p in pages.items():
        for e in p["layout_dets"]:
            if e.get("ignore"):
                continue
            if e.get("category_type") == "table":
                required["table"].add(n)
                required["structure"].add(n)
            if e.get("category_type") == "equation_isolated":
                required["formula"].add(n)
    groups = sorted({source_group(n) for n in pages})
    times = {}
    detail = {}
    models = {}
    for label, folders in systems.items():
        passes = []
        perpage = []
        for folder in folders:
            summ = read(folder / "predictions_quick_match_run_summary.json")["notebook_metric_summary"]
            vals = {k: page_values(folder, k, required[k]) for k in METRICS}
            for k, key in METRICS.items():
                off = summ["metrics"][key]
                assert math.isclose(mean(vals[k].values()), off["raw"], abs_tol=1e-6), (label, k)
                assert len(vals[k]) == off["page_denominator"]
            passes.append(
                {
                    "overall": summ["overall_notebook"],
                    **{k: summ["metrics"][v]["notebook_value"] for k, v in METRICS.items()},
                    "page_denominators": {
                        k: summ["metrics"][v]["page_denominator"] for k, v in METRICS.items()
                    },
                }
            )
            perpage.append(vals)
        detail[label] = perpage
        models[label] = {
            "passes": passes,
            "mean": {k: mean(s[k] for s in passes) for k in ("overall", *METRICS)},
        }
    differences = {}
    rng = random.Random(20261203)
    draws = [rng.choices(groups, k=len(groups)) for _ in range(2000)]
    for left, right in (("A", "B"), ("A", "OCR2"), ("B", "OCR2")):
        aggregate = {}
        for label in (left, right):
            by_round = []
            for row in detail[label]:
                by_metric = {}
                for kind, val in row.items():
                    grouped = defaultdict(list)
                    for n, score in val.items():
                        grouped[source_group(n)].append(score)
                    by_metric[kind] = {k: (sum(v), len(v)) for k, v in grouped.items()}
                by_round.append(by_metric)
            aggregate[label] = by_round

        def draw_stats(label, draw):
            by_metric = defaultdict(list)
            for row in aggregate[label]:
                for k, vals in row.items():
                    total = count = 0
                    for g in draw:
                        v, n = vals.get(g, (0, 0))
                        total += v
                        count += n
                    if count:
                        by_metric[k].append(total / count * (1 if k in ("text", "order") else 100))
            result = {k: mean(v) for k, v in by_metric.items() if len(v) == len(aggregate[label])}
            if all(k in result for k in ("text", "formula", "table")):
                result["overall"] = (100 * (1 - result["text"]) + result["formula"] + result["table"]) / 3
            return result

        diffs = defaultdict(list)
        for draw in draws:
            a, b = draw_stats(left, draw), draw_stats(right, draw)
            for k in a.keys() & b.keys():
                diffs[k].append(a[k] - b[k])
        row = {}
        for k, samples in diffs.items():
            interval = quantiles(samples, n=1000, method="inclusive")
            v = models[left]["mean"][k] - models[right]["mean"][k]
            row[k] = {
                "delta": v,
                "CI95": [interval[24], interval[974]],
                "higher_is_better": k not in ("text", "order"),
            }
        differences[left + "_minus_" + right] = row
    by_type = {}
    attrs = {n: row["page_info"]["page_attribute"] for n, row in pages.items()}
    for group in sorted({a.get("data_source", "unknown") for a in attrs.values()}):
        selected = {n for n, a in attrs.items() if a.get("data_source", "unknown") == group}
        by_type[group] = {"pages": len(selected)}
        for k in METRICS:
            values = {}
            for label in systems:
                runs = [[r[k][n] for n in sorted(selected & r[k].keys())] for r in detail[label]]
                if all(runs):
                    values[label] = mean(mean(s) for s in runs) * (1 if k in ("text", "order") else 100)
            if values:
                by_type[group][k] = values
    examples = {}
    for k in METRICS:
        rows = []
        for n in pages:
            if all(n in r[k] for l in ("A", "B") for r in detail[l]):
                a, b = [mean(r[k][n] for r in detail[label]) for label in ("A", "B")]
                rows.append((a - b, n, a, b))
        examples[k] = [
            {"image": n, "A_raw": a, "B_raw": b} for _, n, a, b in sorted(rows)[:2] + sorted(rows)[-2:]
        ]
    return {
        "pages": len(pages),
        "groups": len(groups),
        "bootstrap_draws": len(draws),
        "ground_truth_sha256": hashlib.sha256(gt.read_bytes()).hexdigest(),
        "models": models,
        "paired": differences,
        "page_types": by_type,
        "extreme_matched_pages": examples,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ground_truth", type=Path)
    p.add_argument("output", type=Path)
    for k in ("A", "B", "OCR2"):
        p.add_argument("--" + k, required=True, nargs=2, type=Path)
    a = p.parse_args()
    result = compute(a.ground_truth, {k: getattr(a, k) for k in ("A", "B", "OCR2")})
    a.output.write_text(json.dumps(result, indent=2) + "\n")
