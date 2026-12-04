"""Score structured chart metadata and category/value associations separately from captions."""

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

CONTROL = {
    "title": "Quarterly deliveries",
    "source": "Sample ledger",
    "x_title": "Region",
    "y_title": "Units",
    "values": {"East": 12, "North": 27, "West": 18},
}


def chart_scores(text, truth=CONTROL):
    try:
        chart = json.loads(text)
    except (TypeError, ValueError):
        chart = {}
    if not isinstance(chart, dict):
        chart = {}

    def label(value):
        return str(value).strip().casefold()

    def leaves(node, path=()):
        if isinstance(node, dict):
            for key, child in node.items():
                yield from leaves(child, (*path, label(key)))
        elif isinstance(node, list):
            for child in node:
                yield from leaves(child, path)
        else:
            try:
                yield path, Decimal(str(node).strip().replace(",", ""))
            except InvalidOperation:
                pass

    pairs = list(leaves(chart.get("values", {})))
    metadata = {}
    for key in ("title", "source", "x_title", "y_title"):
        value = label(chart.get(key, ""))
        if key == "source":
            value = value.removeprefix("source:").strip()
        metadata[key] = key in chart and value == label(truth[key])
    return {
        "schema": set(chart) == {"title", "source", "x_title", "y_title", "values"},
        "metadata": metadata,
        "pairs": {
            key: any(label(key) in path and number == Decimal(str(expected)) for path, number in pairs)
            for key, expected in truth["values"].items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="Raw chart JSON or a JSONL worker response")
    p.add_argument("--truth", type=Path, help="One chart's explicit expected fields and values")
    args = p.parse_args()
    payload = args.output.read_text(encoding="utf-8")
    parsed = json.loads(payload)
    if isinstance(parsed, dict) and "markdown" in parsed:
        payload = parsed["markdown"]
    result = chart_scores(payload, json.loads(args.truth.read_bytes()) if args.truth else CONTROL)
    print(json.dumps(result, indent=2))
    raise SystemExit(
        0
        if result["schema"] and all(result["metadata"].values()) and all(result["pairs"].values())
        else 1
    )
