"""Draw separately labelled chart controls with and without explicit axis titles."""

import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Each tuple has independent wording, categories and data. The held-out set
# is fixed before any second-pass chart policy is developed.
CASES = {
    "development": [
        ("Field visits", "District", "Visits", ["Elm", "Cedar", "Oak"], [18, 26, 11], "bar"),
        ("Weekly readings", None, "Samples", ["Week 1", "Week 2", "Week 3"], [19, 14, 31], "line"),
        ("Transit entries", "Station", "Entries", ["Juniper", "Birch", "Ash"], [14, 34, 21], "bar"),
        ("Parcels sorted", None, "Parcels", ["Mon", "Tue", "Wed"], [13, 23, 28], "bar"),
        ("Plant growth", "Season", "Height", ["April", "May", "June"], [8, 17, 32], "line"),
        ("Wells sampled", None, "Count", ["Site A", "Site B", "Site C"], [21, 15, 29], "bar"),
    ],
    "reserved": [
        ("Books repaired", "Branch", "Volumes", ["Valley", "Heath", "Lake"], [14, 25, 9], "bar"),
        ("Bicycle trips", None, "Trips", ["Spring", "Summer", "Fall"], [13, 31, 17], "line"),
        ("Boxes received", "Depot", "Boxes", ["Coast", "Mesa", "Hill"], [23, 12, 32], "bar"),
        ("Garden plots", None, "Plots", ["Zone I", "Zone II", "Zone III"], [26, 16, 21], "bar"),
        ("Rail distance", "Month", "Miles", ["Aug", "Sep", "Oct"], [11, 33, 24], "line"),
        ("Pages filed", None, "Pages", ["Desk A", "Desk B", "Desk C"], [19, 7, 29], "bar"),
    ],
}


def draw(root, split, index, case):
    title, x_title, y_title, labels, values, style = case
    wide = index % 2 == 0
    width, height = (950, 600) if wide else (830, 660)
    picture = Image.new("RGB", (width, height), "#ffffff")
    canvas = ImageDraw.Draw(picture)

    def text(x, y, value, size, anchor="mm"):
        canvas.text(
            (x, y), value, fill="#20252a", anchor=anchor, font=ImageFont.truetype("DejaVuSans.ttf", size)
        )

    left, right, top, bottom = 112, width - 48, 113, height - 120
    text(width / 2, 39, title, 35)
    text(left - 48, top - 24, y_title, 22)
    for value in (0, 10, 20, 30, 40):
        y = bottom - (bottom - top) * value / 40
        canvas.line((left, y, right, y), fill="#c0c5cb", width=1)
        text(left - 25, y, str(value), 19)
    centers = [left + (right - left) * (i + 0.5) / 3 for i in range(3)]
    points = [(x, bottom - (bottom - top) * value / 40) for x, value in zip(centers, values, strict=True)]
    color = "#37698d" if wide else "#366b64"
    if style == "line":
        canvas.line(points, fill=color, width=4)
    for (x, y), name, value in zip(points, labels, values, strict=True):
        if style == "bar":
            canvas.rectangle((x - 41, y, x + 41, bottom), fill=color)
        else:
            canvas.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        text(x, y - 17, str(value), 23)
        text(x, bottom + 22, name, 20)
    if x_title:
        text((left + right) / 2, bottom + 67, x_title, 21)
    source = "Practice register " + str(index + 1)
    text(21, height - 15, "Source: " + source, 16, anchor="lm")
    dst = root / split / f"{index + 1:02d}.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    picture.save(dst)
    return {
        "path": str(dst.relative_to(root)),
        "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
        "title": title,
        "source": source,
        "x_title": x_title or "None",
        "y_title": y_title,
        "values": dict(zip(labels, map(str, values), strict=True)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    root = parser.parse_args().destination
    rows = {split: [draw(root, split, i, c) for i, c in enumerate(cases)] for split, cases in CASES.items()}
    (root / "truth.json").write_text(json.dumps(rows, indent=2) + "\n")
