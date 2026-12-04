"""Markdown cleanup from the pinned ATH-MaaS/OvisOCR3 model card, Apache-2.0."""
import re

def _clean_truncated_repeats(
    text: str,
    min_text_len: int = 8000,
    max_period: int = 200,
    min_period: int = 1,
    min_repeat_chars: int = 100,
    min_repeat_times: int = 5,
) -> str:
    n = len(text)
    if n < min_text_len:
        return text

    max_period = min(max_period, n - 1)
    for unit_len in range(min_period, max_period + 1):
        if text[n - 1] != text[n - 1 - unit_len]:
            continue

        match_len = 1
        idx = n - 2
        while idx >= unit_len and text[idx] == text[idx - unit_len]:
            match_len += 1
            idx -= 1

        total_len = match_len + unit_len
        repeat_times = total_len // unit_len
        tail_len = total_len % unit_len

        if repeat_times >= min_repeat_times and total_len >= min_repeat_chars:
            return text[: n - total_len + unit_len] + text[n - tail_len :]

    return text


def markdown(raw, filter_imgtags=True):
    text = raw.strip()
    if filter_imgtags:
        text = "\n\n".join(block for block in text.split("\n\n")
                           if not block.strip().startswith('<img src="images/bbox_'))
    return _clean_truncated_repeats(text)


def figures(raw, page):
    matches = re.finditer(r'images/bbox_(\d+)_(\d+)_(\d+)_(\d+)\.jpg', raw)
    found = []
    for match in matches:
        box = [int(v) for v in match.groups()]
        if 0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000:
            row = {"page": page, "bbox": box, "coordinate_system": "0-1000"}
            if row not in found:
                found.append(row)
    return found
