"""Detect a consecutively numbered passage in a generated benchmark answer."""

import re

ITEM = re.compile(r"^(?:\*\*|__)?([0-9]{1,9})\.(?:\*\*|__)?[ \t]+(\S.*)$")
FENCE = re.compile(r"^(`{3,}|~{3,})")


def numbered_passage(answer):
    """Return the first matching pair of line numbers (one-based), or None."""
    previous = None
    first_plain = None
    occupied = 0
    fence = None
    for line_number, raw in enumerate(answer.splitlines(), start=1):
        text = raw.strip()
        if not text:
            continue
        occupied += 1
        mark = FENCE.match(text)
        if mark:
            marker = mark[1]
            if fence is None:
                fence = marker
            elif marker.startswith(fence):
                fence = None
            previous = first_plain = None
            continue
        if fence:
            continue
        item = ITEM.match(text)
        if item:
            number = int(item[1])
            if previous and number == previous[0] + 1:
                return previous[1], line_number
            if occupied == 2 and number == 2 and first_plain is not None:
                return first_plain, line_number
            previous = number, line_number
        else:
            if occupied == 1:
                first_plain = line_number
            if not raw.startswith((" ", "\t")):
                previous = None
    return None
