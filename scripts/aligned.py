"""Checked pairing for the offline audit, including the system Python 3.9 on macOS."""
from itertools import zip_longest


def aligned(*streams):
    """Raise on a short input instead of silently omitting unchecked rows."""
    missing = object()
    for row in zip_longest(*streams, fillvalue=missing):
        if any(value is missing for value in row):
            raise ValueError("Evidence streams have different lengths")
        yield row
