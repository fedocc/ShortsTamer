"""Find probable cross-title subtitle duplicates without using any query or label.

Sample uncommon triples to shortlist pairs, then count full overlaps exactly.
The output contains target IDs and counts only. No target is renamed or removed.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations, groupby
import json
from pathlib import Path
import zlib

from src.bm25 import _tokens
from src.retrieval.dialogue import DEFAULT, DialogueIndex


def triples(rows):
    grams = set()
    for _, payload, evidence in rows:
        meta = json.loads(zlib.decompress(evidence))
        if meta["record_type"] != "subtitle_fragment":
            continue
        words = tuple(_tokens(zlib.decompress(payload).decode("utf-8")))
        grams.update(zip(words, words[1:], words[2:]))
    return grams


def shortlist(signatures):
    """Use a stable 1/32 sample. Common phrases would create too many false candidates."""
    postings = defaultdict(list)
    for group, grams in signatures:
        sampled = {zlib.crc32(" ".join(gram).encode("utf-8")) for gram in grams}
        for key in sampled:
            if key % 32 == 0 and len(postings[key]) <= 8:
                postings[key].append(group)
    counts = Counter(pair for values in postings.values() if 1 < len(values) <= 8
                     for pair in combinations(sorted(set(values)), 2))
    return sorted(pair for pair, count in counts.items() if count >= 5)


def overlap(a, b):
    """Require a substantial absolute overlap as well as a fraction of the shorter transcript."""
    common = len(a.intersection(b))
    if common >= 200 and common >= .12 * min(len(a), len(b)):
        return dict(shared=common, sizes=[len(a), len(b)])
    return None


def scan(index):
    ranges = defaultdict(list)

    def signatures():
        stream = index.db.execute("SELECT position,text,evidence FROM documents ORDER BY position")
        for group, rows in groupby(stream, lambda row: int(index.groups[row[0]])):
            section = list(rows)
            grams = triples(section)
            if grams:
                ranges[group].append((section[0][0], section[-1][0]))
                yield group, grams

    pairs = shortlist(signatures())

    def read(group):
        return triples(row for bounds in ranges[group] for row in index.db.execute(
            "SELECT position,text,evidence FROM documents WHERE position BETWEEN ? AND ?", bounds))

    flagged = []
    remaining = Counter(i for pair in pairs for i in pair)
    cache = {}
    for a, b in pairs:
        for i in (a, b):
            if i not in cache:
                cache[i] = read(i)
        match = overlap(cache[a], cache[b])
        if match:
            flagged.append(dict(ids=[index.targets[i][1] for i in (a, b)], **match))
        for i in (a, b):
            remaining[i] -= 1
            if not remaining[i]:
                del cache[i]
    return dict(catalog_sha256=index.digest, targets=len(ranges), compared=len(pairs), pairs=flagged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--index", type=Path, default=DEFAULT)
    args = parser.parse_args()
    with closing(DialogueIndex(args.index)) as index:
        result = scan(index)
    print("Targets", result["targets"], "shortlisted", result["compared"], "flagged", len(result["pairs"]))
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
