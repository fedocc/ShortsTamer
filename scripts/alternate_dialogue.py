"""Make local, disjoint known-item queries from Russian subtitle variants outside the index.

These are noisy source identities, not human judgments. The approved corpus is never changed.
No network access. The files with extracted lines must remain on the data owner's computer.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import xml.etree.ElementTree as ET

from src.bm25 import _tokens
from .defense_data import SEED


def split(key):
    # All episodes of one show stay in the same partition.
    bucket = int(sha256(f"{SEED}:{key}".encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 64 else "dev" if bucket < 82 else "test"


def transcript(cache, member, expected):
    path = cache / (sha256(member.encode()).hexdigest() + ".xml")
    if not path.exists():
        return ()
    doc = ET.fromstring(path.read_bytes())
    lines = [" ".join(" ".join(s.itertext()).split()) for s in doc.findall("s")]
    text = "\n".join(filter(None, lines))
    if sha256(text.encode()).hexdigest() != expected or doc.findtext("meta/subtitle/language") != "Russian":
        raise ValueError(f"Variant does not match the assessed source {member}")
    return tuple(_tokens(text))


def trigrams(words):
    return set(zip(words, words[1:], words[2:]))


def aligned(reference, other):
    """Remove duplicates and unrelated texts. Neither answers nor search scores affect this rule."""
    if len(other) < 400:
        return False
    grams = trigrams(other)
    count = len(grams.intersection(reference))
    return count >= 40 and .08 <= count / len(grams) <= .80


def sources(catalog, assessments):
    with catalog.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    selected = {row["source_path"] for row in records}
    hashes = {row["assessment"].get("source_text_sha256") for row in records}
    primary = {row["imdb_id"]: row for row in records if row["title_type"] in ("movie", "tvEpisode")
               and row["language"] == "ru" and row["selection_status"] == "runtime_screened"
               and not row.get("identity_status") and row["assessment"].get("source_text_sha256")}
    extra = defaultdict(dict)
    for path in assessments:
        with path.open(encoding="utf-8") as file:
            for line in file:
                q = json.loads(line)
                if (q["imdb_id"] in primary and not q["reasons"] and q["path"] not in selected
                        and q["source_text_sha256"] not in hashes):
                    extra[q["imdb_id"]][q["path"]] = q["source_text_sha256"]
    return primary, extra


BANDS = {None: ((.15, .45), (.55, .85)), "panel-check": ((.47, .53),), "later-check": ((.86, .96),)}


def samples(catalog, assessments, cache, *, replay=None):
    primary, extra = sources(catalog, assessments)
    used = set()
    for i, key in enumerate(sorted(extra)):
        if not i % 200:
            print("Checking variants", i, "/", len(extra), flush=True)
        record = primary[key]
        main = transcript(cache, record["source_path"], record["assessment"]["source_text_sha256"])
        if not main:
            continue
        grams = trigrams(main)
        group = record.get("series_imdb_id") or key
        for path, digest in sorted(extra[key].items()):
            if digest in used:
                continue
            other = transcript(cache, path, digest)
            if not aligned(grams, other):
                continue
            used.add(digest)
            rng = Random(f"{SEED}:{key}:{digest}")
            # New end-to-end replays use intervals disjoint from the original two,
            # only on sources held out from dialogue training.
            if replay and split(group) != "test":
                break
            for lo, hi in BANDS[replay]:
                left = rng.randrange(int(len(other)*lo), int(len(other)*hi) - 15)
                snippet = other[left:left+15]
                yield split(group), dict(target=key, scope="movie" if group == key else "episode",
                                         group=group, short=" ".join(snippet[:6]), more=" ".join(snippet),
                                         source=digest, position=left)
            break


def build(catalog, assessments, cache, out, *, replay=None):
    counts, data = Counter(), defaultdict(list)
    for name, row in samples(catalog, assessments, cache, replay=replay):
        name = replay or name
        counts[name, row["scope"]] += 1
        data[name].append(row)
    if not data:
        raise ValueError("No matching pairs in the supplied local data")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        path = out / (name + ".jsonl")
        with path.open("x", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(name, len(rows), "queries", len({r["target"] for r in rows}), "works",
              len({r["group"] for r in rows}), "films and shows", flush=True)
    print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--assessments", type=Path, nargs="+", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--panel-check", dest="replay", action="store_const", const="panel-check",
                       help="One unused middle excerpt per test work")
    group.add_argument("--later-check", dest="replay", action="store_const", const="later-check",
                       help="One untouched later excerpt per test work")
    args = parser.parse_args()
    build(args.catalog, args.assessments, args.cache, args.out, replay=args.replay)
