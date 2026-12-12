"""Build a disjoint movie-only evaluation. No names or labels leave this module for the ranker."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import zipfile

from .defense_data import ROOT, trec
from .download_models import obtain

DATA = {
    "test-2024.zip": ("https://zenodo.org/records/13370657/files/test-2024.zip?download=1",
                      "5333c7e8906d4322d8868536ba789f59db1c562d4ca1b396e72b8336147f0af0"),
    "2024-qrels.txt": ("https://trec.nist.gov/data/tot/2024-qrels.txt",
                       "d71ad53b4fc75ed16011c843237d28e3e918436e93fcfb87b0cdfd405d4f36ba"),
    "synthetic-2024.jsonl": ("https://raw.githubusercontent.com/kimdanny/llm-tot-query-elicitation/"
                            "29cc38f7f9fee2ba2efee87c8563efc1abed6af4/data/synthetic_queries_movie_landmark_person.jsonl",
                            "26faa292e33dacd3f752e079a63032891327e9fe3872fdc00d8cff85e5e74030"),
}
TRAILERS = Path("data/evaluation/commons-trailers.json")
DEMO = {"wiki:216072", "wiki:74830", "wiki:142327"}


def normalized(query):
    return re.sub("[^a-z0-9]", "", query.casefold())


def partition(raw, labels, generated, catalog, earlier, reserved, expected=150):
    """The published generator has no TREC topic IDs. Require an exact one-to-one text join."""
    keys = [normalized(q["query"]) for q in raw]
    qids = {r["query_id"] for r in raw}
    sources = {normalized(q["query"]): q["domain"] for q in generated}
    group_sizes = {"Movie": expected, "Landmark": expected, "Person": expected}
    if (len(qids) != 4*expected or len(raw) != len(qids) or qids != set(labels) or not all(keys)
            or len(keys) != len(set(keys)) or len(generated) != 3*expected
            or Counter(sources.values()) != group_sizes or not set(sources).issubset(keys)):
        raise ValueError("Incomplete or ambiguous match between NIST, Zenodo and synthetic prompts")
    prior = {r["correct"] for r in earlier}
    used = {normalized(r["text"]) for r in earlier}
    counts = {name: Counter() for name in ("real", "synthetic")}
    tasks = {name: [] for name in counts}
    origins = []
    for q, key in sorted(zip(raw, keys, strict=True), key=lambda x: x[0]["query_id"]):
        source = sources.get(key, "real")
        origins.append([q["query_id"], source, hashlib.sha256(key.encode()).hexdigest()])
        if source in ("Landmark", "Person"):
            continue
        name = "synthetic" if source == "Movie" else "real"
        side = counts[name]
        side["original"] += 1
        doc = labels[q["query_id"]]
        side["in_catalog_before_exclusion"] += int(doc in catalog)
        if doc in prior:
            side["prior_id"] += 1
        elif doc in reserved:
            side["reserved_id"] += 1
        elif key in used:
            side["duplicate"] += 1
        else:
            side["independent"] += 1
            side["covered" if doc in catalog else "missing"] += 1
            tasks[name].append(dict(query_id="tot24-"+q["query_id"], text=q["query"].strip(),
                                    correct=doc, covered=doc in catalog))
    overlap = set.intersection(*[{r["correct"] for r in rows if r["covered"]} for rows in tasks.values()])
    info = dict(counts={name: dict(v) for name, v in counts.items()}, origins=dict(Counter(r[1] for r in origins)),
                topics=len(raw), common_covered_ids=len(overlap),
                origin_fingerprint=hashlib.sha256(json.dumps(origins).encode("ascii")).hexdigest())
    return tasks, info


def source_data():
    paths = {name: obtain(ROOT / name, url, sha) for name, (url, sha) in DATA.items()}
    with zipfile.ZipFile(paths["test-2024.zip"]) as archive:
        raw = [json.loads(row) for row in archive.read("test-2024/queries.jsonl").splitlines()]
    targets = {}
    for line in paths["2024-qrels.txt"].read_text("utf-8").splitlines():
        qid, _, wid, grade = line.split()
        if not wid.isdecimal() or grade != "1" or qid in targets:
            raise ValueError("Unexpected NIST label")
        targets[qid] = "wiki:" + wid
    generated = [json.loads(line) for line in paths["synthetic-2024.jsonl"].read_text("utf-8").splitlines()]
    return raw, targets, generated


def tasks(catalog):
    prior = [row for part in ("train", "dev", "test") for row in trec(part)]
    controls = {r["target_id"] for r in json.loads(TRAILERS.read_text("utf-8"))}
    return partition(*source_data(), catalog, prior, controls | DEMO)


if __name__ == "__main__":
    from .movie_catalog import articles
    print(json.dumps(tasks({r["target_id"] for r in articles()})[1], indent=2))
