"""Sequestered TREC 2025 questions. Only the free-text field may enter search."""
from collections import Counter
import csv
import hashlib
import json

from .defense_data import ROOT, trec
from .download_models import obtain
from .tot24 import DEMO, TRAILERS, normalized, source_data

DATA = {
    "test-2025-query-mapping.tsv": ("https://zenodo.org/records/18235970/files/test-2025-query-mapping.tsv?download=1",
                                    "5743aabe060daa1b22e7a06124c744a3b9b2a0bac3023468214db60f3ab4ad7c"),
    "test-2025-qrel.txt": ("https://zenodo.org/records/19371398/files/test-2025-qrel.txt?download=1",
                           "5f93172964b6486c3a50af9b9aac4acf858f17765b872bb82a9945f1b5b1c491"),
    "test-2025-queries.jsonl": ("https://zenodo.org/records/15869078/files/test-2025-queries.jsonl?download=1",
                                "ab68106c7bf4ddae7d16284a4e26952f98dd1be385d9d047979a0a32d7ff1e43"),
}
PREVIEW = frozenset(("3000", "3001"))
GROUPS = {("ms-tot", "movies"): "community", ("nist", "movie"): "elicited"}


def records():
    files = {name: obtain(ROOT / name, url, sha) for name, (url, sha) in DATA.items()}
    with files["test-2025-query-mapping.tsv"].open(encoding="utf-8", newline="") as stream:
        mapping = list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
    raw = [json.loads(row) for row in files["test-2025-queries.jsonl"].read_text("utf-8").splitlines()]
    queries = {str(r["query_id"]): r["query"] for r in raw}
    answers = {}
    for line in files["test-2025-qrel.txt"].read_text("utf-8").splitlines():
        qid, _, wid, grade = line.split()
        if not wid.isdecimal() or grade != "1" or qid in answers:
            raise ValueError("Unexpected TREC 2025 label")
        answers[qid] = wid
    if (len(queries) != len(raw) or len(raw) != 622 or len(mapping) != len(queries)
            or set(queries) != set(answers) or set(queries) != {r["query_id"] for r in mapping}
            or not PREVIEW.issubset(queries)):
        raise ValueError("Missing or repeated question ID")
    for row in mapping:
        qid = row["query_id"]
        if row["query"] != queries[qid] or row["rel_doc_id"] != answers[qid]:
            raise ValueError("Question mapping disagrees with query or qrel")
        yield dict(qid=qid, text=queries[qid], doc="wiki:"+answers[qid],
                   group=GROUPS.get((row["source"], row["domain"])))


def partition(rows, catalog, earlier, reserved, preview=PREVIEW):
    # Primary questions have priority over elicited ones, then the smallest numerical ID.
    prior_ids = {d for d, _ in earlier}
    prior_text = {normalized(q) for _, q in earlier}
    seen_ids, seen_text = set(), set()
    preview_docs = {r["doc"] for r in rows if r["qid"] in preview}
    preview_text = {normalized(r["text"]) for r in rows if r["qid"] in preview}
    counts = {name: Counter() for name in GROUPS.values()}
    tasks = {name: [] for name in counts}
    ledger = []
    for group in counts:
        for r in sorted((r for r in rows if r["group"] == group), key=lambda x: int(x["qid"])):
            doc, key, qid = r["doc"], normalized(r["text"]), r["qid"]
            covered = doc in catalog
            if not key:
                raise ValueError("Empty question")
            counts[group]["original"] += 1
            if doc in preview_docs or key in preview_text:
                reason = "preview"
            elif doc in prior_ids or key in prior_text:
                reason = "earlier"
            elif doc in reserved:
                reason = "reserved"
            elif doc in seen_ids or key in seen_text:
                reason = "duplicate"
            else:
                counts[group]["independent"] += 1
                reason = "covered" if covered else "missing"
                tasks[group].append(dict(query_id="tot25-"+qid, correct=doc, text=r["text"].strip(),
                                         covered=covered))
            counts[group][reason] += 1
            ledger.append(dict(query_id="tot25-"+qid, group=group, correct=doc, status=reason,
                               normalized_sha256=hashlib.sha256(key.encode()).hexdigest()))
            seen_ids.add(doc)
            seen_text.add(key)
    return tasks, dict(counts={k: dict(v) for k, v in counts.items()}, topics=len(rows),
                       preview=sorted(preview), reserved=sorted(reserved), ledger=ledger,
                       earlier=sorted(prior_ids), preview_docs=sorted(preview_docs))


def tasks(catalog):
    earlier = [(r["correct"], r["text"]) for split in ("train", "dev", "test") for r in trec(split)]
    raw, targets, _ = source_data()
    earlier.extend((targets[r["query_id"]], r["query"]) for r in raw)
    reserved = {r["target_id"] for r in json.loads(TRAILERS.read_text("utf-8"))} | DEMO
    groups, info = partition(list(records()), catalog, earlier, reserved)
    if {k: v["original"] for k, v in info["counts"].items()} != dict(community=172, elicited=50):
        raise ValueError("Unexpected TREC 2025 movie groups")
    return groups, info


if __name__ == "__main__":
    from .movie_catalog import articles
    print(json.dumps(tasks({r["target_id"] for r in articles()})[1]["counts"], indent=2))
