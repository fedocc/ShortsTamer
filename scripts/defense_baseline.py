"""Independent checkpoint. Run the scalar BM25, with no neural models or learned weights."""
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def fingerprint(rows):
    """Include order inside each top ten. The order of queries is immaterial."""
    data = json.dumps(sorted(rows.items()), ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def measure(questions, search, labels):
    from .defense_metrics import latency, summary

    ranks, values, times = {}, [], []
    for q in questions:
        qid = q["query_id"]
        if qid in ranks:
            raise ValueError("Repeated BM25 topic")
        start = perf_counter_ns()
        ids = search(qid, q["text"])
        times.append(perf_counter_ns() - start)
        if len(ids) != len(set(ids)) or len(ids) > 10:
            raise ValueError("Expected at most 10 distinct works")
        ranks[qid] = ids
        values.append(labels(ids, q))
    return dict(queries=len(ranks), top10_sha256=fingerprint(ranks), results=summary(values),
                search_time=latency(times))


def msrd():
    from src.bm25 import BM25
    from .defense_metrics import score
    from .defense_topics import msrd_inputs

    topics, documents = msrd_inputs()
    keys = sorted(documents)
    lookup = {doc: i for i, doc in enumerate(keys)}
    lexical = BM25()
    for doc in keys:
        lexical.add(documents[doc], doc)
    # This function gets the candidate mask but does not see relevance values.
    choices = {q["query_id"]: sorted(q["grades"]) for q in topics}

    def rank(qid, query):
        weights = dict(lexical.search(query, lexical.size))
        return sorted(choices[qid], key=lambda k: (-weights.get(lookup[k], 0.), k))[:10]

    return measure(topics, rank, lambda ids, q: score(ids, q["grades"]))


def trec(corpus, cache):
    from src.cache import open_search
    from src.search import KINDS
    from .defense_data import build
    from .defense_metrics import one_answer
    from .defense_topics import split_topics

    build(corpus)
    with closing(sqlite3.connect(":memory:")) as db:
        search = open_search(corpus, db, KINDS, cache)
        lexical = search.lexical
        targets = [target for scope, target in lexical._group_ids]
        topics, _ = split_topics(set(targets))

        def rank(_qid, query):
            return [targets[lexical.group(position)] for position, _ in lexical.search(query, 10, distinct=True)]

        result = {}
        for part in ("dev", "test"):
            covered = [q for q in topics[part] if q["covered"]]
            print(f"Scalar BM25 on TREC {part} ({len(covered)} topics)", flush=True)
            result[part] = measure(covered, rank, lambda ids, q: one_answer(ids, q["correct"]))
        return result


def execute(args):
    from .defense_data import CORPUS, RELEASE

    out = args.output_dir or Path("experiments/runs") / datetime.now().strftime("bm25-%Y%m%d-%H%M%S-%f")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new empty run directory")
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(release_id=RELEASE, implementation="src.bm25.BM25.search", msrd=msrd())
    with TemporaryDirectory(prefix="shortstamer-bm25-") as tmp:
        tmp = getattr(args, "shared_build", None) or tmp
        corpus = Path(tmp) / "cmu" if args.fresh else CORPUS
        cache = Path(tmp) / "cache" if args.fresh else Path("artifacts/defense-cache")
        stats.update(trec(corpus, cache))
    payload = json.dumps(stats, indent=2, allow_nan=False)
    (out / "baseline.json").write_text(payload + "\n", encoding="utf-8")
    print(payload, f"\nSaved under {out}")
