"""Trace the five worst cross-encoder cases and one exploratory comparison."""
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import mean

from scripts.corpus_release import file_digest, read_rows
from src.cache import open_dense, open_search
from src.cli import PROXY
from src.evaluation import _paired_test
from src.models import load_reranker
from src.search import KINDS


def diagnose(report, search, dense, model):
    queries = {q["query_id"]: q for q in read_rows(PROXY)
               if q["partition"] == "validation_proxy" and q["usage"] == "synthetic_proxy"}
    if (report["quality"] != "target_selected_plot_pilot" or report["corpus_release_id"] != search.release_id
            or report["query_file_sha256"] != file_digest(PROXY)):
        raise ValueError("Pilot, report and queries must match")
    errors = []
    for case in report["worst_queries"]:
        query = queries[case["query_id"]]
        results = search.compare(query["text"], 20, dense, 512, model)
        ranks = {method: next((i + 1 for i, row in enumerate(rows)
                               if row["target_id"] in case["gold"] and row["target_scope"] == query["target_scope"]),
                              None) for method, rows in results.items()}
        docs = {method: results[method][rank - 1]["document_id"] if rank else None
                for method, rank in ranks.items()}
        errors.append({"query_id": query["query_id"], "target_ids": case["gold"],
                       "target_ranks_at_20": ranks, "selected_document": docs,
                       "rank_1": {method: hits[0]["title"] if hits else None for method, hits in results.items()}})
    diffs = []
    families = defaultdict(list)

    def reciprocal(rank):
        return 1 / rank if rank else 0

    for row in report["per_query"]:
        if row["category"] == "positive":
            ranks = row["ranks"]
            diffs.append(reciprocal(ranks["hybrid"]) - reciprocal(ranks["bm25"]))
            families[queries[row["query_id"]]["family_id"]].append(diffs[-1])
    return {"release_id": search.release_id, "quality": report["quality"], "errors": errors,
            "exploratory_hybrid_vs_bm25": {"metric": "target_mrr_at_10",
                                          "by_query": _paired_test(diffs),
                                          "by_family": _paired_test([mean(v) for v in families.values()])}}


if __name__ == "__main__":
    report = json.loads(Path("experiments/pilot/pilot-int8.json").read_text(encoding="utf-8"))
    cache = Path("artifacts/index-cache")
    with closing(sqlite3.connect(":memory:")) as db:
        search = open_search(Path("artifacts/plot-pilot"), db, KINDS, cache)
        dense = open_dense(search, report["encoder"], cache)
        model = load_reranker(report["reranker"], device="cpu")
        print(json.dumps(diagnose(report, search, dense, model), indent=2, ensure_ascii=False))
