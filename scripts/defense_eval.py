"""Train on train, select on dev, evaluate unseen movie IDs once on test."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
from time import perf_counter, perf_counter_ns

from src.scene_rank import FEATURE_SETS, HYBRIDS, fit_pairs, training_pairs
from .defense_data import RELEASE, SEED
from .defense_metrics import deltas, human_scores, latency, one_answer, paired, summary
from .defense_topics import split_topics


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def json_lines(path, rows):
    with Path(path).open("w", encoding="utf8") as file:
        for record in rows:
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=file)


def train(index, questions):
    samples = {name: [] for name in FEATURE_SETS}
    begin = perf_counter()
    for row in questions:
        if not row["covered"]:
            continue
        ev = index.evidence(row["text"])
        for name, channels in FEATURE_SETS.items():
            pairs = training_pairs(ev.values, index.groups[row["correct"]], channels)
            if pairs is not None:
                samples[name].append(pairs)
    models = {name: fit_pairs(rows) for name, rows in samples.items()}
    return models, perf_counter() - begin


def select(table):
    if any(name not in table for name in HYBRIDS):
        raise ValueError("Incomplete development comparison")
    return max(HYBRIDS, key=lambda method: table[method]["ndcg_at_10"])


def representatives(questions, n=20):
    by_movie = {}
    for q in sorted(questions, key=lambda q: q["query_id"]):
        if q["covered"]:
            by_movie.setdefault(q["correct"], q["query_id"])
    chosen = list(by_movie.values())[:n]
    if len(chosen) < n:
        raise ValueError("Not enough unique in-catalog movies")
    return chosen


def title_in_text(title, text):
    def norm(s):
        return " " + " ".join(re.findall(r"\w+", s.casefold())) + " "
    return norm(title) in norm(text)


def run_split(index, topics, models, cross, *, selected=None, out=None):
    rows, grades, stage_times = [], defaultdict(list), defaultdict(list)
    full_times = []
    watched = set(representatives(topics)) if selected else set()
    pool, pool_ranks, example_hits, errors = [], [], {}, []
    rng = random.Random(SEED)
    tok = getattr(index.dense.model, "tok", None)
    if tok is not None:
        from tokenizers import Tokenizer
        exact_tokenizer = Tokenizer.from_str(tok.to_str())
        exact_tokenizer.no_truncation()
        exact_tokenizer.no_padding()
    else:
        exact_tokenizer = None

    for topic in topics:
        if not topic["covered"]:
            continue
        target, qid, query = topic["correct"], topic["query_id"], topic["text"]
        start = perf_counter_ns()
        runs, ev = index.rank(query, models, reranker=cross)
        full_times.append(perf_counter_ns() - start)
        for stage, ns in ev.times.items():
            stage_times[stage].append(ns)
        top = {}
        ranks = {}
        for name, run in runs.items():
            ids = [r["target_id"] for r in run]
            grades[name].append(one_answer(ids, target))
            ranks[name] = ids.index(target) + 1 if target in ids else None
            top[name] = ids

        target_hit = index.search.hit(int(index.starts[index.groups[target]]), 0)
        token_count = (len(exact_tokenizer.encode(query).ids) if exact_tokenizer else None)
        rows.append(dict(query_id=qid, correct=target, ranks=ranks, top10=top,
                         token_count=token_count, parts=ev.parts,
                         target_title_occurs=title_in_text(target_hit["title"], query)))
        if not selected:
            continue
        winning = runs[selected]
        if qid in watched:
            methods = list(dict.fromkeys(["bm25", "dense", "rrf", selected]))
            rankings = {name: [r["document_id"] for r in runs[name]] for name in methods}
            hits = {r["document_id"]: r for name in methods for r in runs[name]}
            pool_ranks.append(dict(query_id=qid, rankings=rankings))
            choices = sorted(hits)
            rng.shuffle(choices)
            for doc in choices:
                pool.append(dict(query_id=qid, query=query, document_id=doc, text=hits[doc]["text"],
                                 corpus_release_id=index.search.release_id, relevance=None))
        winner = winning[0] if winning else None
        errors.append(dict(query_id=qid, target_id=target, correct=target_hit["title"],
                           ndcg_at_10=grades[selected][-1]["ndcg_at_10"], ranks=ranks,
                           first=winner["title"] if winner else None,
                           evidence=winner["document_id"] if winner else None))
        example_hits[qid] = dict(query=query, first=winner,
                                 best_target={name: next((r["text"] for r in hits if r["target_id"] == target), None)
                                              for name, hits in runs.items()})

    table = {name: summary(values) for name, values in grades.items()}
    report = dict(questions=len(rows), results=table, pipeline_all_methods_ms=latency(full_times),
                  stage_timings={k: latency(v) for k, v in stage_times.items()})
    if selected:
        groups = [row["correct"] for row in rows]
        errors.sort(key=lambda x: (x["ndcg_at_10"], x["query_id"]))
        closed = len(rows)
        filters = {"under_limit": [i for i, r in enumerate(rows) if r["token_count"] and r["token_count"] <= 128],
                   "over_limit": [i for i, r in enumerate(rows) if r["token_count"] and r["token_count"] > 128],
                   "no_literal_title": [i for i, r in enumerate(rows) if not r["target_title_occurs"]]}
        slices = {key: dict(n=len(indices), results={name: summary([scores[i] for i in indices])
                                                    for name, scores in grades.items()})
                  for key, indices in filters.items() if indices}
        report.update(selected=selected, all_questions=len(topics), coverage=closed / len(topics),
                      hit1_all={k: sum(q["hit_at_1"] for q in scores) / len(topics) for k, scores in grades.items()},
                      hits={k: {str(t): sum(q[f"hit_at_{t}"] for q in scores) for t in (1, 3, 10)}
                            for k, scores in grades.items()},
                      paired_final_vs_bm25=paired(grades["bm25"], grades[selected], groups),
                      paired_final_vs_plot_bm25=paired(grades["plot_bm25"], grades[selected], groups),
                      paired_ltr_vs_bm25=paired(grades["bm25"], grades["ltr"], groups),
                      ablations_against_ltr=deltas(table, "ltr", list(FEATURE_SETS)),
                      ablations_against_rrf=deltas(table, "rrf", ["bm25", "dense"]),
                      ablations_against_four_rrf=deltas(table, "four_rrf", ["rrf"]),
                      ablations_against_cross=deltas(table, "cross", ["rrf"]),
                      slices=slices, errors=errors[:5],
                      pool={"questions": len(pool_ranks), "pairs": len(pool), "method_names": list(pool_ranks[0]["rankings"])})
        if out:
            json_lines(out / "pool.jsonl", pool)
            write_json(out / "pool-rankings.json", pool_ranks)
            write_json(out / "diagnostics.json", example_hits)
    return report, rows


def evaluate_judgments(pool, rankings, submitted, final):
    """Match the exact pool by identifiers, text, query and release, independent of row order."""
    expected = {(r["query_id"], r["document_id"]): r for r in pool}
    if len(expected) != len(pool) or len({key[0] for key in expected}) < 20:
        raise ValueError("Need a complete, deduplicated pool on at least 20 queries")
    covered = {(r["query_id"], doc) for r in rankings for ids in r["rankings"].values() for doc in ids}
    if covered != set(expected) or len({r["query_id"] for r in rankings}) != len(rankings):
        raise ValueError("Ranking snapshot does not match the candidate list")
    labels = defaultdict(dict)
    for r in submitted:
        q, doc = r["query_id"], r["document_id"]
        key = (q, doc)
        if key not in expected or doc in labels[q]:
            raise ValueError("Unexpected or duplicate judgment")
        if any(r.get(field) != expected[key][field] for field in ("query", "text", "corpus_release_id")):
            raise ValueError("Judged text or corpus differs from the frozen pool")
        grade = r["relevance"]
        if type(grade) is not int or grade not in (0, 1, 2):
            raise ValueError("Missing or invalid grade")
        labels[q][doc] = grade
    if sum(map(len, labels.values())) != len(expected):
        raise ValueError("Incomplete judgments")
    table, scores = human_scores(rankings, labels)
    if final not in table:
        raise ValueError("Pool does not contain selected ranker")
    return dict(queries=len(labels), pairs=len(expected), results=table,
                zero_positive_questions=sum(not any(r.values()) for r in labels.values()),
                grades=dict(Counter(v for g in labels.values() for v in g.values())),
                final=final, paired_final_vs_bm25=paired(scores["bm25"], scores[final],
                                                        [row["query_id"] for row in rankings]))


def main_experiment(index, cross, out):
    topics, counts = split_topics(index.groups, splits=("train", "dev"))
    print("Learning to rank over hard train candidates", flush=True)
    models, seconds = train(index, topics["train"])
    print("Selecting on dev", flush=True)
    dev, dev_rows = run_split(index, topics["dev"], models, cross)
    selected = select(dev["results"])
    fixed = dict(release_id=RELEASE, selected=selected, models=models)
    write_json(out / "model.json", fixed)
    write_json(out / "dev.json", dev)
    write_json(out / "dev-rankings.json", dev_rows)
    print(f"Frozen choice {selected}. Evaluating test.", flush=True)
    topics, counts = split_topics(index.groups)
    test, test_rows = run_split(index, topics["test"], models, cross, selected=selected, out=out)
    write_json(out / "test-rankings.json", test_rows)
    report = dict(split=counts, train_seconds=seconds, dev=dev, test=test, model=fixed)
    write_json(out / "trec.json", report)
    return report, topics
