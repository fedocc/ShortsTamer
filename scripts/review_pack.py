"""Build a self-contained, blind, local review page and combine team exports offline."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from .aligned import aligned
from .corpus_release import read_rows
from src.evaluation import graded_metrics, _paired_test


def normalized(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def snapshot(rows, rankings):
    positions = {}
    groups = {}
    for q in rankings:
        if q["query_id"] in positions:
            raise ValueError("Duplicate query in candidate ordering")
        union = set()
        for ids in q["rankings"].values():
            if len(ids) != len(set(ids)) or len(ids) > 10:
                raise ValueError("Invalid top ten")
            union.update(ids)
        positions[q["query_id"]] = union
    for row in rows:
        key, doc = row["query_id"], row["document_id"]
        group = groups.setdefault(key, dict(question=key, text=row["query"], passages=[]))
        if (row["query"] != group["text"] or row["relevance"] is not None
                or key not in positions or doc not in positions[key]):
            raise ValueError("Unexpected or duplicate pool entry")
        group["passages"].append([doc, row["text"]])
        positions[key].remove(doc)
    if len(groups) != 20 or any(positions.values()) or set(positions) != groups.keys():
        raise ValueError("Expected complete pools on exactly twenty different questions")
    payload = list(groups.values())
    signature = sha256(normalized(payload).encode()).hexdigest()
    return dict(signature=signature, groups=payload)


def create(run, output):
    rankings = json.loads((run / "pool-rankings.json").read_text(encoding="utf-8"))
    data = snapshot(read_rows(run / "pool.jsonl"), rankings)
    source = (Path(__file__).resolve().parents[1] / "tools/review.html").read_text(encoding="utf-8")
    if source.count("/*POOLED_QUESTIONS*/null") != 1:
        raise ValueError("Unexpected review template")
    # No raw HTML, scores, model names, movie titles, answer IDs or relevance hints.
    embedded = normalized(data).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    output.write_text(source.replace("/*POOLED_QUESTIONS*/null", embedded), encoding="utf-8")
    (run / "pool-signature.json").write_text(normalized({"signature": data["signature"]}) + "\n", encoding="utf-8")


def merged(files, signature, rankings):
    required = {(q["query_id"], doc) for q in rankings for ids in q["rankings"].values() for doc in ids}
    votes = {}
    for records in files:
        if not isinstance(records, dict) or records.get("signature") != signature:
            raise ValueError("Export was created for a different set of questions")
        for key, doc, grade in records["ratings"]:
            if type(grade) is not int or grade not in (0, 1, 2):
                raise ValueError("Grades must be 0, 1 or 2")
            if (key, doc) not in required or (key, doc) in votes:
                raise ValueError(f"Duplicated or unknown pair {key} {doc}")
            votes[key, doc] = grade
    if votes.keys() != required:
        raise ValueError(f"Missing {len(required - votes.keys())} labels. Include both halves or one full export.")
    return votes


def assess(votes, rankings, final):
    by_method = defaultdict(list)
    empty = 0
    worst = []
    for q in rankings:
        key = q["query_id"]
        grades = {doc: value for (qid, doc), value in votes.items() if qid == key}
        empty += int(max(grades.values()) == 0)
        for method, ids in q["rankings"].items():
            by_method[method].append(graded_metrics(ids, grades))
        worst.append(dict(query_id=key, ndcg_at_10=by_method[final][-1]["ndcg_at_10"],
                          ranked_first=q["rankings"][final][:1],
                          confirmed=[k for k, v in grades.items() if v == 2]))
    if len(rankings) < 20 or len(set(q["query_id"] for q in rankings)) != len(rankings):
        raise ValueError("Need 20 distinct questions")
    results = {m: {name: mean(r[f] for r in scores)
                   for f, name in (("ap", "map_at_10"), ("rr", "mrr_at_10"), ("ndcg_at_10", "ndcg_at_10"))}
               for m, scores in by_method.items()}
    paired = _paired_test([b["ndcg_at_10"] - a["ndcg_at_10"]
                           for a, b in aligned(by_method["bm25"], by_method[final])])
    return dict(questions=len(rankings), pairs=len(votes), grades=dict(Counter(votes.values())),
                provenance="submitted files, authorship not authenticated", zero_positive=empty, results=results,
                final=final, paired_final_vs_bm25=paired,
                errors=sorted(worst, key=lambda x: (x["ndcg_at_10"], x["query_id"]))[:5])


AI_GRADES = Path("data/evaluation/tot23-ai-judgments.json")


def ai_review(folder):
    """Recalculate the archived model judgments separately from any team-supplied votes."""
    data = json.loads(AI_GRADES.read_bytes())
    signature = json.loads((folder / "pool-signature.json").read_bytes())["signature"]
    rankings = list(read_rows(folder / "pool-order.jsonl"))
    method = json.loads((folder / "model.json").read_bytes())["selected"]
    votes = merged([data], signature, rankings)
    if {(q, d) for q, d, reason in data["rationales"] if reason.strip()} != {k for k, v in votes.items() if v}:
        raise ValueError("Missing or unmatched AI judgment note")
    result = assess(votes, rankings, method)
    result.update(provenance=data["source"], judgments_sha256=sha256(AI_GRADES.read_bytes()).hexdigest(),
                  instruction=data["instruction"], signature=signature)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path, nargs="+")
    parser.add_argument("--directory", type=Path, default=Path("experiments/defense"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        folder = args.directory
        rankings = list(read_rows(folder / "pool-order.jsonl"))
        fingerprint = json.loads((folder / "pool-signature.json").read_text(encoding="utf-8"))["signature"]
        final = json.loads((folder / "model.json").read_text(encoding="utf-8"))["selected"]
        input_files = [json.loads(f.read_text(encoding="utf-8")) for f in args.exports]
        if any(f.get("source", "").startswith("AI review") for f in input_files):
            if len(input_files) != 1 or input_files[0] != json.loads(AI_GRADES.read_bytes()):
                raise ValueError("Keep the archived AI review separate from manual exports")
            report = ai_review(folder)
        else:
            report = assess(merged(input_files, fingerprint, rankings), rankings, final)
        result = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as file:
                file.write(result + "\n")
        print(result)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
