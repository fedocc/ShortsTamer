"""Disjoint movie splits and a second, explicitly restricted human-judged task."""
from collections import Counter, defaultdict
from hashlib import sha256
import re
import unicodedata

from .defense_data import msrd_rows, trec


def split_topics(catalog, splits=("train", "dev", "test"), reader=trec):
    previous_ids, previous_questions = set(), set()
    reports, topics = {}, {}
    for split in splits:
        records = reader(split)
        visible, counts, current, questions = [], Counter(), set(), set()
        for row in records:
            normalized = " ".join(row["text"].casefold().split())
            if not normalized:
                raise ValueError("Empty TREC topic")
            target = row["correct"]
            counts["original"] += 1
            counts["original_in_catalog"] += int(target in catalog)
            if target in previous_ids:
                counts["earlier_target"] += 1
            elif normalized in previous_questions or normalized in questions:
                counts["duplicate_text"] += 1
            else:
                visible.append(dict(row, covered=target in catalog))
                counts["unique_split"] += 1
                counts["covered"] += int(target in catalog)
                counts["outside"] += int(target not in catalog)
            current.add(target)
            questions.add(normalized)
        previous_ids.update(current)
        previous_questions.update(questions)
        counts["covered_movies"] = len({q["correct"] for q in visible if q["covered"]})
        topics[split], reports[split] = visible, dict(counts)
    return topics, reports


def intent_key(query):
    compact = " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", query).lower()))
    return re.sub(r" (?:film|movie)$", "", compact)


def paired_intents(rows):
    """Retain the common candidates of exactly two query variants, judged by different users.

    The user field is read solely for the inequality check and is never exported.
    """
    votes, tasks = defaultdict(dict), defaultdict(set)
    by_intent = defaultdict(set)
    for row in rows:
        query, movie, grade = row["query"], row["id"], row["label"]
        if grade not in ("0", "1") or movie in votes[query]:
            raise ValueError("Each MSRD query-film pair needs a single binary judgment")
        if not row["user"]:
            raise ValueError("Missing annotator")
        votes[query][movie] = int(grade)
        tasks[query].add(row["user"])
        by_intent[intent_key(query)].add(query)

    for key, group in sorted(by_intent.items()):
        if not key or len(group) != 2:
            continue
        a, b = sorted(group, key=lambda q: (len(q), q))
        if len(tasks[a]) != 1 or len(tasks[b]) != 1 or tasks[a] == tasks[b]:
            continue
        common = sorted(votes[a].keys() & votes[b].keys())
        if len(common) < 10:
            continue
        grades = {doc: votes[a][doc] + votes[b][doc] for doc in common}
        yield dict(query_id="msrd-" + sha256(key.encode()).hexdigest()[:14],
                   text=a, other=b, grades=grades,
                   primary={doc: votes[a][doc] for doc in common},
                   secondary={doc: votes[b][doc] for doc in common})


def msrd_inputs():
    questions = list(paired_intents(msrd_rows("queries")))
    required = {doc for q in questions for doc in q["grades"]}
    fields = ("title", "year", "overview", "genres", "tags", "actors", "characters", "director")
    docs = {row["id"]: " ".join(row[field] for field in fields).strip()
            for row in msrd_rows("movies") if row["id"] in required}
    if len(questions) < 20 or set(docs) != required or not all(docs.values()):
        raise ValueError("Insufficient judged data in the MSRD snapshot")
    return questions, docs
