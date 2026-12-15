"""Choose when to display a possible episode. Only the frozen development tracks may be used."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

from src.bm25 import _tokens
from src.retrieval.cascade import overlapping_sources
from src.retrieval.dialogue import DEFAULT, DialogueIndex
from src.retrieval.lambdamart import SAVED
from src.retrieval.spoken import EPISODE_MARGIN, EPISODE_SCORE, SpokenRanker, episode_evidence


def choose(observations):
    table = []
    for score in (0., 1., 2.):
        for margin in (0., .5, 1., 2., 3.):
            shown = [ok for value, gap, ok in observations if value >= score and gap >= margin]
            table.append(dict(score=score, margin=margin, shown=len(shown), correct=sum(shown)))
    # On a small development sample require at least 30 predictions and 97.5% precision.
    eligible = [r for r in table if r["shown"] >= 30 and r["correct"] >= .975*r["shown"]]
    if not eligible:
        raise ValueError("Do not display tentative episode numbers")
    selected = max(eligible, key=lambda r: (r["shown"], r["correct"], r["margin"], r["score"]))
    return dict(selected=selected, grid=table)


def measure(path, index):
    data = path.read_bytes()
    dev = json.loads((SAVED / "spoken-dev.json").read_bytes())
    model = SpokenRanker.load(index)
    if not model or sha256(data).hexdigest() != dev["input_sha256"]:
        raise ValueError("Use the development source and matching subtitle index only")
    blocked = overlapping_sources(index.digest)
    observations = []
    for line in data.splitlines():
        # Include movies. Predicting an episode number for a film counts as an error.
        row = json.loads(line)
        hits = model.search(index, row["more"])
        values = episode_evidence(hits, len(tuple(_tokens(row["more"]))))
        if values and hits[0]["target_id"] not in blocked:
            correct = hits[0]["target_id"] == row["target"] and row["scope"] == "episode"
            observations.append((*values, correct))
    report = choose(observations)
    selected = report["selected"]
    if (selected["score"], selected["margin"]) != (EPISODE_SCORE, EPISODE_MARGIN):
        raise ValueError("Serving thresholds differ from the development selection")
    return dict(input_sha256=dev["input_sha256"], n=len(data.splitlines()), **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("--index", type=Path, default=DEFAULT)
    args = parser.parse_args()
    with closing(DialogueIndex(args.index)) as db:
        print(json.dumps(measure(args.dev, db), indent=2))
