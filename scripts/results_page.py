"""Build the offline results explorer from the same signed-off ID lists as the defense."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .audit_diagnostics import audit as check_diagnostics

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "src/web"
DATA = ROOT / "experiments/defense"
GROUPS = {"community": "third-community", "nist": "third-elicited", "earlier": "movie-real"}
FIELDS = ("mean_scanned", "recall_at_10", "vector_index_bytes", "p50_ms", "p95_ms", "coarse_comparisons",
          "exact_rescore_cap")


def payload(directory=DATA):
    """Fixed inputs only. Never return original prompts, local folders, movie plots or media."""
    manifest = (directory / "hashes.json").read_bytes()
    checksums = json.loads(manifest)

    def get(name):
        data = (directory / name).read_bytes()
        if sha256(data).hexdigest() != checksums[name]:
            raise ValueError(f"Different snapshot file: {name}")
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in data.splitlines()]
        return json.loads(data)

    validation = get("third-dev.json")
    choice = {key: validation["results"][key]["ndcg_at_10"] for key in ("half_bge", "content")}
    sets = {}
    for key, name in GROUPS.items():
        stats = get(name + ".json")
        final = stats["selected"]
        methods = [final] + (["movie_ltr"] if key != "earlier" else [])
        methods.extend(["enriched", "ltr", "plot_bm25", "bge_parts" if key != "earlier" else "sections", "bm25"])
        if key != "earlier":
            methods.append("content")
        rows = []
        for record in get(name + "-ranks.jsonl"):
            ranks = {}
            for method in methods:
                ids = record["top10"][method][:10]
                ranks[method] = ids.index(record["correct"]) + 1 if record["correct"] in ids else None
                if ranks[method] != record["ranks"][method]:
                    raise ValueError(f"Wrong position for {record['query_id']}")
            rows.append(dict(id=record["query_id"], target=record["correct"], ranks=ranks))
        if (len(rows) != stats["questions"] or len(rows) + len(stats["missing"]) != stats["all_questions"]
                or len({r["id"] for r in rows}) != len(rows)):
            raise ValueError("Inconsistent question cohort")
        paired = stats["other_tests"]["enriched"]
        sets[key] = dict(rows=rows, outside=len(stats["missing"]), final=final, methods=methods,
                         interval=paired["ci95"], p=paired["p_value"])
    indexes = {}
    for model, prefix in (("BGE", "third-"), ("E5", "movie-"), ("MiniLM", "")):
        stats = get(prefix + "scale.json")
        indexes[model] = dict(n=stats["questions"], fragments=stats["vector_count"], width=stats["width"],
                              methods={key: {k: row[k] for k in FIELDS} for key, row in stats["results"].items()})
    gallery = get("gallery.json")
    video = get("video-v3.json")
    replay = get("extension-replay.json")["results"]
    same = replay["same"]
    outside = [replay[k] for k in ("original_outside", "new_outside")]
    if not (same["n"] == gallery["known"] == video["known"]):
        raise ValueError("Different known video groups")
    clips = dict(n=same["n"], frames=same["first_frame_counts"], photos=same["photos"],
                 repeat=same["correct"], wrong=sum(r["false"] for r in outside),
                 outside=sum(r["n"] for r in outside),
                 other=gallery["results"]["other_vertical"]["correct1"],
                 landscape=gallery["results"]["other_times"]["correct1"],
                 full={key: [row["correct1"], row["correct3"]] for key, row in video["results"].items()})
    extra = check_diagnostics() if directory.resolve() == DATA.resolve() else None
    return dict(manifest=sha256(manifest).hexdigest(), sets=sets, choice=choice,
                indexes=indexes, clips=clips, extra=extra)


def standalone(directory=DATA):
    """Use literal data so a file opened from disk needs no local HTTP server."""
    page = (WEB / "results.html").read_text(encoding="utf-8")
    style = (WEB / "results.css").read_text(encoding="utf-8")
    script = (WEB / "results.js").read_text(encoding="utf-8")
    data = json.dumps(payload(directory), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    for marker, value in (
        ('<link rel="stylesheet" href="/results.css">', "<style>" + style + "</style>"),
        ('<a class="home" href="/">', '<a class="home" href="http://127.0.0.1:7344/">'),
        ('<script src="/results.js"></script>',
         '<script type="application/json" id="snapshot">' + data + '</script>\n<script>' + script + '</script>'),
    ):
        if page.count(marker) != 1:
            raise ValueError(f"Missing or ambiguous template slot: {marker}")
        page = page.replace(marker, value)
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New .html file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html" or args.output.exists():
        parser.error("Choose a new .html file")
    from .audit_defense import audit
    audit(DATA)
    page = standalone()
    with args.output.open("x", encoding="utf-8") as file:
        file.write(page)
    print("Offline explorer:", args.output)


if __name__ == "__main__":
    main()
