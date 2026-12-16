"""Recover a small, target-selected plot demo without using query text.

The source IDs come from previously documented positive cases. Never report
these as an independent test or as the full November release.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from urllib.parse import urlencode

if __package__:
    from .build_plot_corpus import digest, normalized_title, plain_html, plot_sections
    from .collect_plot_sources import PublicClient
    from .corpus_release import read_rows
else:
    from build_plot_corpus import digest, normalized_title, plain_html, plot_sections
    from collect_plot_sources import PublicClient
    from corpus_release import read_rows


META = Path("data/manifests")
EVAL = Path("data/evaluation")
CC_WIKI = "Wikipedia contributors, CC BY-SA 4.0, plot section stripped of markup"
CC_TV = "TVmaze, CC BY-SA 4.0, episode summary stripped of markup"
LOCK_PATH = Path(__file__).resolve().parents[1] / "experiments" / "pilot" / "pilot-sources.json"


def source_lock():
    """SHA-256 values refer to extracted UTF-8 text, not the mutable API wrapper."""
    return json.loads(LOCK_PATH.read_text(encoding="utf-8"))


def catalog():
    """Only join identifiers, not any query text, partition, ranking or judgments."""
    selected = {row["case_id"]: row["target_id"] for row in
                json.loads((EVAL / "authored-cases-2026-11-24.json").read_text(encoding="utf-8"))["cases"]
                if row["category"] == "present"}
    numbering = {r["imdb_id"]: r for r in read_rows(META / "ru-diverse-corpus-selection-2026-11-19.jsonl")}
    result = {}
    for row in read_rows(META / "corpus-release-coverage-2026-11-24.jsonl"):
        media = row["media_id"]
        if media not in selected or row["target_id"] != selected[media]:
            continue
        item = {key: row[key] for key in ("target_id", "target_scope", "title", "year")}
        if row.get("series_imdb_id"):
            series = row["series_imdb_id"]
            item["series_imdb_id"] = series
            numbered = numbering.get(media, {})
            item["series_title"] = numbered.get("series_title") or next(
                (r["series_title"] for r in numbering.values() if r.get("series_imdb_id") == series), None)
            if row["target_scope"] == "episode":
                if media == "tt1848618":
                    # IMDb and TVmaze numbering after source correction.
                    item.update(season=7, episode=24)
                elif media == "tt1848619":
                    item.update(season=7, episode=25)
                elif numbered:
                    item.update(season=numbered["season"], episode=numbered["episode"])
        result[media] = item
    # Two subtitle files actually reference sequels. Their original plots remain valid.
    for media in ("tt0078748", "tt0241527"):
        row = numbering[media]
        result[media] = dict(target_id=media, target_scope="movie", title=row["title"], year=row["year"])
    if set(selected) != set(result):
        raise ValueError(f"Unmatched catalog IDs: {sorted(selected.keys() - result.keys())}")
    return result


def as_record(meta, doc, text, lang, url, attribution, **extra):
    if not text.strip():
        raise ValueError("empty plot")
    checksum = digest(text)
    return dict(meta, record_type="plot_chunk", source_url=url, attribution=attribution,
                retrieval_text=text, language=lang, document_id=f"pilot:{doc}:{checksum[:12]}",
                text_sha256=checksum, **extra)


def get(client, url):
    record = client.get(url)
    if record.get("status") != 200:
        raise ValueError(f"HTTP {record['status']}: {record.get('error', 'failed')}")
    result = record["data"]
    if result.get("error"):
        raise ValueError(str(result["error"]))
    return result


def wiki(client, lang, **params):
    params.update(format="json", formatversion=2, maxlag=5)
    return get(client, f"https://{lang}.wikipedia.org/w/api.php?" + urlencode(params))


def parse_plot(html, heading):
    # Russian Wikipedia's navigation heading is also called «Содержание».
    html = re.sub(r'<h2 id="mw-toc-heading">.*?</h2>', "", html, flags=re.S)
    html = re.sub(r"<(style|script|sup|table|figure)\b[^>]*>.*?</\1>", "", html, flags=re.I | re.S)
    html = re.sub(r'<span [^>]*class="mw-editsection"[^>]*>.*?</span>.*?</span>', "", html, flags=re.S)

    def title(m):
        sep = "=" * int(m[1])
        return "\n" + sep + " " + plain_html(m[2]).strip() + " " + sep + "\n"

    html = re.sub(r"<h([2-6])\b[^>]*>(.*?)</h\1>", title, html, flags=re.I | re.S)
    for name, body in plot_sections(plain_html(html)):
        if name.casefold() == heading.casefold():
            # Match MediaWiki's plain-text convention for paragraph separators.
            return re.sub(r"\n+", "\n", body.replace("\xa0", " "))
    raise ValueError("named plot section missing")


def wiki_row(client, spec, meta, verified=None):
    if "replaces_source_document_id" in spec:
        # The public pilot used English Wikipedia for Brother, not the CMU archive.
        doc = spec["replaces_source_document_id"]
        _, page, media, _ = doc.split(":")
        source, revision, heading = "wikipedia-en", str(spec["oldid"]), "Plot"
        provenance = dict(replaces_source_document_id=doc, exact_original_text=False)
    else:
        doc = spec["source_document_id"]
        source, page, revision, heading, media, oldhash = doc.split(":")
        provenance = dict(source_document_id=doc, exact_original_text=spec["text_sha256"].startswith(oldhash))
    lang = source.split("-")[1]
    result = wiki(client, lang, action="parse", oldid=revision, prop="text|revid", disableeditsection=1)["parse"]
    if (str(result.get("revid")) != revision or str(result.get("pageid")) != page
            or (verified is not None and verified.get(revision) != page)):
        raise ValueError("revision ID or page ID mismatch")
    text = parse_plot(result["text"], heading)
    if digest(text) != spec["text_sha256"]:
        raise ValueError(f"Wikipedia plot changed for oldid={revision}")
    url = f"https://{lang}.wikipedia.org/w/index.php?oldid={revision}"
    # A page may be renamed without changing its old revision.
    return as_record(meta[media], f"{source}:{page}:{revision}:{media}", text, lang, url, CC_WIKI,
                     source_title=spec["title"], **provenance)


def tv_row(client, spec, meta):
    media, episode_id = spec["media"], spec["episode_id"]
    item = meta[media]
    episode = get(client, f"https://api.tvmaze.com/episodes/{episode_id}")
    if (episode["id"] != episode_id
            or normalized_title(item["title"]) != normalized_title(episode["name"])
            or (episode["season"], episode["number"]) != (item["season"], item["episode"])):
        raise ValueError(f"TVmaze ID, title or episode mismatch: {episode['name']}")
    text = plain_html(episode["summary"])
    if digest(text) != spec["text_sha256"]:
        raise ValueError(f"TVmaze summary changed for episode {episode_id}")
    return as_record(item, f"tvmaze:{episode_id}:{media}", text, "en", spec["url"], CC_TV)


def save(output, rows, errors, meta, expected_digest):
    path = output / "linked.jsonl"
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    targets = {row["target_id"] for row in rows}
    missing = sorted({r["target_id"] for r in meta.values()} - targets)
    if not errors and digest(content) != expected_digest:
        errors.append({"source": "linked.jsonl", "error": "Pilot metadata, order or text changed"})
    summary = {"selected_on_known_targets": True, "eligible_for_independent_test": False,
               "sources": len(rows), "targets": len(targets), "missing_targets": missing,
               "errors": errors}
    (output / "source-status.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if errors or missing:
        raise ValueError(f"Pilot snapshot incomplete or changed. See {output / 'source-status.json'}")
    # Keep any previous complete snapshot intact on download or validation failures.
    stage = path.with_suffix(".tmp")
    stage.write_bytes(content.encode("utf-8"))
    stage.replace(path)
    return summary


def build(output):
    meta, snapshot = catalog(), source_lock()
    client = PublicClient(output / "responses", 0.8)
    rows, errors = [], []

    def attempt(label, operation):
        try:
            rows.append(operation())
            print(f"OK {label} ({len(rows[-1]['retrieval_text'])} chars)", flush=True)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append({"source": label, "error": str(exc)})
            print(f"{label}: {exc}", flush=True)

    wiki_docs = defaultdict(list)
    for spec in snapshot["wikipedia"]:
        wiki_docs[spec["source_document_id"].split(":")[0][-2:]].append(spec)
    for lang, group in sorted(wiki_docs.items()):
        try:
            batch = wiki(client, lang, action="query", prop="revisions", rvprop="ids",
                         revids="|".join(spec["source_document_id"].split(":")[2] for spec in group))
            verified = {str(r["revid"]): str(page["pageid"]) for page in batch["query"]["pages"]
                        for r in page.get("revisions", [])}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            print("Batch revision lookup failed. Checking individual page and revision IDs:", exc, flush=True)
            verified = None
        for spec in group:
            attempt(spec["source_document_id"], lambda: wiki_row(client, spec, meta, verified))
    for spec in snapshot["tvmaze"]:
        attempt(spec["media"], lambda: tv_row(client, spec, meta))
    replacement = snapshot["replacement"]
    attempt(replacement["replaces_source_document_id"], lambda: wiki_row(client, replacement, meta))
    return save(output, rows, errors, meta, snapshot["linked_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/pilot-input"))
    build(parser.parse_args().output)
