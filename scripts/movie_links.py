"""A query-independent exposure proxy from the fixed TREC 2023 link graph."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

from .corpus_release import file_digest
from .download_models import obtain
from .movie_catalog import ARTICLE_SHA256, ARTICLE_URL, ENRICHED, ROOT, articles, prepare_articles

LINK = re.compile(r"\[\[([^\[\]#\n|]{1,250})(?=[|#]|\]\])")


def clean(name):
    name = " ".join(name.replace("_", " ").split())
    return name[:1].upper() + name[1:]


def count_links(records, films):
    """Count distinct referring pages, excluding self-links and ambiguous titles.

    Exact internal links only. Redirects, namespaces and template expansion are out of scope.
    """
    lookup, conflicted = {}, set()
    for item in films:
        title = clean(item.get("page_title", ""))
        if not title:
            continue
        if title in lookup:
            conflicted.add(title)
        lookup[title] = item["target_id"]
    for title in conflicted:
        del lookup[title]
    seen, counts = set(), Counter()
    for record in records:
        source = "wiki:" + record["doc_id"]
        if source in seen:
            continue
        seen.add(source)
        destinations = {lookup.get(clean(name)) for name in set(LINK.findall(record["page_source"]))}
        counts.update(wid for wid in destinations if wid and wid != source)
    return [counts[f["target_id"]] for f in films], len(seen), len(lookup)


def prepare_links(folder=ENRICHED):
    manifest = prepare_articles(folder)
    key = hashlib.sha256((file_digest(Path(__file__))+manifest["sha256"]+ARTICLE_SHA256).encode()).hexdigest()
    info, data = folder / "inlinks.json", folder / "incoming.json"
    if info.exists() and data.exists():
        result = json.loads(info.read_bytes())
        if key != result["key"] or file_digest(data) != result["sha256"]:
            raise ValueError("Invalid links cache")
        return result, json.loads(data.read_bytes())
    source = obtain(ROOT / "trec23wiki.zip", ARTICLE_URL, ARTICLE_SHA256)
    start = perf_counter()
    films = list(articles(folder))
    with zipfile.ZipFile(source) as archive, archive.open("corpus.jsonl") as stream:
        counts, pages, unique = count_links((json.loads(r) for r in stream), films)
    if pages != manifest["article_ids"] or len(counts) != manifest["cmu_films"]:
        raise ValueError("Incomplete article graph")
    with TemporaryDirectory(dir=folder) as temp:
        raw = Path(temp) / data.name
        meta = Path(temp) / info.name
        raw.write_text(json.dumps(counts)+"\n", encoding="utf-8")
        result = dict(key=key, sha256=file_digest(raw), sources=pages, distinct_titles=unique, links=sum(counts),
                      nonzero=sum(v > 0 for v in counts), build_seconds=perf_counter()-start, bytes=raw.stat().st_size)
        meta.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
        raw.replace(data)
        meta.replace(info)
    return result, counts


if __name__ == "__main__":
    print(json.dumps(prepare_links()[0], indent=2))
