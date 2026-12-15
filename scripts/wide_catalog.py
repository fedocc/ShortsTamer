"""A label-free supplement to the CMU catalog from the already pinned TREC Wikipedia dump.

One compact representation per extra article keeps the first pass cheap. Each batch
is quantized independently and completed blocks are resumable after a cold start.
"""
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

import numpy as np

from src.cache import _checked, _key, _publish
from .bge_vectors import FILES, WIDTH, bge_encoder
from .corpus_release import file_digest, read_rows
from .download_models import obtain
from .movie_catalog import ARTICLE_SHA256, ARTICLE_URL, ENRICHED, ROOT, articles, prepare_articles, select_sections

WIDE = ENRICHED / "wide"
FILM = re.compile(r"\b(?:film|movie)\b", re.I)
TV = re.compile(r"\b(?:TV|television|sitcom|series|episode)\b", re.I)
SERIES = re.compile(r"\b(?:television series|TV series|sitcom|television show|animated series)\b", re.I)
EPISODE = re.compile(r"\bepisode\b", re.I)
BLOCK = 4096


def extra(record):
    """The first few sentences usually distinguish a film, episode and series.

    A broad inclusion rule is separate from the much stricter UI type. A mention
    of a film in an article is insufficient evidence to supply its release year.
    """
    fields = select_sections(record)
    title = " ".join(fields["page_title"].split())
    lead, plot = fields["lead"], fields["article_plot"]
    if not title or not (FILM.search(lead[:450]) or TV.search(lead[:250]) or len(plot.split()) >= 45):
        return None
    intro = lead[:180]
    kind = "article"
    if EPISODE.search(intro):
        kind = "tv_article"
    elif SERIES.search(intro):
        kind = "series"
    elif FILM.search(intro):
        kind = "movie"
    item = dict(target_id="wiki:" + record["doc_id"], title=title, target_scope=kind,
                lead=" ".join(lead.split()[:240]), article_plot=" ".join(plot.split()[:1400]),
                cast=" ".join(fields["cast"].split()[:100]))
    if kind == "movie":
        year = re.search(r"\b(?:is|was) (?:a |an )?((?:18[89]|19\d|20[012])\d)\b", intro)
        if year:
            item["year"] = int(year[1])
    return item


def supplement(records, existing):
    # Multiple records for one page cannot silently split a movie across folds.
    seen = set(existing)
    for record in records:
        key = "wiki:" + record["doc_id"]
        if key in seen:
            continue
        seen.add(key)
        row = extra(record)
        if row:
            yield row


def prepare_extra(folder=WIDE):
    base = prepare_articles()
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "extra.gz"
    key = _key("wide-articles-1", base["sha256"], ARTICLE_SHA256, file_digest(__file__))
    if info := _checked(path, key):
        return info
    source = obtain(ROOT / "trec23wiki.zip", ARTICLE_URL, ARTICLE_SHA256)
    counts = Counter()
    with TemporaryDirectory(dir=folder) as temp:
        dest = Path(temp) / path.name
        existing = {row["target_id"] for row in articles()}
        with zipfile.ZipFile(source) as archive, archive.open("corpus.jsonl") as stream, \
                gzip.GzipFile(str(dest), "wb", compresslevel=3, mtime=0) as writer:
            for row in supplement((json.loads(line) for line in stream), existing):
                counts[row["target_scope"]] += 1
                writer.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        _publish(dest, path, key, types=dict(counts), rows=sum(counts.values()))
    return _checked(path, key)


def description(row):
    # Reserve room for the story even if the intro is mostly names.
    lead = row["lead"].split()
    body = row["article_plot"].split()
    n = 48 if body else 144
    return row["title"] + ". " + " ".join(lead[:n] + body[:144-min(n, len(lead))])


def encode_block(model, strings):
    matrix = np.empty((len(strings), WIDTH), dtype="<f4")
    order = sorted(range(len(strings)), key=lambda i: len(strings[i]))
    for start in range(0, len(strings), 32):
        indices = order[start:start+32]
        matrix[indices] = model.encode([strings[i] for i in indices])
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1., atol=1e-4):
        raise ValueError("Invalid supplemental BGE embeddings")
    return matrix


def prepare_wide_vectors(model, folder=WIDE):
    meta = prepare_extra(folder)
    key = _key(meta["sha256"], file_digest("src/bge.py"), file_digest(__file__), FILES, WIDTH)
    dest = folder / "extra-bge.f32"
    expected = meta["rows"] * WIDTH * 4
    if _checked(dest, key) and dest.stat().st_size == expected:
        return np.memmap(dest, dtype="<f4", mode="r", shape=(meta["rows"], WIDTH))
    start = perf_counter()
    parts = folder / ("blocks-" + key[:16])
    parts.mkdir(exist_ok=True)
    from itertools import islice
    rows = read_rows(folder / "extra.gz")
    with TemporaryDirectory(dir=folder) as temp:
        staged = Path(temp) / dest.name
        blocks = []
        with staged.open("wb") as writer:
            while group := list(islice(rows, BLOCK)):
                part = parts / f"part-{len(blocks):04}.f32"
                group_key = _key(key, len(blocks))
                if not _checked(part, group_key):
                    encode_block(model, [description(r) for r in group]).tofile(Path(temp) / part.name)
                    _publish(Path(temp) / part.name, part, group_key)
                writer.write(part.read_bytes())
                blocks.append(part)
                print(f"Wide BGE: {writer.tell()//(WIDTH*4)} / {meta['rows']}, {perf_counter()-start:.1f} s",
                      flush=True)
        if staged.stat().st_size != expected:
            raise ValueError("Incomplete supplemental BGE index")
        _publish(staged, dest, key, rows=meta["rows"], width=WIDTH)
        for part in blocks:
            part.unlink(missing_ok=True)
            part.with_suffix(".json").unlink(missing_ok=True)
    return np.memmap(dest, dtype="<f4", mode="r", shape=(meta["rows"], WIDTH))


if __name__ == "__main__":
    print(prepare_extra(), flush=True)
    print(prepare_wide_vectors(bge_encoder()).shape)
