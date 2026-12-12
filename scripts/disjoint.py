"""A size and granularity control. Every CMU plot token belongs to exactly one document."""
from collections import Counter
from contextlib import closing, nullcontext
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

from .aligned import aligned
from .corpus_release import file_digest, load_manifest
from .defense_data import CMU, SOURCES, films, pinned

RELEASE = "cmu-disjoint-v1-5-40-" + SOURCES[CMU][1][:10]
ROOT = Path("artifacts/cmu-disjoint-v1")
CONTENT = "9d5b2cfc272c4053ab70cb11a66fedab94f2eaacfacaec5abd666df41d091782"
LIMIT = 40
MIN = 5


def segments(plot):
    """Split at simple punctuation, join tiny pieces, balance long ones. Offsets count words."""
    spans, buf = [], []
    for phrase in re.split(r"(?<=[.!?])\s+", plot):
        buf.extend(phrase.split())
        if len(buf) >= MIN:
            spans.append(buf)
            buf = []
    if buf:
        if spans:
            spans[-1].extend(buf)
        else:
            spans.append(buf)
    offset = 0
    for span in spans:
        count = (len(span) + LIMIT - 1) // LIMIT
        for j in range(count):
            words = span[j*len(span)//count:(j+1)*len(span)//count]
            yield offset, " ".join(words)
            offset += len(words)


def examples(source):
    for wiki, title, year, plot in films(source):
        if not title.strip() or not plot.strip():
            continue
        words = plot.split()
        offset = 0
        for start, text in segments(plot):
            parts = text.split()
            if (start != offset or not 1 <= len(parts) <= LIMIT or words[start:start+len(parts)] != parts
                    or len(parts) < MIN and len(words) >= MIN):
                raise ValueError(f"Overlap, missing text or invalid length in movie {wiki}")
            yield dict(document_id=f"disjoint:{wiki}:{start}", release_id=RELEASE,
                       target_id=f"wiki:{wiki}", target_scope="movie", record_type="plot_chunk",
                       title=title, year=year, source_url=f"https://en.wikipedia.org/?curid={wiki}",
                       word_offset=start, language="en", retrieval_text=text)
            offset += len(parts)
        if offset != len(words):
            raise ValueError("Uncovered end of plot")


def validate(data):
    file, = data["files"]
    if not (data["release_id"] == RELEASE and data["source_sha256"] == SOURCES[CMU][1]
            and file["path"] == "parts.jsonl.gz" and file["rows"] == data["documents"]
            and data["movies"] == 42207 and data["words"] == 13110935
            and data["content_sha256"] == CONTENT and data["documents"] == 680568
            and data["distinct_casefolded_texts"] == 679843 and data["short_plots"] == 3
            and data["repeated_source_positions"] == 0):
        raise ValueError("Invalid disjoint control corpus")


def build(path):
    if path.exists():
        data = load_manifest(path)
        validate(data)
        file = path / "parts.jsonl.gz"
        with gzip.open(file, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != data["content_sha256"] or file_digest(file) != data["files"][0]["sha256"]:
            raise ValueError("Disjoint corpus changed. Rebuild under a new path.")
        return data
    path.parent.mkdir(parents=True, exist_ok=True)
    stats, rows, content = Counter(), set(), hashlib.sha256()
    with TemporaryDirectory(dir=path.parent) as tmp:
        folder = Path(tmp) / "new"
        folder.mkdir()
        file = folder / "parts.jsonl.gz"
        with gzip.GzipFile(str(file), "wb", compresslevel=4, mtime=0) as out:
            for row in examples(pinned(CMU)):
                serialized = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
                out.write(serialized)
                content.update(serialized)
                units = len(row["retrieval_text"].split())
                rows.add(hashlib.sha256(row["retrieval_text"].casefold().encode()).digest())
                stats["documents"] += 1
                stats["short_plots"] += int(units < MIN)
                stats["movies"] += int(row["word_offset"] == 0)
                stats["words"] += units
        data = dict(stats, release_id=RELEASE, status="validated", scope="CMU disjoint punctuation units",
                    repeated_source_positions=0, source=SOURCES[CMU][0], source_sha256=SOURCES[CMU][1],
                    license="https://creativecommons.org/licenses/by-sa/3.0/us/",
                    attribution="English Wikipedia via D. Bamman, B. O'Connor and N. Smith, CMU Movie Summary Corpus",
                    distinct_casefolded_texts=len(rows), content_sha256=content.hexdigest(),
                    files=[dict(record_type="plot_chunk", path=file.name, sha256=file_digest(file), rows=stats["documents"])])
        validate(data)
        (folder / "manifest.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
        folder.rename(path)
    return data


def audit(path, dev):
    from .audit_defense import check_table, read, require, reference_path
    from .corpus_release import read_rows
    stats = read(path / "disjoint.json")
    validate(stats["corpus"])
    require(stats["split"] == "tot23-dev" and stats["model_sha256"] == file_digest(reference_path(path)),
            "Disjoint ablation must use the exact V1 checkpoint")
    require(stats["corpus"]["documents"] * 384 * 4 == stats["vector_bytes"], "Wrong disjoint index size")
    ranks = list(read_rows(path / "disjoint-ranks.jsonl"))
    check_table(ranks, stats, label="Development · same plot words with zero overlap")
    for a, b in aligned(dev, ranks):
        require((a["query_id"], a["correct"]) == (b["query_id"], b["correct"]), "Disjoint cohort changed")
        require(a["top10"]["plot_bm25"] == b["top10"]["plot_bm25"], "Different reconstructed plot ranking")
        require(set(a["top10"]) - {"cross"} == set(b["top10"]), "Missing disjoint method")


def execute(args):
    from src.cache import open_search, open_dense
    from src.cli import KINDS, memory_usage
    from src.scene_rank import MovieIndex
    from .defense import SAVED, CACHE, report_table
    from .defense_eval import write_json, json_lines, run_split
    from .defense_topics import split_topics
    from .download_models import obtain, MODELS

    out = args.output_dir or Path("experiments/runs") / datetime.now().strftime("disjoint-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Please choose an empty output directory")
    for name, url, sha in MODELS:
        if name.startswith("encoder/"):
            obtain(Path("models") / name, url, sha)
    frozen = SAVED / "model.json"
    model = json.loads(frozen.read_bytes())
    scratch = TemporaryDirectory(prefix="cmu-disjoint-") if args.fresh and not args.shared_build else nullcontext()
    with scratch as tmp, closing(sqlite3.connect(":memory:")) as db:
        work = Path(args.shared_build or tmp) if args.fresh else None
        corpus = work / "disjoint" if work else ROOT
        cache = work / "cache" if work else CACHE
        manifest = build(corpus)
        print("Disjoint units", manifest, flush=True)
        started = perf_counter()
        search = open_search(corpus, db, KINDS, cache)
        lexical_seconds = perf_counter() - started
        print("BM25 ready. Starting MiniLM on non-overlapping passages", flush=True)
        started = perf_counter()
        dense = open_dense(search, "models/encoder", cache)
        dense_seconds = perf_counter() - started
        if dense.shape != (manifest["documents"], 384):
            raise ValueError("Expected one 384-dimensional vector per unit")
        # No truncation when restoring an entire plot. Each segment has at most LIMIT words.
        index = MovieIndex(search, dense, LIMIT)
        topics, _ = split_topics(index.groups)
        report, rankings = run_split(index, topics["dev"], model["models"], None)
        report.update(corpus=manifest, model_sha256=file_digest(frozen), split="tot23-dev",
                      lexical_cached=search.cache_hit, dense_cached=dense.cache_hit,
                      lexical_seconds=lexical_seconds, dense_seconds=dense_seconds,
                      lexical_bytes=search.cache_path.stat().st_size, vector_bytes=dense.array_path.stat().st_size,
                      vector_sha256=file_digest(dense.array_path), peak_process_bytes=memory_usage())
        write_json(out / "disjoint.json", report)
        json_lines(out / "disjoint-ranks.jsonl", rankings)
        print(report_table(report), flush=True)
