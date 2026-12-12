"""Versioned movie search collection. Only the raw public data is downloaded.

Do not mix the November release, the small target-selected pilot and this snapshot.
No query, score or relevance judgment enters the construction of the corpus.
"""
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import zipfile

from .corpus_release import file_digest, load_manifest
from .download_models import obtain

ROOT = Path("data/raw/defense")
CORPUS = Path("artifacts/cmu-scenes-v1")
SEED = 20260605
WORDS, STRIDE = 40, 22
CMU = "cmu-2012.tar.gz"
NIST = "https://trec.nist.gov/data/tot/"
MSRD = ("https://media.githubusercontent.com/media/metarank/msrd/"
        "bf981b4a425c81c4568dfb062c1f8f0d895b6b45/dataset/")
SOURCES = {
    CMU: ("https://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz",
          "6c3bd3d42046c4b87e2267f2e2599ba6f651b8ad23a8998237c3d2bb338ac559"),
    "2023-dev.zip": (NIST + "2023-dev.zip", "9852035915563b533ef5cb7e2b5819633a61bab7b18add6cf6a53455652d7490"),
    "2023-test.zip": (NIST + "2023-test.zip", "5c132a2ec1dd710b0b5f87a9f03ed5db60c31024d9c5691d9e30d914f70c40ed"),
    "2023-train.zip": (NIST + "2023-train.zip", "a27b1b9dc646491a8b2dcc68fce2adb49171acad0ea97b929c62c6aed17a2506"),
    "2023-qrels.txt": (NIST + "2023-qrels.txt", "21be87db47e695f1766681b3165182a2c340a8439954077d3f9f0b6025a7b001"),
    "metarank/movies.csv.gz": (MSRD + "movies.csv.gz", "3aed8bea5ec07b66fb603eebbc0ec50fd6519678b2bfcd5ce63cb85b7a92cf2f"),
    "metarank/queries.csv.gz": (MSRD + "queries.csv.gz", "1acfecad1871f2503b185a27a65897624f08b5fda2d43b9d91d2f171749a30d1"),
}
RELEASE = f"cmu-scenes-v1-{WORDS}-{STRIDE}-{SOURCES[CMU][1][:10]}"
CONTENT_SHA256 = "1500eddf435d6ab13feb6ff19798080d21be5091b5ef62e0d893d867359d5b98"


def pinned(name):
    return obtain(ROOT / name, *SOURCES[name])


def films(source):
    """Read two fixed regular files in memory, never extract arbitrary tar paths."""
    with tarfile.open(source, "r:gz") as archive:
        def lines(name):
            item = archive.getmember("MovieSummaries/" + name)
            if not item.isreg() or item.size > 128_000_000:
                raise ValueError(f"Unexpected member {name}")
            with io.TextIOWrapper(archive.extractfile(item), encoding="utf-8") as file:
                yield from file

        metadata = {}
        for line in lines("movie.metadata.tsv"):
            wiki, _, name, date, *_ = line.rstrip("\n").split("\t")
            if wiki in metadata or not wiki.isdecimal():
                raise ValueError("Invalid or duplicate CMU identifier")
            metadata[wiki] = (name, int(date[:4]) if date[:4].isdecimal() else None)
        seen = set()
        for line in lines("plot_summaries.txt"):
            wiki, plot = line.rstrip("\n").split("\t", 1)
            if wiki in seen or not wiki.isdecimal():
                raise ValueError("Invalid or duplicate plot identifier")
            seen.add(wiki)
            title, year = metadata.get(wiki, ("", None))
            yield wiki, title, year, plot


def scenes(text, size=WORDS, step=STRIDE):
    if not 0 < step <= size:
        raise ValueError("A stride must keep the entire plot covered")
    words = text.split()
    for i in range(0, len(words), step):
        yield i, " ".join(words[i:i + size])
        if i + size >= len(words):
            break


def build(path=CORPUS):
    path = Path(path)
    if path.exists():
        return verify(path)
    source = pinned(CMU)
    stats = Counter()
    years = Counter()
    distinct = set()
    content = hashlib.sha256()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        folder = Path(tmp) / "new"
        folder.mkdir()
        file = folder / "scenes.jsonl.gz"
        with gzip.GzipFile(str(file), "wb", compresslevel=4, mtime=0) as out:
            for wiki, title, year, plot in films(source):
                stats["raw_plots"] += 1
                if not title.strip() or not plot.strip():
                    stats["missing_title_or_text"] += 1
                    continue
                years[str(year // 10 * 10) if year else "unknown"] += 1
                stats["movies"] += 1
                stats["words"] += len(plot.split())
                for start, text in scenes(plot):
                    row = dict(document_id=f"cmu:{wiki}:{start}", release_id=RELEASE,
                               target_id="wiki:" + wiki, target_scope="movie", record_type="plot_chunk",
                               title=title, year=year, source_url=f"https://en.wikipedia.org/?curid={wiki}",
                               word_offset=start, language="en", retrieval_text=text)
                    serialized = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
                    out.write(serialized)
                    content.update(serialized)
                    distinct.add(hashlib.sha256(text.casefold().encode()).digest())
                    stats["documents"] += 1
        stats["distinct_casefolded_texts"] = len(distinct)
        if len(distinct) < 500_000:
            raise ValueError(f"Corpus below the required scale: {stats}")
        meta = {**stats, "release_id": RELEASE, "status": "validated", "scope": "CMU plot passages",
                "source": SOURCES[CMU][0], "source_sha256": SOURCES[CMU][1],
                "license": "https://creativecommons.org/licenses/by-sa/3.0/us/",
                "attribution": "English Wikipedia via D. Bamman, B. O'Connor and N. Smith, CMU Movie Summary Corpus",
                "decades": dict(sorted(years.items())), "window_words": WORDS, "stride": STRIDE,
                "content_sha256": content.hexdigest(),
                "files": [dict(record_type="plot_chunk", path=file.name, sha256=file_digest(file),
                               rows=stats["documents"])]}
        (folder / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
        verify(folder)
        folder.rename(path)
    return meta


def verify(path):
    meta = load_manifest(path)
    file, = meta["files"]
    if (meta["release_id"] != RELEASE or meta["source_sha256"] != SOURCES[CMU][1]
            or file["path"] != "scenes.jsonl.gz" or file_digest(path / file["path"]) != file["sha256"]
            or file["rows"] != meta["documents"] or meta["distinct_casefolded_texts"] < 500_000
            or meta["content_sha256"] != CONTENT_SHA256):
        raise ValueError("Changed or incomplete CMU release. Rebuild under a new path.")
    logical = hashlib.sha256()
    with gzip.open(path / file["path"], "rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            logical.update(data)
    if logical.hexdigest() != CONTENT_SHA256:
        raise ValueError("CMU logical content differs from the frozen snapshot")
    return meta


def trec(split):
    """Only 'text' is visible to the ranker. Labels are joined separately by ID."""
    if split not in ("train", "dev", "test"):
        raise ValueError("Unknown TREC split")
    with zipfile.ZipFile(pinned(f"2023-{split}.zip")) as z:
        queries = z.read(f"{split}/queries.jsonl").decode().splitlines()
        labels = (pinned("2023-qrels.txt").read_text(encoding="utf-8")
                  if split == "test" else z.read(f"{split}/qrel.txt").decode())
    gold = {}
    for line in labels.splitlines():
        qid, _, wiki, grade = line.split()
        if grade != "1" or qid in gold or not wiki.isdecimal():
            raise ValueError("Expected one known film per topic")
        gold[qid] = "wiki:" + wiki
    output = []
    for line in queries:
        item = json.loads(line)
        qid, text = str(item["id"]), item["text"].strip()
        if qid not in gold or not text:
            raise ValueError("Empty or unlabelled TREC question")
        output.append(dict(query_id=f"tot23-{split}-{qid}", text=text, correct=gold.pop(qid)))
    if gold or len(output) != 150:
        raise ValueError("Incomplete TREC collection")
    return output


def msrd_rows(name):
    with gzip.open(pinned("metarank/" + name + ".csv.gz"), "rt", encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
