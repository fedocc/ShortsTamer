"""Build a second, label-free view of the same 42,207 CMU movies. No topics are read."""
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

from .corpus_release import file_digest
from .defense_data import CMU, CORPUS, RELEASE, ROOT, films, pinned
from .download_models import obtain

ARTICLE_URL = "https://surfdrive.surf.nl/files/index.php/s/sWLysSXtFRLz8R1/download"
ARTICLE_SHA256 = "5bcccf1df55d08f24e8cd7a09d8f0ab53bc00876ce40cba9e10c2d5c61280e4d"
E5_URL = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/"
E5 = (("tokenizer.json", "tokenizer.json", "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
      ("model.onnx", "onnx/model_quantized.onnx", "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"))
MODEL_PATH = Path("models/movie-e5")
ENRICHED = Path("artifacts/scene-features")
ARTICLES = "movie-articles.jsonl.gz"
HEADER = "movie-articles.json"
PLOT = re.compile(r"^(?:plot(?: summary| synopsis| outline)?|synopsis|story(?:line)?|premise|plotline)$")
CAST = re.compile(r"^(?:characters|cast.*|voice cast.*|main cast|actors)$")


def text(value):
    return " ".join(str(value or "").split())


def select_sections(record):
    sections = record["sections"]
    lead = text(sections.get("abstract"))
    story = " ".join(text(v) for k, v in sections.items() if PLOT.fullmatch(k.casefold().strip()))
    cast = " ".join(text(v) for k, v in sections.items() if CAST.fullmatch(k.casefold().strip()))
    return dict(lead=lead, article_plot=story, cast=cast, page_title=record["page_title"])


def prepare_articles(folder=ENRICHED):
    out, info = folder / ARTICLES, folder / HEADER
    key = file_digest(Path(__file__))
    if info.exists() and out.exists():
        manifest = json.loads(info.read_text("utf-8"))
        if (manifest["key"] != key or manifest["article_sha256"] != ARTICLE_SHA256 or
                manifest["sha256"] != file_digest(out) or manifest["release_id"] != RELEASE):
            raise ValueError("Unexpected article cache. Rebuild under a new path.")
        return manifest
    folder.mkdir(exist_ok=True, parents=True)
    source = obtain(ROOT / "trec23wiki.zip", ARTICLE_URL, ARTICLE_SHA256)
    t0 = perf_counter()
    catalog = {"wiki:"+wiki: dict(title=title, year=year, original=plot)
               for wiki, title, year, plot in films(pinned(CMU)) if title.strip() and plot.strip()}
    if len(catalog) != 42207:
        raise ValueError("Incorrect base movie count")
    rows = 0
    duplicates = 0
    conflicts = set()
    seen = set()
    with zipfile.ZipFile(source) as archive:
        if archive.getinfo("corpus.jsonl").file_size != 4_272_648_496:
            raise ValueError("Unexpected TREC corpus member")
        with archive.open("corpus.jsonl") as stream:
            for raw in stream:
                rows += 1
                item = json.loads(raw)
                identifier = "wiki:" + item["doc_id"]
                seen.add(identifier)
                movie = catalog.get(identifier)
                if movie is not None:
                    fields = select_sections(item)
                    if "page_title" in movie:
                        duplicates += 1
                        if any(movie[key] != value for key, value in fields.items()):
                            conflicts.add(identifier)
                    else:
                        movie.update(fields)
    # Identical matches contribute once. Keep only the original CMU fields for ambiguous joins.
    for identifier in conflicts:
        catalog[identifier] = {k: catalog[identifier][k] for k in ("title", "year", "original")}
    counts = Counter()
    with TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp) / ARTICLES
        with gzip.GzipFile(str(temp), "wb", compresslevel=3, mtime=0) as writer:
            for identifier, movie in catalog.items():
                for field in ("page_title", "lead", "article_plot", "cast"):
                    counts[field] += int(bool(movie.get(field)))
                row = dict(target_id=identifier, **movie)
                writer.write((json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n").encode())
        manifest = dict(release_id=RELEASE, key=key, sha256=file_digest(temp), article_sha256=ARTICLE_SHA256,
                        article_source=ARTICLE_URL, cmu_films=len(catalog), article_records=rows, matched=dict(counts),
                        article_ids=len(seen), duplicate_rows_in_join=duplicates, ambiguous_joins=len(conflicts),
                        preparation_seconds=perf_counter()-t0, file_bytes=temp.stat().st_size)
        marker = Path(tmp) / HEADER
        marker.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        temp.replace(out)
        marker.replace(info)
    return manifest


def articles(folder=ENRICHED):
    with gzip.open(folder / ARTICLES, "rb") as source:
        for line in source:
            yield json.loads(line)


def e5_encoder():
    from src.models import Onnx
    for target, path, sha in E5:
        obtain(MODEL_PATH / target, E5_URL + path, sha)
    model = Onnx(MODEL_PATH, pairs=False, device="cpu")
    model.tok.enable_truncation(max_length=256)
    return model


if __name__ == "__main__":
    print(json.dumps(prepare_articles(), indent=2))
