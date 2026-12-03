"""Reproducible plot-only pilot, separate from the team's reference corpus."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from .corpus_release import file_digest, read_rows
from .download_models import obtain
from .pilot_sources import build as collect, source_lock

SNAPSHOT = source_lock()
PROFILE = SNAPSHOT["background"]
DATASET = PROFILE["dataset"]
REV = PROFILE["revision"]
CHECKSUM = PROFILE["sha256"]
SEED = PROFILE["seed"]
ROOT = Path("artifacts/pilot-input")
PARQUET = Path("data/raw/wiki-ru-train.parquet")


def windows(text, size=50, stride=38):
    words = text.split()
    for i in range(0, len(words), stride):
        yield i, " ".join(words[i:i + size])
        if i + size >= len(words):
            break


def title_key(text):
    return re.sub(r"\s*\(.*$", "", text).casefold().replace("ё", "е").strip()


def background(linked, count, parquet=PARQUET):
    if not count:
        return
    import pyarrow.parquet as pq
    source = obtain(parquet,
                    f"{DATASET}/resolve/{REV}/data/train-00000-of-00001.parquet", CHECKSUM)
    rows = pq.read_table(source, columns=["title", "plot", "type"], use_threads=False)
    names = {title_key(r[k]) for r in linked for k in ("title", "source_title", "series_title") if r.get(k)}
    # Avoid second identities for the selected films and out-of-catalog controls.
    names.update(title_key(s) for s in (
        "Брат", "Чужой", "Матрица", "Титаник", "Интерстеллар", "Бойцовский клуб", "Психо", "Челюсти",
        "Крёстный отец", "Крёстный отец 2", "Терминатор", "Начало", "Шоу Трумана", "Криминальное чтиво",
        "Хороший, плохой, злой", "Гарри Поттер и философский камень", "Побег из Шоушенка", "Окно во двор",
        "Таксист", "Пролетая над гнездом кукушки", "Звёздные войны. Эпизод IV. Новая надежда"))
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    used = set()
    for idx in order:
        if rows["type"][idx].as_py() != "film":
            continue
        plot = (rows["plot"][idx].as_py() or "").strip()
        name = (rows["title"][idx].as_py() or "").strip()
        key = title_key(name)
        if not key or key in names or plot in used or len(plot.split()) < 40:
            continue
        names.add(key)
        used.add(plot)
        yield dict(target_id=f"ruwiki-train:{idx}", target_scope="movie", document_id=f"ruwiki-train:{idx}",
                   title=name, language="ru", record_type="plot_chunk", retrieval_text=plot,
                   source_url=f"{DATASET}/viewer/default/train?row={idx}", attribution="Russian Wikipedia via B1KO1L")
        if len(used) == count:
            return
    raise ValueError(f"Only {len(used)} distinct eligible films available")


def verify_release(directory, manifest):
    entry, = manifest["files"]
    path = directory / "plots.jsonl.gz"
    if (manifest["status"] != "validated" or entry["path"] != path.name
            or file_digest(path) != entry["sha256"]):
        raise ValueError(f"Corrupt pilot release in {directory}")
    # Different zlib versions may compress identical JSONL records differently.
    content = sha256()
    rows = 0
    with gzip.open(path, "rb") as stream:
        for line in stream:
            content.update(line)
            rows += 1
    if rows != entry["rows"] or rows != manifest["documents"]:
        raise ValueError("Truncated pilot corpus")
    if manifest["release_id"] == SNAPSHOT["release_id"] and (
            rows != SNAPSHOT["documents"] or content.hexdigest() != SNAPSHOT["plots_jsonl_sha256"]):
        raise ValueError("Public pilot differs from experiments/pilot-sources.json")


def build(output, count=PROFILE["count"], input_dir=ROOT, background_file=PARQUET):
    if count < 0:
        raise ValueError("background size must be non-negative")
    input_dir = Path(input_dir)
    linked_path = input_dir / "linked.jsonl"
    if not linked_path.exists():
        collect(input_dir)
    linked_hash = file_digest(linked_path)
    if linked_hash != SNAPSHOT["linked_sha256"]:
        raise ValueError(f"{linked_path} differs from the pilot snapshot. Use a new --input-dir.")
    linked = list(read_rows(linked_path))
    expected = {r["target_id"] for r in json.loads(Path(
        "data/evaluation/authored-cases-2026-11-24.json").read_text(encoding="utf-8"))["cases"]
        if r["category"] == "present"}
    if {r["target_id"] for r in linked} != expected:
        raise ValueError("Pilot sources do not cover the expected targets")
    signature = sha256(f"{linked_hash}-{CHECKSUM}-{count}-{SEED}-50-38".encode()).hexdigest()[:14]
    release_id = "plot-pilot-" + signature
    if count == PROFILE["count"] and release_id != SNAPSHOT["release_id"]:
        raise ValueError("Public pilot build parameters changed")
    output = Path(output)
    if output.exists():
        existing = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if existing["release_id"] != release_id:
            raise ValueError(f"{output} contains a different corpus. Use a new --output.")
        verify_release(output, existing)
        return existing
    sources = linked + list(background(linked, count, background_file))
    output.parent.mkdir(exist_ok=True, parents=True)
    total = 0
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "pilot"
        staged.mkdir()
        file = staged / "plots.jsonl.gz"
        with gzip.GzipFile(str(file), "wb", compresslevel=9, mtime=0) as f:
            for item in sources:
                for offset, text in windows(item["retrieval_text"]):
                    record = dict(item, document_id=f"{item['document_id']}:{offset}", release_id=release_id,
                                  retrieval_text=text, word_offset=offset)
                    f.write((json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode())
                    total += 1
        manifest = {"release_id": release_id, "status": "validated", "scope": "target-selected plot pilot",
                    "independent_test": False, "seed": SEED, "selected_targets": len(expected),
                    "background_movies": count, "documents": total,
                    "languages_by_source": dict(Counter(x["language"] for x in sources)),
                    "linked_sources": len(linked), "window_words": 50, "stride": 38,
                    "files": [{"path": file.name, "rows": total, "sha256": file_digest(file),
                               "record_type": "plot_chunk"}]}
        verify_release(staged, manifest)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staged.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/plot-pilot"))
    parser.add_argument("--input-dir", type=Path, default=ROOT, help="Cache for Wikipedia and TVmaze inputs")
    parser.add_argument("--background-file", type=Path, default=PARQUET, help="Cache path for pinned Parquet")
    parser.add_argument("--background", type=int, default=PROFILE["count"])
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.background, args.input_dir, args.background_file), indent=2))
