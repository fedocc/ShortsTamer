"""Content-addressed, local retrieval caches. Only JSON, SQLite and numeric arrays."""
from array import array
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

from scripts import corpus_release
from scripts.corpus_release import file_digest, load_manifest

from . import bm25, search as search_module, semantic, visual
from .search import Search
from .semantic import DenseIndex


def _key(*values):
    payload = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(payload.encode()).hexdigest()


def _code(*modules):
    return [file_digest(source.__file__) for source in modules]


def _checked(path, key):
    """Treat a partial publication, bad checksum or old schema as a cache miss."""
    try:
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if (isinstance(info, dict) and info.get("key") == key
                and info.get("sha256") == file_digest(path)):
            return info
    except (OSError, ValueError):
        pass
    return None


def _publish(staged, destination, key, **info):
    # The checksum sidecar is the commit marker. No reader sees partially written data.
    marker = staged.with_suffix(".json")
    marker.write_text(json.dumps(dict(info, key=key, sha256=file_digest(staged))), encoding="utf-8")
    staged.replace(destination)
    marker.replace(destination.with_suffix(".json"))


def _save_lexical(index, database):
    lexical = index.lexical
    # Group IDs are zero-based, assigned in insertion order. Arrays use native endian
    # unsigned integers, so architecture is part of the key.
    stats = json.dumps({"counts": index.counts, "titles": list(index.titles.items()),
                        "targets": list(lexical._group_ids), "k1": lexical.k1, "b": lexical.b},
                       ensure_ascii=False)
    with database:
        database.execute("CREATE TABLE stats (metadata TEXT, lengths BLOB, groups_blob BLOB)")
        database.execute("INSERT INTO stats VALUES (?, ?, ?)", (stats, lexical._lengths, lexical._groups))
        database.execute("CREATE TABLE postings (token TEXT, entries BLOB)")
        database.executemany("INSERT INTO postings VALUES (?, ?)", lexical._postings.items())


def _load_lexical(database, release_id):
    metadata, lengths, groups = database.execute(
        "SELECT metadata, lengths, groups_blob FROM cached.stats").fetchone()
    stats = json.loads(metadata)
    lexical = bm25.BM25(stats["k1"], stats["b"])
    lexical._lengths = array("I", lengths)
    lexical._total_length = sum(lexical._lengths)
    lexical._groups = array("I", groups)
    lexical._group_ids = {tuple(target): i for i, target in enumerate(stats["targets"])}
    for term, entries in database.execute("SELECT token, entries FROM cached.postings"):
        lexical._postings[term] = array("I", entries)

    # Search.__init__ builds from the corpus. Restore the already-built state instead.
    index = Search.__new__(Search)
    index.lexical = lexical
    index.release_id = release_id
    index.titles = defaultdict(dict, {tuple(k): v for k, v in stats["titles"]})
    index.counts = Counter(stats["counts"])
    return index


def open_search(corpus, database, kinds, cache_dir):
    """Open one corpus on an empty caller-owned SQLite connection (including :memory:)."""
    corpus, cache_dir = Path(corpus), Path(cache_dir)
    kinds = tuple(kinds)
    manifest = load_manifest(corpus)
    # Both the order of the files and the serialized order of rows in each file
    # matter. Do not sort the file list: position is shared with the dense index.
    key = _key(manifest, kinds, sys.byteorder, array("I").itemsize, sys.version_info[:2],
               file_digest(__file__), _code(search_module, bm25, corpus_release, visual))
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"lexical-{key}.sqlite3"
    hit = _checked(path, key) is not None
    if hit:
        # Keep the loader's integrity guarantee even on a warm run.
        for entry in manifest["files"]:
            if entry["record_type"] in kinds and file_digest(corpus / entry["path"]) != entry["sha256"]:
                raise ValueError(f'Changed release file: {entry["path"]}')
    else:
        with TemporaryDirectory(dir=cache_dir) as tmp:
            staged = Path(tmp) / path.name
            with closing(sqlite3.connect(staged)) as db:
                index = Search(corpus, db, kinds)
                _save_lexical(index, db)
            _publish(staged, path, key)
    # Reuse documents in place, without copying a gigabyte DB into RAM or temp.
    database.execute("ATTACH DATABASE ? AS cached", (str(path.resolve()),))
    if hit:
        index = _load_lexical(database, manifest["release_id"])
    index.database = database
    index.cache_key = key
    index.cache_path = path
    index.cache_hit = hit
    return index


def _model_signature(name, model):
    path = Path(name).expanduser()
    if path.is_file():
        return path.name, file_digest(path)
    if path.is_dir():
        def files():
            for child in sorted(path.rglob("*")):
                relative = child.relative_to(path)
                if child.is_file() and not {".cache", ".git", "__pycache__"}.intersection(relative.parts):
                    yield str(relative), file_digest(child)
        return list(files())
    # A model ID can refer to a moving branch. Reuse it only with a resolved
    # revision, or an explicit immutable signature supplied by the backend.
    fingerprint = getattr(model, "cache_fingerprint", None)
    if not fingerprint and hasattr(model, "_first_module"):
        transformer = model._first_module()
        config = getattr(getattr(transformer, "auto_model", None), "config", None)
        fingerprint = getattr(config, "_commit_hash", None)
    if not fingerprint:
        raise ValueError("Encoder revision is unknown. Use a local model directory for reproducible indexing.")
    return str(name), str(fingerprint)


def _versions():
    installed = {}
    for package in ("numpy", "sentence-transformers", "torch", "transformers", "tokenizers", "onnxruntime"):
        try:
            installed[package] = version(package)
        except PackageNotFoundError:
            pass
    return installed


def open_dense(search, encoder, cache_dir, device="cpu", batch_size=128):
    """Only the query encoder is needed on a hit. Never re-encode documents on a hit."""
    from . import models

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = models.load_encoder(str(encoder), device=device)
    key = _key(search.cache_key, _model_signature(encoder, model), _versions(),
               str(device), batch_size, sys.byteorder, _code(semantic, models))
    path = cache_dir / f"dense-{key}.f32"
    info = _checked(path, key)
    size = search.lexical.size
    width = info.get("width") if info else None
    hit = (type(width) is int and width > 0 and info.get("rows") == size
           and path.stat().st_size == size * width * 4)
    if hit:
        dense = DenseIndex.restore(model, path, (size, width))
    else:
        with TemporaryDirectory(dir=cache_dir) as tmp:
            staged = Path(tmp) / path.name
            dense = DenseIndex(search.texts(), size, staged, encoder, batch_size=batch_size, model=model)
            _publish(staged, path, key, rows=size, width=dense.shape[1])
        dense.array_path = path
    dense.cache_key = key
    dense.cache_hit = hit
    return dense
