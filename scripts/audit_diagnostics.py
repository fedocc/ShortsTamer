"""Independent checks for the follow-up probes. No numerical, image or audio libraries required."""
from pathlib import Path

from . import check_decoder, clip_diagnostics, film_compression
from .corpus_release import file_digest
from .save_defense import read

MANIFEST = Path("experiments/diagnostics-hashes.json")
FILES = (film_compression.PUBLISHED, clip_diagnostics.PUBLISHED, check_decoder.PUBLISHED)


def checksums():
    return {path.name: file_digest(path) for path in FILES}


def audit():
    if checksums() != read(MANIFEST):
        raise ValueError("A supplemental evidence file changed")
    compression, video, decoding = (read(p) for p in FILES)
    if (compression["config"] != film_compression.config() or
            compression["summary"] != film_compression.aggregate(compression["rows"])):
        raise ValueError("Unexpected compression results")
    if (video["config"] != clip_diagnostics.config() or video["summary"] != clip_diagnostics.aggregate(video["rows"])
            or video["gallery_sha256"] != read(clip_diagnostics.BASE / "gallery.json")["gallery"]["sha256"]):
        raise ValueError("Different clip inputs, gallery or results")
    check_decoder.audit(decoding)
    return dict(sha256=file_digest(MANIFEST), compression=compression["summary"],
                memory=compression["config"]["per_method_bytes"], montage=video["summary"],
                decoder={k: v["summary"] for k, v in decoding.items()})
