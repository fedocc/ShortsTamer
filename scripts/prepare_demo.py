"""Prepare the live demo without evaluating a single question or downloading the stress-test videos."""
from pathlib import Path
import re
from socket import socket

from .corpus_release import file_digest
from .demo_clip import EXAMPLES
from .movie_art import PREVIEWS, local_stills, prepare_posters
from .save_defense import read
from .trailer_media import SOURCES, obtain, paths


def ready_previews(records, folder=PREVIEWS):
    expected = {r["target_id"] for r in records if r["covered"]}
    try:
        table = read(folder / "stills.json")
        if not isinstance(table, dict) or set(table) != expected:
            return False
        for key, sha in table.items():
            if (not re.fullmatch(r"wiki:[0-9]{1,10}", key)
                    or not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha)):
                return False
            if file_digest(folder / (key[5:] + "-" + sha[:16] + ".jpg")) != sha:
                return False
    except (OSError, ValueError):
        return False
    return True


def prepare_gallery(records):
    from .gallery_index import build, load
    gallery, _ = load()
    previews = ready_previews(records)
    sample_ids = {file_id for file_id, _ in EXAMPLES.values()}
    if gallery is None:
        # build verifies all originals before indexing. Rebuild stills from the same sources.
        gallery, _ = build()
        previews = False
    elif not previews or any(not paths(r)[0].is_file() for r in records if r["file_id"] in sample_ids):
        obtain(records)
    if not previews:
        local_stills(records)
    if len(gallery.ids) != 26 or not ready_previews(records):
        raise ValueError("Missing video references or gallery stills")


def prepare_demo(port):
    """Catch occupied ports before a potentially long build. The server binds to loopback only."""
    with socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise ValueError(f"Local port {port} is already in use. Check http://127.0.0.1:{port}/health "
                             "or use --demo --port NUMBER.")
    if not Path("experiments/defense/third-model.json").is_file():
        raise ValueError("Missing the checked-in V3 model")
    print("Preparing the local video gallery and examples. First launch also builds the text indexes.", flush=True)
    records = read(SOURCES)
    try:
        prepare_gallery(records)
    except (OSError, ValueError) as error:
        raise ValueError(f"Gallery unavailable ({error}). For text-only search run "
                         f"python3 run.py --live --port {port} (V4) or --third --serve --port {port} (V3)") from error
    print(f"26 reference trailers, {prepare_posters(optional=True)} of 3 optional example posters. "
          "Opening BM25, BGE, CLIP and Whisper. A first build can take over an hour.", flush=True)
