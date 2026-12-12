"""Local optional film reference index. Do not retain decoded images."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json

import numpy as np

from scripts import trailer_media
from scripts.corpus_release import file_digest
from scripts.save_defense import read
from src import local_clip
from src.cache import _key, _publish, _checked
from src.movie_media import prepare, media_files
from src.trailer_gallery import Gallery

CLIP = Path("models/clip")
STORE = Path("artifacts/clip-trailers")


def portrait(data, quality):
    """Model input transform only, never export a copy of the input image."""
    from PIL import Image
    with Image.open(BytesIO(data), formats=["JPEG"]) as image:
        width = min(image.width, max(1, round(9*image.height/16)))
        left = (image.width-width)//2
        crop = image.crop((left, 0, left+width, image.height))
        buffer = BytesIO()
        crop.save(buffer, "JPEG", quality=quality)
        return buffer.getvalue()


def reference_frames(row):
    path, _ = trailer_media.paths(row)
    next_sample = .25
    duration = row["duration_ms"] / 1000
    with trailer_media.open_file(path, 0., False) as source:
        for packet in source.demux(video=0):
            if not packet.size and packet.pts is not None:
                continue
            for frame in packet.decode():
                if frame.pts is None or next_sample >= duration:
                    continue
                stamp = float(frame.pts * frame.time_base)
                if stamp >= next_sample:
                    if stamp - next_sample > .5:
                        raise ValueError(f"Noncontinuous video time at {row['file_id']}, {stamp}")
                    yield stamp, trailer_media.jpeg(frame)
                    next_sample += 1
    if next_sample < duration - 1.5:
        raise ValueError("Unexpected video duration")


def identity():
    return _key([file_digest(Path(__file__)), file_digest(trailer_media.__file__), file_digest(local_clip.__file__),
                 file_digest(trailer_media.SOURCES), file_digest(trailer_media.SHA256)],
                [(name, sha) for name, _, sha in media_files() if name.startswith("clip/")])


def load(root=STORE):
    path = root / "trailers.npz"
    info = _checked(path, identity())
    if not info:
        return None, None
    with np.load(path, allow_pickle=False) as data:
        refs = [row["target_id"] for row in read(trailer_media.SOURCES) if row["covered"]]
        if data["targets"].tolist() != refs:
            raise ValueError("Wrong video gallery targets")
        gallery = Gallery(refs, data["times"], data["counts"].tolist(), data["vectors"])
    return gallery, info


def build(root=STORE):
    current, info = load(root)
    if current is not None:
        return current, info
    rows = read(trailer_media.SOURCES)
    trailer_media.obtain(rows)
    prepare()
    encoder = local_clip.ImageEncoder(CLIP)
    root.mkdir(exist_ok=True, parents=True)
    names, counts, times, features = [], [], [], []
    start = perf_counter()
    for row in rows:
        if not row["covered"]:
            continue
        before = len(times)
        for t, buf in reference_frames(row):
            features.append([encoder.encode(buf, padded=True), encoder.encode(portrait(buf, 90), padded=True)])
            times.append(t)
        names.append(row["target_id"])
        counts.append(len(times)-before)
        print(f"Reference movie {len(names)}: {counts[-1]} frames ({perf_counter()-start:.1f} s)", flush=True)
    vectors = np.asarray(features, dtype="<f4")
    Gallery(names, times, counts, vectors)
    path = root / "trailers.npz"
    with TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / path.name
        np.savez(staged, targets=names, counts=counts, times=times, vectors=vectors)
        _publish(staged, path, identity(), frames=len(times), movies=len(names), build_seconds=perf_counter()-start,
                 bytes=staged.stat().st_size)
    return load(root)


if __name__ == "__main__":
    print(json.dumps(build()[1], indent=2))
