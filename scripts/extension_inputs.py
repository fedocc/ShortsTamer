"""Send verified local vertical frames to the extension replay via a pipe, with no files on disk."""
from base64 import b64encode
from io import BytesIO
import json
import sys

from .save_defense import read
from .trailer_media import SOURCES, SHA256, DIRECTORY, paths, sample_frames, verify_movie


def clip_frame(raw):
    from PIL import Image
    with Image.open(BytesIO(raw), formats=["JPEG"]) as image:
        width = max(1, round(9*image.height/16))
        left = (image.width-width)//2
        crop = image.crop((left, 0, left+width, image.height))
        crop.thumbnail((512, 512), Image.Resampling.LANCZOS)
        buf = BytesIO()
        crop.save(buf, "JPEG", quality=81)
        return b64encode(buf.getvalue()).decode("ascii")


def emit(row, path, digest, family, wanted):
    verify_movie(path, row, digest)
    frames, _ = sample_frames(path, row["start_ms"]/1000)
    print(json.dumps(dict(file_id=row["file_id"], family=family, wanted=wanted,
                          frames=[clip_frame(frame) for frame in frames])), flush=True)


def main():
    if sys.stdout.isatty():
        raise ValueError("Run node scripts/extension_replay.cjs to consume the private in-memory stream")
    hashes = read(SHA256)
    for row in read(SOURCES):
        path, _ = paths(row)
        emit(row, path, hashes[str(row["file_id"])], "same" if row["covered"] else "original_outside",
             row["target_id"] if row["covered"] else None)
    if "--controls" in sys.argv:
        from .gallery_controls import population
        rows, _, hashes = population()
        for row in rows:
            path, _ = paths(dict(row, caption_revision=0), DIRECTORY / "controls")
            emit(row, path, hashes[str(row["file_id"])], "alternate" if row["gallery_id"] else "new_outside",
                 row["gallery_id"])


if __name__ == "__main__":
    main()
