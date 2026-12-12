"""Show locally available, verified pictures. No image may influence the text ranking."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re

from .film_art import FOLDER, Picture, catalogue, selection, verify
from .save_defense import read
from .visual_sources import Client, IMDB, write

MANIFEST = Path("data/manifests/defense-posters.json")
PREVIEWS = Path("artifacts/clip-trailers/stills")


def examples():
    for row in read(MANIFEST):
        if (not IMDB.fullmatch(row["imdb_id"]) or row["ext"] not in ("webp", "jpg")
                or not re.fullmatch("wiki:[0-9]{1,10}", row["target_id"])
                or not re.fullmatch("[a-f0-9]{64}", row["sha256"])):
            raise ValueError("Invalid poster metadata")
        pic = Picture(row["imdb_id"], "poster", row["sha256"], row["ext"], "demo")
        if pic.url != row["url"]:
            raise ValueError("Unexpected poster host or path")
        yield row, pic


def exact_pairs(records, selection):
    """Match only when both the normalized title and the release year give one pair."""
    by_movie, by_title = defaultdict(list), defaultdict(list)
    for doc, title, year in records:
        if year:
            by_movie[title.casefold().strip(), year].append(doc)
    for imdb, (title, year) in selection.items():
        by_title[title.casefold().strip(), year].append(imdb)
    return {keys[0]: by_movie[key][0] for key, keys in by_title.items()
            if len(keys) == 1 and len(by_movie[key]) == 1}


def attach(art, records):
    names = {key: (title, year) for key, title, year in records}
    if FOLDER.is_dir():
        pairs = exact_pairs(records, selection())
        for pic in catalogue():
            key = pairs.get(pic.target)
            if key and pic.path(FOLDER).is_file() and (key not in art.film_posters or pic.kind == "poster"):
                art.film_posters[key] = (pic.path(FOLDER), pic.digest)
        for row, pic in examples():
            if names.get(row["target_id"]) == (row["title"], row["year"]) and pic.path(FOLDER).is_file():
                art.film_posters[row["target_id"]] = (pic.path(FOLDER), pic.digest)
    if (PREVIEWS / "stills.json").is_file():
        for key, sha in read(PREVIEWS / "stills.json").items():
            if key in names and re.fullmatch("wiki:[0-9]{1,10}", key) and re.fullmatch("[a-f0-9]{64}", sha):
                path = (PREVIEWS / (key[5:] + "-" + sha[:16] + ".jpg")).absolute()
                if path.is_file():
                    art.film_posters.setdefault(key, (path, sha))


def local_stills(rows):
    # These are only low-resolution local previews of already checked public sources, never user video.
    from io import BytesIO
    from PIL import Image
    from .trailer_media import paths, sample_frames
    from .defense_eval import write_json
    result = {}
    for row in rows:
        if not row["covered"]:
            continue
        key = row["target_id"]
        if not re.fullmatch(r"wiki:[0-9]{1,10}", key):
            raise ValueError("Invalid film identifier")
        frames, _ = sample_frames(paths(row)[0], row["duration_ms"]/5000)
        def detail(buf):
            with Image.open(BytesIO(buf)) as picture:
                return picture.convert("L").entropy()
        image = max(frames, key=detail)
        digest = sha256(image).hexdigest()
        write(PREVIEWS / (key[5:] + "-" + digest[:16] + ".jpg"), image)
        result[key] = digest
    write_json(PREVIEWS / "stills.json", result)
    return len(result)


def prepare_posters(*, optional=False):
    """Fetch only the three pinned sample posters. An optional image never affects ranking."""
    client = Client(FOLDER)
    count = 0
    for item, image in examples():
        path = image.path(FOLDER)
        try:
            if path.is_file():
                verify(path.read_bytes(), image)
            else:
                write(path, verify(client.read(image.url, image.limit), image))
        except (OSError, ValueError) as error:
            if not optional:
                raise
            print(f'Optional poster unavailable for {item["title"]} ({type(error).__name__})', flush=True)
            continue
        count += 1
    return count


if __name__ == "__main__":
    print("Verified posters:", prepare_posters())
