"""Local thumbnails for indexed public artwork and optional Wikipedia posters."""
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import re
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from .local_clip import copy_descriptor, reference_bytes, unique_copy

try:
    from PIL import Image, ImageOps
except ImportError:  # Pillow is optional for text-only installations.
    Image = None


POSTERS = Path(__file__).resolve().parents[1] / "artifacts/catalog-art/posters.jsonl"
WIKI_ID = re.compile(r"ruwiki-train:([0-9]{1,8})")
THUMB = re.compile(rf"/thumb/(tt[0-9]{{7,12}}|wiki:[0-9]{{1,10}}|{WIKI_ID.pattern}|episode-group:tt0386676:classy-christmas)\.jpg")
EXTRA_THUMB = re.compile(r"/thumb/(tt[0-9]{7,12})/([23])\.jpg")


def _movies(search):
    seen, titles, positions = set(), {}, {}
    for pos in range(search.lexical.size):
        group = search.lexical.group(pos)
        if group in seen:
            continue
        seen.add(group)
        row = search.hit(pos, 0)
        if row["target_scope"] == "movie" and WIKI_ID.fullmatch(row["target_id"]) and row.get("title"):
            titles[row["target_id"]] = row["title"]
            positions[row["target_id"]] = pos
    return titles, positions


def _public_url(value, hosts, prefix):
    if not isinstance(value, str):
        return False
    url = urlsplit(value)
    return (url.scheme == "https" and url.netloc in hosts and not url.fragment
            and url.path.startswith(prefix) and len(url.path) > len(prefix))


def _poster(row, titles):
    target, digest = row.get("target_id"), row.get("sha256")
    if (not isinstance(target, str) or target not in titles or row.get("title") != titles[target]
            or row.get("source") != "ruwiki" or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or not _public_url(row.get("source_url"), {"upload.wikimedia.org", "thumb.wikimedia.org"}, "/")
            or not _public_url(row.get("page_url"), {"ru.wikipedia.org"}, "/wiki/")):
        raise ValueError("Invalid poster metadata")
    name = f"images/{WIKI_ID.fullmatch(target)[1]}-{digest[:16]}.jpg"
    if row.get("path") != name:
        raise ValueError("Invalid poster path")
    return target, (POSTERS.parent / name, digest)


def _version(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError("Invalid catalogue file")
    info = path.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _image(path, digest):
    raw = reference_bytes(path, digest)
    if path.suffix == ".jpg" and not (raw.startswith(b"\xff\xd8\xff") and raw.endswith(b"\xff\xd9")):
        raise ValueError("Expected JPEG")
    try:
        image = Image.open(BytesIO(raw), formats=["JPEG" if path.suffix == ".jpg" else path.suffix[1:].upper()])
    except Image.DecompressionBombError as error:
        raise ValueError("Image too large") from error
    if image.width * image.height > 16_000_000:
        image.close()
        raise ValueError("Image too large")
    return image


@lru_cache(maxsize=64)
def _thumbnail(path, digest, version):
    # Include the file version in the cache key so replacements must pass SHA-256 again.
    with _image(path, digest) as source:
        image = ImageOps.exif_transpose(source)
        image.thumbnail((520, 360), Image.Resampling.LANCZOS)
        image = image.convert("RGB")
        image.info.clear()
        for quality in (84, 72):
            output = BytesIO()
            image.save(output, "JPEG", quality=quality)
            if output.tell() <= 256 * 1024:
                return output.getvalue()
    raise ValueError("Thumbnail too large")


class CoverArt:
    def __init__(self, search, local_clip):
        self.lock = Lock()
        self.previews = local_clip.previews if local_clip and Image else {}
        self.show_posters = {}
        if Image and (catalogue := getattr(local_clip, "series_posters", None)) is not None:
            self.show_posters = {target: ref for target, ref in catalogue.images.items()
                                 if target not in self.previews}
        self.titles, self.positions = _movies(search) if Image else ({}, {})
        self.enable_copies = local_clip is not None
        self.descriptors = {}
        self.posters = {}
        self.version = None
        self.next_check = 0.
        self._refresh()
        self.films = None
        self.film_posters = {}
        self.extras = {}
        if Image and getattr(local_clip, "series_scenes", None) is not None:
            for target, refs in getattr(local_clip.series_scenes, "stills", {}).items():
                if target in self.show_posters:
                    self.extras[target] = refs
            from .film_art import FilmArt
            self.films = FilmArt.optional(self)
            if self.films is not None:
                # Previously verified previews keep their existing IDs and photos.
                self.film_posters = {target: ref for target, ref in self.films.images.items()
                                     if target not in self.previews and target not in self.show_posters}
                for target, poster in self.films.images.items():
                    # The pilot can already supply the backdrop as its main image.
                    if target in self.show_posters:
                        continue
                    first = self.previews.get(target, poster)
                    options = (poster, self.films.backdrops.get(target))
                    more = tuple(ref for ref in options if ref and ref[1] != first[1])
                    if more:
                        self.extras[target] = more

    def _refresh(self):
        now = monotonic()
        if not self.titles or now < self.next_check:
            return
        self.next_check = now + 5
        try:
            version = _version(POSTERS)
            if version == self.version:
                return
            posters, descriptors = {}, {}
            with POSTERS.open("rb") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            continue
                        target, ref = _poster(row, self.titles)
                        if self.posters.get(target) == ref:
                            descriptor = self.descriptors.get(target)
                        else:
                            _version(ref[0])
                            with _image(*ref) as source:
                                descriptor = copy_descriptor(source) if self.enable_copies else None
                                if not self.enable_copies:
                                    source.verify()
                        posters[target] = ref
                        if descriptor is not None:
                            descriptors[target] = descriptor
                    except (OSError, ValueError, RuntimeError, SyntaxError):
                        continue
            self.version, self.posters, self.descriptors = version, posters, descriptors
        except (OSError, ValueError, RuntimeError):
            self.version, self.posters, self.descriptors = None, {}, {}

    @property
    def poster_copy_count(self):
        with self.lock:
            self._refresh()
            return len(self.descriptors)

    def match_poster(self, frames):
        """Return a catalogue position only if every frame is the same unambiguous copy."""
        with self.lock:
            self._refresh()
            if not self.descriptors or not frames:
                return None
            target = unique_copy(frames[0], self.descriptors)
            if target is None or any(unique_copy(f, self.descriptors) != target for f in frames[1:]):
                return None
            path, digest = self.posters[target]
            try:
                _thumbnail(path, digest, _version(path))
            except (OSError, ValueError, RuntimeError, SyntaxError):
                return None
            return self.positions[target]

    def __len__(self):
        with self.lock:
            self._refresh()
            return len(self.previews) + len(self.posters) + len(self.show_posters) + len(self.film_posters)

    def _render(self, target):
        ref = (self.previews.get(target) or self.posters.get(target)
               or self.show_posters.get(target) or self.film_posters.get(target))
        if ref:
            try:
                return _thumbnail(*ref, _version(ref[0]))
            except (OSError, ValueError, RuntimeError, SyntaxError):
                pass
        return None

    def film_hint(self, key):
        with self.lock:
            self._refresh()
            hint = self.films.hint(key, self.posters) if self.films is not None else None
            if hint and self._render(hint["target_id"]) is not None:
                return hint
        return None

    def thumbnail(self, target):
        with self.lock:
            self._refresh()
            return self._render(target)

    def photos(self, target):
        """Bounded, local and ordered. Never substitute another work's picture."""
        first = self.thumbnail(target)
        if first is None:
            return ()
        results = [first]
        for path, digest in self.extras.get(target, ())[:2]:
            try:
                data = _thumbnail(path, digest, _version(path))
            except (OSError, RuntimeError, SyntaxError, ValueError):
                continue
            if data not in results:
                results.append(data)
        return tuple(results)
