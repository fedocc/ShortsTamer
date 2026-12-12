"""Optional on-device recognition of printed film titles. Never emit OCR text."""
import json
import re
import sys
from typing import NamedTuple

from .cover_art import POSTERS, WIKI_ID
from .local_clip import IMDB


class Heading(NamedTuple):
    key: str
    with_year: bool
    strip: bool = False


_FILM_SUFFIX = re.compile(r"\s+\(фильм(?:, ([0-9]{4}))?\)$", re.I)
# Only strip an introduction when a sentence follows the year. Otherwise
# a leading preposition may be part of the title itself.
_DATED = re.compile(
    r"(?:(?P<intro>in|в фильме)\s+(?=[^()]+\([0-9]{4}\),\s))?(?P<quote>[«\"]?)"
    r"(?P<title>[a-zA-Zа-яА-ЯёЁ0-9][a-zA-Zа-яА-ЯёЁ0-9 :,'’\-.]{1,97}[a-zA-Zа-яА-ЯёЁ0-9])"
    r"(?P<closing>[»\"]?)\s*\((?P<year>(?:18|19|20)[0-9]{2})\)(?P<more>,\s+[^()]+)?", re.I)


def _key(text):
    return " ".join(re.findall(r"[a-zа-яё0-9]+", text.lower()))


def _insert(index, label, key):
    if index.setdefault(label, key) != key:
        index[label] = None


def catalogue(rows, aliases, *, years=None, dated=None):
    """Keep ambiguous names as explicit abstentions, including across languages."""
    names = {}
    for row in rows:
        target = row["target_id"]
        series = row.get("series_imdb_id")
        known_years = set()
        if series and IMDB.fullmatch(series):
            key = "series:" + series
            labels = (row.get("series_title"),)
        elif row["target_scope"] == "movie" and (IMDB.fullmatch(target) or WIKI_ID.fullmatch(target)):
            key = "movie:" + target
            title = row.get("title", "")
            labels = (_FILM_SUFFIX.sub("", title), aliases.get(target))
            suffix = _FILM_SUFFIX.search(title)
            for value in (row.get("year"), (years or {}).get(target), suffix and suffix[1]):
                if re.fullmatch(r"(?:18|19|20)[0-9]{2}", str(value)):
                    known_years.add(int(value))
        else:
            continue
        for label in labels:
            if not label:
                continue
            name = _key(label)
            length = len(name.replace(" ", ""))
            if length >= 6:
                _insert(names, name, key)
            if dated is not None and length >= 3 and len(known_years) == 1:
                _insert(dated, (name, next(iter(known_years))), key)
    return names


def _heading(lines, names, dated):
    """Whole headings or a strictly formatted title and release year, never substring search."""
    matches = set()
    with_year = False
    for line, confidence, y in lines:
        line = line.strip()
        if not (confidence >= .9 and y >= .66 and 6 <= len(line) <= 120):
            continue
        match = _DATED.fullmatch(line)
        if match:
            if (match["more"] and not match["intro"]
                    or match["quote"] + match["closing"] not in ("", "«»", '""')):
                continue
            key = dated.get((_key(match["title"]), int(match["year"])))
            if key:
                with_year = True
                matches.add(key)
            continue
        if not re.fullmatch(r"[a-zA-Zа-яА-ЯёЁ0-9][a-zA-Zа-яА-ЯёЁ0-9 :,'’\-.]*[a-zA-Zа-яА-ЯёЁ0-9]", line):
            continue
        if not line.isupper() and (" " not in line or not line[0].isupper()):
            continue
        key = names.get(_key(line))
        if key:
            matches.add(key)
    return Heading(next(iter(matches)), with_year) if len(matches) == 1 else None


def exact_label(lines, names):
    heading = _heading(lines, names, {})
    return heading.key if heading else None


def series_labels(names, titles, keys):
    """Only keep distinctive multi-word labels from the pictured gallery."""
    known = dict(names)
    for imdb, title in titles.items():
        label = _key(title)
        if IMDB.fullmatch(imdb) and " " in label and len(label.replace(" ", "")) >= 9:
            _insert(known, label, "series:" + imdb)
    return {name: key for name, key in known.items() if key in keys
            and " " in name and len(name.replace(" ", "")) >= 9}


def _strip(lines, names):
    # Full uppercase labels at the edge of the frame only. Never return the
    # text, run fuzzy matches on dialogue, or match a substring of a sentence.
    matches = set()
    for line, confidence, y in lines:
        line = line.strip()
        if (confidence >= .90 and (0 <= y <= .20 or .66 <= y <= 1.)
                and line.isupper() and re.fullmatch(r"[A-ZА-ЯЁ0-9][A-ZА-ЯЁ0-9 :,'’\-.]{7,98}[A-ZА-ЯЁ0-9]", line)):
            key = names.get(_key(line))
            if key:
                matches.add(key)
    return next(iter(matches)) if len(matches) == 1 else None


def _aliases(art):
    path = POSTERS.with_name("aliases.jsonl")
    aliases, years = {}, {}
    if not path.is_file() or path.resolve() != path or path.stat().st_size > 1_000_000:
        return aliases, years
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        target = row["target_id"]
        if (target in art.posters and row["sha256"] == art.posters[target][1]
                and row["title"] == art.titles[target] and isinstance(row["original"], str)
                and len(row["original"]) <= 120):
            aliases[target] = row["original"]
            if type(row.get("year")) is int:
                years[target] = row["year"]
    return aliases, years


def _apple_vision():
    import objc
    import Vision
    from Foundation import NSData

    def read(data):
        with objc.autorelease_pool():
            image = NSData.dataWithBytes_length_(data, len(data))
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(image, {})
            request = Vision.VNRecognizeTextRequest.alloc().init()
            request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            request.setUsesLanguageCorrection_(False)
            request.setRecognitionLanguages_(["en-US", "ru-RU"])
            request.setMinimumTextHeight_(.01)
            ok, _ = handler.performRequests_error_([request], None)
            if not ok:
                return []
            lines = []
            for item in request.results() or ():
                box = item.boundingBox()
                if .20 < box.origin.y < .66:
                    continue
                candidates = item.topCandidates_(1)
                if candidates:
                    best = candidates[0]
                    lines.append((str(best.string()), float(best.confidence()), float(box.origin.y)))
            return lines
    return read


class TitleReader:
    def __init__(self, names, read, dated=None, strips=None):
        self.names = names
        self.read = read
        self.dated = dated or {}
        self.strips = strips or {}

    @classmethod
    def from_catalogue(cls, rows, aliases, years, read):
        dated = {}
        names = catalogue(rows, aliases, years=years, dated=dated)
        return cls(names, read, dated)

    @classmethod
    def optional(cls, search, clip, art):
        if sys.platform != "darwin" or not clip:
            return None
        try:
            read = _apple_vision()
        except (ImportError, OSError, AttributeError):
            return None
        try:
            aliases, years = _aliases(art)
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            aliases, years = {}, {}
        reader = cls.from_catalogue((search.hit(i, 0) for i in clip.first.values()), aliases, years, read)
        scenes = getattr(clip, "series_scenes", None)
        if scenes is not None:
            from scripts.series_titles import selection
            titles = getattr(scenes, "catalogue_titles", None) or selection()
            reader.strips = series_labels(reader.names, titles, set(scenes.keys))
        return reader if reader.names or reader.dated or reader.strips else None

    def match(self, frame):
        try:
            lines = list(self.read(frame))
            heading = _heading(lines, self.names, self.dated)
            label = self.strips and _strip(lines, self.strips)
            if heading and label and heading.key != label:
                return None
            return heading or (Heading(label, False, True) if label else None)
        except Exception:
            # Native OCR is optional. Do not log exceptions that might contain user text.
            return None
