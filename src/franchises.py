"""Optional, identity-checked media franchise labels. Never cast a vote."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re


MANIFEST = Path(__file__).resolve().parents[1] / "data/manifests/franchises-v1.json"
DIGEST = "72c33aff8e1327df996853c045255ed5b9a44e74526e11a6e84361b6f23e04a8"


def parse(data):
    rows = json.loads(data)
    if rows["source"] != "https://www.wikidata.org/" or rows["license"] != "CC0-1.0":
        raise ValueError("Unexpected source")
    result = {}
    for kind, imdb, title, source, prop, target, name, translation in rows["rows"]:
        key = f"{kind}:{imdb}"
        if (kind not in ("movie", "series") or not re.fullmatch(r"tt[0-9]{7,12}", imdb)
                or not all(re.fullmatch(r"Q[1-9][0-9]*", item) for item in (source, target))
                or source == target or key in result or not title or title.casefold() == name.casefold()
                or prop not in ("P179", "P8345") or prop == "P179" and
                (kind != "movie" or not re.match(re.escape(name) + r"[: -]", title, re.I))
                or not all(re.fullmatch(r"[\w &(),.:\-«»×]{2,96}", text)
                           for text in (name, translation or name))):
            raise ValueError("Invalid franchise link")
        result[key] = (title, translation or name)
    return result


@lru_cache(maxsize=1)
def labels():
    try:
        data = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() == DIGEST:
            return parse(data)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return {}


def attach(info):
    """Verify the exact pictured target and title before adding a broader label."""
    key = info["key"]
    row = labels().get(key)
    hint = info.get("hint")
    if not row or not hint or row[0] != hint.get("title"):
        return
    if key.startswith("series:") and hint.get("series_imdb_id") != hint.get("target_id"):
        return
    if hint.get("target_id") == key.split(":")[1]:
        info["franchise"] = row[1]
