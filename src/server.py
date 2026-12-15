import argparse
from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from collections import OrderedDict
import json
import re
import sqlite3
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from time import monotonic

from .cli import CORPUS, ROOT
from .cover_art import CoverArt, THUMB, EXTRA_THUMB
from .franchises import attach as attach_franchise
from .search import KINDS


WEB_ROOT = Path(__file__).with_name("web")
# This describes the running server, even if a newer extension is on disk.
SERVER_VERSION = "0.8.0"
ASSETS = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
          "/app.js": ("app.js", "text/javascript")}
ASSETS.update({"/lab": ("lab.html", "text/html"), "/lab.css": ("lab.css", "text/css"),
               "/lab.js": ("lab.js", "text/javascript"), "/sample.mp4": ("sample.mp4", "video/mp4")})
ASSETS.update({"/results": ("results.html", "text/html"), "/results.css": ("results.css", "text/css"),
               "/results.js": ("results.js", "text/javascript")})
RETRIEVAL_ASSETS = {"/quality": ("quality.html", "text/html"),
                    "/quality.css": ("quality.css", "text/css"),
                    "/quality.js": ("quality.js", "text/javascript")}
ASSETS.update(RETRIEVAL_ASSETS)
SAMPLE = ROOT / "artifacts/sample.mp4"
MOVIE_EXAMPLES = {"/example-a.webm": "a", "/example-b.webm": "b"}
PREVIEW = re.compile(r"/preview/(tt[0-9]{7,12})\.jpg")
AUDIO_LIMIT = 4 * 1024 * 1024
FRAME_LIMIT = 200 * 1024
FRAME_COUNT = 3
GALLERY_FRAME_COUNT = 12
FRAME_BASE64_LIMIT = 4 * ((FRAME_LIMIT + 2) // 3)
JSON_LIMIT = 64 * 1024 + FRAME_COUNT * FRAME_BASE64_LIMIT
VIDEO_KEY = re.compile(r"[a-z][a-z0-9_-]{0,20}:[!-~]+", re.IGNORECASE | re.ASCII)
EXTENSION_ORIGIN = re.compile(r"chrome-extension://[a-p]{32}")
SCAN_MARKER = re.compile(rb"\xff+[\x01-\xcf\xd8-\xfe]")
DIRECT_LINK = re.compile(r"https://(?:www\.)?(?:imdb\.com/title/tt[0-9]{7,12}|kinopoisk\.ru/(?:film|series)/[1-9][0-9]{0,13})/?")
HIT_FIELDS = ("title", "year", "target_id", "target_scope", "imdb_url", "series_title", "series_imdb_id",
              "season", "episode", "source_url", "subtitle_interval_ms", "record_type",
              "language", "document_id", "origin")


def is_jpeg(image):
    if not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9"):
        return False
    offset = 2
    markers = set()
    while offset < len(image) and image[offset] == 255:
        while offset < len(image) and image[offset] == 255:
            offset += 1
        if offset >= len(image):
            return False
        marker = image[offset]
        offset += 1
        if marker == 217:
            return 218 in markers and offset == len(image)
        if marker not in (192, 193, 194, 196, 218, 219, 221, 254) and not 224 <= marker <= 239:
            return False
        size = int.from_bytes(image[offset:offset + 2], "big")
        end = offset + size
        if size < 2 or end > len(image):
            return False
        if marker in (192, 193, 194):
            if size < 11 or markers.intersection((192, 193, 194)):
                return False
            height = int.from_bytes(image[offset + 3:offset + 5], "big")
            width = int.from_bytes(image[offset + 5:offset + 7], "big")
            components = image[offset + 7]
            if image[offset + 2] != 8 or not 1 <= components <= 4 or size != 8 + 3 * components:
                return False
            if not (1 <= width <= 4096 and 1 <= height <= 4096 and width * height <= 4_194_304):
                return False
        if marker == 218:
            if not markers.intersection((192, 193, 194)) or not {196, 219}.issubset(markers) or size < 8:
                return False
            components = image[offset + 2]
            if not 1 <= components <= 4 or size != 6 + 2 * components:
                return False
            following = SCAN_MARKER.search(image, end)
            if following is None or following.start() == end:
                return False
            end = following.start()
        markers.add(marker)
        offset = end
    return False


def frame_offsets(times, count):
    if (not isinstance(times, list) or len(times) != count or not 1 <= count <= GALLERY_FRAME_COUNT
            or any(type(t) is not int or not 0 <= t <= 12000 for t in times)
            or any(b <= a for a, b in zip(times, times[1:]))):
        raise RequestError(400, "Expected increasing local frame timestamps in the first 12 seconds")
    return [(t - times[0])/1000 for t in times]


def decode_frames(values, *, limit=FRAME_COUNT, unique=True):
    if not isinstance(values, list) or len(values) > limit:
        raise RequestError(400, f"Expected up to {limit} JPEG frames")
    images = []
    for value in values:
        if not isinstance(value, str) or not value.isascii() or not value or len(value) % 4:
            raise RequestError(400, "Frame must be a base64 JPEG")
        if len(value) > FRAME_BASE64_LIMIT:
            raise RequestError(413, "JPEG frame is too large")
        try:
            image = b64decode(value, validate=True)
        except Base64Error as error:
            raise RequestError(400, "Invalid base64 frame") from error
        if len(image) > FRAME_LIMIT:
            raise RequestError(413, "JPEG frame is too large")
        if b64encode(image).decode("ascii") != value or not is_jpeg(image):
            raise RequestError(400, "Frame must be a base64 JPEG")
        if not unique or image not in images:
            images.append(image)
    return images


def decode_timed_frames(values, times):
    """Drop exact duplicate JPEGs with their own timestamps, retaining the original time gaps."""
    images = decode_frames(values, limit=GALLERY_FRAME_COUNT, unique=False)
    offsets = frame_offsets(times, len(images))
    first = {}
    for frame, offset in zip(images, offsets, strict=True):
        first.setdefault(frame, offset)
    return list(first), list(first.values())


def public_match(match):
    if not isinstance(match, dict):
        return None
    title, year, url = match.get("title"), match.get("year"), match.get("url")
    if not isinstance(title, str) or not title.strip() or not isinstance(url, str) or not DIRECT_LINK.fullmatch(url):
        return None
    year = int(year) if re.fullmatch(r"[0-9]{4}", str(year)) else None
    return {"title": title.strip()[:160], "year": year, "url": url}


def text_match(query, hits):
    """Use a conservative rule on the displayed top three. No probability is implied."""
    from .visual import choose_match

    match = public_match(choose_match(hits[:3], {}, query=query))
    return match if match and hits and match["url"] == hits[0].get("imdb_url") else None


class Backend:
    def __init__(self, corpus, database, cache_dir, encoder=None, whisper=None, corpus_mode=None,
                 reranker=None, device="cpu", batch_size=128, enable_vision=False, local_clip=None, references=None):
        from .cache import open_dense, open_search
        from .visual import Vision

        self.instance = token_urlsafe(12)
        if reranker and not encoder:
            raise ValueError("--reranker requires --encoder")
        self.search = open_search(corpus, database, KINDS, cache_dir)
        self.scene_index = None
        self.article_model = None
        self.cascade = None
        self.translator = None
        self.movie_pictures = None
        self.trailer_gallery = None
        self.demo_clips = {}
        self.demo_stills = []
        self.samples = self._examples()
        self.corpus_mode = corpus_mode or (
            "project" if self.search.release_id.startswith("shortstamer-corpus-") else "pilot"
        )
        self.dense = None
        self.whisper = None
        self.reranker = None
        self.ranking = "bm25"
        if encoder:
            self.dense = open_dense(self.search, str(encoder), cache_dir, device=device, batch_size=batch_size)
            self.ranking = "hybrid"
        if reranker:
            from .models import load_reranker

            self.reranker = load_reranker(str(reranker), device=device)
            self.ranking = "final"
        self.local_clip = None
        if local_clip:
            from .local_clip import LocalClip
            self.local_clip = LocalClip(self.search, local_clip, cache_dir, references)
        self.cover_art = CoverArt(self.search, self.local_clip)
        from .frame_titles import TitleReader
        self.frame_titles = TitleReader.optional(self.search, self.local_clip, self.cover_art)
        if whisper:
            try:
                from faster_whisper import WhisperModel
            except ImportError as error:
                raise ValueError("--whisper requires faster-whisper") from error
            self.whisper = WhisperModel(str(whisper), device="cpu", compute_type="int8",
                                        local_files_only=True, cpu_threads=4)
        self.search_lock = Lock()
        self.audio_lock = Lock()
        self.vision = Vision.from_environment() if enable_vision else None
        if enable_vision and not self.vision:
            raise ValueError("--enable-vision requires GOOGLE_VISION_API_KEY")
        self.vision_lock = Lock()
        self.cache_lock = Lock()
        self.evidence = OrderedDict()

    def _examples(self):
        # Excerpts are for checking the interface only. Skip other windows of the same work.
        seen, examples = set(), []
        for position in range(min(self.search.lexical.size, 10_000)):
            group = self.search.lexical.group(position)
            if group in seen:
                continue
            text = " ".join(self.search.hit(position, 0)["text"].split())
            quote = " ".join(text.split()[:10])[:102].strip()
            if len(quote) >= 12 and quote not in examples:
                seen.add(group)
                examples.append(quote)
                if len(examples) == 3:
                    break
        return examples

    def enable_scene_search(self, checkpoint):
        from .scene_rank import HYBRIDS, MovieIndex
        from scripts.defense_data import RELEASE, STRIDE
        if self.search.release_id != RELEASE or checkpoint.get("release_id") != RELEASE:
            raise ValueError("This scene model requires the matching CMU release")
        name = checkpoint.get("selected")
        if name not in HYBRIDS or self.dense is None or (name == "cross" and self.reranker is None):
            raise ValueError("Missing or unavailable scene model")
        if self.local_clip is not None or self.vision is not None:
            raise ValueError("Use the CMU title index for local media with the scene model")
        self.scene_index = MovieIndex(self.search, self.dense, STRIDE)
        self.scene_models = checkpoint["models"]
        self.ranking = name
        self._scene_examples()

    def enable_articles(self, checkpoint, *, all_features=False):
        from hashlib import sha256
        from scripts.defense_data import RELEASE
        from scripts.movie_index import open_movies
        from .movie_rank import CANDIDATES
        is_third = checkpoint.get("version") == 3
        if is_third:
            from .third_rank import OPTIONS as CANDIDATES
        if (self.search.release_id != RELEASE or checkpoint.get("release_id") != RELEASE
                or checkpoint.get("selected") not in CANDIDATES or self.local_clip or self.vision):
            raise ValueError("Invalid movie checkpoint or incompatible search backend")
        if is_third and checkpoint["selected"] == "half_bge" and not all_features:
            from scripts.movie_index import open_selected
            index = open_selected()
        elif is_third:
            from scripts.third_study import open_third
            index, _ = open_third()
        else:
            index, _ = open_movies()
        if sha256("\n".join(index.ids).encode()).hexdigest() != checkpoint["movie_order_sha256"]:
            raise ValueError("Movie catalog order differs from the training snapshot")
        self.scene_index = index
        from .window_baseline import WindowBaseline
        self.window_baseline = WindowBaseline(self.search, index.ids)
        self.article_model = checkpoint
        from .movie_translate import RussianQuery
        self.translator = RussianQuery()
        self.ranking = checkpoint["selected"]
        self._scene_examples()

    def enable_cascade(self, *, wide=True, dialogue_index=None):
        from .retrieval.catalog import open_catalog
        from .retrieval.cascade import Cascade
        from .retrieval.dialogue import DEFAULT, DialogueIndex
        from .retrieval.episodes import Episodes
        from .retrieval.lambdamart import LambdaMART
        from .retrieval.spoken import SpokenRanker

        if not self.article_model or self.ranking != "half_bge":
            raise ValueError("V4 requires the V3 BGE catalog")
        catalog = open_catalog(self.scene_index, wide)
        source = dialogue_index or DEFAULT
        local = None
        try:
            model = LambdaMART.load(catalog)
            if dialogue_index or source.exists():
                local = DialogueIndex(source)
            episodes = Episodes.open(self.scene_index.encoder)
            spoken = SpokenRanker.load(local) if local else None
            self.cascade = Cascade(catalog, model, self.translator, local, episodes, spoken)
        except Exception:
            catalog.close()
            if local:
                local.close()
            raise
        self.ranking = "LambdaMART"

    def _scene_examples(self):
        self.corpus_mode = "cmu"
        self.samples = [
            "Человек каждый день просыпается в одном и том же дне. Он приехал в город, чтобы снять репортаж про сурка.",
            "A boy is left alone at home for Christmas and sets traps for two burglars.",
            "Огромная акула нападает на отдыхающих. Шериф просит закрыть пляжи, но мэр боится потерять туристов.",
        ]

    def enable_movie_pictures(self, root, cache):
        from .movie_media import MoviePictures
        if self.scene_index is None:
            raise ValueError("A CMU scene model is required for the movie title index")
        self.movie_pictures = MoviePictures(self.scene_index.ids, root=root, cache=cache)
        if self.article_model:
            from scripts.gallery_index import load
            from scripts.movie_art import attach
            self.trailer_gallery, _ = load()
            attach(self.cover_art, self.movie_pictures.records)
            if self.trailer_gallery:
                from scripts.demo_clip import prepare
                self.demo_clips = prepare()
                self.demo_stills = [
                    dict(target_id=key, title=self.movie_pictures.names[key][0])
                    for key in ("wiki:57585", "wiki:74577", "wiki:76310")
                    if key in self.trailer_gallery.ids and self.cover_art.thumbnail(key)
                ]

    def movie_results(self, text, frames, *, offsets=None, dialogue="", refine=False, series_id=None,
                      manual=False):
        from .movie_media import blend, corroborated
        started = monotonic()
        with self.search_lock:
            features = self.movie_pictures.encode(frames)
            visual = self.movie_pictures.match(features)
            gallery = getattr(self, "trailer_gallery", None)
            match = gallery.search(features, offsets) if gallery is not None and offsets is not None else None
            found = []
            cascade = getattr(self, "cascade", None)
            diagnostics = {}
            if cascade and text.strip():
                result = cascade.search(text, dialogue=dialogue, refine=refine, series_id=series_id)
                found = result.hits
                diagnostics["retrieval"] = result.diagnostics
            elif text.strip() and getattr(self, "article_model", None):
                from .movie_translate import expanded_live
                found, _, _, _ = expanded_live(self.scene_index, text, self.article_model, self.translator, limit=10)
            elif text.strip():
                ranks, _ = self.scene_index.rank(text, self.scene_models, only=self.ranking,
                                                 reranker=self.reranker if self.ranking == "cross" else None)
                found = ranks[self.ranking]
            hits = {hit["target_id"]: hit for hit in found}
            if match and match.verified:
                ordered = match.verified
            elif cascade:
                # A generic CLIP neighbour is not proof of a movie, particularly on a blank frame.
                suggestions = match.order[:1] if match and match.score >= .80 and match.margin >= .05 else []
                # For a manually uploaded still show the same optional title
                # suggestions as V3. Never promote them in the live panel.
                fallback = visual[:3] if manual and len(frames) == 1 and not hits else []
                ordered = list(dict.fromkeys([*list(hits)[:2], *suggestions, *hits, *fallback]))[:3]
            elif getattr(self, "article_model", None):
                # The V1 equal-weight fusion lost top-three hits. Keep the text leader
                # first unless a sequence of reference images supports a repeat.
                suggestions = match.order[:1] if match and match.score >= .80 and match.margin >= .05 else []
                ordered = list(dict.fromkeys([*list(hits)[:2], *suggestions, *visual[:3]]))[:3]
            else:
                ordered = blend(list(hits), visual, 3)
            results = []
            for key in ordered:
                hit = {} if key in hits and cascade else self.movie_pictures.describe(key)
                if key in hits:
                    hit.update(self._public_hit(hits[key], "dialogue", "episode_evidence", "initial_rank"))
                    hit["via"] = ["text", "clip"] if key in visual else ["text"]
                if match and key == match.order[0] and (match.verified or (match.score >= .80 and match.margin >= .05)):
                    hit["via"] = [s for s in hit["via"] if s != "clip"] + ["reference"]
                if self.cover_art.thumbnail(key) is not None:
                    hit["thumbnail"] = True
                results.append(hit)
        return dict(hits=results, match=None, corpus_mode="cmu", ranking=self.ranking,
                    search_ms=round((monotonic()-started)*1000, 2),
                    local_visual=dict(frames=len(frames), indexed=len(self.movie_pictures.names),
                                      reference_movies=len(gallery.ids) if gallery else 0,
                                      verified=bool(match and match.verified),
                                      support=match.support if match else 0,
                                      same_leader=bool(corroborated(list(hits), visual))),
                    branches={"visual": visual[:3], "text": list(hits)[:3]}, **diagnostics)

    def scene_results(self, text, *, dialogue="", refine=False, compare=True, series_id=None):
        start = monotonic()
        with self.search_lock:
            if getattr(self, "cascade", None):
                result = self.cascade.search(text, dialogue=dialogue, refine=refine, compare=compare,
                                             series_id=series_id)

                def render(rows):
                    return [self._public_hit(row, "dialogue", "episode_evidence", "initial_rank") for row in rows[:3]]

                return dict(hits=render(result.hits), match=None, corpus_mode=self.corpus_mode,
                            ranking=self.ranking, articles=True, translation=result.translation,
                            search_ms=round((monotonic()-start)*1000, 2), parts=result.parts,
                            comparison={k: render(rows) for k, rows in result.comparison.items()},
                            retrieval=result.diagnostics)
            if getattr(self, "article_model", None):
                from .movie_translate import expanded_live
                hits, alternatives, parts, translation = expanded_live(
                    self.scene_index, text, self.article_model, self.translator)
                alternatives["windows"] = self.window_baseline.hits(translation or text)
                return {"hits": [self._public_hit(h, "fusion") for h in hits], "match": None,
                        "corpus_mode": self.corpus_mode, "ranking": self.ranking, "articles": True,
                        "translation": translation,
                        "search_ms": round((monotonic() - start) * 1000, 2), "parts": parts,
                        "comparison": {k: [self._public_hit(h, "fusion") for h in rows]
                                       for k, rows in alternatives.items()}}
            runs, ev = self.scene_index.rank(text, self.scene_models, only=self.ranking,
                                             reranker=self.reranker, limit=3)
            elapsed = (monotonic() - start) * 1000
            from .scene_rank import top
            comparison = {}
            for name, j, mode in (("bm25", 0, "lexical"), ("dense", 2, "neural")):
                indices = top(ev.values[:, j], 3, positive=(j == 0))
                rows = [(g, ev.values[g, j]) for g in indices]
                comparison[name] = self.scene_index.resolve(ev, rows, mode=mode, limit=3)

        def display(hits):
            result = []
            for hit in hits:
                public = self._public_hit(hit)
                if public.get("year") and not 1880 <= public["year"] <= 2013:
                    public.pop("year")
                result.append(public)
            return result

        return {"hits": display(runs[self.ranking]), "match": None, "corpus_mode": self.corpus_mode,
                "ranking": self.ranking, "search_ms": round(elapsed, 2), "parts": ev.parts,
                "comparison": {k: display(hits) for k, hits in comparison.items()}}

    def health(self):
        cards = len(self.cover_art)
        extras = getattr(self.cover_art, "extras", {})
        cascade = getattr(self, "cascade", None)
        return {**(cascade.status() if cascade else {}),
                "status": "ok", "audio": self.whisper is not None, "corpus_mode": self.corpus_mode,
                "server_version": "0.11.0" if cascade else SERVER_VERSION,
                "release_id": self.search.release_id, "documents": self.search.lexical.size,
                "movie_count": len(self.scene_index.ids) if getattr(self, "scene_index", None) else None,
                "article_version": 4 if cascade else (getattr(self, "article_model", None) or {}).get("version"),
                "article_sections": len(self.scene_index.vectors) if getattr(self, "article_model", None) else 0,
                "ranking": self.ranking, "samples": self.samples,
                "cache": {"lexical": self.search.cache_hit, "dense": self.dense.cache_hit if self.dense else None},
                "local_clip": self.local_clip is not None or getattr(self, "movie_pictures", None) is not None,
                "movie_pictures": getattr(self, "movie_pictures", None) is not None,
                "reference_movies": len(self.trailer_gallery.ids) if getattr(self, "trailer_gallery", None) else 0,
                "local_title_check": getattr(self.local_clip, "title_pairs", None) is not None,
                "local_ocr": self.frame_titles is not None,
                "series_reference_count": getattr(getattr(self.local_clip, "gallery", None), "count", 0),
                "series_title_count": len(getattr(getattr(self.local_clip, "series_titles", None), "keys", ())),
                "series_poster_count": len(getattr(self.cover_art, "show_posters", {})),
                "series_scene_count": getattr(getattr(self.local_clip, "series_scenes", None), "count", 0),
                "series_scene_shows": len(getattr(getattr(self.local_clip, "series_scenes", None), "keys", ())),
                "film_poster_count": len(getattr(getattr(self.cover_art, "films", None), "cover_ids", ())),
                "film_background_count": len(getattr(getattr(self.cover_art, "films", None), "scene_ids", ())),
                "film_name_count": len(getattr(getattr(self.cover_art, "films", None), "title_ids", ())),
                "reference_count": len(self.local_clip.ref_groups) if self.local_clip else 0,
                "thumbnail_count": cards,
                "gallery_count": len(extras),
                "photo_count": cards + sum(len(pictures) for pictures in extras.values()),
                "movie_pair": callable(getattr(getattr(self.cover_art, "films", None), "compare", None)),
                "poster_copy_count": getattr(self.cover_art, "poster_copy_count", 0),
                "image_samples": self.local_clip.image_samples if self.local_clip else getattr(self, "demo_stills", []),
                "video_examples": sorted(getattr(self, "demo_clips", {})),
                "sample": SAMPLE.is_file() and self.corpus_mode != "cmu",
                "visual": self.vision is not None, "instance": self.instance}

    def cached(self, video_key):
        with self.cache_lock:
            entry = self.evidence.get(video_key)
            if entry is None:
                return None
            expires, evidence = entry
            if monotonic() >= expires:
                del self.evidence[video_key]
                return None
            self.evidence.move_to_end(video_key)
            return evidence

    def visual_evidence(self, frames, video_key):
        if not self.vision:
            return {}, "disabled" if frames else "no_frames"
        cached = self.cached(video_key) if video_key else None
        if cached is not None:
            return cached, "cached"
        if not frames:
            return {}, "no_frames"
        if not self.vision_lock.acquire(blocking=False):
            return {}, "busy"
        try:
            if video_key:
                cached = self.cached(video_key)
                if cached is not None:
                    return cached, "cached"
            try:
                evidence = self.vision.lookup(frames)
            except (OSError, ValueError):
                return {}, "error"
            if video_key:
                with self.cache_lock:
                    self.evidence[video_key] = (monotonic() + 300, evidence)
                    if len(self.evidence) > 128:
                        self.evidence.popitem(last=False)
            return evidence, "complete"
        finally:
            self.vision_lock.release()

    def text_hits(self, text):
        if not text:
            return []
        with self.search_lock:
            if self.dense is None:
                return self.search.bm25(text, 3)
            return self.search.compare(text, 3, self.dense, 512, self.reranker)[self.ranking]

    def _show_art(self, series):
        posters = getattr(self.local_clip, "series_posters", None)
        if (series and posters and series in self.cover_art.show_posters
                and self.cover_art.thumbnail(series) is not None):
            hint = posters.hint("series:" + series)
            if hint and hint.get("target_id") == series and hint.get("series_imdb_id") == series:
                return hint
        return None

    def _title_art(self, key, hint):
        # A series title can come from the first episode in the pilot.
        # Prefer the verified show poster and gallery over that episode.
        series = hint.get("series_imdb_id")
        if series and key == "series:" + series:
            art = self._show_art(series)
            if art and art.get("title") == hint.get("title"):
                return art
        return hint

    def _public_hit(self, hit, *extra):
        fields = {key: hit[key] for key in (*HIT_FIELDS, *extra) if key in hit}
        clue = fields.get("dialogue", {})
        possible = clue.get("possible_episode") and not clue.get("source_ambiguous")
        numbered = hit.get("target_scope") == "episode" and (
            clue.get("verified") or possible or fields.get("episode_evidence", {}).get("specific"))
        if possible and not clue.get("verified"):
            fields.pop("subtitle_interval_ms", None)
        if getattr(self, "cascade", None) and hit.get("series_title") and not numbered:
            # Use show-level metadata on every client, including the original media page.
            for key in ("season", "episode", "year", "imdb_url", "subtitle_interval_ms"):
                fields.pop(key, None)
            fields.update(title=hit["series_title"], target_scope="series")
        if self.cover_art.thumbnail(hit["target_id"]) is not None:
            fields["thumbnail"] = True
            if hint := self._show_art(hit.get("series_imdb_id")):
                fields["series_art"] = hint
        snippet = " ".join(hit["text"].split())
        fields["text"] = snippet[:359] + "…" if len(snippet) > 360 else snippet
        return fields

    def find(self, text, frames=(), video_key=None):
        from .visual import choose_match

        if getattr(self, "scene_index", None):
            if not text or frames or video_key:
                raise RequestError(400, "CMU live comparison requires a text-only query")
            return self.scene_results(text)

        start = monotonic()
        hits = self.text_hits(text)
        elapsed = (monotonic() - start) * 1000
        evidence, status = self.visual_evidence(frames, video_key)
        visual_hits = self.search.title_hits(evidence.get("titles", ()))
        match = (public_match(choose_match([*visual_hits, *hits], evidence, query=text))
                 if evidence else text_match(text, hits))
        frames_used = evidence.get("frames", 0)
        result = [self._public_hit(hit) for hit in hits]
        return {"hits": result, "match": match, "corpus_mode": self.corpus_mode,
                "ranking": self.ranking, "search_ms": round(elapsed, 2),
                "visual": {"available": self.vision is not None, "status": status,
                           "frames": frames_used if type(frames_used) is int and 0 <= frames_used <= FRAME_COUNT else 0,
                           "sources": len({page["domain"] for page in evidence.get("pages", ())})}}

    def find_local(self, text, frames, *, video=False):
        """Strictly local pathway. No remote vision provider or shared visual cache."""
        from .local_clip import combine
        start = monotonic()
        with self.search_lock:
            try:
                visual = self.local_clip.top(frames)
                poster = (self.cover_art.match_poster(frames)
                          if visual and getattr(self.cover_art, "poster_copy_count", 0) else None)
            except (OSError, ValueError, SyntaxError) as error:
                raise RequestError(422, "Could not read the local JPEG frames") from error
            poster_id = None
            if poster is not None:
                copy = self.search.hit(poster, 0)
                poster_id = copy["target_id"]
                visual = [dict(copy, reference=True, near_duplicate=True),
                          *(row for row in visual if row["target_id"] != poster_id)]
            scenes = getattr(self.local_clip, "series_scenes", None)
            films = getattr(self.cover_art, "films", None)
            scene = None
            scene_title = None
            scene_context = None
            movie = None
            movie_pair = None
            picture_band = None
            scene_evaluated = False
            if (scenes is not None and video and not text and len(frames) == 1
                    and visual and not visual[0].get("near_duplicate")):
                # The optional larger encoder is only for a single video frame.
                # It never reranks the regular one-shot search or a poster copy.
                small = self.local_clip.cached(frames[0])
                if small is not None:
                    if films is None and not hasattr(scenes, "assess"):
                        scene = scenes.check(frames[0], small)
                    else:
                        # Share the two forward passes across both galleries.
                        large, picture_band = scenes.encoder.encode_video(frames[0])
                        if hasattr(scenes, "compare"):
                            scene, scene_title, scene_context = scenes.compare(large, small)
                        elif hasattr(scenes, "assess"):
                            scene, scene_title = scenes.assess(large, small)
                        else:
                            scene = scenes.vote(large, small)
                        if films is not None:
                            if hasattr(films, "compare") and hasattr(scenes, "titles"):
                                movie, movie_pair = films.compare(large, small, series_titles=scenes.titles)
                            elif hasattr(films, "compare"):
                                movie, movie_pair = films.compare(large, small)
                            else:
                                movie = films.vote(large, small)
                    scene_evaluated = True
            lexical = []
            if text:
                if self.dense is None:
                    lexical = self.search.bm25(text, 20)
                else:
                    lexical = self.search.compare(text, 20, self.dense, 512, self.reranker)[self.ranking]
            top = combine(lexical, visual)
        output = []
        for hit in top:
            fields = self._public_hit(hit, "via", "reference")
            if not text and len(frames) == 1 and not output and not poster_id:
                # Distinguish an abstention from a server without this model.
                if scene_evaluated and not hit.get("near_duplicate"):
                    fields["scene_evaluated"] = True
                    if picture_band is not None:
                        fields["picture_band"] = picture_band
                    for field, key in (("scene_title", scene_title), ("scene_context", scene_context)):
                        if (isinstance(key, str) and re.fullmatch(r"series:tt[0-9]{7,12}", key)
                                and key in scenes.keys and key[7:] in self.cover_art.show_posters):
                            fields[field] = key
                    for field, info, keys in (
                            ("movie_check", movie, ("clear", "named", "supported", "visual")),
                            ("movie_pair", movie_pair, ("strong", "clear", "supported"))):
                        if info and (hint := self.cover_art.film_hint(info["key"])):
                            if info["key"] != "movie:" + hint["target_id"]:
                                continue
                            flags = {k: info.get(k) is True for k in keys}
                            if field == "movie_pair":
                                if info.get("ahead") is True:
                                    flags.update(ahead=True, separated=info.get("separated") is True)
                                family = info.get("family")
                                if isinstance(family, str) and (base := self.cover_art.film_hint(family)):
                                    if family == "movie:" + base["target_id"]:
                                        flags.update(family=family, base=base)
                            fields[field] = dict(key=info["key"], hint=hint, **flags)
                            attach_franchise(fields[field])
                for signal in ("still_vote", "clear_still", "title_vote", "title_still_agree",
                               "title_in_plots", "title_plot_agree", "nonfilm_hint", "documentary_hint",
                               "object_hint", "street_hint", "series_vote", "series_caution", "title_reference"):
                    if hit.get(signal):
                        fields[signal] = hit[signal]
                for signal, check in (("series_check", hit.get("series_check")), ("scene_check", scene)):
                    if not check or hit.get("near_duplicate"):
                        continue
                    key = check["key"]
                    public = {"key": key, "clear": check.get("clear") is True}
                    posters = getattr(self.local_clip, "series_posters", None)
                    hint = posters.hint(key) if posters else None
                    if (hint and hint["target_id"] in self.cover_art.show_posters
                            and self.cover_art.thumbnail(hint["target_id"]) is not None):
                        public["hint"] = hint
                        if signal == "series_check" and check.get("poster") is True:
                            public["poster"] = True
                        if signal == "scene_check":
                            public.update({k: check.get(k) is True for k in ("named", "supported", "visual")})
                            attach_franchise(public)
                    if signal == "series_check" or "hint" in public:
                        fields[signal] = public
                hint = hit.get("title_hint")
                if hint and hint["target_id"] in self.local_clip.previews:
                    fields["title_hint"] = self._title_art(hit.get("title_vote"), hint)
                if "title_check" in hit and not hit.get("near_duplicate"):
                    # Empty means the second model abstained. Older servers omit this key.
                    check = hit["title_check"]
                    public = check.get("hint", {}).get("target_id") in self.local_clip.previews
                    fields["title_check"] = (
                        dict(check, hint=self._title_art(check.get("key"), check["hint"])) if public else {})
                if video and self.frame_titles and not hit.get("near_duplicate"):
                    printed = self.frame_titles.match(frames[0])
                    if printed and getattr(printed, "strip", False):
                        fields["series_strip"] = printed.key
                    elif printed:
                        fields["printed_title"] = printed.key
                        if printed.with_year:
                            fields["printed_with_year"] = True
            if hit.get("near_duplicate"):
                fields["near_duplicate"] = True
            if hit["target_id"] == poster_id:
                fields["poster_copy"] = True
            if hit["target_id"] in self.local_clip.previews:
                fields["preview"] = True
            output.append(fields)
        return {"hits": output, "match": None, "corpus_mode": self.corpus_mode,
                "ranking": self.ranking if text else "clip",
                "search_ms": round((monotonic() - start) * 1000, 2),
                "local_visual": {"frames": len(frames), "indexed": len(self.local_clip.first),
                                 "mode": self.local_clip.mode, "references": len(self.local_clip.ref_groups)}}

    def transcribe(self, audio):
        from .local_audio import transcribe
        with self.audio_lock:
            return transcribe(self.whisper, audio)


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Handler(BaseHTTPRequestHandler):
    origin = None

    def setup(self):
        self.request.settimeout(15)
        super().setup()

    def log_message(self, format, *args):
        pass

    def reply(self, status, data=None):
        mime = "application/json"
        if isinstance(data, bytes):
            body = data
            mime = ("video/webm" if self.path in MOVIE_EXAMPLES else
                    ASSETS[self.path][1] if self.path in ASSETS else "image/jpeg")
        else:
            body = b"" if data is None else json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        if self.origin:
            self.send_header("Access-Control-Allow-Origin", self.origin)
            self.send_header("Vary", "Origin")
        if status == 200 and isinstance(data, bytes) and getattr(self, "photo_count", 0):
            self.send_header("X-ShortsTamer-Photos", str(self.photo_count))
            self.send_header("Access-Control-Expose-Headers", "X-ShortsTamer-Photos")
        if status == 204:
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-ShortsTamer")
            if self.origin and self.headers.get("Access-Control-Request-Private-Network") == "true":
                self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; "
                         "connect-src 'self'; media-src 'self' blob:; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        if body:
            self.send_header("Content-Type", mime if mime.startswith(("video/", "image/")) else f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def check_origin(self):
        origin = self.headers.get_all("Origin", [])
        port = self.server.server_port
        if self.headers.get_all("Host", []) not in ([f"127.0.0.1:{port}"], [f"localhost:{port}"]):
            raise RequestError(403, "Host must be the local server")
        if origin and origin != ["http://" + self.headers["Host"]]:
            if len(origin) != 1 or not EXTENSION_ORIGIN.fullmatch(origin[0]):
                raise RequestError(403, "Origin is not allowed")
            self.origin = origin[0]

    def body(self, limit):
        sizes = self.headers.get_all("Content-Length", [])
        if self.headers.get_all("Transfer-Encoding") or len(sizes) > 1:
            raise RequestError(400, "Invalid request framing")
        if not sizes:
            raise RequestError(411, "Content-Length is required")
        if not re.fullmatch(r"[0-9]{1,10}", sizes[0]) or int(sizes[0]) == 0:
            raise RequestError(400, "Invalid Content-Length")
        size = int(sizes[0])
        if size > limit:
            raise RequestError(413, "Request body is too large")
        data = self.rfile.read(size)
        if len(data) != size:
            raise RequestError(400, "Incomplete request body")
        return data

    def dispatch(self):
        self.photo_count = 0
        self.check_origin()
        if self.command == "OPTIONS" and self.path in ("/health", "/search", "/transcribe"):
            return 204, None
        if self.command == "GET" and self.path in ASSETS:
            if self.path == "/sample.mp4":
                if not SAMPLE.is_file():
                    raise RequestError(404, "Sample unavailable")
                return 200, SAMPLE.read_bytes()
            assets = Path(__file__).parent / "retrieval"
            if self.path in RETRIEVAL_ASSETS:
                return 200, (assets / RETRIEVAL_ASSETS[self.path][0]).read_bytes()
            if getattr(self.server.backend, "cascade", None):
                if self.path == "/app.js":
                    return 200, (assets / "web.js").read_bytes()
                if self.path == "/app.css":
                    return 200, (WEB_ROOT / "app.css").read_bytes() + b"\n" + (assets / "web.css").read_bytes()
            return 200, (WEB_ROOT / ASSETS[self.path][0]).read_bytes()
        backend = self.server.backend
        if self.command == "GET" and self.path in MOVIE_EXAMPLES:
            data = getattr(backend, "demo_clips", {}).get(MOVIE_EXAMPLES[self.path])
            if not data:
                raise RequestError(404, "Example unavailable")
            return 200, data
        if self.command == "GET" and self.path == "/health":
            return 200, backend.health()
        if self.command == "GET" and self.path in ("/results.json", "/quality.json"):
            if self.path == "/quality.json":
                from scripts.quality_page import payload
            else:
                from scripts.results_page import payload
            try:
                return 200, payload()
            except (OSError, KeyError, TypeError, ValueError) as error:
                raise RequestError(503, "Published results unavailable") from error
        if self.command == "GET" and (match := THUMB.fullmatch(self.path) or EXTRA_THUMB.fullmatch(self.path)):
            number = int(match[2]) if match.re is EXTRA_THUMB else 1
            pictures = backend.cover_art.photos(match[1])
            if number > len(pictures):
                raise RequestError(404, "Thumbnail unavailable")
            self.photo_count = len(pictures)
            return 200, pictures[number - 1]
        if self.command == "GET" and (match := PREVIEW.fullmatch(self.path)):
            data = backend.local_clip.preview(match[1]) if backend.local_clip else None
            if data is None:
                raise RequestError(404, "Preview unavailable")
            return 200, data
        if self.command != "POST" or self.path not in ("/search", "/transcribe"):
            raise RequestError(404, "Endpoint not found")
        if self.headers.get_all("X-ShortsTamer", []) != ["1"]:
            raise RequestError(403, "X-ShortsTamer: 1 is required")
        media = self.headers.get_content_type()
        if self.path == "/search":
            if media != "application/json":
                raise RequestError(415, "Content-Type must be application/json")
            try:
                local_gallery = getattr(backend, "trailer_gallery", None) is not None
                limit = 64 * 1024 + GALLERY_FRAME_COUNT * FRAME_BASE64_LIMIT if local_gallery else JSON_LIMIT
                data = json.loads(self.body(limit))
            except (UnicodeError, ValueError) as error:
                raise RequestError(400, "Invalid JSON") from error
            if not isinstance(data, dict):
                raise RequestError(400, "Expected a search object")
            text = data.get("text", "")
            source = data.get("source", "")
            video_key = data.get("videoKey")
            if not isinstance(text, str) or len(text) > 16_000 or not isinstance(source, str):
                raise RequestError(400, "Invalid search text or source")
            if video_key is not None and (not isinstance(video_key, str) or len(video_key) > 128
                                          or not VIDEO_KEY.fullmatch(video_key)):
                raise RequestError(400, "Invalid videoKey")
            options = {}
            cascade = getattr(backend, "cascade", None)
            if "dialogue" in data or "refine" in data:
                dialogue, refine = data.get("dialogue"), data.get("refine", False)
                if (not cascade or not isinstance(dialogue, str) or not dialogue.strip() or len(dialogue) > 500
                        or not text.strip().endswith(dialogue) or type(refine) is not bool):
                    raise RequestError(400, "Invalid dialogue context")
                options = {"dialogue": dialogue, "refine": refine}
            if "seriesId" in data:
                key = data["seriesId"]
                if not cascade or not isinstance(key, str) or not re.fullmatch(r"tt[0-9]{7,12}", key):
                    raise RequestError(400, "Invalid series ID")
                options["series_id"] = key
            if "localFrames" in data:
                if data.get("localConsent") is not True:
                    raise RequestError(403, "Confirm local frame processing")
                if "frames" in data or video_key is not None:
                    raise RequestError(400, "Local and external frames must not be mixed")
                if "frameTimesMs" in data and not local_gallery:
                    raise RequestError(400, "Frame positions require the local gallery")
                timed = "frameTimesMs" in data and local_gallery
                if timed:
                    images, offsets = decode_timed_frames(data["localFrames"], data["frameTimesMs"])
                else:
                    images = decode_frames(data["localFrames"])
                if not images:
                    raise RequestError(400, "Expected local JPEG frames")
                if getattr(backend, "movie_pictures", None) is not None:
                    if cascade and source == "manual":
                        options["manual"] = True
                    if timed:
                        return 200, backend.movie_results(text.strip(), images, offsets=offsets, **options)
                    return 200, backend.movie_results(text.strip(), images, **options)
                if backend.local_clip is None:
                    raise RequestError(503, "Local CLIP is disabled")
                return 200, backend.find_local(text.strip(), images, video=source == "video")
            frames = decode_frames(data.get("frames", []))
            if frames and data.get("frameConsent") is not True:
                raise RequestError(403, "Explicit consent is required for frame search")
            text = text.strip()
            if not text and not frames and not video_key:
                raise RequestError(400, "Expected text, frames, or a cached video")
            if cascade and not frames and not video_key:
                return 200, backend.scene_results(text, compare=source in ("", "manual"), **options)
            return 200, backend.find(text, frames, video_key)
        if backend.whisper is None:
            raise RequestError(503, "Local audio transcription is disabled")
        if media not in ("application/octet-stream", "audio/webm"):
            raise RequestError(415, "Expected application/octet-stream or audio/webm")
        data = self.body(AUDIO_LIMIT)
        try:
            return 200, backend.transcribe(data)
        except (OSError, RuntimeError, ValueError) as error:
            raise RequestError(422, "Could not transcribe the audio") from error

    def handle_api(self):
        try:
            status, data = self.dispatch()
        except RequestError as error:
            status, data = error.status, {"error": str(error)}
        except TimeoutError:
            status, data = 408, {"error": "Request timed out"}
        except Exception:
            status, data = 500, {"error": "Local server error"}
        self.reply(status, data)

    do_GET = handle_api
    do_OPTIONS = handle_api
    do_POST = handle_api


class Server(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, port, backend):
        self.backend = backend
        super().__init__(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description="Serve ShortsTamer search on 127.0.0.1")
    parser.add_argument("--port", type=int, default=7340)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--corpus-mode", choices=("pilot", "project"))
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--scene-model", type=Path, help="Frozen, dev-selected CMU ranker")
    scene.add_argument("--movie-model", type=Path, help="Frozen E5 + Wikipedia ranker")
    parser.add_argument("--movie-pictures", type=Path, help="Optional CLIP movie title index for CMU")
    parser.add_argument("--cascade", action="store_true", help="V4 retrieval and LambdaMART")
    parser.add_argument("--core-only", action="store_true", help="Use only the original article catalog")
    parser.add_argument("--dialogue-index", type=Path, help="Local all-layer subtitle index")
    parser.add_argument("--require-demo", action="store_true", help="Require all local V3 demo examples")
    parser.add_argument("--encoder", type=Path, help="directory of a local sentence encoder")
    parser.add_argument("--reranker", type=Path, help="directory of a local cross encoder")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "artifacts" / "index-cache")
    parser.add_argument("--enable-vision", action="store_true", help="allow explicitly requested Google Vision lookups")
    parser.add_argument("--local-clip", type=Path, help="directory of local CLIP weights")
    parser.add_argument("--references", type=Path, help="optional visual reference JSONL")
    parser.add_argument("--whisper", type=Path, help="directory of a local faster-whisper model")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not (args.corpus / "manifest.json").is_file():
        parser.error(f"Corpus manifest not found in {args.corpus}. Set --corpus to the release directory.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.reranker and not args.encoder:
        parser.error("--reranker requires --encoder")
    if args.cascade and not args.movie_model:
        parser.error("--cascade requires --movie-model")
    if (args.dialogue_index or args.core_only) and not args.cascade:
        parser.error("Use --cascade for dialogue search or --core-only")
    if args.references and not args.local_clip:
        parser.error("--references requires --local-clip")
    if args.movie_pictures and (not (args.scene_model or args.movie_model) or args.local_clip or args.enable_vision):
        parser.error("--movie-pictures requires a local-only CMU model")
    for model in (args.encoder, args.reranker, args.whisper, args.local_clip):
        if model and not model.is_dir():
            parser.error(f"Local model directory not found: {model}")
    try:
        with closing(sqlite3.connect("", check_same_thread=False)) as database:
            backend = Backend(args.corpus, database, args.cache_dir, args.encoder, args.whisper, args.corpus_mode,
                              args.reranker, args.device, args.batch_size, args.enable_vision,
                              args.local_clip, args.references)
            if args.scene_model:
                backend.enable_scene_search(json.loads(args.scene_model.read_text(encoding="utf-8")))
            if args.movie_model:
                backend.enable_articles(json.loads(args.movie_model.read_text(encoding="utf-8")))
            if args.cascade:
                backend.enable_cascade(wide=not args.core_only, dialogue_index=args.dialogue_index)
            if args.movie_pictures:
                backend.enable_movie_pictures(args.movie_pictures, args.cache_dir)
            if args.require_demo:
                from scripts.open_demo import demo_ready
                if not demo_ready(backend.health()):
                    parser.error("Incomplete demo. Rebuild with python3 run.py --demo or start without examples "
                                 "using python3 run.py --live --media")
            try:
                with Server(args.port, backend) as server:
                    print(f"ShortsTamer: http://127.0.0.1:{args.port} ({backend.corpus_mode}, {backend.ranking})", flush=True)
                    server.serve_forever()
            finally:
                if backend.cascade:
                    backend.cascade.close()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
