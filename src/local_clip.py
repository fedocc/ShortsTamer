"""Private, local CLIP retrieval over multilingual plot windows and optional stills."""
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
import os
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.parse import urlsplit

from scripts.corpus_release import file_digest, read_rows
from scripts.download_models import TITLE_MODELS
from scripts.visual_sources import CINEMETA, DEFAULT, IMDB, TVMAZE, check_url, image_suffix
from .scene_context import CHARACTER_PROMPTS, OBJECT_PROMPTS, STREET_PROMPTS, preferred


PUBLIC_REFERENCES = Path(__file__).resolve().parents[1] / DEFAULT / "references.jsonl"
SAMPLE_IDS = ("tt0133093", "tt5218268", "tt0816692")


# Paired sets of broad descriptions for abstaining on weak suggestions.
# They are never added to the catalogue, title votes, or retrieval scores.
CINEMA_PROMPTS = (
    "a still from a feature film",
    "a scene with actors in a movie",
    "an animated movie scene",
    "a scene from a television series",
    "a scene from a science fiction movie",
    "a dramatic scene in a historical film",
    "a scene from a comedy show",
    "a shot from an action movie",
    "a dialogue between two characters in a film",
    "an actor wearing a costume on a film set",
    "a scene from a movie with subtitles",
    "a close-up of a movie character in a dramatic scene",
)
EVERYDAY_PROMPTS = (
    "a video tutorial showing how to make something",
    "a close-up of hands working on a craft project",
    "a cooking demonstration in a kitchen",
    "footage of animals in nature",
    "a video of someone playing a musical instrument at home",
    "a product review showing an object close up",
    "a recording of a sporting event",
    "a travel video showing a landscape",
    "a news report with a caption and a channel logo",
    "a person demonstrating a scientific experiment for an educational video",
    "a social media vlog in which someone talks to the camera",
    "a TV news clip with a headline over a video",
)

# Alternative descriptions for a weak winner supported by plot similarity
# alone. Compare prompt families within each encoder, never across encoders.
FICTION_PROMPTS = (
    "a scene from a movie",
    "a screenshot from a feature film",
    "a clip from a TV series",
    "a still from a science-fiction film",
    "a science fiction movie with special effects",
    "a dramatic scene from a movie",
    "a close-up of an actor playing a character",
    "a scene from an animated TV show",
    "a scene from a historical drama",
    "a film in which actors play fictional characters",
    "cinematic footage from an action movie",
    "a scene filmed for a comedy",
)
DOCUMENTARY_PROMPTS = (
    "a photo of an actual event",
    "real footage of an event from a live broadcast",
    "a TV news report with live footage",
    "footage from a science documentary",
    "a documentary about technology",
    "an educational video about science",
    "a person demonstrating an experiment",
    "a documentary about the natural world",
    "amateur footage of a live event",
    "a real life recording made with a smartphone",
    "a documentary about space exploration",
    "a live demonstration of machinery in action",
)


def reference_bytes(image, digest):
    if not image.is_file() or image.stat().st_size > 12_000_000:
        raise ValueError("Invalid local CLIP reference")
    raw = image.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Reference checksum changed")
    return raw


def public_reference(entry, hit, image, raw):
    """Only publish artwork in the catalogue builder's own directory and format."""
    target = entry["target_id"]
    if not IMDB.fullmatch(target) or not isinstance(entry.get("source_url"), str):
        return False
    try:
        host = urlsplit(check_url(entry["source_url"])).hostname
        suffix = image_suffix(raw)
    except ValueError:
        return False
    name = f"images/{target}-{entry['sha256'][:16]}.{suffix}"
    if entry["path"] != name or image != PUBLIC_REFERENCES.parent / name:
        return False
    source = entry.get("source"), entry.get("kind"), hit["target_scope"]
    if source == ("Cinemeta", "movie_backdrop", "movie"):
        return (host in {"images.metahub.space", "images2.metahub.space", "image.tmdb.org"}
                and entry.get("metadata_url") == f"{CINEMETA}/{target}.json")
    if source == ("TVmaze", "episode_still", "episode"):
        return (host == "static.tvmaze.com" and type(entry.get("tvmaze_id")) is int
                and entry.get("metadata_url") == f"{TVMAZE}/episodes/{entry['tvmaze_id']}"
                and entry.get("series_imdb_id") == hit.get("series_imdb_id"))
    return False


def norm(values):
    import numpy as np
    vectors = np.asarray(values, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths < 1e-8).any():
        raise ValueError("Invalid CLIP embeddings")
    return vectors / lengths


def session(path):
    import onnxruntime as rt
    options = rt.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return rt.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def projection(path):
    # Read just the pinned, uncompressed F32 projection. Never load a pickle.
    import numpy as np
    data = path.read_bytes()
    offset = 8 + int.from_bytes(data[:8], "little")
    if not 8 < offset < 65536 or len(data) != offset + 512 * 768 * 4:
        raise ValueError("Invalid projection size")
    info = json.loads(data[8:offset])["linear.weight"]
    if info != {"dtype": "F32", "shape": [512, 768], "data_offsets": [0, 1572864]}:
        raise ValueError("Invalid multilingual projection")
    return np.frombuffer(data, dtype="<f4", offset=offset).reshape(512, 768)


def plot_embeddings(search, root):
    yield from text_embeddings(search.texts(), root, search.lexical.size)


def text_embeddings(strings, root, total):
    import numpy as np
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")
    tok.enable_truncation(max_length=128)
    model = session(root / "text.onnx")
    weights = projection(root / "projection.safetensors")
    names = {field.name for field in model.get_inputs()}
    texts = iter(strings)
    count = 0
    while group := list(islice(texts, 32)):
        items = tok.encode_batch(group)
        mask = np.array([x.attention_mask for x in items], dtype=np.int64)
        fields = {"input_ids": np.array([x.ids for x in items], dtype=np.int64),
                  "attention_mask": mask, "token_type_ids": np.zeros_like(mask)}
        hidden = model.run(None, {k: fields[k] for k in names})[0]
        if hidden.shape != mask.shape + (768,):
            raise ValueError(f"Unexpected multilingual output: {hidden.shape}")
        pooled = np.einsum("ntd,nt->nd", hidden, mask.astype(np.float32)) / mask.sum(1, keepdims=True).clip(min=1)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            result = pooled.astype(np.float32) @ weights.T
        count += len(group)
        if count % 1024 == 0:
            print(f"CLIP: {count}/{total}", flush=True)
        yield norm(result)


def matrix(search, root, cache):
    import numpy as np
    key = sha256()
    key.update(f"clip-v1/{search.cache_key}/128/mean/normalized".encode())
    for name in ("text.onnx", "projection.safetensors", "tokenizer.json"):
        key.update(file_digest(root / name).encode())
    target = cache / f"clip-{key.hexdigest()}.npy"
    meta = target.with_suffix(".sha256")
    if target.is_file() and meta.is_file() and file_digest(target) == meta.read_text().strip():
        cached = np.load(target, mmap_mode="r", allow_pickle=False)
        if cached.shape == (search.lexical.size, 512) and cached.dtype == np.float32:
            return cached
    print("CLIP: building text index for the selected corpus", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache, delete=False) as handle:
        temp = Path(handle.name)
    try:
        index = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(search.lexical.size, 512))
        pos = 0
        for rows in plot_embeddings(search, root):
            index[pos:pos + len(rows)] = rows
            pos += len(rows)
        if pos != search.lexical.size:
            raise ValueError("Incomplete CLIP index")
        index.flush()
        del index
        os.replace(temp, target)
        meta.write_text(file_digest(target))
        return np.load(target, mmap_mode="r", allow_pickle=False)
    finally:
        temp.unlink(missing_ok=True)


def has_detail(image):
    """Reject blank frames, simple slates and stripes before they can vote."""
    from PIL import Image
    # Sample the original without interpolation, which would add artificial detail.
    gray = image.convert("L").resize((96, 96), Image.Resampling.NEAREST)
    if sum(sorted(gray.histogram(), reverse=True)[:3]) >= 0.99 * 96 * 96:
        return False
    # A test pattern can have high contrast but very few distinct lines.
    def repeated_lines(plane):
        raw = plane.tobytes()
        return len({raw[i:i+96] for i in range(0, len(raw), 96)}) <= 3
    return not (repeated_lines(gray) or repeated_lines(gray.transpose(Image.Transpose.TRANSPOSE)))


def copy_descriptor(source):
    """Whole image, never a centre crop. Keep absolute RGB and spatial detail."""
    import numpy as np
    from PIL import Image, ImageOps
    if min(source.size) < 48 or not has_detail(source):
        return None
    image = ImageOps.exif_transpose(source)
    small = image.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
    rgb = np.asarray(small, dtype=np.int16)
    if rgb.std(axis=(0, 1)).max() < 10:
        return None
    return image.width / image.height, rgb


def unique_copy(frame, descriptors):
    import numpy as np
    from PIL import Image
    with Image.open(BytesIO(frame), formats=["JPEG"]) as image:
        query = copy_descriptor(image)
    if query is None:
        return None
    ratio, rgb = query
    # Allow resize rounding and small JPEG errors. Reject a close runner-up.
    distances = sorted((np.abs(rgb - pixels).mean(), key)
                       for key, (aspect, pixels) in descriptors.items()
                       if abs(ratio / aspect - 1) <= .02)
    if not distances or distances[0][0] > 3:
        return None
    if len(distances) > 1 and distances[1][0] - distances[0][0] < 4:
        return None
    return distances[0][1]


def visual_leader(refs, corroborated=()):
    """Prefer a clear visual lead over a rank-only plot association.

    These thresholds are heuristics, not identification probabilities.
    A close runner-up should not trigger the promotion on generic scenery.
    """
    if not refs:
        return None
    best = max(refs, key=refs.get)
    second = max((value for group, value in refs.items() if group != best), default=0.)
    # A title embedding can support the nearest still, never select a title
    # on its own. Episode siblings share a title, not an episode label.
    if refs[best] >= .70 and (refs[best] - second >= .04 or best in corroborated):
        return best
    return None


def still_vote(refs):
    """Report one visual vote, retaining the score floor as a missing runner-up.

    A smaller absolute similarity needs twice the ordinary margin. This is
    evidence across frames only, never a change to the single-frame ranking.
    """
    if not refs:
        return None, False
    best = max(refs, key=refs.get)
    second = max((value for group, value in refs.items() if group != best), default=.56)
    gap = refs[best] - max(.56, second)
    if gap <= 0 or (refs[best] < .70 and gap < .08):
        return None, False
    return best, gap >= .04


def title_key(hits):
    """Match one catalogue work, abstaining on remakes and missing IDs."""
    keys = set()
    for hit in hits:
        if hit.get("series_imdb_id"):
            keys.add("series:" + hit["series_imdb_id"])
        elif hit.get("target_scope") == "movie" and hit.get("target_id"):
            keys.add("movie:" + hit["target_id"])
        else:
            return None
    return next(iter(keys)) if len(keys) == 1 else None


def clear_title_lead(scores):
    """Require a separated winner when using a title without a matching still."""
    import numpy as np
    if len(scores) < 2 or not np.isfinite(scores).all():
        return False
    second, best = np.partition(scores, -2)[-2:]
    return bool(best - second >= .02)


def _title_encoder(root, *, files=TITLE_MODELS, dimension=512):
    """Load the optional encoder only while preparing catalogue vectors."""
    for name, _, digest in files:
        path = root / name
        if not path.is_file() or file_digest(path) != digest:
            return None

    import numpy as np
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(root / "title_tokenizer.json"))
    end = "<|endoftext|>"
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id(end), pad_token=end)
    tokenizer.enable_truncation(max_length=77)
    model = session(root / "title.onnx")

    def encode(prompts):
        batches = []
        for start in range(0, len(prompts), 32):
            items = tokenizer.encode_batch(prompts[start:start + 32])
            ids = np.asarray([item.ids for item in items], dtype=np.int64)
            output, = model.run(["text_embeds"], {"input_ids": ids})
            if output.shape != (len(items), dimension):
                raise ValueError("Invalid CLIP title shape")
            batches.append(norm(output))
        return np.concatenate(batches)

    return encode


def title_pairs(root, titles, keys, years, *, encode=None):
    """Encode two catalogue prompts per work once. No media or network access."""
    if len(titles) < 2:
        return None
    encode = encode or _title_encoder(root)
    if encode is None:
        return None
    prompts = ["a scene from " + title for title in titles]
    for name, key, year in zip(titles, keys, years):
        # A series has many different episode years. Do not select one of them.
        if key and key.startswith("series:"):
            prompts.append("a frame from the TV series " + name)
        else:
            suffix = f" ({year})" if year else ""
            prompts.append("a frame from the movie " + name + suffix)
    return encode(prompts).reshape(2, len(titles), 512)


class ImageEncoder:
    """Image features shared by the search service and offline catalogue tools."""
    dimension = 512

    def __init__(self, root, *, dimension=512):
        import numpy as np
        self.dimension = dimension
        self.vision = session(root / "vision.onnx")
        self.output = next((o.name for o in self.vision.get_outputs() if o.name == "image_embeds"), None)
        if not self.output:
            raise ValueError("Expected CLIP image_embeds output")
        config = json.loads((root / "preprocess.json").read_text())
        self.mean = np.asarray(config["image_mean"], dtype=np.float32)
        self.std = np.asarray(config["image_std"], dtype=np.float32)

    def encode(self, data, *, query=False, padded=False):
        return self._encode(data, query=query, padded=padded, video=False)[0]

    def encode_video(self, data):
        """One large-model pass plus optional row limits in thousandths of the frame height."""
        return self._encode(data, query=False, padded=True, video=True)

    def _encode(self, data, *, query, padded, video):
        import numpy as np
        from PIL import Image, ImageOps
        limits = None
        with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("Image too large")
            if query and not has_detail(image):
                return None, None
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            if video:
                # Only the large gallery model uses this view. The small
                # model, OCR, poster-copy and episode checks keep the input.
                from .video_view import picture_band
                band = picture_band(rgb)
                if band is not None:
                    limits = [round(row * 1000 / rgb.height) for row in band]
                    rgb = rgb.crop((0, band[0], rgb.width, band[1]))
            # Keep the existing central crop for the plot and reference ranking.
            # A second view retains the edges of a portrait or a landscape image.
            if padded:
                crop = ImageOps.pad(rgb, (224, 224), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
            else:
                crop = ImageOps.fit(rgb, (224, 224), method=Image.Resampling.BICUBIC)
            pixels = (np.asarray(crop, dtype=np.float32) / 255. - self.mean) / self.std
        batch = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        values, = self.vision.run([self.output], {"pixel_values": batch})
        if values.shape != (1, self.dimension):
            raise ValueError("Invalid CLIP frame shape")
        return norm(values)[0], limits


class LocalClip(ImageEncoder):
    context_vectors = None
    documentary_vectors = None
    object_vectors = None
    street_vectors = None
    title_pairs = None
    gallery = None
    series_titles = None
    series_posters = None
    series_scenes = None
    episode_groups = frozenset()

    def __init__(self, search, folder, cache, references=None):
        import numpy as np
        self.search = search
        root = Path(folder)
        self.index = matrix(search, root, Path(cache))
        super().__init__(root)
        self.first = {}
        for pos in range(search.lexical.size):
            self.first.setdefault(search.lexical.group(pos), pos)
        self.ref_groups = []
        self.refs = None
        self.previews = {}
        self.image_samples = []
        self.memo = OrderedDict()
        if references is not None:
            self.read_references(Path(references))
        self.mode = "clip+references" if self.ref_groups else "clip+plots"
        self.title_vectors = None
        self.title_groups = []
        self.title_keys = []
        if self.ref_groups:
            titles, years = {}, {}
            for group in self.ref_groups:
                row = self.search.hit(self.first[group], 0)
                title = row.get("series_title") or row.get("title")
                if title:
                    titles.setdefault(title, set()).add(group)
                    years.setdefault(title, row.get("year"))
            if titles:
                self.title_groups = list(titles.values())
                self.title_keys = [title_key(self.search.hit(self.first[g], 0) for g in groups)
                                   for groups in self.title_groups]
                prompts = ("a scene from " + title for title in titles)
                self.title_vectors = np.concatenate(list(text_embeddings(prompts, root, len(titles))))

                # Use a separate batch to leave padding of the original title prompts unchanged.
                context = CINEMA_PROMPTS + EVERYDAY_PROMPTS
                self.context_vectors = np.concatenate(list(text_embeddings(context, root, len(context))))
                encode = _title_encoder(root) if len(titles) >= 2 else None
                if encode:
                    self.title_pairs = title_pairs(root, titles, self.title_keys, years.values(), encode=encode)
                    def paired(left, right):
                        prompts = left + right
                        multilingual = np.concatenate(list(text_embeddings(prompts, root, len(prompts))))
                        return np.stack((multilingual, encode(prompts))).reshape(2, 2, len(left), 512)
                    self.documentary_vectors = paired(FICTION_PROMPTS, DOCUMENTARY_PROMPTS)
                    self.object_vectors = paired(CHARACTER_PROMPTS, OBJECT_PROMPTS)
                    self.street_vectors = paired(FICTION_PROMPTS, STREET_PROMPTS)
                if Path(references).resolve() == PUBLIC_REFERENCES:
                    from .series_gallery import SeriesGallery
                    from .series_titles import SeriesTitles
                    from .series_posters import SeriesPosters
                    self.gallery = SeriesGallery.optional(self)
                    if encode:
                        self.series_titles = SeriesTitles.optional()
                        if self.series_titles is not None:
                            from .series_expansion import load
                            self.series_titles, self.series_posters, self.series_scenes = load(
                                self.series_titles, SeriesPosters.optional())

    def check_title(self, vector):
        """One secondary vote only if both prompts have the same unique winner."""
        import numpy as np
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            scores = self.title_pairs @ vector
        if not np.isfinite(scores).all():
            return {}
        index = int(scores[0].argmax())
        key = self.title_keys[index]
        if not key or any(row.argmax() != index or np.count_nonzero(row == row[index]) != 1
                          for row in scores):
            return {}
        hint = self.title_hint(self.title_groups[index])
        if not hint:
            return {}
        return {"key": key, "hint": hint, "clear": clear_title_lead(scores.mean(axis=0))}

    def prefers_everyday(self, vector, best_plot):
        """One weak negative vote, never an independent classification."""
        import numpy as np
        if self.context_vectors is None or self.title_vectors is None:
            return False
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            context = self.context_vectors @ vector
            titles = self.title_vectors @ vector
        if not np.isfinite(context).all() or not np.isfinite(titles).all():
            return False
        n = len(CINEMA_PROMPTS)
        other = context[n:].max()
        cinema = max(context[:n].max(), titles.max())
        return bool(other > best_plot and other - cinema >= .02)

    def prefers_documentary(self, vector):
        """One weak signal for uncorroborated plot guesses, never a veto on the ranking."""
        return preferred(self.documentary_vectors, vector, .005, .01)

    def title_hint(self, groups):
        """Return display data only for a public preview, never an episode guess."""
        for group in sorted(groups, key=self.first.get):
            hit = self.search.hit(self.first[group], 0)
            if hit["target_id"] not in self.previews:
                continue
            hint = {"title": hit.get("series_title") or hit["title"], "target_id": hit["target_id"]}
            if hit.get("series_imdb_id"):
                hint["series_imdb_id"] = hit["series_imdb_id"]
            elif hit.get("year"):
                hint["year"] = hit["year"]
            return hint
        return None

    def read_references(self, path):
        import numpy as np
        from PIL import Image
        if not path.is_file():
            raise ValueError("Missing visual reference manifest")
        idx = {}
        for group, pos in self.first.items():
            tid = self.search.hit(pos, 0)["target_id"]
            idx.setdefault(tid, []).append(group)
        public = path.resolve() == PUBLIC_REFERENCES
        self.episode_groups = set()
        self.episode_copies = {}
        vectors, titles = [], {}
        for entry in read_rows(path):
            groups = idx.get(entry["target_id"], [])
            if len(groups) != 1:
                continue
            image = (path.parent / entry["path"]).resolve()
            if not image.is_relative_to(path.parent.resolve()):
                raise ValueError("Invalid local CLIP reference")
            raw = reference_bytes(image, entry["sha256"])
            vectors.append(self.encode(raw))
            self.ref_groups.append(groups[0])
            hit = self.search.hit(self.first[groups[0]], 0)
            if hit.get("series_imdb_id") or hit.get("target_scope") == "episode":
                self.episode_groups.add(groups[0])
                with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as source:
                    descriptor = copy_descriptor(source)
                if descriptor is not None:
                    self.episode_copies[groups[0]] = descriptor
            if public:
                if public_reference(entry, hit, image, raw):
                    target = entry["target_id"]
                    self.previews[target] = image, entry["sha256"]
                    titles[target] = hit.get("series_title") or hit.get("title") or target
        if vectors:
            self.refs = np.stack(vectors)
        order = dict.fromkeys((*SAMPLE_IDS, *titles))
        self.image_samples = [{"target_id": tid, "title": titles[tid]} for tid in order if tid in titles][:3]

    def preview(self, target):
        # Never construct a filesystem path from a request, or serve a changed file.
        if target not in self.previews:
            return None
        image, digest = self.previews[target]
        try:
            if image.resolve() != image:
                return None
            raw = reference_bytes(image, digest)
            if image.suffix == ".jpg":
                return raw
            from PIL import Image, ImageOps
            with Image.open(BytesIO(raw), formats=["PNG", "WEBP"]) as source:
                result = BytesIO()
                ImageOps.exif_transpose(source).convert("RGB").save(result, "JPEG", quality=90)
                return result.getvalue()
        except (OSError, ValueError, RuntimeError):
            return None

    def cached(self, data):
        key = sha256(data).digest()
        now = monotonic()
        while self.memo and next(iter(self.memo.values()))[0] < now:
            self.memo.popitem(last=False)
        if key not in self.memo:
            self.memo[key] = (now + 45, self.encode(data, query=True))
            if len(self.memo) > 24:
                self.memo.popitem(last=False)
        return self.memo[key][1]

    def top(self, frames, k=25):
        import numpy as np
        usable = [v for image in frames if (v := self.cached(image)) is not None]
        if not usable:
            return []
        vectors = np.stack(usable)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            scores = self.index @ vectors.T
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite CLIP score")
        quality = .65 * scores.mean(axis=1) + .35 * scores.max(axis=1)
        ranked = {}
        for pos in np.argsort(-quality, kind="stable"):
            ranked.setdefault(self.search.lexical.group(int(pos)), int(pos))
            if len(ranked) == k:
                break
        first_plots = tuple(ranked)[:3]
        refs = {}
        if self.refs is not None:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                cross = self.refs @ vectors.T
            if not np.isfinite(cross).all():
                raise ValueError("Non-finite reference score")
            for g, row in zip(self.ref_groups, cross):
                # Similarity is a retrieval signal, never a confidence percentage.
                sim = .55 * float(row.max()) + .45 * float(row.mean())
                if sim > .56:
                    refs[g] = max(refs.get(g, 0.), sim)
        strengths = {g: 1. / (4 + r) for r, g in enumerate(ranked, 1)}
        for g, sim in refs.items():
            strengths[g] = strengths.get(g, 0.) + (sim - .56) * .85
            ranked.setdefault(g, self.first[g])
        # Keep near-identical stills above generic plot associations. The
        # heuristic does not imply a calibrated probability of identification.
        corroborated = ()
        title_index = None
        if refs and self.title_vectors is not None:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                support = (self.title_vectors @ vectors.T).mean(axis=1)
            if np.isfinite(support).all():
                title_index = int(support.argmax())
                corroborated = self.title_groups[title_index]
        leader = visual_leader(refs, corroborated)

        duplicates = {g for g, sim in refs.items() if sim >= .88}
        # A familiar character or set can look nearly identical in another
        # episode. Verify the whole image before disclosing episode metadata.
        if self.episode_groups.intersection(duplicates):
            copies = {unique_copy(frame, self.episode_copies) for frame in frames}
            duplicates.difference_update(g for g in self.episode_groups if copies != {g})

        def order(g):
            return (-refs[g] if g in duplicates else 0., g != leader, -strengths[g], g)
        hits = [self.search.hit(ranked[g], strengths[g]) | {
                    "reference": g in refs, "near_duplicate": g in duplicates}
                for g in sorted(ranked, key=order)[:k]]
        # Only expose evidence about a single frame. No state shared across tabs.
        # Title-only votes cannot identify an episode or create a card alone.
        if hits and len(frames) == 1 and not hits[0]["near_duplicate"]:
            if self.prefers_everyday(vectors[0], quality.max()):
                hits[0]["nonfilm_hint"] = True
            if self.prefers_documentary(vectors[0]):
                hits[0]["documentary_hint"] = True
            if preferred(self.object_vectors, vectors[0], .02, .02):
                hits[0]["object_hint"] = True
            if preferred(self.street_vectors, vectors[0], .015, .015):
                hits[0]["street_hint"] = True
            if self.gallery is not None:
                series = self.gallery.vote(vectors[0])
                if series:
                    hits[0]["series_vote"] = series
            if self.series_titles is not None:
                covers = self.series_posters
                check = self.series_titles.vote(vectors[0], include_partial=covers is not None)
                if check:
                    if covers and covers.hint(check["key"]):
                        if covers.supports(check["key"], self.encode(frames[0], padded=True)):
                            check["poster"] = True
                    if not check.get("partial"):
                        hits[0]["series_check"] = check
                    elif check.get("poster"):
                        hits[0]["series_caution"] = check["key"]
            if self.title_pairs is not None:
                hits[0]["title_check"] = self.check_title(vectors[0])
        if hits and len(frames) == 1 and refs:
            # One frame, one nearest public still. It may be displaced by
            # text-rank fusion, or belong to a sibling episode of the same show.
            nearest, clear = still_vote(refs)
            if nearest is not None:
                still = self.search.hit(self.first[nearest], 0)
                if still["target_id"] in self.previews:
                    hits[0]["still_vote"] = title_key([still])
                    if clear:
                        hits[0]["clear_still"] = True
        if hits and len(frames) == 1 and title_index is not None:
            key = self.title_keys[title_index]
            if key and np.count_nonzero(support == support[title_index]) == 1:
                hits[0]["title_vote"] = key
                hits[0]["title_hint"] = self.title_hint(corroborated)
                if hits[0]["title_hint"] and any(refs.get(g, 0.) >= .70 for g in corroborated):
                    hits[0]["title_reference"] = True
                if any(g in corroborated for g in first_plots):
                    hits[0]["title_in_plots"] = True
                    if (first_plots[0] in corroborated and title_key([hits[0]]) == key
                            and clear_title_lead(support)):
                        hits[0]["title_plot_agree"] = True
                if leader in corroborated and title_key([hits[0]]) == key:
                    hits[0]["title_still_agree"] = True
        return hits


def combine(text_hits, image_hits, limit=3):
    """Weighted reciprocal ranks group both retrieval paths by work and scope."""
    table = {}
    for branch, weight, rows in (("text", 1., text_hits), ("clip", .45, image_hits)):
        seen = set()
        for rank, row in enumerate(rows, 1):
            key = row["target_scope"], row["target_id"]
            if key in seen:
                continue
            seen.add(key)
            item = table.setdefault(key, dict(row, via=[], fusion=0.))
            item["via"].append(branch)
            # Plot-to-image evidence is weaker than a spoken query. Only a
            # close reference match may outweigh the first lexical result.
            # With no text to fuse, preserve the visual model's ranking.
            boost = weight
            if text_hits and branch == "clip":
                boost = 1.2 if row.get("near_duplicate") else .8 if row.get("reference") else weight
            item["fusion"] += boost / (1 + rank)
            for flag in ("reference", "near_duplicate"):
                if row.get(flag):
                    item[flag] = True
    return sorted(table.values(), key=lambda row: -row["fusion"])[:limit]
