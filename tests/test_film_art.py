"""Movie identity, catalogue checks, model isolation and failure modes."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

from scripts import film_art as source
from scripts import check_film_art as benchmark
from scripts import fit_film_pair as fitting
from src.film_art import FilmArt, evidence, numbered_families, poster_title_pair, title_context

try:
    import numpy as np
except ImportError:
    np = None

try:
    from PIL import Image
except ImportError:
    Image = None


class FilmManifestTests(TestCase):
    def test_only_unique_recent_direct_sequels_can_supply_a_family_example(self):
        names = {"a": ("Northern Road", 1999), "b": ("Northern Road II", 2003),
                 "c": ("Northern Road 3", 2006), "d": ("Northern Road 2", 1965),
                 "e": ("Sunny", 1940), "f": ("Sunny II", 2021),
                 "g": ("Southern Road", 1988), "h": ("Southern Road 2", 1998)}
        self.assertEqual(numbered_families(names, set(names)),
                         {frozenset("ab"): "a", frozenset("gh"): "g"})
        self.assertEqual(numbered_families(names, set(names) - {"a","h"}), {})

    def test_pair_metrics_never_replace_a_vote_or_count_a_frame_twice(self):
        counts = benchmark.pair_counts()
        correct = dict(key="movie:gold", strong=True, clear=True)
        wrong = dict(key="movie:other", strong=True, clear=False)
        for original, pair in ((wrong, correct), (None, correct), (None, wrong),
                               (None, dict(correct, strong=False, clear=False)), (None, None)):
            benchmark.record_pair(counts, "gold", original, pair)
        self.assertEqual(counts["any"], dict(correct=3, wrong=1, abstained=1))
        self.assertEqual(counts["strong"], dict(correct=2, wrong=1, abstained=2))
        self.assertEqual(counts["clear"], dict(correct=2, wrong=0, abstained=3))
        self.assertEqual(counts["original_else_clear"], dict(correct=1, wrong=1, abstained=3))

    def test_development_reads_only_the_requested_split_and_holds_shows_together(self):
        movie = SimpleNamespace(target="known")
        outside = SimpleNamespace(target="other")
        rows = [("series:comedy", dict(split=k, n=i))
                for i, k in enumerate(("ref", "dev", "test", "dev", "outside"))]
        with (patch.object(fitting, "subsets", return_value={"dev": [movie], "outside": [outside]}) as split,
              patch.object(source, "obtain", return_value=b"movie") as read,
              patch.object(fitting.series_scenes, "catalogue", return_value=rows),
              patch.object(fitting.series_gallery, "read_verified", return_value=b"show") as verified):
            samples = list(fitting.development("index"))
        self.assertEqual(split.call_args.args[-1], "dev")
        self.assertTrue(all(call.args[-1] is True for call in read.call_args_list))
        self.assertEqual([call.args[-1]["n"] for call in verified.call_args_list], [1, 3])
        self.assertEqual(samples, [("known", "dev", b"movie"), ("other", "outside", b"movie"),
                                   ("comedy", "tv", b"show"), ("comedy", "tv", b"show")])
        self.assertEqual(len({fitting.fold(key) for key, group, _ in samples if group == "tv"}), 1)

    def test_locked_movie_pairs_separate_from_outside_controls(self):
        rows = source.catalogue()
        names, covers, scenes = source.layout(rows, [])
        self.assertEqual((len(names), len(covers), len(scenes)), (1105, 344, 338))
        self.assertEqual(Counter(p.split for p in scenes), {"dev": 211, "test": 127})
        outside = {p.target for p in rows if p.split == "outside"}
        self.assertEqual(len(outside), 47)
        self.assertTrue(outside.isdisjoint(p.target for p in covers + scenes))
        self.assertEqual(len(set(p.digest for p in rows)), len(rows))
        for p in rows:
            self.assertTrue(p.url.startswith("https://images.metahub.space/"))
            self.assertTrue(p.url.endswith("/" + p.target + "/img"))

    def test_ownership_extension_year_and_hash(self):
        names = {"tt0000001": ("Movie", 1982)}
        row = ["tt0000001", 1982, "test", "1"*64 + ".jpg", "2"*64 + ".webp"]
        self.assertEqual(len(source.validate([row], names)), 2)
        with self.assertRaises(ValueError):
            source.validate([row, row], names)
        for position, invalid in ((0, "tt0000002"), (0, "../tt0000001"), (1, 1981),
                                  (1, 1982.), (2, "outside"), (2, "poster"), (2, "ref"),
                                  (3, None), (3, "a"*64 + ".svg"), (3, "../x.jpg"),
                                  (3, "2"*64 + ".jpg"), (4, "1"*64 + ".jpg")):
            changed = row.copy()
            changed[position] = invalid
            with self.assertRaises(ValueError):
                source.validate([changed], names)

    def test_heldout_and_development_samples_do_not_overlap_posters_or_wiki_aliases(self):
        rows = source.catalogue()
        labels, covers, _ = source.layout(rows, [])
        art = SimpleNamespace(originals={p.target: labels[p.target][0] for p in covers},
                              cover_ids=[p.target for p in covers], wiki={})
        dev = benchmark.subsets(art, rows, "dev")
        test = benchmark.subsets(art, rows, "test")
        self.assertEqual(len(test["test"]), 127)
        self.assertEqual(len(test["outside"]), 12)
        self.assertTrue(set(dev["dev"] + dev["outside"]).isdisjoint(test["test"] + test["outside"]))
        art.originals["ruwiki-train:1"] = labels[test["outside"][0].target][0]
        self.assertEqual(len(benchmark.subsets(art, rows, "test")["outside"]), 11)
        art.wiki["ruwiki-train:1"] = test["test"][0].digest
        with self.assertRaises(ValueError):
            benchmark.subsets(art, rows, "test")

    @skipIf(Image is None, "Install Pillow for the image checks")
    def test_verified_jpeg_missing_corrupt_symlink_or_wrong_aspect_never_fetch_offline(self):
        io = BytesIO()
        Image.new("RGB", (110, 150)).save(io, "JPEG")
        raw = io.getvalue()
        row = source.Picture("tt0000001", "poster", sha256(raw).hexdigest(), "jpg", "test")
        with TemporaryDirectory() as tmp, patch.object(source.Client, "read", side_effect=AssertionError):
            root = Path(tmp).resolve()
            client = source.Client(root)
            path = row.path(root)
            with self.assertRaises(ValueError):
                source.obtain(client, row, True, root)
            path.parent.mkdir()
            path.write_bytes(raw + b"bad")
            with self.assertRaises(ValueError):
                source.obtain(client, row, False, root)
            path.write_bytes(raw)
            self.assertEqual(source.obtain(client, row, True, root), raw)
            with self.assertRaises(ValueError):
                source.verify(raw, row._replace(kind="background"))
            with self.assertRaises(ValueError):
                source.verify(raw, row._replace(extension="webp"))
            link = root / "link"
            link.symlink_to(root, target_is_directory=True)
            with self.assertRaises(ValueError):
                source.obtain(client, row, False, link)


@skipIf(np is None, "Install numpy for the film gallery tests")
class MovieEvidenceTests(TestCase):
    def test_a_film_must_lead_the_full_series_list_or_match_two_related_titles(self):
        names, shows = np.array([.30, .265, .22, .17]), np.array([.232, .241])
        family = {frozenset("ab"): "a"}
        def find(key="a", scores=names, rivals=shows, groups=None):
            return title_context(key, scores, rivals, "abcd", groups or {})
        self.assertEqual(find(), dict(ahead=True, separated=True))
        self.assertEqual(find(rivals=shows+.035), dict(ahead=True, separated=False))
        self.assertEqual(find(rivals=shows+.08), {})
        self.assertEqual(find("b"), {})
        self.assertEqual(find("a", groups=family), dict(family="movie:a"))
        self.assertEqual(find("b", groups=family), dict(family="movie:a"))
        self.assertEqual(find("c", groups=family), {})
        self.assertEqual(find("b", rivals=shows+.01, groups=family), {})
        for bad in [names[:-1], np.array([.26, .26, .26, .17]), names*np.nan]:
            self.assertEqual(find(scores=bad), {})
        self.assertEqual(find(rivals=shows*np.nan), {})

    def test_training_uses_all_names_before_reordering_and_has_no_backdrop_channel(self):
        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(4, 1280)).astype("f")
        cover = np.arange(6)
        titles = rng.normal(size=(10, 1280)).astype("f")
        index = SimpleNamespace(blocks=[((np.zeros(768), titles[cover, :768]),
                                         (np.zeros(512), titles[cover, 768:]))],
                                titles=titles, title_positions=cover[::-1])
        result = fitting.features(index, vectors)
        self.assertEqual(result.shape, (4, 6, 4))
        expected = np.einsum("ij,kj->ik", vectors[:, :768], titles[:, :768], dtype=np.float64)
        expected = (expected - expected.mean(axis=1, keepdims=True)) / expected.std(axis=1, keepdims=True)
        np.testing.assert_allclose(result[:, :, 2], expected[:, cover[::-1]], atol=1e-5)
        index.blocks.append(object())
        np.testing.assert_array_equal(result, fitting.features(index, vectors))
        index.titles = np.zeros_like(titles)
        with self.assertRaises(ValueError):
            fitting.features(index, vectors)

    def test_poster_and_name_scores_match_by_id_and_require_distinct_winners(self):
        ids = tuple(f"tt{i:07d}" for i in range(120))
        order = np.arange(len(ids))[::-1]
        # Title rows are deliberately in a different order from covers.
        covers = np.linspace(.18, .07, len(ids))
        covers[4] = .66
        names = covers[::-1] + .02
        def find(a=covers, b=covers, x=names, y=names, allowed=set(ids)):
            return poster_title_pair((a, b), (x, y), ids, order, allowed)
        expected = dict(key='movie:'+ids[4], strong=True, clear=True, supported=True)
        self.assertEqual(find(), expected)
        self.assertEqual(find(a=covers*1.1-.12, b=covers*.7, x=names*.8), expected)
        self.assertIsNone(find(allowed=set(ids)-{ids[4]}))
        self.assertIsNone(find(x=names[::-1]))
        for bad in [np.ones_like(names), names*np.nan, names[:-1]]:
            self.assertIsNone(find(a=bad))
            self.assertIsNone(find(b=bad))
            self.assertIsNone(find(x=bad))
        self.assertIsNone(find(y=names*np.nan))
        self.assertIsNone(find(y=names[:-1]))
        twin = covers.copy()
        twin[3] = covers[4]
        self.assertIsNone(find(a=twin, b=twin, x=twin[::-1]))
        self.assertIsNone(find(a=twin, b=twin))
        # A second model cannot confirm a tie or a rank below ten.
        result = find(b=covers[::-1], y=covers)
        self.assertTrue(result['strong'])
        self.assertFalse(result['supported'])
        # Titles without any poster still compete in the full name ranking.
        more = np.r_[names, [.8, .83, .91]]
        self.assertIsNone(find(x=more, y=more))

    def test_a_poster_or_a_title_alone_cannot_win_the_joint_comparison(self):
        ids = tuple(f"tt{i:07d}" for i in range(100))
        order = np.arange(len(ids))
        plain = np.linspace(.15, .12, len(ids))
        high, other = plain.copy(), plain.copy()
        high[16], other[41] = .91, .94
        for cover, title in ((plain, plain), (high, plain), (plain, high), (other, high)):
            self.assertIsNone(poster_title_pair((cover, cover), (title, title), ids, order, set(ids)))
        # A tied top title is not counted even if the poster dominates.
        title = high.copy()
        title[18] = high[16]
        self.assertIsNone(poster_title_pair((high, high), (title, title), ids, order, set(ids)))

    def test_visual_and_title_paths_require_independent_support(self):
        ids = tuple(f"tt{i:07d}" for i in range(12))
        low = np.linspace(.09, .215, 12)
        def first(x):
            v = low.copy()
            v[0] = x
            return v
        poster = (first(.43), first(.28))
        back = (first(.39), first(.30))
        title = (first(.29), first(.34))
        def find(p=poster, b=back, t=title, allowed=ids):
            return evidence(p, b, t, ids, ids, ids, set(allowed))
        self.assertEqual(find(), dict(key="movie:tt0000000", clear=True, named=True,
                                      supported=True, visual=True))
        # A poster and the broad name must still be independently consistent.
        self.assertTrue(find(b=(low, low))["named"])
        self.assertTrue(find(t=(low, low))["visual"])
        self.assertIsNone(find(p=(low, low), b=(low, low)))
        self.assertIsNone(find(b=(low, low), t=(low, low)))
        self.assertIsNone(find(allowed=ids[1:]))
        self.assertIsNone(find(t=(low, low), p=(poster[0], low)))
        self.assertIsNone(find(p=(first(float("nan")), low)))
        self.assertIsNone(find(t=(first(float("inf")), low)))
        self.assertIsNone(find(b=(low[:-1], low)))
        self.assertIsNone(find(p=(np.full(12, .43), low)))
        self.assertIsNone(find(t=(np.ones(12), np.ones(12)), p=(poster[0], np.ones(12))))
        # A distinct top backdrop plus both name encoders may recover a weak
        # but still corroborating poster. Neither match alone is enough.
        paired = find(p=(low, low))
        self.assertTrue(paired["named"] and paired["clear"] and not paired["visual"])
        self.assertIsNone(find(p=(low, low), t=(title[0], low)))
        self.assertIsNone(find(p=(low, low), b=(first(.23), back[1])))

    def test_overlapping_leaders_do_not_create_two_votes(self):
        keys = tuple(f"tt{i:07d}" for i in range(15))
        a = np.linspace(.30, 0., 15)
        a[0] = .45
        b = a.copy()
        b[0], b[1] = a[1], a[0]
        self.assertIsNone(evidence((a, a), (a, a), (b, b), keys, keys, keys, set(keys)))

    def test_optional_index_order_shapes_checksums_alias_identity_and_no_backdrop_leak(self):
        names = {"tt0000001": ("North", 2001), "tt0000002": ("South", 2002)}
        covers = [source.Picture(k, "poster", str(i)*64, "jpg", "dev") for i, k in enumerate(names)]
        scenes = [p._replace(kind="background") for p in covers]
        key = "ruwiki-train:71"
        alias = source.Alias(key, "Запад", "West", 1999, "a"*64)
        vectors = np.hstack([np.eye(3, 768, dtype="<f4"), np.eye(3, 512, dtype="<f4")])
        labels = vectors.tobytes() * len(source.PROMPTS)
        raw = vectors.tobytes() + vectors[:2].tobytes() + labels
        art = SimpleNamespace(posters={key: ("poster", alias.digest)})
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with (patch.object(source, "catalogue", return_value=covers + scenes),
                  patch.object(source, "selection", side_effect=lambda: dict(names)),
                  patch.object(source, "aliases", return_value=[alias])):
                self.assertIsNone(FilmArt.optional(art, root))
                for data in (raw[1:], raw+b"x", bytes(len(raw)), b"\xff"*len(raw), raw):
                    (root/"v1.f32").write_bytes(data)
                    digest = source.checksum(data, [alias]) if data != raw else source.checksum(data, [])
                    (root/"v1.sha256").write_bytes(digest)
                    self.assertIsNone(FilmArt.optional(art, root))
                (root/"v1.sha256").write_bytes(source.checksum(raw, [alias]))
                model = FilmArt.optional(art, root)
                self.assertEqual(model.hint("movie:"+key, art.posters), dict(target_id=key, title="Запад", year=1999))
                self.assertIsNone(model.hint("movie:"+key, {key: ("poster", "b"*64)}))
                self.assertIsNone(model.hint("series:"+key, art.posters))
                self.assertIsNone(model.hint("movie:tt1234567", art.posters))
                x, y = vectors[0, :768], vectors[0, 768:]
                self.assertTrue(model.vote(x, y)["visual"])
                self.assertFalse(model.vote(x, y, posters_only=True)["visual"])
                with patch("src.film_art.poster_title_pair", return_value={"key": "movie:"+key}):
                    base, pair = model.compare(x, y, posters_only=True)
                    self.assertFalse(base["visual"])
                    self.assertEqual(pair["key"], "movie:"+key)
                    self.assertEqual(model.vote(x, y, posters_only=True), base)
                self.assertEqual(model.compare(x*np.nan, y), (None, None))
                self.assertIsNone(model.vote(x*np.nan, y))
                with patch.object(source, "aliases", return_value=[alias._replace(original="East")]):
                    self.assertIsNone(FilmArt.optional(art, root))
