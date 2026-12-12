"""Offline invariants for the second study and the independent media benchmark."""
from hashlib import sha1, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import movie_catalog as catalog
from scripts.tot24 import normalized, partition
from scripts.trailer_media import captions, check_caption, paths, verify_movie
from scripts.trailer_metrics import METHODS, summarize
try:
    import numpy as np
except ImportError:
    np = None


class MovieQuestions(unittest.TestCase):
    def setUp(self):
        labels = ["Movie", "Landmark", "Person", "real"]
        self.raw = [dict(query_id=str(i), query=f"Find my {name}") for i, name in enumerate(labels)]
        self.keys = {q["query_id"]: "wiki:" + q["query_id"] for q in self.raw}
        self.fake = [dict(query=f"find MY {name}!!!", domain=name) for name in labels[:3]]

    def run_split(self, *, prior=(), controls=()):
        return partition(self.raw, self.keys, self.fake, {"wiki:3"}, prior, controls, expected=1)

    def test_perfect_origin_join_separates_humans_from_synthetic_films(self):
        tasks, info = self.run_split()
        self.assertEqual(info["origins"]["real"], 1)
        self.assertTrue(tasks["real"][0]["covered"])
        self.assertFalse(tasks["synthetic"][0]["covered"])
        self.assertEqual(info["counts"]["synthetic"]["missing"], 1)
        self.assertEqual(normalized("Is it... 1982?"), "isit1982")

    def test_no_unknown_generator_or_duplicate(self):
        self.fake[0]["query"] = "Some new prompt"
        with self.assertRaises(ValueError):
            self.run_split()
        self.fake[0]["query"] = self.fake[1]["query"]
        with self.assertRaises(ValueError):
            self.run_split()

    def test_remove_prior_queries_films_and_controls(self):
        a, counts = self.run_split(prior=[dict(correct="wiki:3", text="other")], controls={"wiki:0"})
        self.assertEqual(a, {"real": [], "synthetic": []})
        self.assertEqual(counts["counts"]["real"]["prior_id"], 1)
        _, counts = self.run_split(prior=[dict(correct="wiki:99", text="find MY real...")])
        self.assertEqual(counts["counts"]["real"]["duplicate"], 1)

    def test_article_fields_do_not_read_topic_or_cast_evidence_from_reviews(self):
        fields = catalog.select_sections(dict(page_title="X", sections={"abstract": "a", "Storyline": "b",
                                                                         "Cast": "c", "Awards": "d"}))
        self.assertEqual(fields, dict(page_title="X", lead="a", article_plot="b", cast="c"))


class Video(unittest.TestCase):
    def test_only_vp8_is_pinned_before_seeking_and_on_fallback(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts.trailer_media import open_file

        calls = []

        def fake_open(*args, **kwargs):
            streams = [SimpleNamespace(codec_context=SimpleNamespace(name=name, thread_count=0))
                       for name in ("vp8", "vp9", "theora")]
            calls.append(streams)

            def seek(*args, **kwargs):
                self.assertEqual(streams[0].codec_context.thread_count, 1)
                raise OSError("no index")

            return SimpleNamespace(streams=SimpleNamespace(video=streams), seek=seek, close=lambda: None)

        fake = SimpleNamespace(open=fake_open, time_base=1_000_000, error=SimpleNamespace(FFmpegError=OSError))
        with patch.dict("sys.modules", av=fake):
            container = open_file(Path("test.webm"), 10, True)
        self.assertEqual(len(calls), 2)
        self.assertIs(container.streams.video, calls[-1])
        for streams in calls:
            self.assertEqual([s.codec_context.thread_count for s in streams], [1, 0, 0])

    def test_srt_overlaps_and_no_duplicate_counters(self):
        text = ("\ufeff1\r\n00:00:00,000 --> 00:00:02,000\r\ngone\n\n"
                "2\n00:00:01,100 --> 00:00:03,000\n<i>One</i> &amp; two\n"
                "3\n00:00:03.02 --> 00:00:06,02\nThird\nline\n\n"
                "4\n00:00:04,000 --> 00:00:10,000\nnext")
        self.assertEqual(captions(text.encode(), 2000, 4000), "One & two Third line")
        self.assertEqual(captions(text.encode(), 10000, 11000), "")
        with self.assertRaises(ValueError):
            captions(b"00:00:04,001 --> 00:00:04,000", 0, 12000)

    def test_paths_and_hashes(self):
        row = dict(file_id=3, caption_revision=4, url="https://upload.wikimedia.org/wikipedia/commons/a/a0/X.ogv",
                   bytes=3, sha1=sha1(b"abc").hexdigest(), caption_sha256=sha256(b"foo").hexdigest())
        with TemporaryDirectory() as d:
            movie, sub = paths(row, Path(d))
            self.assertEqual((movie.name, sub.name), ("3.ogv", "4.srt"))
            movie.write_bytes(b"abc")
            verify_movie(movie, row, sha256(b"abc").hexdigest())
            check_caption(b"foo", row)
            with self.assertRaises(ValueError):
                verify_movie(movie, row, "0"*64)
            with self.assertRaises(ValueError):
                check_caption(b"bar", row)
            with self.assertRaises(ValueError):
                paths({**row, "url": "https://example.com/film.webm"})

    def test_abstention_denominators(self):
        times = dict.fromkeys((*METHODS, "decode", "transcribe", "speech_search", "fusion", "agreement"), 50)
        rows = [dict(file_id=i, target_id=i, covered=i < 2, time_ns=times,
                     predictions={k: [] if k == "consensus" else [0, 1] for k in METHODS}) for i in range(3)]
        table = summarize(rows)["results"]
        self.assertEqual(table["frames"]["hit1"], .5)
        self.assertEqual(table["frames"]["hit3_all"], 2/3)
        self.assertEqual(table["speech"]["false_accepts"], 1)
        self.assertEqual(table["consensus"]["false_accepts"], 0)
        self.assertIsNone(table["consensus"]["precision1_accepted"])
        rows[2]["predictions"]["frames"] = [2]
        with self.assertRaises(ValueError):
            summarize(rows)


@unittest.skipUnless(np is not None, "NumPy CPU environment required")
class MovieModel(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(title=name, year=1990, target_id=f"wiki:{i}", original=plot)
                     for i, (name, plot) in enumerate((("Sample", "blue boats"), ("Other", "cars and a hill")))]
        self.vec = np.array([[0, 1], [1, 0], [1, 0], [0, 1]], dtype="f")

    def index(self, **kwargs):
        from src.movie_rank import ArticleIndex
        class Encoder:
            def encode(self, texts):
                assert all(t.startswith("query: ") for t in texts)
                return np.tile(np.array([[1., 0.]], dtype="f"), (len(texts), 1))
        return ArticleIndex(self.rows, Encoder(), self.vec, [2, 2], {}, **kwargs)

    def test_evenly_spaced_sections_and_clean_control(self):
        from scripts.movie_vectors import passages, descriptions
        from scripts.movie_control import original
        row = {**self.rows[0], "lead": "intro", "article_plot": "a b c d e f g h i"}
        parts = list(passages(row, length=3, cap=3))
        self.assertEqual(parts, ["intro", "a b c", "d e f", "g h i"])
        self.assertEqual(list(passages(original(row))), ["blue boats", "blue boats"])
        self.assertTrue(descriptions(row)[0].startswith("passage: Sample (1990)."))

    def test_different_parts_can_match_different_scenes_and_exclude_lead(self):
        from src.movie_rank import evidence_scores
        mtx = np.array([[1., 0], [0., 1], [0., 1], [1., 0], [0., 1]])
        queries = np.array([[1., 0], [1., 0], [0., 1]])
        a, b, intro, _ = evidence_scores(mtx, np.array([0, 2]), queries)
        self.assertEqual(a.tolist(), [0., 1.])
        self.assertEqual(b.tolist(), [.5, 1.])
        self.assertEqual(intro.tolist(), [1., 0.])

    def test_query_and_catalog_alignment(self):
        index = self.index()
        hits, comparison, n = index.live("blue boat", {"selected": "balanced", "models": {}})
        self.assertEqual(n, 1)
        self.assertEqual(hits[0]["target_id"], "wiki:0")
        self.assertEqual(hits[0]["text"], "blue boats")
        self.assertEqual(hits[0]["origin"], "CMU 2012")
        self.assertIn("dense", comparison)
        self.assertEqual(index.evidence("boat " * 120).parts, 2)
        with self.assertRaises(ValueError):
            index.evidence("boat", control=True)
        self.rows[0]["target_id"] = "wiki:1"
        with self.assertRaises(ValueError):
            self.index()

    def test_cache_preserves_order_and_values(self):
        from scripts.movie_index import load_fields, save_fields
        origin = self.index()
        with TemporaryDirectory() as folder:
            p = Path(folder) / "fields.sqlite3"
            save_fields(p, "test", origin, 2, .5)
            other = self.index(cached=load_fields(p, origin.ids))
            for key, values in origin.evidence("boat").values.items():
                np.testing.assert_array_equal(values, other.evidence("boat").values[key])
            self.assertEqual(json.loads(p.with_suffix(".json").read_bytes())["movies_with_credits"], 2)

    def test_random_pairs_exclude_target_and_fit_is_monotone(self):
        from src.movie_rank import differences, fit_monotone
        values = {"x": np.array([0., 1., .5]), "y": np.array([1., 0., 1.])}
        data = differences(values, 1, ("x", "y"), rng=np.random.default_rng(42))
        self.assertEqual(data.tolist(), [[1., -1.], [.5, -1.]])
        coef = fit_monotone([data])["weights"]
        self.assertGreater(coef[0], 0)
        self.assertEqual(coef[1], 0.)

    def test_ties_and_no_unknown_word_hits(self):
        from src.movie_rank import normalize, ordering, terms
        self.assertEqual(terms("I saw that movie about HillS", query=True), "hill")
        self.assertEqual(ordering({"enriched": normalize(np.zeros(4))}, "enriched", {}), [])
        self.assertEqual(ordering({"enriched": np.array([1., 1., 0.])}, "enriched", {}, 1), [(0, 1.)])
        with self.assertRaises(ValueError):
            normalize([np.nan, 0.])

    def test_russian_translation_is_optional_and_separate(self):
        from src.movie_translate import expanded_live, needs_translation
        index = self.index()
        checkpoint = {"selected": "balanced", "models": {}}
        class Translation:
            def translate(self, text):
                return "blue boats" if needs_translation(text) else ""
        hits, compare, n, translated = expanded_live(index, "Описание", checkpoint, Translation())
        self.assertEqual(hits[0]["target_id"], "wiki:0")
        self.assertEqual(translated, "blue boats")
        self.assertIn("original", compare)
        self.assertEqual(n, 1)
        self.assertEqual(expanded_live(index, "I saw a boat", checkpoint, Translation())[-1], "")
        self.assertFalse(needs_translation("а" * 1400))


if __name__ == "__main__":
    unittest.main()
