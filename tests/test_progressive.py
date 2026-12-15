from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from scripts.alternate_dialogue import aligned, split, trigrams
from scripts.check_dialogue_sources import overlap, scan, shortlist
from scripts.calibrate_episodes import choose
from scripts.dialogue_index import populate
from scripts.episode_index import episodes
from src.retrieval.candidates import FEATURES
from src.retrieval.cascade import Cascade, Result, assess, combine_contexts, context, distinct, overlapping_sources
from src.retrieval.dialogue import DialogueIndex, align, contradictory
from src.retrieval.episodes import Episodes
from src.retrieval.spoken import FEATURES as SPOKEN_FEATURES, SpokenRanker, alignment, features, prefix, suggest_episode


def scene(i, text, *, movie=None, kind="subtitle_fragment"):
    return dict(title=f"Film {i}", target_scope="movie", document_id=f"scene-{i}",
                target_id=f"tt{movie or 1000000+i}", record_type=kind, source_path="local-only.srt",
                retrieval_text=text, language="ru", start_ms=1200, end_ms=36000, time_status="contiguous")


def proposal(key, weak, support=.4, margin=.05):
    return Result([{"target_id": key}], dict(needs_more=weak, margin=margin, support=support,
                  route="articles", candidates=160), {"hybrid": []})


class DialogueTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "dialogue.db"
        self.first = "янтарная сова охраняет медный замок древних кузнецов"
        self.second = "уставший космонавт ищет заброшенную станцию среди обломков"
        rows = [scene(0, self.first), scene(1, self.first, movie=1000000),
                scene(2, self.second), scene(3, "корабль идёт в далёкий порт Малаги", kind="plot_chunk")]
        rows.extend(scene(i, "местный житель достаёт маленький ключ") for i in range(4, 120))
        with closing(sqlite3.connect(self.path)) as db, db:
            populate(db, rows, "test-release", "123")
        self.index = DialogueIndex(self.path)
        self.addCleanup(self.index.close)

    def test_shared_prefix_is_evidence_only_and_only_for_the_compatible_release(self):
        spec = dict(catalog_sha256="123", objective="lambdarank", schema=1, features=list(SPOKEN_FEATURES),
                    trees=[[0, 0., -1., 1.]])
        scorer = SpokenRanker(spec, self.index.digest)
        self.assertEqual(prefix("корабля"), prefix("корабль"))
        self.assertFalse(scorer.search(self.index, "янтарная сова охраняет медный замок древних")[0]["dialogue"]["verified"])
        self.assertTrue(scorer.search(self.index, self.first)[0]["dialogue"]["verified"])
        with self.assertRaises(ValueError):
            SpokenRanker(spec, "different")
        self.assertEqual(scorer.search(self.index, "  "), [])

    def test_probable_duplicates_need_uncommon_overlap_and_recheck_full_sets(self):
        grams = {(str(i), "новая", "реплика") for i in range(1500)}
        self.assertEqual(shortlist([(7, grams), (2, grams), (2, grams)]), [(2, 7)])
        self.assertEqual(shortlist([(i, grams) for i in range(10)]), [])
        self.assertIsNone(overlap(grams, set(list(grams)[:150])))
        self.assertEqual(overlap(grams, grams)["shared"], 1500)
        self.assertEqual(scan(self.index)["pairs"], [])

    def test_overlap_report_is_scoped_to_its_own_release(self):
        report = {"catalog_sha256": "abc", "pairs": [{"ids": ["tt1000000", "tt1000001"]}]}
        (self.path.parent / "dialogue-overlap.json").write_text(json.dumps(report), encoding="utf-8")
        self.assertEqual(overlapping_sources("abc", self.path.parent), {"tt1000000", "tt1000001"})
        self.assertFalse(overlapping_sources("new", self.path.parent))

    def test_episode_suggestion_needs_margin_support_and_an_unambiguous_single_part(self):
        def guess(n=12, kind="episode", runner=1.5, **changes):
            clue = dict(reranked=True, terms=3, verified=False, conflict=False)
            clue.update(changes)
            lead = dict(score=2., target_scope=kind, series_imdb_id="tt1234567", record_type="subtitle_fragment",
                        season=2, episode=9, dialogue=clue)
            suggest_episode([lead, {"score": runner, "dialogue": {"reranked": True}}], n)
            self.assertFalse(clue["verified"])
            return clue.get("possible_episode")

        self.assertTrue(guess())
        self.assertFalse(guess(n=9))
        self.assertFalse(guess(kind="episode_group"))
        self.assertFalse(guess(runner=1.6))
        self.assertFalse(guess(conflict=True))
        self.assertFalse(guess(terms=2))
        self.assertFalse(guess(source_ambiguous=True))

    def test_episode_thresholds_optimize_yield_only_at_high_precision(self):
        rows = [(2., .9, True)]*39 + [(2., .6, False), (2., .2, False)]
        chosen = choose(rows)["selected"]
        self.assertEqual((chosen["shown"], chosen["correct"], chosen["margin"]), (40, 39, .5))
        with self.assertRaises(ValueError):
            choose(rows[:20])

    def test_alignment_rewards_order_and_limits_a_repeated_word(self):
        q = ("чита", "пись", "ночь")
        self.assertEqual(alignment(q, q, {}), (3., 3, 1.))
        self.assertEqual(alignment(q, q[::-1], {})[1], 1)
        self.assertEqual(alignment(q, ("пись",)*3, {"пись": 5})[:2], (5., 1))
        self.assertEqual(features(q, {}, []).shape, (0, len(SPOKEN_FEATURES)))

    def test_alternate_tracks_exclude_duplicates_and_unrelated_works(self):
        main = tuple(str(i) for i in range(500))
        grams = trigrams(main)
        self.assertFalse(aligned(grams, main))
        self.assertFalse(aligned(grams, main[::-1]))
        self.assertTrue(aligned(grams, main[:250]+main[250:][::-1]))
        self.assertIn(split("tt1234567"), ("train", "dev", "test"))

    def test_strong_dialogue_has_original_times_and_no_private_path(self):
        hits = self.index.search(self.first)
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["dialogue"]["verified"])
        self.assertEqual(hits[0]["subtitle_interval_ms"], [1200, 36000])
        self.assertNotIn("source_path", hits[0])
        self.assertEqual(self.index.search("местный житель"), [])
        self.assertEqual(self.index.search("янтарная"), [])

    def test_montage_and_plot_are_not_proof(self):
        hits = self.index.search(self.first+" "+self.second)
        self.assertEqual(len(hits), 2)
        self.assertTrue(hits[0]["dialogue"]["conflict"])
        self.assertFalse(any(h["dialogue"]["verified"] for h in hits))
        hit = self.index.search("корабль идёт в далёкий порт Малаги")[0]
        self.assertFalse(hit["dialogue"]["verified"])
        self.assertNotIn("subtitle_interval_ms", hit)

    def test_competing_phrases_must_match_different_tokens(self):
        q = tuple(self.first.split()+["снова", "потом"])
        hit = dict(dialogue={"phrase": 5}, text=self.first)
        self.assertFalse(contradictory(q, [hit, hit]))
        self.assertEqual(align(q, q, {q[0]: 2., q[1]: 3.}), (2, 5., 8, 8))


class ProgressiveTests(unittest.TestCase):
    def cascade(self, **kw):
        engine = Cascade.__new__(Cascade)
        engine.dialogue = kw.get("dialogue")
        engine.spoken = kw.get("spoken")
        engine.episodes = kw.get("episodes")
        engine.translator = None
        engine.articles = Mock(return_value=proposal("wiki:1", True))
        return engine

    def test_fresh_context_retrieves_an_unseen_work_and_preserves_alternatives(self):
        engine = self.cascade()
        engine.articles.side_effect = [proposal("wiki:1", True), proposal("wiki:222", False)]
        answer = engine.search("channel caption an escaped fox", dialogue="an escaped fox", refine=True)
        self.assertEqual([hit["target_id"] for hit in answer.hits], ["wiki:222", "wiki:1"])
        self.assertEqual(answer.diagnostics["passes"], 2)
        self.assertTrue(answer.diagnostics["refined"])
        self.assertFalse(answer.diagnostics["needs_more"])
        self.assertEqual(engine.articles.call_args_list[-1].args[0], "an escaped fox")

    def test_no_blind_retry_and_no_retry_when_leader_is_strong(self):
        self.assertEqual(context("a b c", "a b c", True), ("a b c", ""))
        engine = self.cascade()
        engine.articles.return_value = proposal("wiki:2", False)
        result = engine.search("channel subtitle", dialogue="subtitle", refine=True)
        engine.articles.assert_called_once()
        self.assertTrue(result.diagnostics["refined"])
        self.assertFalse(result.diagnostics["needs_more"])
        engine.articles.reset_mock()
        engine.search("channel subtitle", dialogue="subtitle")
        engine.articles.assert_called_once()
        weak = combine_contexts(proposal("a", True), proposal("b", True, .2, .01))
        self.assertEqual(weak.hits[0]["target_id"], "a")

    def test_flat_top_ten_or_low_coverage_requests_more(self):
        matrix = np.ones((10, len(FEATURES)))
        self.assertTrue(assess([], matrix)["needs_more"])
        self.assertTrue(assess(np.linspace(.5, .45, 10), matrix)["needs_more"])
        scores = np.linspace(.99, .1, 10)
        self.assertFalse(assess(scores, matrix)["needs_more"])
        matrix[0, FEATURES.index("idf_share")] = 0.
        self.assertTrue(assess(scores, matrix)["needs_more"])

    def test_local_result_comparison_and_remakes(self):
        dialogue = Mock()
        quote = dict(target_id="tt1111111", title="Example", year=1990, target_scope="movie",
                     dialogue={"verified": True, "conflict": False}, record_type="subtitle_fragment")
        dialogue.search.return_value = [quote]
        engine = self.cascade(dialogue=dialogue)
        old = [dict(target_id=f"wiki:{i}", title="Example", year=y, target_scope="movie")
               for i, y in enumerate((1990, 2004, None))]
        engine.articles.return_value.hits = old
        result = engine.search("фрагмент сцены со мной и тремя друзьями", compare=True)
        self.assertEqual(result.hits, [quote, *old[1:]])
        self.assertEqual(result.comparison["articles"], old)
        self.assertEqual(result.diagnostics["route"], "dialogue")
        self.assertFalse(result.diagnostics["needs_more"])

    def test_overlapping_subtitles_remain_candidates_without_an_episode_confirmation(self):
        dialogue = Mock()
        clue = dict(terms=7, pairs=6, idf=37, margin=.4, verified=True, conflict=False)
        dialogue.search.return_value = [dict(target_id="tt1111111", target_scope="episode", dialogue=clue,
                                             record_type="subtitle_fragment")]
        engine = self.cascade(dialogue=dialogue)
        engine.review = {"tt1111111"}
        text = "рассказ про хитрого медведя и его друга"
        result = engine.search(text, dialogue=text)
        lead = result.hits[0]
        self.assertEqual(lead["target_id"], "tt1111111")
        self.assertTrue(lead["dialogue"]["source_ambiguous"])
        self.assertFalse(lead["dialogue"]["verified"])
        self.assertTrue(result.diagnostics["needs_more"])

    def test_plot_needs_multiple_rare_words_before_overtaking_an_article(self):
        dialogue = Mock()
        clue = dict(terms=3, pairs=0, idf=12, margin=.1, verified=False, conflict=False)
        dialogue.search.return_value = [dict(target_id="tt1000000", dialogue=clue, record_type="plot_chunk")]
        engine = self.cascade(dialogue=dialogue)
        result = engine.search("русская реплика", compare=True)
        self.assertEqual(result.hits[0]["target_id"], "wiki:1")
        clue["idf"] = 25
        engine.articles.return_value = proposal("wiki:1", False)
        result = engine.search("русская реплика", compare=True)
        self.assertEqual(result.hits[0]["target_id"], "tt1000000")
        self.assertEqual(result.diagnostics["route"], "local_candidate")
        self.assertTrue(result.diagnostics["needs_more"])

    def test_strong_dialogue_shortcuts_article_search(self):
        dialogue = Mock()
        dialogue.search.return_value = [dict(target_id="tt1111111", dialogue={"verified": True})]
        engine = self.cascade(dialogue=dialogue)
        line = "the amber owl guards an old gate"
        result = engine.search("the title and " + line, dialogue=line)
        dialogue.search.assert_called_once_with(line)
        engine.articles.assert_not_called()
        self.assertFalse(result.diagnostics["needs_more"])
        self.assertEqual(result.diagnostics["route"], "dialogue")

    def test_api_passes_tentative_episode_to_the_panel_but_keeps_timestamps_unverified(self):
        from src.server import Backend
        backend = Backend.__new__(Backend)
        backend.cascade = True
        backend.cover_art = Mock()
        backend.cover_art.thumbnail.return_value = None
        row = dict(target_id="tt1234567", target_scope="episode", title="Example", series_title="Test Series",
                   season=4, episode=9, text="example", dialogue={"verified": False, "possible_episode": True},
                   subtitle_interval_ms=[1000, 9000])
        public = backend._public_hit(row, "dialogue")
        self.assertEqual((public["season"], public["episode"]), (4, 9))
        self.assertNotIn("subtitle_interval_ms", public)
        self.assertFalse(public["dialogue"]["verified"])
        self.assertNotIn("episode", backend._public_hit(row))
        row["dialogue"]["source_ambiguous"] = True
        self.assertNotIn("episode", backend._public_hit(row, "dialogue"))
        row["target_scope"] = "episode_group"
        row["dialogue"] = {"verified": True}
        self.assertNotIn("episode", backend._public_hit(row, "dialogue"))

    def test_series_collisions_and_unknown_episode_number(self):
        examples = [dict(target_id=f"tt{i}", series_imdb_id="tt1234567", episode=i) for i in (1, 2, 3)]
        self.assertEqual(distinct(examples, 10), examples[:1])
        episodes = Mock()
        episodes.series.return_value = None
        episodes.search.return_value = [dict(examples[0], episode_evidence={"specific": False})]
        engine = self.cascade(episodes=episodes)
        engine.search("a red fox")
        episodes.search.assert_not_called()
        result = engine.search("a red fox", series_id="tt1234567")
        episodes.search.assert_called_once_with("a red fox", series="tt1234567")
        self.assertTrue(result.diagnostics["needs_more"])

    def test_tvmaze_regular_only_and_no_guessed_duplicate_numbers(self):
        show = (9, "tt1000000", "Example")
        row = dict(name="Taking flight", season=1, number=1, id=1, url="https://www.tvmaze.com/episodes/1/title",
                   type="regular", summary="<p>A young girl takes off on a long journey.</p>",
                   _links={"show": {"href": "https://api.tvmaze.com/shows/9"}})
        self.assertEqual(list(episodes(show, [row, row])), [])
        for bad in (dict(type="special"), dict(number=None), dict(url="bad"), dict(_links={})):
            self.assertEqual(list(episodes(show, [dict(row, **bad)])), [])
        example, = episodes(show, [row])
        self.assertNotIn("<", example["text"])
        names = {"Example": "Пример|Тестовый сериал"}
        other = dict(example, series_title="Another Title", target_id="tvmaze:2", series_imdb_id="tt1000001")
        encoder = Mock()
        encoder.encode.return_value = np.array([[1., 0.]])
        index = Episodes(encoder, [example, other], np.eye(2), names)
        self.assertIsNone(index.series("Пример из жизни"))
        self.assertEqual(index.series("сериал Пример"), "tt1000000")
        self.assertIsNone(index.series("Тестовый сериал Another Title"))
        self.assertEqual(index.search("journey", series="tt9999999"), [])
        self.assertFalse(index.search("journey")[0]["episode_evidence"]["specific"])
        self.assertEqual(index.search("journey", series="tt1000001")[0]["series_imdb_id"], "tt1000001")
