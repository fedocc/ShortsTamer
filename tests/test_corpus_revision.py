from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_subtitle_corpus import choose_variant
from prepare_corpus_revision import ranked_pool


class CorpusRevisionTests(unittest.TestCase):
    def test_reviewed_episode_wins_over_a_longer_mislabeled_variant(self):
        passed = [
            {"path": "correct.xml", "word_count": 100, "timed_sentences": 30, "source_text_sha256": "correct"},
            {"path": "wrong.xml", "word_count": 200, "timed_sentences": 50, "source_text_sha256": "wrong"},
        ]
        entries = [{"name": "correct.xml", "crc32": 123}, {"name": "wrong.xml", "crc32": 456}]
        override = {"episode": {"source_path": "correct.xml", "source_crc32": 123, "source_text_sha256": "correct"}}
        self.assertEqual(choose_variant("episode", passed, entries, {})[0]["path"], "wrong.xml")
        self.assertEqual(choose_variant("episode", passed, entries, override)[0]["path"], "correct.xml")
        for field, value in (("source_path", "absent.xml"), ("source_crc32", 999), ("source_text_sha256", "changed")):
            changed = deepcopy(override)
            changed["episode"][field] = value
            with self.assertRaises(ValueError):
                choose_variant("episode", passed, entries, changed)
        with self.assertRaises(ValueError):
            choose_variant("episode", passed[1:], entries, override)

    def test_year_pools_are_deterministic_and_keep_only_eligible_new_films(self):
        titles = {f"film-{year}-{i}": {"title_type": "movie", "year": year, "runtime_minutes": 100}
                  for year in range(1960, 1980) for i in range(5)}
        titles.update({"no-runtime": {"title_type": "movie", "year": 1960, "runtime_minutes": None},
                       "episode": {"title_type": "tvEpisode", "year": 1960, "runtime_minutes": 40},
                       "wrong-year": {"title_type": "movie", "year": 1980, "runtime_minutes": 100}})
        available = set(titles)
        base = {"film-1960-0"}
        first = ranked_pool(titles, available, base, 123, 3, anchors=["film-1960-1"])
        second = ranked_pool(titles, set(reversed(list(titles))), base, 123, 3, anchors=["film-1960-1"])
        self.assertEqual(first, second)
        self.assertEqual(first[1960][0], "film-1960-1")
        self.assertEqual(set(first), set(range(1960, 1980)))
        self.assertTrue(all(len(pool) == 3 for pool in first.values()))
        self.assertTrue(all(identifier not in base and titles[identifier]["title_type"] == "movie"
                            and titles[identifier].get("runtime_minutes")
                            for pool in first.values() for identifier in pool))


if __name__ == "__main__":
    unittest.main()
