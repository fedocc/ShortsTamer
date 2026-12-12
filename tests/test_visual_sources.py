"""Offline unit tests for the optional local preview builder."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import visual_sources as vs


class LocalReferenceTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(target_id="tt0000001", title="A Hero", target_scope="episode",
                        series_imdb_id="tt0000002", season=1, episode=1)
        self.movie = dict(target_id="tt0000003", title="Movie", target_scope="movie")
        self.show = dict(id=45, externals={"imdb": "tt0000002"})
        self.ep = dict(id=23, name="A Hero", season=1, number=1,
                       image={"medium": "https://static.tvmaze.com/uploads/images/medium_landscape/1/1.jpg"})
        self.meta = dict(type="movie", id="tt0000003", background="https://image.tmdb.org/t/p/original/x.jpg")

    def test_title_number_and_parent_must_agree(self):
        self.assertEqual(vs.episode_metadata(self.row, self.show, [self.ep])["tvmaze_id"], 23)
        for show, episodes in [(dict(self.show, externals={"imdb": "tt0000001"}), [self.ep]),
                               (self.show, [dict(self.ep, name="Another")]),
                               (self.show, [dict(self.ep, number=2)]),
                               (self.show, [self.ep, self.ep]),
                               (self.show, [dict(self.ep, image=None)])]:
            with self.assertRaises(ValueError):
                vs.episode_metadata(self.row, show, episodes)

    def test_use_backdrops_only_for_exact_movie(self):
        self.assertEqual(vs.movie_metadata(self.movie, {"meta": self.meta})["source_url"],
                         "https://image.tmdb.org/t/p/w500/x.jpg")
        for extra in [dict(type="series"), dict(id="tt0000001"), dict(imdb_id="tt0000001"),
                      dict(background="http://example.org/a.jpg"),
                      dict(background="https://images.metahub.space/background/medium/tt0000001/img")]:
            with self.assertRaises(ValueError):
                vs.movie_metadata(self.movie, {"meta": dict(self.meta, **extra)})

    def test_ignores_groups_and_rows_without_verified_identifiers(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            data = [self.row, self.movie, dict(self.movie, target_id="ruwiki:1"),
                    dict(self.row, target_scope="episode_group", target_id="tt0000005")]
            with patch.object(vs, "catalog", return_value=dict(enumerate(data))), \
                    patch.object(vs.Client, "metadata", side_effect=[self.show, [self.ep], {"meta": self.meta}]), \
                    patch.object(vs.Client, "read", return_value=b"\xff\xd8\xffx\xff\xd9") as read:
                with patch("builtins.print"):
                    result = vs.build(out, workers=1)
                    self.assertEqual(set(result), {"tt0000001", "tt0000003"})
                    self.assertEqual(result, vs.build(out, workers=1))
                self.assertEqual(read.call_count, 2)
                for row in map(json.loads, (out / "references.jsonl").read_text().splitlines()):
                    self.assertEqual(sha256((out / row["path"]).read_bytes()).hexdigest(), row["sha256"])
                (out / result["tt0000001"]["path"]).write_bytes(b"corrupt")
                self.assertEqual(set(vs.load_previous(out, result)), {"tt0000003"})

    def test_unexpected_content_and_unknown_destinations(self):
        for url in ["https://static.tvmaze.com.example.org/x", "http://static.tvmaze.com/x", "file:///local"]:
            with self.assertRaises(ValueError):
                vs.check_url(url)
        with self.assertRaises(ValueError):
            vs.image_suffix(b"<html>not an image</html>")


if __name__ == "__main__":
    unittest.main()
