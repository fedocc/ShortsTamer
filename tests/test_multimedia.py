from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave
from src.local_clip import LocalClip, combine, visual_leader, title_key, clear_title_lead, still_vote
from scripts.visual_sources import episode_metadata, fetch_image, movie_metadata


def hit(i, **kwargs):
    return {"target_id":str(i), "target_scope":"movie", "text":str(i), **kwargs}


class FusionTests(unittest.TestCase):
    def test_clear_visual_lead_and_ambiguous_stills(self):
        self.assertEqual(visual_leader({1: .79, 2: .74, 3: .72}), 1)
        self.assertIsNone(visual_leader({1: .74, 2: .72}))
        self.assertIsNone(visual_leader({1: .66, 2: .56}))
        self.assertIsNone(visual_leader({}))

    def test_nearest_still_keeps_both_margin_and_absolute_guards(self):
        self.assertEqual(still_vote({1:.67, 2:.58}), (1, True))
        self.assertEqual(still_vote({1:.67, 2:.63}), (None, False))
        self.assertEqual(still_vote({1:.58}), (None, False))
        self.assertEqual(still_vote({1:.80, 2:.79}), (1, False))
        self.assertEqual(still_vote({1:.80, 2:.80}), (None, False))
        self.assertEqual(still_vote({}), (None, False))

    def test_title_lead_needs_a_runner_up_and_finite_separation(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("Optional image dependencies unavailable")
        self.assertTrue(clear_title_lead([.31, .25, .27]))
        self.assertFalse(clear_title_lead([.28, .27, .23]))
        self.assertFalse(clear_title_lead([.31]))
        self.assertFalse(clear_title_lead([.30, float("nan")]))

    def test_title_keys_reject_remakes_and_preserve_series(self):
        self.assertIsNone(title_key([hit(1), hit(2)]))
        self.assertIsNone(title_key([hit(1, target_scope='episode')]))
        siblings = [hit(i, target_scope='episode', series_imdb_id='tt1234567') for i in (4, 5)]
        self.assertEqual(title_key(siblings), 'series:tt1234567')
        self.assertEqual(title_key([hit('tt3333333')]), 'movie:tt3333333')

    def test_title_hint_only_uses_public_stills_without_inventing_episode_details(self):
        clip = LocalClip.__new__(LocalClip)
        clip.first = {5: 0}
        clip.previews = {}
        clip.search = SimpleNamespace(hit=lambda pos, score: hit('tt0000005', title='Pilot', year=2000,
            series_title='Test series', series_imdb_id='tt0000006', episode=1))
        self.assertIsNone(clip.title_hint({5}))
        clip.previews['tt0000005'] = object()
        self.assertEqual(clip.title_hint({5}), {'title': 'Test series', 'target_id': 'tt0000005',
                                                'series_imdb_id': 'tt0000006'})

    def test_title_only_corroborates_the_closest_sufficiently_similar_still(self):
        refs = {1: .71, 2: .70}
        self.assertEqual(visual_leader(refs, {1, 3}), 1)
        self.assertIsNone(visual_leader(refs, {2}))
        self.assertIsNone(visual_leader({1: .59}, {1}))

    def test_visual_ranking_is_not_reweighted_twice(self):
        # A weak reference at rank 2 used to take rank 1 even without a text query.
        first, second = combine([], [hit(1), hit(2, reference=True)])
        self.assertEqual([first["target_id"], second["target_id"]], ["1", "2"])

    def test_strong_visual_reference_can_outweigh_text(self):
        image = hit(9, reference=True, near_duplicate=True)
        self.assertEqual(combine([hit(1)], [image])[0]["target_id"], "9")

    def test_support_is_grouped_and_order_can_change(self):
        combined = combine([hit(1), hit(2), hit(3)], [hit(2), hit(5), hit(6)])
        self.assertEqual(combined[0]["target_id"], "2")
        self.assertEqual(combined[0]["via"], ["text","clip"])
        self.assertEqual(len(combined), 3)

    def test_clip_only_and_same_id_different_scopes(self):
        img = hit(1) | {"target_scope":"episode"}
        self.assertEqual(combine([], [img])[0]["via"], ["clip"])
        self.assertEqual(len(combine([hit(1)], [img])), 2)

    def test_weak_signal_does_not_override_stronger_text(self):
        rows = combine([hit(1), hit(2)], [hit(3),hit(4),hit(2)])
        self.assertEqual(rows[0]["target_id"], "1")

    def test_text_row_retains_strong_visual_flags(self):
        image = hit(1, reference=True, near_duplicate=True)
        row, = combine([hit(1, text="plot")], [image])
        self.assertEqual(row["via"], ["text", "clip"])
        self.assertEqual(row["text"], "plot")
        self.assertTrue(row["reference"] and row["near_duplicate"])
        self.assertAlmostEqual(row["fusion"], 1.1)


class PreviewTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy
            from PIL import Image
        except ImportError:
            self.skipTest("Optional image dependencies unavailable")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.manifest = self.root / "references.jsonl"
        self.hits = [hit("tt0000001", title="First"), hit("tt0816692", title="Interstellar"),
                     hit("tt5218268", title="Pickle Rick", target_scope="episode", season=3,
                         episode=3, series_title="Rick and Morty", series_imdb_id="tt2861424"),
                     hit("tt0133093", title="The Matrix")]
        self.rows = []
        for item in self.hits:
            buf = io.BytesIO()
            if item["target_scope"] == "movie":
                Image.new("RGB", (4, 4)).save(buf, "JPEG")
                meta = movie_metadata(item, {"meta": {"type": "movie", "id": item["target_id"],
                                      "background": "https://image.tmdb.org/t/p/original/movie.jpg"}})
            else:
                Image.new("RGB", (4, 4)).save(buf, "PNG")
                show = {"id": 8, "externals": {"imdb": "tt2861424"}}
                episode = dict(id=1, season=3, number=3, name="Pickle Rick",
                               image={"medium": "https://static.tvmaze.com/episode.png"})
                meta = episode_metadata(item, show, [episode])
            self.rows.append(fetch_image(Mock(read=lambda url: buf.getvalue()), self.root, item, meta))

    def index(self, rows, filename="references.jsonl"):
        manifest = self.root / filename
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        # Exercise the manifest loader without model weights.
        clip = LocalClip.__new__(LocalClip)
        clip.first = {n: n for n in range(len(self.hits))}
        clip.search = SimpleNamespace(hit=lambda pos, score: self.hits[pos])
        clip.encode = lambda raw: [1.]
        clip.ref_groups, clip.previews = [], {}
        with patch("src.local_clip.PUBLIC_REFERENCES", self.manifest):
            clip.read_references(manifest)
        return clip

    def test_sample_order_fallback_and_jpeg_output(self):
        clip = self.index(self.rows)
        self.assertEqual(clip.image_samples, [
            {"target_id": "tt0133093", "title": "The Matrix"},
            {"target_id": "tt5218268", "title": "Rick and Morty"},
            {"target_id": "tt0816692", "title": "Interstellar"}])
        self.assertEqual(sha256(clip.preview("tt0133093")).hexdigest(), self.rows[-1]["sha256"])
        self.assertTrue(clip.preview("tt5218268").startswith(b"\xff\xd8\xff"))
        self.assertIsNone(clip.preview("tt9999999"))
        self.assertEqual(self.index(self.rows[:2]).image_samples[-1],
                         {"target_id": "tt0000001", "title": "First"})

    def test_private_and_non_catalogue_references_remain_searchable_only(self):
        private = self.index(self.rows, "private.jsonl")
        self.assertEqual(len(private.ref_groups), 4)
        self.assertEqual(private.image_samples, [])
        self.assertEqual(private.previews, {})
        row = self.rows[0]
        original = self.root / row["path"]
        private_image = self.root / "private.jpg"
        original.rename(private_image)
        original.symlink_to(private_image)
        clip = self.index([row, dict(self.rows[1], source="Private"),
                           dict(self.rows[2], source_url="https://static.tvmaze.com.invalid/img.jpg"),
                           dict(self.rows[3], path="private.jpg")])
        self.assertEqual(len(clip.ref_groups), 4)
        self.assertEqual(clip.previews, {})

    def test_replaced_image_is_never_served(self):
        row = self.rows[0]
        clip = self.index([row])
        (self.root / row["path"]).write_bytes(b"private")
        self.assertIsNone(clip.preview(row["target_id"]))
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.index([row])


class AudioTests(unittest.TestCase):
    def setUp(self):
        try:
            import av
        except ImportError:
            self.skipTest("Optional audio dependencies unavailable")

    def silence(self, seconds):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as stream:
            stream.setparams((1,2,16000,0,"NONE",""))
            stream.writeframes(bytes(seconds*32000))
        return buf.getvalue()

    def test_silence_never_calls_model(self):
        from src.local_audio import transcribe
        model = Mock()
        self.assertEqual(transcribe(model, self.silence(1))["text"], "")
        model.transcribe.assert_not_called()

    def test_invalid_or_long_audio_rejected(self):
        from src.local_audio import samples
        for data in (b"bad data", self.silence(13)):
            with self.assertRaises(ValueError):
                samples(data)
