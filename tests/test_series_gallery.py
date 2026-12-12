"""The optional gallery adds show-level evidence without changing the retrieval order."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf
from unittest.mock import patch, Mock

from scripts import series_gallery as assets
from src.series_gallery import SeriesGallery, winner
from src.local_clip import LocalClip

try:
    import numpy as np
except ImportError:
    np = None


class GallerySourceTests(TestCase):
    def test_pinned_split_has_no_shared_ids_or_images(self):
        refs = list(assets.records("gallery"))
        held = list(assets.records("test"))
        self.assertEqual((len(refs), len(held)), (103, 68))
        self.assertEqual(len({name for name, _ in refs}), 9)
        self.assertEqual({name for name, _ in refs}, {name for name, _ in held})
        for field in ("tvmaze_episode_id", "source_url", "sha256"):
            self.assertEqual(len({r[field] for _, r in refs+held}), len(refs+held))
        with self.assertRaises(ValueError):
            list(assets.records("arbitrary"))

    def test_corrupt_or_replaced_images_are_never_used_or_fetched_on_load(self):
        with TemporaryDirectory() as d, patch.object(assets.Client, 'read', side_effect=AssertionError('network')):
            folder = Path(d).resolve()
            _, row = next(assets.records('gallery'))
            p = assets.filename(folder, row)
            p.write_bytes(b'wrong image')
            with self.assertRaises(ValueError):
                assets.read_verified(folder, row)
            p.unlink()
            target = folder / 'other.jpg'
            target.write_bytes(b'content')
            p.symlink_to(target)
            with self.assertRaises(ValueError):
                assets.read_verified(folder, row)
            clip = Mock(title_keys=[name for name, _ in assets.records()])
            self.assertIsNone(SeriesGallery.optional(clip, folder))
            clip.encode.assert_not_called()

    def test_malformed_manifest_or_untrusted_url_cannot_fetch(self):
        with TemporaryDirectory() as d, patch.object(assets.Client, 'read', side_effect=AssertionError('network')):
            p = Path(d) / 'manifest.json'
            p.write_text('{"shows":[]}')
            with patch.object(assets, 'MANIFEST', p):
                with self.assertRaises(ValueError):
                    list(assets.records())
            for url in ['https://other.invalid/uploads/images/medium_landscape/1/3.jpg',
                        'https://static.tvmaze.com/uploads/images/medium_landscape/1/3.jpg?x=y',
                        'file:///local.jpg', 'https://static.tvmaze.com/other.jpg']:
                self.assertFalse(assets.IMAGE_URL.fullmatch(url))


@skipIf(np is None, "Install the local image search dependencies")
class GalleryScoringTests(TestCase):
    def test_nearest_three_and_centred_prototype_must_both_support_one_series(self):
        self.assertEqual(winner(np.array([.81, .74]), np.array([.53, .47])), 0)
        self.assertEqual(winner(np.array([.74, .81]), np.array([.47, .53])), 1)
        for nearest, centered in [
                ([.81, .80], [.50, .20]), ([.69, .62], [.50, .20]),
                ([.81, .74], [.20, .10]), ([.81, .74], [.35, .39]),
                ([.82, .76], [.50, .50]), ([.91, np.nan], [.75, .55]),
                ([.91, .81], [np.nan, .60]), ([.92], [.81])]:
            self.assertIsNone(winner(np.array(nearest), np.array(centered)))

    def test_duplicate_neighbours_do_not_count_as_multiple_frames_or_an_episode(self):
        a = np.array([[1.,0.,0.], [.99,.1,0.], [.99,0.,.1]])
        b = a[:,[1,0,2]]
        classifier = SeriesGallery({'series:tt1111111':a,'series:tt2222222':b})
        self.assertEqual(classifier.count, 6)
        self.assertEqual(classifier.vote(np.array([1.,0.,0.])), 'series:tt1111111')
        self.assertIsNone(classifier.vote(np.array([0.,0.,1.])))
        self.assertIsNone(classifier.vote(classifier.center))
        self.assertIsNone(classifier.vote(np.array([0.,np.inf,0.])))

    def test_one_signal_only_for_a_single_frame_and_never_reranks(self):
        clip = LocalClip.__new__(LocalClip)
        clip.cached = Mock(return_value=np.array([1., 0.]))
        clip.index = np.array([[.35, 0.], [.24, .1]])
        clip.refs = None
        clip.search = Mock()
        clip.search.lexical.group.side_effect = lambda pos: pos
        clip.search.hit.side_effect = lambda pos, weight: {"pos": pos}
        base = clip.top([b'image'])
        clip.gallery = Mock()
        clip.gallery.vote.return_value = 'series:tt1234567'
        clip.series_titles = Mock()
        check = {"key": "series:tt2345678", "clear": True}
        clip.series_titles.vote.return_value = check
        one = clip.top([b'image'])
        self.assertEqual(one[0].pop('series_vote'), 'series:tt1234567')
        self.assertEqual(one[0].pop('series_check'), check)
        self.assertEqual(one, base)
        self.assertEqual(clip.top([b'image', b'other']), base)
        clip.gallery.vote.assert_called_once()
        clip.series_titles.vote.assert_called_once()
        clip.gallery.vote.return_value = None
        clip.series_titles.vote.return_value = None
        self.assertEqual(clip.top([b'image']), base)
