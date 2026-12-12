"""Verify that the larger set can detect a conflict without guessing an episode."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf
from unittest.mock import patch

from scripts import series_titles as catalogue
from src.series_titles import SeriesTitles, agreement, paired_leader

try:
    import numpy as np
except ImportError:
    np = None


class SelectionTests(TestCase):
    def test_only_the_locked_selection_may_define_title_ids(self):
        labels = catalogue.selection()
        self.assertEqual(len(labels), 850)
        self.assertEqual(list(labels), sorted(labels))
        self.assertEqual(len(set(labels.values())), 845)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "titles.jsonl"
            path.write_text("{}\n")
            with patch.object(catalogue, "SOURCE", path), self.assertRaises(ValueError):
                catalogue.selection()


@skipIf(np is None, "Install the local image search dependencies")
class SeriesTitlesTests(TestCase):
    def test_partial_agreement_requires_two_unique_mean_leaders_and_opt_in(self):
        scores = np.array([[[.3, .29], [.25, .26]], [[.31, .29], [.29, .28]]])
        self.assertIsNone(paired_leader(scores))
        scores[0, 0, 0] = .32
        self.assertEqual(paired_leader(scores), 0)
        self.assertIsNone(agreement(scores))
        model = SeriesTitles({"tt1111111":"A","tt2222222":"B"}, scores[..., None])
        self.assertIsNone(model.vote(np.ones(1)))
        self.assertEqual(model.vote(np.ones(1), include_partial=True), {"key":"series:tt1111111","partial":True})
        scores[1,0,1] = .42
        self.assertIsNone(paired_leader(scores))
        scores[1,0,1] = np.nan
        self.assertIsNone(paired_leader(scores))

    def test_every_ranking_needs_a_unique_winner_and_both_mean_margins_must_be_clear(self):
        base = np.array([[[.35, .29, .21], [.32, .29, .22]],
                         [[.27, .23, .19], [.28, .20, .21]]])
        self.assertEqual(agreement(base), (0, True))
        self.assertEqual(agreement(base[:, :, ::-1]), (2, True))
        close = base.copy()
        close[1, :, 1] = .265
        self.assertEqual(agreement(close), (0, False))
        for value in (.35, .42, np.nan, np.inf):
            scores = base.copy()
            scores[0, 0, 1] = value
            self.assertIsNone(agreement(scores))
        self.assertIsNone(agreement(base[:1]))
        self.assertIsNone(agreement(base[:, :, :1]))

    def test_remakes_are_competitors_but_never_an_unambiguous_result(self):
        names = {"tt1111111": "Title", "tt2222222": "title", "tt3333333": "Another"}
        matrix = np.tile(np.eye(3), (2, 2, 1, 1))
        model = SeriesTitles(names, matrix)
        self.assertIsNone(model.vote(np.array([1., 0., 0.])))
        self.assertIsNone(model.vote(np.array([0., 1., 0.])))
        self.assertIsNone(model.vote(np.array([0., 0., 0.])))
        self.assertEqual(model.vote(np.array([0., 0., 1.])), {"key": "series:tt3333333", "clear": True})

    def test_cache_is_bound_to_labels_shape_and_digest_and_never_uses_pickle(self):
        names = {"tt1111111": "One", "tt2222222": "Two"}
        with TemporaryDirectory() as tmp, patch("src.series_titles.selection", return_value=names):
            path = Path(tmp).resolve() / "titles.f32"
            meta = path.with_suffix(".sha256")
            self.assertIsNone(SeriesTitles.optional(path))
            matrix = np.tile(np.eye(2, 512, dtype="<f4"), (2, 2, 1, 1))
            data = matrix.tobytes()
            path.write_bytes(data)
            self.assertIsNone(SeriesTitles.optional(path))
            meta.write_bytes(catalogue.checksum(names, data))
            self.assertEqual(SeriesTitles.optional(path).keys, ("series:tt1111111", "series:tt2222222"))
            meta.write_bytes(catalogue.checksum(dict(reversed(list(names.items()))), data))
            self.assertIsNone(SeriesTitles.optional(path))
            for corrupted in (data[:-1], data + b'X', bytes(len(data)), (matrix * np.nan).tobytes()):
                path.write_bytes(corrupted)
                meta.write_bytes(catalogue.checksum(names, corrupted))
                self.assertIsNone(SeriesTitles.optional(path))
            path.unlink()
            second = path.parent / "other.bin"
            second.write_bytes(data)
            path.symlink_to(second)
            meta.write_bytes(catalogue.checksum(names, data))
            self.assertIsNone(SeriesTitles.optional(path))
