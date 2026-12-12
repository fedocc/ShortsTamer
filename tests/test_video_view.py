"""Geometric checks of a portrait clip, independent of any film or model weights."""
from io import BytesIO
from unittest import TestCase, skipIf
from unittest.mock import Mock

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageOps
except ImportError:
    Image = None

from scripts.check_frame_matches import jpeg
from src.local_clip import ImageEncoder
from src.video_view import picture_band


@skipIf(Image is None, "Install the local image search dependencies")
class VideoViewTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        grid = rng.integers(10, 245, (48, 64, 3), dtype=np.uint8)
        self.content = Image.fromarray(grid).resize((288, 162))
        self.full = ImageOps.fit(self.content, (288, 512))

    def layout(self, style, height=162, shift=0):
        frame = self.full.filter(ImageFilter.GaussianBlur(12)) if style == "blur" else (
            self.full.copy() if style == "busy" else Image.new("RGB", self.full.size, style))
        draw = ImageDraw.Draw(frame)
        draw.text((34, 30), "Sample headline", fill="white", stroke_width=2, stroke_fill="black")
        draw.text((45, 416), "Third line", fill="white", stroke_width=2, stroke_fill="black")
        top = (frame.height - height) // 2 + shift
        frame.paste(self.content.resize((288, height)), (0, top))
        return frame, (top, top + height)

    def test_find_the_two_picture_edges_even_with_text_and_compression(self):
        for style in ("black", "white", "#151e25", "blur"):
            for h, shift in ((128, 0), (162, 16), (216, -10), (272, 0)):
                with self.subTest(style=style, h=h):
                    image, edges = self.layout(style, h, shift)
                    with Image.open(BytesIO(jpeg(image))) as frame:
                        band = picture_band(frame)
                    self.assertIsNotNone(band)
                    self.assertTrue(all(abs(i - j) <= 2 for i, j in zip(band, edges)), band)

    def test_keep_native_video_dark_scenes_and_incomplete_or_text_only_layouts_intact(self):
        dark = self.full.point(lambda value: value // 10)
        top_only = self.full.copy()
        top_only.paste("black", (0, 0, 288, 160))
        slate = Image.new("RGB", (288, 512))
        draw = ImageDraw.Draw(slate)
        draw.rectangle((0, 168, 288, 344), fill="white")
        draw.text((40, 221), "Title card", fill="black")
        for image in (self.content, self.full, self.full.convert("L"), dark, top_only, slate,
                      self.layout("busy")[0], self.layout("black", 40)[0], self.layout("black", 162, 92)[0],
                      self.layout("black")[0].resize((32, 54)), self.full.resize((100, 1000))):
            with self.subTest(size=image.size):
                self.assertIsNone(picture_band(image))

    def test_only_the_video_gallery_view_is_cropped_and_encoded_once(self):
        encoder = ImageEncoder.__new__(ImageEncoder)
        encoder.mean, encoder.std = np.zeros(3), np.ones(3)
        encoder.dimension = 3
        encoder.vision = Mock()
        encoder.vision.run.return_value = [np.ones((1, 3), dtype=np.float32)]
        encoder.output = "embedding"

        def encode(data, video=False):
            encoder.vision.reset_mock()
            if video:
                vector, limits = encoder.encode_video(data)
                self.assertEqual(vector.shape, (3,))
                self.assertEqual(limits, [342, 658] if data == raw else None)
            else:
                encoder.encode(data, padded=True)
            encoder.vision.run.assert_called_once()
            return encoder.vision.run.call_args.args[1]["pixel_values"]

        frame, _ = self.layout("black")
        raw = jpeg(frame)
        original, cropped = encode(raw), encode(raw, video=True)
        self.assertEqual(original.shape, (1, 3, 224, 224))
        self.assertFalse(np.array_equal(original, cropped))
        self.assertTrue(np.allclose(cropped[0, :, 0], 127 / 255))
        for data in (jpeg(self.full), jpeg(self.content)):
            self.assertTrue(np.array_equal(encode(data), encode(data, video=True)))

    def test_benchmark_keeps_the_same_source_and_uses_no_title_or_network(self):
        from scripts.check_video_view import portrait_views, detected, vote
        raw = jpeg(self.content)
        views = portrait_views(raw, "geometry")
        self.assertEqual(views, portrait_views(raw, "geometry"))
        style, ideal, edit, full = views
        self.assertIn(style, ("blur", "black"))
        self.assertEqual(detected(edit), ideal)
        self.assertIsNone(detected(full))
        movies, shows = Mock(), Mock()
        movies.compare.return_value = None, {"key": "other", "clear": False}
        self.assertIsNone(vote("movie_outside", movies, shows, "L", "B"))
        movies.compare.assert_called_once_with("L", "B", posters_only=True)
        shows.vote.assert_not_called()
        movies.compare.return_value = {"key": "first"}, {"key": "other", "clear": True}
        self.assertEqual(vote("movie", movies, shows, "L", "B")["key"], "first")
        vote("show_outside", movies, shows, "L", "B")
        shows.vote.assert_called_once_with("L", "B")


class WindowTests(TestCase):
    def test_early_button_and_later_pin_are_separate_outcomes(self):
        from scripts.check_video_windows import outcomes
        target = "tt8888888"
        correct = dict(id=target, guess=False)
        wrong = dict(id="tt1111111", guess=True)
        self.assertEqual(outcomes(target, dict(automatic=correct, early=wrong)),
                         dict(automatic="correct", first_available="wrong_or_unlinked"))
        self.assertEqual(outcomes(target, dict(automatic=None, early=wrong))["automatic"], "abstained")
        self.assertEqual(outcomes(target, dict(automatic=None, early=None))["first_available"], "abstained")
        for invalid in [dict(automatic=correct, early=None), dict(automatic=wrong, early=wrong)]:
            with self.assertRaises(ValueError):
                outcomes(target, invalid)

    def test_only_unique_outside_scenes_are_grouped_without_reshuffling(self):
        from scripts.check_video_windows import groups
        key = "series:tt1111111"
        def row(i, split):
            return dict(sha256=str(i), source_url=str(i), tvmaze_episode_id=-i, split=split)
        rows = [(key if i > 3 else "series:tt5555555", row(i, label))
                for i, label in enumerate(["ref", "dev", "test", "outside", "outside"], 1)]
        self.assertEqual(list(groups(rows[::-1])), [("tt1111111", [row(4, "outside"), row(5, "outside")])])
        with self.assertRaises(ValueError):
            list(groups(rows + [rows[-1]]))
        with self.assertRaises(ValueError):
            list(groups(rows + [(key, row(6, "ref"))]))
