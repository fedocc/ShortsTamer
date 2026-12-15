"""The offline pilot, full demonstration and evaluations must remain separate entry points."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import open_demo, prepare_demo, reproduce


class DemoTests(unittest.TestCase):
    def test_explicit_demo_can_be_started_without_running_benchmarks(self):
        for extras, port in (([], 7344), (["--port", "7347"], 7347)):
            with patch.object(sys, "argv", ["reproduce", "--demo", *extras]), \
                    patch("scripts.prepare_demo.prepare_demo") as prepare, \
                    patch("scripts.defense.execute") as serve, \
                    patch("scripts.third_study.evaluate") as evaluate:
                reproduce.main()
            prepare.assert_called_once_with(port)
            evaluate.assert_not_called()
            args = serve.call_args.args[0]
            self.assertTrue(args.demo and args.serve and args.media and args.third and args.cascade)
            self.assertEqual(args.port, port)
            self.assertFalse(args.complete or args.pilot)

    def test_live_and_archived_demo_modes(self):
        for command, live, media in ((["--v3-demo"], False, True), (["--live", "--core-only"], True, False),
                                     (["--live", "--episodes", "--dialogue-corpus", "local"], True, False),
                                     (["--live", "--media", "--dialogue-index", "own.db"], True, True)):
            with patch.object(sys, "argv", ["reproduce", *command]), \
                    patch("scripts.prepare_demo.prepare_demo") as prepare, \
                    patch("scripts.defense.execute") as serve:
                reproduce.main()
            args = serve.call_args.args[0]
            self.assertEqual(args.port, 7344)
            self.assertEqual(args.cascade, live)
            self.assertEqual(args.media, media)
            self.assertEqual(prepare.called, not live)
            self.assertEqual(args.core_only, "--core-only" in command)
            self.assertEqual(args.episodes, "--episodes" in command)
            if "--dialogue-corpus" in command:
                self.assertEqual(args.dialogue_corpus, Path("local"))
            if "--dialogue-index" in command:
                self.assertEqual(args.dialogue_index, Path("own.db"))
        for bad in (["--live", "--demo"], ["--live", "--pilot"], ["--live", "--queries", "file"],
                    ["--v3-demo", "--core-only"], ["--third", "--dialogue-index", "file"],
                    ["--v3-demo", "--episodes"], ["--pilot", "--dialogue-corpus", "local"],
                    ["--live", "--dialogue-corpus", "local", "--dialogue-index", "file"]):
            with patch.object(sys, "argv", ["reproduce", *bad]), redirect_stderr(StringIO()), \
                    self.assertRaises(SystemExit) as failure:
                reproduce.main()
            self.assertEqual(failure.exception.code, 2)

    def test_no_overwriting_results_or_reusing_conflicting_ports(self):
        for extra in (["--gallery"], ["--third"], ["--fresh"], ["--fp32"], ["--output-dir", "folder"],
                      ["--queries", "file"], ["--compare-articles"], ["--repeats", "3"], ["--port", "65536"]):
            with patch.object(sys, "argv", ["reproduce", "--demo", *extra]), redirect_stderr(StringIO()), \
                    self.assertRaises(SystemExit) as error, patch("scripts.prepare_demo.prepare_demo") as run:
                reproduce.main()
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()
        with patch("scripts.prepare_demo.socket") as probe, patch("scripts.prepare_demo.prepare_gallery") as build:
            probe.return_value.__enter__.return_value.connect_ex.return_value = 0
            with self.assertRaisesRegex(ValueError, "already in use"):
                prepare_demo.prepare_demo(7344)
            build.assert_not_called()

    def test_full_media_health(self):
        good = dict(article_version=3, movie_count=42207, movie_pictures=True, reference_movies=26,
                    video_examples=["a", "b"], local_clip=True, audio=True, image_samples=["a", "b", "c"])
        self.assertTrue(open_demo.demo_ready(good))
        for key in good:
            self.assertFalse(open_demo.demo_ready({**good, key: None}), key)
        self.assertFalse(open_demo.demo_ready({**good, "article_version": 2}))
        self.assertFalse(open_demo.demo_ready({**good, "reference_movies": 25}))

    def test_launcher_reuses_only_ready_demo_and_keeps_pilot_independent(self):
        with patch.object(sys, "argv", ["demo", "--no-browser", "--defense"]), \
                patch("scripts.open_demo.ready", return_value=True) as ready, \
                patch("scripts.open_demo.subprocess.Popen") as spawn, redirect_stdout(StringIO()):
            self.assertEqual(open_demo.main(), 0)
            self.assertEqual(ready.call_args.args[1:], ("http://127.0.0.1:7344/", "LambdaMART"))
            self.assertTrue(ready.call_args.kwargs["movie_pictures"])
            spawn.assert_not_called()
        for flags, expected in (([], ["--pilot", "--serve", "--media"]), (["--defense"], ["--demo"]),
                                (["--live"], ["--live", "--media"])):
            with patch.object(sys, "argv", ["demo", "--no-browser", *flags]), \
                    patch("scripts.open_demo.ready", side_effect=[False, True]), \
                    patch("scripts.open_demo.subprocess.Popen") as spawn, redirect_stdout(StringIO()):
                spawn.return_value.wait.return_value = 0
                self.assertEqual(open_demo.main(), 0)
                spawn.assert_called_once_with([sys.executable, "run.py", *expected])

    def test_verify_gallery_stills_before_reuse(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"example preview"
            digest = sha256(data).hexdigest()
            records = [{"covered": True, "target_id": "wiki:42"}, {"covered": False, "target_id": "wiki:1"}]
            manifest = root / "stills.json"
            image = root / ("42-" + digest[:16] + ".jpg")
            def available():
                return prepare_demo.ready_previews(records, root)
            for value in (None, {}, {"wiki:42": 0}, {"wiki:42": "../image"}, {"wiki:42": digest}):
                manifest.write_text(json.dumps(value))
                self.assertFalse(available())
            image.write_bytes(data)
            self.assertTrue(available())
            image.write_bytes(b"other")
            self.assertFalse(available())

    def test_no_extra_download_or_compute_on_a_warm_start(self):
        gallery = SimpleNamespace(ids=range(26))
        records = [{"file_id": 37357685}]
        with patch("scripts.gallery_index.load", return_value=(gallery, {})), \
                patch("scripts.gallery_index.build") as build, patch("scripts.prepare_demo.obtain") as obtain, \
                patch("scripts.prepare_demo.ready_previews", return_value=True), \
                patch("scripts.prepare_demo.paths", return_value=(Path(__file__), None)), \
                patch("scripts.prepare_demo.local_stills") as previews:
            prepare_demo.prepare_gallery(records)
        build.assert_not_called()
        obtain.assert_not_called()
        previews.assert_not_called()

    def test_build_only_missing_resources_and_fail_on_incomplete_references(self):
        records = [{"file_id": 37357685}]
        for size in (25, 26):
            gallery = SimpleNamespace(ids=range(size))
            with patch("scripts.gallery_index.load", return_value=(None, None)), \
                    patch("scripts.gallery_index.build", return_value=(gallery, {})) as build, \
                    patch("scripts.prepare_demo.ready_previews", side_effect=[False, True]), \
                    patch("scripts.prepare_demo.local_stills") as previews:
                if size == 25:
                    with self.assertRaisesRegex(ValueError, "Missing"):
                        prepare_demo.prepare_gallery(records)
                else:
                    prepare_demo.prepare_gallery(records)
            build.assert_called_once()
            previews.assert_called_once_with(records)

    def test_missing_optional_poster_cannot_break_the_demo(self):
        from scripts import movie_art
        with TemporaryDirectory() as tmp, patch.object(movie_art, "FOLDER", Path(tmp)), \
                patch.object(movie_art.Client, "read", side_effect=OSError("offline")), redirect_stdout(StringIO()):
            self.assertEqual(movie_art.prepare_posters(optional=True), 0)
            with self.assertRaises(OSError):
                movie_art.prepare_posters()
            self.assertFalse(any(Path(tmp).iterdir()))
