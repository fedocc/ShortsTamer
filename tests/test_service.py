"""Exercise the HTTP handler and a disposable miniature corpus without opening sockets."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.server import Backend, Handler, text_match


class LocalRequest:
    def __init__(self, request):
        self.input, self.output = BytesIO(request), bytearray()

    def settimeout(self, seconds):
        pass

    def makefile(self, mode, buffering):
        return self.input

    def sendall(self, block):
        self.output.extend(block)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = path = Path(temp.name)
        rows = [
            dict(document_id=f'doc-{i}', target_scope='movie', target_id=f'tt{num:07d}',
                 title=f'Film {num}', year=2020, retrieval_text=text,
                 record_type='subtitle_fragment', release_id='fixture')
            for i, (num, text) in enumerate([(1, 'Ночной поезд вёз золотые монеты на север'),
                                            (1, 'Ночной поезд вёз золотые монеты на юг'),
                                            (2, 'Городской поезд на станции'),
                                            (3, 'Поезд и пассажиры'),
                                            (4, 'Поезд и проводник')])
        ]
        data = path / 'windows.jsonl'
        data.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        entry = dict(path=data.name, record_type='subtitle_fragment', rows=len(rows),
                     sha256=sha256(data.read_bytes()).hexdigest())
        (path / 'manifest.json').write_text(json.dumps(dict(status='validated', release_id='fixture',
                                                           files=[entry])), encoding='utf-8')
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        with patch('src.visual.Vision.from_environment') as external:
            self.backend = Backend(path, db, path / 'cache')
            external.assert_not_called()

    def request(self, route, payload=None, *, origin=None, host='127.0.0.1:7340', token=True):
        method = 'POST' if payload is not None else 'GET'
        raw = json.dumps(payload).encode() if payload is not None else b''
        headers = [f'{method} {route} HTTP/1.1', f'Host: {host}', 'Content-Type: application/json',
                   f'Content-Length: {len(raw)}']
        if origin:
            headers.append('Origin: ' + origin)
        if token:
            headers.append('X-ShortsTamer: 1')
        client = LocalRequest(('\r\n'.join(headers) + '\r\n\r\n').encode() + raw)
        Handler(client, ('127.0.0.1', 42), SimpleNamespace(server_port=7340, backend=self.backend))
        head, body = bytes(client.output).split(b'\r\n\r\n', 1)
        return int(head.split()[1]), head, body

    def test_ui_local_assets_and_origin(self):
        for path, mime in [('/', b'text/html'), ('/app.js', b'text/javascript'), ('/app.css', b'text/css')]:
            code, headers, body = self.request(path)
            self.assertEqual(code, 200)
            self.assertIn(mime, headers)
            self.assertIn(b"frame-ancestors 'none'", headers)
            self.assertTrue(body)
        self.assertEqual(self.request('/../server.py')[0], 404)
        self.assertEqual(self.request('/', host='wrong.invalid:7340')[0], 403)
        self.assertEqual(self.request('/health', origin='http://localhost:7340')[0], 403)
        self.assertEqual(self.request('/health', origin='http://127.0.0.1:9999')[0], 403)
        self.assertEqual(self.request('/health', origin='chrome-extension://' + 'b'*32)[0], 200)

    def test_frozen_experiments_use_only_named_assets_and_checked_data(self):
        for path, mime in (('/results', b'text/html'), ('/results.css', b'text/css'),
                           ('/results.js', b'text/javascript'), ('/results.json', b'application/json')):
            code, headers, body = self.request(path)
            self.assertEqual(code, 200)
            self.assertIn(mime, headers)
            self.assertIn(b"frame-ancestors 'none'", headers)
            self.assertTrue(body)
        self.assertEqual(len(json.loads(body)['sets']['community']['rows']), 110)
        for path in ('/results.json?path=test', '/experiments/defense/third-community.json'):
            self.assertEqual(self.request(path)[0], 404)
        with patch("scripts.results_page.payload", side_effect=ValueError("broken manifest")):
            code, _, body = self.request('/results.json')
            self.assertEqual(code, 503)
            self.assertNotIn(b'broken manifest', body)

    def test_trailer_examples_are_local_and_allowlisted(self):
        self.assertEqual(self.request('/example-a.webm')[0], 404)
        self.backend.demo_clips = {"a": b"offline media"}
        self.assertEqual(json.loads(self.request('/health')[2])['video_examples'], ['a'])
        code, head, body = self.request('/example-a.webm')
        self.assertEqual((code, body), (200, b"offline media"))
        self.assertIn(b'Content-Type: video/webm\r\n', head)
        self.assertIn(b'Cache-Control: no-store', head)
        for path in ('/example-b.webm', '/example-a.webm?name', '/example-x.webm', '/example-../a.webm'):
            self.assertEqual(self.request(path)[0], 404)
        self.assertEqual(self.request('/example-a.webm', origin='https://example.org')[0], 403)

    def test_search_distinct_top_three_and_abstention(self):
        payload = {'text': 'поезд'}
        self.assertEqual(self.request('/search', payload, token=False)[0], 403)
        self.assertEqual(self.request('/search', payload, origin='https://invalid.test')[0], 403)
        code, _, raw = self.request('/search', payload, origin='http://127.0.0.1:7340')
        result = json.loads(raw)
        self.assertEqual(code, 200)
        self.assertEqual(len({h['target_id'] for h in result['hits']}), 3)
        self.assertTrue(all(h['text'] and h['record_type'] for h in result['hits']))
        self.assertEqual(result['ranking'], 'bm25')
        self.assertGreaterEqual(result['search_ms'], 0)
        self.assertIsNone(result['match'])
        self.assertIsNone(self.backend.find('неизвестный')['match'])
        self.assertEqual(self.request('/search', {'text': '   '})[0], 400)

    def test_only_indexed_jpeg_previews_by_target(self):
        route = '/preview/tt0000001.jpg'
        self.assertEqual(self.request(route)[0], 404)
        self.assertEqual(json.loads(self.request('/health')[2])['image_samples'], [])
        samples = [{'target_id': 'tt0000001', 'title': 'Film 1'}]
        jpeg = b'\xff\xd8\xfftest\xff\xd9'
        self.backend.local_clip = SimpleNamespace(
            ref_groups=[0], image_samples=samples, preview={'tt0000001': jpeg}.get)
        self.assertEqual(json.loads(self.request('/health')[2])['image_samples'], samples)
        code, headers, body = self.request(route, token=False)
        self.assertEqual((code, body), (200, jpeg))
        self.assertIn(b'Content-Type: image/jpeg\r\n', headers)
        self.assertIn(b'X-Content-Type-Options: nosniff', headers)
        self.assertEqual(self.request(route, origin='https://invalid.test')[0], 403)
        self.assertEqual(self.request(route, {})[0], 404)
        for path in ('tt0000002.jpg', '../sample.mp4', 'tt0000001.jpg?x', 'tt0000001.png',
                     'tt123456.jpg', 'tt1234567890123.jpg', '%2e%2e/server.py'):
            with self.subTest(path=path):
                self.assertEqual(self.request('/preview/' + path)[0], 404)

    def test_match_only_when_first_candidate_has_support(self):
        q = 'Ночной поезд вёз золотые монеты'
        result = self.backend.find(q)
        self.assertEqual(result['match']['title'], 'Film 1')
        self.assertIsNone(text_match(q, result['hits'][::-1]))
        self.assertFalse(self.backend.health()['visual'])
        self.assertEqual(len(self.backend.health()['samples']), 3)

    def test_health_describes_loaded_gallery_without_opening_photos(self):
        art = self.backend.cover_art
        initial = self.backend.health()
        self.assertRegex(initial["server_version"], r"^\d+\.\d+\.\d+$")
        self.assertFalse(initial["movie_pair"])
        self.assertEqual(initial["gallery_count"], 0)
        self.assertEqual(initial["photo_count"], initial["thumbnail_count"])
        with (patch.object(art, "photos", side_effect=AssertionError),
              patch.object(art, "extras", {"movie": [1], "show": [2,3]}),
              patch.object(art, "films", SimpleNamespace(compare=lambda:None))):
            live = json.loads(self.request('/health')[2])
            self.assertTrue(live["movie_pair"])
            self.assertEqual(live["gallery_count"], 2)
            self.assertEqual(live["photo_count"], live["thumbnail_count"] + 3)

    def test_thumbnail_ids_headers_and_local_access(self):
        self.assertEqual(self.request('/thumb/tt0000001.jpg')[0], 404)
        with patch.object(self.backend.cover_art, 'thumbnail', return_value=b'jpeg') as thumbnail:
            for target in ('tt0000001', 'tt123456789012', 'ruwiki-train:0', 'ruwiki-train:12345678',
                           'episode-group:tt0386676:classy-christmas'):
                code, headers, body = self.request(f'/thumb/{target}.jpg', token=False)
                self.assertEqual((code, body), (200, b'jpeg'))
                self.assertIn(b'Content-Type: image/jpeg\r\n', headers)
                self.assertIn(b'X-Content-Type-Options: nosniff', headers)
                self.assertIn(b'Cache-Control: no-store', headers)
                thumbnail.assert_called_with(target)
            thumbnail.reset_mock()
            for target in ('tt123456', 'tt1234567890123', 'ruwiki-train%3A1', 'ruwiki-train:123456789',
                           'ruwiki-train:', 'episode-group:tt0386676:other', '../private', 'tt0000001.jpg?'):
                self.assertEqual(self.request(f'/thumb/{target}.jpg')[0], 404)
            path = '/thumb/tt0000001.jpg'
            self.assertEqual(self.request(path, {})[0], 404)
            self.assertEqual(self.request(path, origin='https://invalid.test')[0], 403)
            self.assertEqual(self.request(path, host='wrong.invalid:7340')[0], 403)
            thumbnail.assert_not_called()

    def test_series_art_is_bound_to_the_series_and_both_photos_must_exist(self):
        show, episode = 'tt4520300', 'tt1209900'
        hit = dict(target_id=episode, target_scope='episode', series_imdb_id=show,
                   title='Morning', series_title='Spring', text='The first day')
        hint = dict(target_id=show, title='Spring', series_imdb_id=show, tvmaze_show_id=81)
        posters = SimpleNamespace(hint=lambda k: hint if k=='series:'+show else None)
        self.backend.local_clip = SimpleNamespace(series_posters=posters)
        art = self.backend.cover_art
        art.show_posters = {show: 'dummy'}
        for missing in (episode, show, None):
            with self.subTest(missing=missing), patch.object(
                    art, "thumbnail", side_effect=lambda key: None if key == missing else b"jpeg"):
                result = self.backend._public_hit(hit)
                self.assertEqual('thumbnail' in result, missing != episode)
                self.assertEqual(result.get('series_art'), hint if missing is None else None)
                self.assertNotIn('series_art', self.backend._public_hit(dict(hit, series_imdb_id='tt0000001')))
        with patch.object(art, 'thumbnail', return_value=b'jpeg'):
            hint['target_id'] = 'tt0000002'
            self.assertNotIn('series_art', self.backend._public_hit(hit))

    def test_gallery_numbers_are_strict_and_only_stored_jpegs_are_served(self):
        with patch.object(self.backend.cover_art, "photos", return_value=(b"one", b"two", b"three")) as get:
            for n, value in enumerate((b"one", b"two", b"three"), 1):
                part = f"/{n}" if n > 1 else ""
                code, headers, body = self.request(f"/thumb/tt0000001{part}.jpg", token=False)
                self.assertEqual((code, body), (200, value))
                self.assertIn(b"X-ShortsTamer-Photos: 3\r\n", headers)
                self.assertIn(b"Access-Control-Expose-Headers: X-ShortsTamer-Photos", headers)
                self.assertIn(b"Content-Type: image/jpeg", headers)
                get.assert_called_with("tt0000001")
            get.reset_mock()
            for target in ("tt0000001/1", "tt0000001/0", "tt0000001/4", "tt0000001/02", "tt0000001/-1",
                           "tt0000001/3/2", "tt0000001%2F2", "../tt0000001/2", "ruwiki-train:3/2", "tt123/2"):
                self.assertEqual(self.request(f"/thumb/{target}.jpg")[0], 404, target)
            path = "/thumb/tt0000001/2.jpg"
            self.assertEqual(self.request(path, origin="https://invalid.test")[0], 403)
            self.assertEqual(self.request(path, host="wrong.invalid:7340")[0], 403)
            self.assertEqual(self.request(path, {})[0], 404)
            get.assert_not_called()
            get.return_value = (b"one",)
            code, headers, body = self.request(path)
            self.assertEqual(code, 404)
            self.assertNotIn(b"X-ShortsTamer-Photos", headers)
            self.assertNotIn(b"one", body)

    def test_thumbnails_and_parent_series_on_both_search_paths(self):
        class Thumbnails(dict):
            thumbnail = dict.get

        self.backend.cover_art = Thumbnails({'tt0000001': b'jpeg'})
        self.assertEqual(json.loads(self.request('/health')[2])['thumbnail_count'], 1)
        episode = self.backend.search.hit(0, .9) | dict(target_scope='episode', series_imdb_id='tt1234567')
        hits = [episode, self.backend.search.hit(2, .5)]
        self.backend.local_clip = SimpleNamespace(
            first={0: 0}, ref_groups=[], mode='clip+plots', previews={}, top=lambda _: hits)
        with patch.object(self.backend, 'text_hits', return_value=hits), \
                patch('src.server.decode_frames', side_effect=lambda values: [b'frame'] if values else []):
            for body in ({'text': 'поезд'}, {'localFrames': ['x'], 'localConsent': True}):
                code, _, raw = self.request('/search', body)
                self.assertEqual(code, 200)
                first, second = json.loads(raw)['hits']
                self.assertTrue(first['thumbnail'])
                self.assertEqual(first['series_imdb_id'], 'tt1234567')
                self.assertNotIn('thumbnail', second)
                self.assertNotIn('preview', first)

    def test_final_overrides_hybrid(self):
        self.backend.dense = object()
        self.backend.reranker = object()
        self.backend.ranking = 'final'
        with patch.object(self.backend.search, 'compare', return_value={'final': [42], 'hybrid': [8]}) as compare:
            self.assertEqual(self.backend.text_hits('abc'), [42])
            compare.assert_called_once_with('abc', 3, self.backend.dense, 512, self.backend.reranker)

    def test_local_clip_requires_separate_consent_and_no_remote_branch(self):
        self.assertEqual(self.request('/lab')[0], 200)
        with patch('src.server.decode_frames', return_value=[b'frame']):
            body = {"localFrames":["x"]}
            self.assertEqual(self.request('/search', body)[0], 403)
            body["localConsent"] = True
            self.assertEqual(self.request('/search', body | {"frames":["x"]})[0], 400)
            self.assertEqual(self.request('/search', body)[0], 503)
            self.backend.local_clip = SimpleNamespace(
                first={0:0}, ref_groups=[], mode="clip+plots", previews={},
                top=lambda _: [self.backend.search.hit(0, .8)])
            with patch.object(self.backend, "visual_evidence") as remote:
                code, _, raw = self.request('/search', body)
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(raw)["hits"][0]["via"], ["clip"])
                remote.assert_not_called()

    def test_local_previews_do_not_require_visual_support(self):
        strong = self.backend.search.hit(0, .8) | dict(reference=True, near_duplicate=True)
        weak = self.backend.search.hit(2, .4) | dict(reference=False, near_duplicate=False)
        self.backend.local_clip = SimpleNamespace(
            first={0: 0, 1: 2}, ref_groups=[0, 1], mode="clip+references",
            previews={'tt0000001', 'tt0000002'}, top=lambda _: [strong, weak])
        payload = {'localFrames': ['x'], 'localConsent': True, 'text': 'Ночной поезд'}
        with patch('src.server.decode_frames', return_value=[b'frame']):
            code, _, raw = self.request('/search', payload)
        self.assertEqual(code, 200)
        hits = {row['target_id']: row for row in json.loads(raw)['hits']}
        first = hits['tt0000001']
        self.assertEqual(first['via'], ['text', 'clip'])
        self.assertTrue(first['preview'] and first['reference'] and first['near_duplicate'])
        self.assertTrue(hits['tt0000002']['preview'])
        self.assertNotIn('near_duplicate', hits['tt0000002'])
        self.assertNotIn('preview', list(hits.values())[2])
        self.assertNotIn('preview', self.backend.find('Ночной поезд')['hits'][0])

    def test_single_frame_title_evidence_excludes_text_and_multiple_frames(self):
        key = 'movie:tt0000001'
        hit = self.backend.search.hit(0, .8) | dict(reference=True, title_vote=key, title_still_agree=True,
                                                   still_vote=key, clear_still=True, title_in_plots=True, title_plot_agree=True)
        self.backend.local_clip = SimpleNamespace(first={0:0}, ref_groups=[], mode="clip+plots",
                                                  previews={}, top=lambda _: [hit])
        one = self.backend.find_local('', [b'img'])['hits'][0]
        self.assertEqual(one['title_vote'], key)
        self.assertEqual(one['still_vote'], key)
        for signal in ['title_still_agree','clear_still','title_plot_agree','title_in_plots']:
            self.assertTrue(one[signal])
        for text, frames in [('query', [b'img']), ('', [b'img', b'other'])]:
            for result in self.backend.find_local(text, frames)['hits']:
                self.assertNotIn('title_vote', result)
                for signal in ['still_vote','title_still_agree','clear_still','title_plot_agree','title_in_plots']:
                    self.assertNotIn(signal, result)

    def test_context_hint_only_on_first_local_image_hit_without_text_or_poster(self):
        backend = self.backend
        rows = [backend.search.hit(i,.2) | dict(nonfilm_hint=True, documentary_hint=True,object_hint=True,
                                                 street_hint=True,
                                                 series_vote='series:tt1234567',title_reference=True,
                                                 series_caution='series:tt9999999',
                                                 series_check={"key":"series:tt2345678","clear":True})
                for i in [0,2]]
        backend.local_clip = SimpleNamespace(first={0:0,1:2},ref_groups=[],mode='clip+plots',
                                              previews={},top=lambda _: rows)
        first, second = backend.find_local('',[b'frame'])['hits']
        for flag in ('nonfilm_hint', 'documentary_hint', 'object_hint', 'street_hint', 'series_vote', 'series_check',
                     'series_caution', 'title_reference'):
            self.assertTrue(first[flag])
            self.assertNotIn(flag, second)
        for text,frames in [('clue',[b'frame']), ('',[b'frame',b'frame'])]:
            for hit in backend.find_local(text,frames)['hits']:
                self.assertNotIn('nonfilm_hint',hit)
                self.assertNotIn('street_hint',hit)
                self.assertNotIn('documentary_hint',hit)
                self.assertNotIn('object_hint',hit)
                self.assertNotIn('series_vote',hit)
                self.assertNotIn('series_check',hit)
                self.assertNotIn('series_caution',hit)
                self.assertNotIn('title_reference',hit)
        backend.cover_art = SimpleNamespace(poster_copy_count=1,match_poster=lambda frames:2,
                                           thumbnail=lambda tid:None)
        hits = backend.find_local('',[b'frame'])['hits']
        self.assertTrue(hits[0]['poster_copy'])
        for hit in hits:
            self.assertNotIn('nonfilm_hint',hit)
            self.assertNotIn('street_hint',hit)
            self.assertNotIn('documentary_hint',hit)
            self.assertNotIn('object_hint',hit)
            self.assertNotIn('series_vote',hit)
            self.assertNotIn('series_check',hit)
            self.assertNotIn('series_caution',hit)
            self.assertNotIn('title_reference',hit)

    def test_optional_title_check_is_limited_to_public_single_frame_data(self):
        backend = self.backend
        hint = dict(title="Film 1",target_id='tt0000001')
        check = dict(key="movie:tt0000001",hint=hint,clear=True)
        rows = [backend.search.hit(i,.2) | dict(title_check=check) for i in [0,2]]
        clip = SimpleNamespace(first={0:0,1:2},ref_groups=[],mode='clip+plots',image_samples=[],
                               previews={'tt0000001':object()},top=lambda _: rows,title_pairs=object())
        backend.local_clip = clip
        self.assertTrue(backend.health()['local_title_check'])
        first, second = backend.find_local('',[b'frame'])['hits']
        self.assertEqual(first['title_check'],check)
        self.assertNotIn('title_check',second)
        for text,frames in [('clue',[b'frame']), ('',[b'frame',b'other'])]:
            for hit in backend.find_local(text,frames)['hits']:
                self.assertNotIn('title_check',hit)
        clip.previews.clear()
        self.assertEqual(backend.find_local('',[b'frame'])['hits'][0]['title_check'],{})
        rows[0]['title_check'] = {}
        self.assertEqual(backend.find_local('',[b'frame'])['hits'][0]['title_check'],{})
        rows[0]['near_duplicate'] = True
        self.assertNotIn('title_check',backend.find_local('',[b'frame'])['hits'][0])

    def test_title_only_guesses_prefer_the_checked_show_gallery_without_guessing_an_episode(self):
        backend = self.backend
        show, episode = 'tt4520300', 'tt1209900'
        key = 'series:' + show
        hint = dict(target_id=episode, series_imdb_id=show, title='Spring')
        poster = dict(hint, target_id=show, tvmaze_show_id=81)
        check = dict(key=key, hint=hint, clear=True)
        rows = [backend.search.hit(0, .2) | dict(title_hint=hint, title_vote=key, title_check=check)]
        art = backend.cover_art
        art.show_posters = {show: 'dummy'}
        posters = SimpleNamespace(hint=lambda k: poster if k == key else None)
        backend.local_clip = SimpleNamespace(first={0: 0}, ref_groups=[], mode='clip+plots', image_samples=[],
                                             series_posters=posters, previews={episode: object()}, top=lambda _: rows)

        def find():
            return backend.find_local('', [b'frame'])['hits'][0]

        with patch.object(art, 'thumbnail', return_value=b'jpeg'):
            result = find()
            self.assertEqual(result['title_hint'], poster)
            self.assertEqual(result['title_check'], dict(check, hint=poster))
            self.assertEqual(check['hint']['target_id'], episode)
            for bad in (dict(title='Other'), dict(target_id='tt1234567'), dict(series_imdb_id='tt1234567')):
                with self.subTest(bad=bad), patch.object(posters, 'hint', return_value=poster | bad):
                    result = find()
                    self.assertEqual((result['title_hint'], result['title_check']), (hint, check))
            rows[0]['title_check'] = dict(check, key='series:tt0000001')
            self.assertEqual(find()['title_check']['hint'], hint)
            backend.local_clip.previews.clear()
            self.assertNotIn('title_hint', find())
            self.assertEqual(find()['title_check'], {})
        backend.local_clip.previews = {episode: object()}
        with patch.object(art, 'thumbnail', return_value=None):
            self.assertEqual(find()['title_hint'], hint)

    def test_scene_check_is_scoped_to_one_video_frame_and_verified_poster(self):
        backend = self.backend
        rows = [backend.search.hit(i, .2) for i in [0, 2]]
        calls = []
        key = "series:tt0000031"
        official = dict(target_id="tt0000031", series_imdb_id="tt0000031", title="Example")
        flags = dict(key=key, clear=True, named=True, supported=False, visual=False)
        def check(data, vector):
            calls.append((data, vector))
            return dict(flags, hint={"title":"Not a catalogue label"}, episode=17)
        scenes = SimpleNamespace(count=25, keys=(key, "series:tt0000032"), check=check)
        backend.local_clip = SimpleNamespace(first={0:0,1:2}, ref_groups=[], mode="clip+plots",
            previews={}, image_samples=[], top=lambda _:rows, cached=lambda _:1,
            series_scenes=scenes, series_posters=SimpleNamespace(hint=lambda k:official if k==key else None))
        self.assertEqual(backend.health()["series_scene_count"], 25)
        self.assertEqual(backend.health()["series_scene_shows"], 2)
        backend.cover_art.show_posters["tt0000031"] = object()
        with patch.object(backend.cover_art, "thumbnail", return_value=b"known") as thumb:
            for args in [("query", [b"a"], True), ("", [b"a", b"b"], True), ("", [b"a"], False)]:
                for hit in backend.find_local(args[0], args[1], video=args[2])["hits"]:
                    self.assertNotIn("scene_check", hit)
                    self.assertNotIn("scene_evaluated", hit)
            rows[0]["near_duplicate"] = True
            self.assertNotIn("scene_check", backend.find_local("", [b"a"], video=True)["hits"][0])
            rows[0].pop("near_duplicate")
            self.assertFalse(calls)
            first, second = backend.find_local("", [b"b"], video=True)["hits"]
            self.assertEqual(first["scene_check"], dict(flags, hint=official))
            self.assertNotIn("scene_check", second)
            self.assertTrue(first["scene_evaluated"])
            self.assertNotIn("scene_evaluated", second)
            self.assertEqual(calls, [(b"b", 1)])
            thumb.return_value = None
            self.assertNotIn("scene_check", backend.find_local("", [b"x"], video=True)["hits"][0])
            scenes.check = lambda data, vector: None
            abstain = backend.find_local("", [b"y"], video=True)["hits"][0]
            self.assertTrue(abstain["scene_evaluated"])
            self.assertNotIn("scene_check", abstain)

    def test_wide_scene_title_only_returns_an_indexed_show_id_on_the_first_video_hit(self):
        backend = self.backend
        rows = [backend.search.hit(i, .2) for i in [0, 2]]
        known, other = "series:tt0000031", "series:tt0000032"
        def encode(frame):
            return frame.decode(), None
        scenes = SimpleNamespace(encoder=SimpleNamespace(encode_video=encode), keys=(known, other),
                                 assess=lambda text, v: (None, text))
        backend.local_clip = SimpleNamespace(first={0:0,1:2}, ref_groups=[], mode="clip+plots",
            previews={}, image_samples=[], top=lambda _:rows, cached=lambda _:1, series_scenes=scenes)
        backend.cover_art.show_posters["tt0000031"] = object()
        with patch.object(backend.cover_art, "thumbnail", return_value=None):
            first, second = backend.find_local("", [known.encode()], video=True)["hits"]
            self.assertEqual(first["scene_title"], known)
            self.assertNotIn("scene_check", first)
            self.assertNotIn("scene_title", second)
            self.assertNotIn("scene_context", first)
            scenes.compare = lambda text, v: (None, text, text)
            first, second = backend.find_local("", [known.encode()], video=True)["hits"]
            self.assertEqual(first["scene_context"], known)
            self.assertNotIn("scene_context", second)
            self.assertNotIn("scene_check", first)
            for name in (other, "series:tt1111111", "movie:tt0000031", "https://invalid/"):
                hit = backend.find_local("", [name.encode()], video=True)["hits"][0]
                self.assertNotIn("scene_title", hit)
                self.assertNotIn("scene_context", hit)
            for args in [("query", [b"a"], True), ("", [b"a", b"b"], True), ("", [b"a"], False)]:
                hit = backend.find_local(args[0], args[1], video=args[2])["hits"][0]
                self.assertNotIn("scene_title", hit)
                self.assertNotIn("scene_context", hit)
            rows[0]["near_duplicate"] = True
            hit = backend.find_local("", [known.encode()], video=True)["hits"][0]
            self.assertNotIn("scene_title", hit)
            self.assertNotIn("scene_context", hit)

    def test_movie_and_series_share_one_encode_for_video_and_never_expose_unchecked_labels(self):
        backend = self.backend
        rows = [backend.search.hit(i, .2) for i in [0, 2]]
        calls = []
        key = "movie:tt0000031"
        official = dict(target_id="tt0000031", title="Verified title", year=1990)
        flags = dict(key=key, clear=True, named=True, visual=False, supported=True)
        def encode(frame):
            calls.append(("encode_video", frame))
            return "large", [345, 655]
        def vote(x, y):
            calls.append(("film", x, y))
            return dict(flags, hint={"title": "Wrong title"}, raw="unverified", season=2)
        scenes = SimpleNamespace(encoder=SimpleNamespace(encode_video=encode),
                                  vote=lambda x, y: calls.append(("show", x, y)))
        films = SimpleNamespace(vote=vote, hint=lambda k, posters: official if k == key else None,
                                cover_ids=["a", "b"], title_ids=["a", "b", "c"], scene_ids=["b"])
        backend.local_clip = SimpleNamespace(first={0:0,1:2}, ref_groups=[], mode="clip+plots",
            previews={}, image_samples=[], top=lambda _:rows, cached=lambda _: "small", series_scenes=scenes)
        backend.cover_art.films = films
        health = backend.health()
        self.assertEqual([health[k] for k in ("film_poster_count", "film_background_count", "film_name_count")],
                         [2, 1, 3])
        for text, frames, video in [("query", [b"a"], True), ("", [b"a", b"b"], True), ("", [b"a"], False)]:
            for hit in backend.find_local(text, frames, video=video)["hits"]:
                self.assertNotIn("movie_check", hit)
                self.assertNotIn("picture_band", hit)
        rows[0]["near_duplicate"] = True
        self.assertNotIn("movie_check", backend.find_local("", [b"a"], video=True)["hits"][0])
        rows[0].pop("near_duplicate")
        self.assertFalse(calls)
        with patch.object(backend.cover_art, "_render", return_value=b"known") as thumb:
            first, second = backend.find_local("", [b"b"], video=True)["hits"]
            self.assertEqual(first["movie_check"], dict(flags, hint=official))
            self.assertNotIn("movie_check", second)
            self.assertEqual(first["picture_band"], [345, 655])
            self.assertNotIn("picture_band", second)
            self.assertEqual(calls, [("encode_video", b"b"), ("show", "large", "small"),
                                     ("film", "large", "small")])
            self.assertIn(unittest.mock.call("tt0000031"), thumb.call_args_list)
            thumb.return_value = None
            self.assertNotIn("movie_check", backend.find_local("", [b"x"], video=True)["hits"][0])
            thumb.return_value = b"known"
            films.vote = lambda x, y: dict(flags, key="movie:tt2222222")
            self.assertNotIn("movie_check", backend.find_local("", [b"x"], video=True)["hits"][0])

    def test_poster_title_pair_never_supplies_a_title_url_or_thumbnail_of_its_own(self):
        backend = self.backend
        rows = [backend.search.hit(i, .2) for i in [0, 2]]
        key = "movie:tt0000081"
        official = dict(target_id="tt0000081", title="Verified title", year=1990)
        raw = dict(key=key, strong=True, clear=False, supported=True, hint={"title":"Wrong"},
                   season=2, url="https://invalid.example", score=12)
        encode = unittest.mock.Mock(return_value=("large", None))
        scenes = SimpleNamespace(encoder=SimpleNamespace(encode_video=encode), vote=lambda x, y: None)
        films = SimpleNamespace(compare=lambda x, y: (None, raw),
                                hint=lambda k, posters: official if k==key else None)
        backend.local_clip = SimpleNamespace(first={0:0,1:2}, ref_groups=[], mode="clip+plots",
            previews={}, image_samples=[], top=lambda _:rows, cached=lambda _: "small", series_scenes=scenes)
        backend.cover_art.films = films
        with patch.object(backend.cover_art, "_render", return_value=b"known") as thumb:
            for text,frames,video in [("query",[b"a"],True),("",[b"a",b"b"],True),("",[b"a"],False)]:
                self.assertNotIn("movie_pair", backend.find_local(text, frames, video=video)["hits"][0])
            rows[0]["near_duplicate"]=True
            self.assertNotIn("movie_pair", backend.find_local("",[b"a"],video=True)["hits"][0])
            rows[0].pop("near_duplicate")
            encode.assert_not_called()
            first, second = backend.find_local("",[b"a"],video=True)["hits"]
            encode.assert_called_once_with(b"a")
            self.assertNotIn("picture_band", first)
            self.assertEqual(first["movie_pair"],dict(key=key,hint=official,strong=True,clear=False,supported=True))
            self.assertNotIn("movie_pair",second)
            self.assertNotIn("movie_check",first)
            scenes.titles = "show names"
            films.compare = unittest.mock.Mock(return_value=(None, raw))
            raw.update(family=key, base={"target_id":"wrong"}, ahead=True, separated=True)
            extra = backend.find_local("", [b"ctx"], video=True)["hits"][0]["movie_pair"]
            films.compare.assert_called_once_with("large", "small", series_titles="show names")
            self.assertEqual(extra["base"], official)
            self.assertEqual(extra["family"], key)
            self.assertTrue(extra["ahead"] and extra["separated"])
            raw.update(family="movie:tt9999999", ahead=1)
            self.assertEqual(backend.find_local("",[b"ctx"],video=True)["hits"][0]["movie_pair"],
                             first["movie_pair"])
            thumb.return_value=None
            self.assertNotIn("movie_pair",backend.find_local("",[b"a"],video=True)["hits"][0])
            thumb.return_value=b'known'
            raw["key"]="movie:tt0000099"
            self.assertNotIn("movie_pair",backend.find_local("",[b"a"],video=True)["hits"][0])

    def test_ocr_is_only_used_for_local_video_without_text_and_exposes_a_catalogue_key(self):
        backend=self.backend
        rows=[backend.search.hit(i,.2) for i in [0,2]]
        backend.local_clip=SimpleNamespace(first={0:0,1:2},ref_groups=[],mode='clip+plots',previews={},
                                           image_samples=[],top=lambda _: rows)
        calls=[]
        heading=SimpleNamespace(key="movie:tt0000002", with_year=True)
        backend.frame_titles=SimpleNamespace(match=lambda raw: calls.append(raw) or heading)
        self.assertTrue(backend.health()["local_ocr"])
        for text,frames in [("query",[b"one"]),("",[b"one",b"two"])]:
            backend.find_local(text,frames,video=True)
        backend.find_local("",[b"one"])
        self.assertEqual(calls,[])
        result=backend.find_local("",[b"one"],video=True)
        self.assertEqual(calls,[b"one"])
        self.assertEqual(result["hits"][0]["printed_title"],"movie:tt0000002")
        self.assertIs(result["hits"][0]["printed_with_year"],True)
        self.assertNotIn("printed_with_year",result["hits"][1])
        self.assertNotIn("printed_title",result["hits"][1])
        self.assertIsNone(result["match"])
        self.assertEqual(result["hits"][0]["target_id"],"tt0000001")
        heading = SimpleNamespace(key="series:tt0000031", with_year=False, strip=True)
        first, second = backend.find_local("", [b"scene"], video=True)["hits"]
        self.assertEqual(first["series_strip"], heading.key)
        self.assertNotIn("series_strip", second)
        self.assertNotIn("printed_title", first)
        self.assertNotIn("series_strip", backend.find_local("", [b"scene"])["hits"][0])
        self.assertNotIn("series_strip", backend.find_local("", [b"a", b"b"], video=True)["hits"][0])
        rows[0]["near_duplicate"]=True
        backend.find_local("",[b"other"],video=True)
        self.assertEqual(calls,[b"one", b"scene"])

    def test_media_requires_consent(self):
        with patch('src.server.decode_frames', return_value=[b'frame']):
            self.assertEqual(self.request('/search', {'frames': ['frame']})[0], 403)
        self.assertEqual(self.request('/transcribe', {})[0], 503)


if __name__ == '__main__':
    unittest.main()
