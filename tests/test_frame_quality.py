"""Frame quality checks run before image inference without loading model weights."""
from collections import OrderedDict
from io import BytesIO
from unittest import TestCase, skipIf
from unittest.mock import Mock

from src.local_clip import CINEMA_PROMPTS, EVERYDAY_PROMPTS, LocalClip, has_detail

try:
    from PIL import Image
    import numpy as np
except ImportError:
    Image = None


@skipIf(Image is None, "Install the local image search dependencies")
class FrameQualityTests(TestCase):
    def test_episode_copy_needs_shared_pixels_even_with_identical_embeddings(self):
        from src.local_clip import copy_descriptor
        from scripts.check_frame_matches import jpeg
        clip = LocalClip.__new__(LocalClip)
        clip.index = np.eye(2)
        clip.cached = Mock(return_value=np.array([1., 0.]))
        clip.first = {0:0, 1:1}
        clip.refs = np.array([[.97, .04]])
        clip.ref_groups = [0]
        clip.title_vectors = None
        clip.previews = {}
        clip.search = Mock()
        clip.search.lexical.group.side_effect = lambda pos: pos
        clip.search.hit.side_effect = lambda pos, weight: dict(
            target_id=('tt1111111','tt2222222')[pos], target_scope='episode',
            series_imdb_id='tt3333333', series_title='Show')
        grid = np.random.default_rng(42).integers(0, 255, (18, 32, 3), dtype='uint8')
        image = Image.fromarray(grid).resize((640, 360))
        raw = jpeg(image)
        crop = jpeg(image.crop((220, 0, 420, 360)))
        other = jpeg(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        clip.episode_groups = {0}
        clip.episode_copies = {0: copy_descriptor(image)}
        self.assertTrue(clip.top([raw])[0]['near_duplicate'])
        self.assertTrue(clip.top([raw,raw])[0]['near_duplicate'])
        for frames in [[crop], [other], [raw, other]]:
            hit = clip.top(frames)[0]
            self.assertTrue(hit['reference'])
            self.assertFalse(hit['near_duplicate'])
        clip.episode_copies[1] = clip.episode_copies[0]
        self.assertFalse(clip.top([raw])[0]['near_duplicate'])
        clip.episode_copies.clear()
        self.assertFalse(clip.top([raw])[0]['near_duplicate'])

    def test_synthetic_frames_cannot_vote(self):
        clip = LocalClip.__new__(LocalClip)
        clip.memo, clip.vision = OrderedDict(), Mock()
        bars = Image.new("RGB", (288, 512))
        for x in range(288):
            bars.paste((x % 255, 40, 155), (x, 0, x + 1, 512))
        board = Image.fromarray((np.indices((512, 288)) // 32).sum(0).astype("uint8") % 2 * 255)
        for image in [Image.new("RGB", (256, 512), (v, v, v)) for v in (0, 128, 255)] + [bars, board]:
            data = BytesIO()
            image.save(data, "JPEG", quality=81)
            self.assertEqual(clip.top([data.getvalue()]), [])
        clip.vision.run.assert_not_called()

    def test_low_light_and_monochrome_detail_are_usable(self):
        noise = np.random.default_rng(42).integers(0, 15, (144, 256), dtype="uint8")
        self.assertTrue(has_detail(Image.fromarray(noise)))
        self.assertTrue(has_detail(Image.fromarray(noise * 15)))

    def test_mixed_clip_ignores_blank_frames(self):
        clip = LocalClip.__new__(LocalClip)
        clip.cached = Mock(side_effect=[None, np.array([1., 0.]), None])
        clip.index = np.eye(2)
        clip.refs = None
        clip.search = Mock()
        clip.search.lexical.group.side_effect = lambda pos: pos
        clip.search.hit.side_effect = lambda pos, weight: {"pos": pos}
        self.assertEqual(clip.top([b"a", b"b", b"c"])[0]["pos"], 0)

    def test_vote_metadata_does_not_change_single_frame_ranks_or_leak_into_batches(self):
        clip = LocalClip.__new__(LocalClip)
        clip.cached = Mock(return_value=np.array([1., 0.]))
        clip.index = np.array([[.37, .1], [.25, .1]])
        clip.refs = np.array([[.67, .1], [.57, .2]])
        clip.first = {0: 0, 1: 1}
        clip.ref_groups = [0, 1]
        clip.title_groups = [{0}, {1}]
        clip.title_keys = ['movie:tt1111111','movie:tt2222222']
        clip.title_vectors = np.array([[.30,.3],[.24,.2]])
        clip.previews = {'tt1111111': object()}
        clip.search = Mock()
        clip.search.lexical.group.side_effect = lambda pos: pos
        clip.search.hit.side_effect = lambda pos, weight: dict(
            target_id=('tt1111111','tt2222222')[pos], target_scope='movie', title='Movie')
        one = clip.top([b'first'])
        batch = clip.top([b'first',b'second'])
        self.assertEqual([x['target_id'] for x in one], [x['target_id'] for x in batch])
        self.assertEqual(one[0]['still_vote'], 'movie:tt1111111')
        self.assertEqual(one[0]['title_vote'], 'movie:tt1111111')
        self.assertTrue(one[0]['clear_still'] and one[0]['title_plot_agree'])
        self.assertTrue(one[0]['title_in_plots'])
        self.assertNotIn('title_reference',one[0])
        self.assertNotIn('title_still_agree',one[0])
        for item in batch + one[1:]:
            self.assertNotIn('still_vote', item)
            self.assertNotIn('title_vote', item)
            self.assertNotIn('title_reference', item)
        clip.refs[0,0] = .74
        self.assertTrue(clip.top([b'first'])[0]['title_reference'])
        clip.refs[1,0] = .83
        self.assertTrue(clip.top([b'first'])[0]['title_reference'])
        clip.previews.clear()
        self.assertNotIn('still_vote',clip.top([b'first'])[0])
        self.assertNotIn('title_reference',clip.top([b'first'])[0])

    def test_context_needs_clear_evidence_and_never_reranks_or_labels_a_batch(self):
        clip = LocalClip.__new__(LocalClip)
        clip.cached = Mock(side_effect=lambda b: None if b == b'blank' else np.array([1., 0.]))
        clip.index = np.array([[.25, 0.], [.24, .1]])
        clip.refs = None
        clip.title_vectors = np.array([[.26, 0.], [.24, .1]])
        clip.search = Mock()
        clip.search.lexical.group.side_effect = lambda pos: pos
        clip.search.hit.side_effect = lambda pos, weight: {"pos": pos}
        base = clip.top([b'img'])
        for cinema, other, expected in [(.22,.31,True), (.30,.31,False),
                                        (.19,.27,False), (.22,float('nan'),False)]:
            clip.context_vectors = np.array([[cinema,0.]] * len(CINEMA_PROMPTS) +
                                            [[other,0.]] * len(EVERYDAY_PROMPTS))
            one = clip.top([b'img'])
            self.assertEqual(bool(one[0].pop('nonfilm_hint', False)), expected)
            self.assertEqual(one, base)
            self.assertEqual(clip.top([b'img',b'blank']), base)
        clip.context_vectors = np.array([[.22,0.]] * len(CINEMA_PROMPTS) +
                                        [[.31,0.]] * len(EVERYDAY_PROMPTS))
        clip.index[0,0] = .34
        self.assertNotIn('nonfilm_hint',clip.top([b'img'])[0])

    def test_news_and_education_can_outweigh_an_unrelated_plot(self):
        clip = LocalClip.__new__(LocalClip)
        clip.title_vectors = np.array([[.24, 0.]])
        for cue in ('news', 'educational'):
            with self.subTest(cue=cue):
                clip.context_vectors = np.array([[.24, 0.]] * len(CINEMA_PROMPTS) +
                    [[.31 if cue in text else .21, 0.] for text in EVERYDAY_PROMPTS])
                self.assertTrue(clip.prefers_everyday(np.array([1., 0.]), .28))
                self.assertFalse(clip.prefers_everyday(np.array([1., 0.]), .33))
                clip.context_vectors[0, 0] = .305
                self.assertFalse(clip.prefers_everyday(np.array([1., 0.]), .28))

    def test_a_collectible_needs_two_clear_margins_and_only_marks_a_single_query(self):
        clip = LocalClip.__new__(LocalClip)
        vector = np.array([1., 0.])
        clip.cached = Mock(return_value=vector)
        clip.index = np.array([[.25, 0.], [.24, .1]])
        clip.search = Mock()
        clip.search.lexical.group.side_effect = lambda pos: pos
        clip.search.hit.side_effect = lambda pos, weight: {"pos": pos}
        clip.refs = None
        base = clip.top([b'image'])
        blocks = np.zeros((2, 2, 4, 2))
        blocks[:, 0, :, 0] = [.19, .23, .23, .23]
        blocks[:, 1, :, 0] = [.15, .26, .26, .26]
        for model in (0, 1):
            for values, expected in (([.1, .26, .26, .26], True), ([.1, .24, .24, .24], False),
                                     ([.1, .12, .15, .4], False), ([.15, .26, np.nan, .26], False)):
                clip.object_vectors = blocks.copy()
                clip.object_vectors[model, 1, :, 0] = values
                hits = clip.top([b'image'])
                self.assertEqual(hits[0].pop('object_hint', False), expected)
                self.assertEqual(hits, base)
                self.assertEqual(clip.top([b'image', b'image']), base)

    def test_traffic_cue_needs_both_encoders_and_does_not_change_the_ranking(self):
        clip = LocalClip.__new__(LocalClip)
        clip.cached = Mock(return_value=np.array([1., 0.]))
        clip.index = np.array([[.25, 0.], [.24, .1]])
        clip.search = Mock()
        clip.search.lexical.group.side_effect = lambda pos: pos
        clip.search.hit.side_effect = lambda pos, weight: {"pos": pos}
        clip.refs = None
        base = clip.top([b'image'])
        blocks = np.zeros((2, 2, 4, 2))
        blocks[:, 0, :, 0] = [.15, .20, .20, .20]
        blocks[:, 1, :, 0] = [.10, .22, .22, .22]
        for model in (0, 1):
            for value, expected in ((.22, True), (.21, False), (.19, False), (np.nan, False)):
                clip.street_vectors = blocks.copy()
                clip.street_vectors[model, 1, 1:, 0] = value
                hits = clip.top([b'image'])
                self.assertEqual(hits[0].pop('street_hint', False), expected)
                self.assertEqual(hits, base)
                self.assertEqual(clip.top([b'image', b'image']), base)
        clip.street_vectors = blocks
        clip.street_vectors[:, 1, :, 0] = [.1, .1, .1, .4]
        self.assertEqual(clip.top([b'image']), base)

    def test_documentary_hint_requires_two_encoders_and_broad_agreement(self):
        clip = LocalClip.__new__(LocalClip)
        vector = np.array([1., 0.])
        self.assertFalse(clip.prefers_documentary(vector))
        # Two encoders, two families of prompts, four prompts per family.
        blocks = np.zeros((2, 2, 4, 2))
        blocks[:, 0, :, 0] = [.2, .22, .21, .22]
        blocks[:, 1, :, 0] = [.1, .24, .24, .24]
        clip.documentary_vectors = blocks
        self.assertTrue(clip.prefers_documentary(vector))
        # A modest lead on one encoder is OK if both agree and together
        # they have a clear margin. A tie must not be rescued by the other.
        clip.documentary_vectors = blocks.copy()
        clip.documentary_vectors[1, 1, :, 0] = [.1, .225, .225, .225]
        self.assertTrue(clip.prefers_documentary(vector))
        for values in ([.1, .1, .1, .29], [.1, .22, .22, .22], [.2, .28, .27, np.nan]):
            for model in (0, 1):
                clip.documentary_vectors = blocks.copy()
                clip.documentary_vectors[model, 1, :, 0] = values
                self.assertFalse(clip.prefers_documentary(vector))

    def test_title_prompts_must_agree_and_never_rerank_or_identify_episode(self):
        clip = LocalClip.__new__(LocalClip)
        clip.cached = Mock(return_value=np.array([1., 0.]))
        clip.index = np.array([[.37,.1],[.25,.1]])
        clip.refs = None
        clip.first = {0:0,1:1}
        clip.title_groups = [{0},{1}]
        clip.title_keys = ['movie:tt1111111','series:tt3333333']
        clip.previews = {'tt2222222':object()}
        clip.search = Mock()
        clip.search.lexical.group.side_effect = lambda pos: pos
        clip.search.hit.side_effect = lambda pos, weight: (
            dict(target_id='tt1111111',target_scope='movie',title='Film') if pos==0 else
            dict(target_id='tt2222222',target_scope='episode',title='Pilot',year=2001,
                 series_title='Show',series_imdb_id='tt3333333',episode=1))
        base = clip.top([b'image'])
        self.assertNotIn('title_check',base[0])
        clip.title_pairs = np.array([[[.21,0.],[.25,0.]],[[.24,0.],[.27,0.]]])
        one = clip.top([b'image'])
        check = one[0].pop('title_check')
        self.assertEqual(one,base)
        self.assertEqual(check,dict(key='series:tt3333333',clear=True,
                                    hint=dict(target_id='tt2222222',title='Show',series_imdb_id='tt3333333')))
        self.assertEqual(clip.top([b'image',b'other']),base)
        for val in [.27,.30,float('nan')]:
            clip.title_pairs[1,0,0] = val
            self.assertEqual(clip.top([b'image'])[0]['title_check'],{})
        clip.title_pairs[1,0,0] = .25
        clip.title_keys[1] = None
        self.assertEqual(clip.top([b'image'])[0]['title_check'],{})
        clip.title_keys[1] = 'series:tt3333333'
        clip.previews.clear()
        self.assertEqual(clip.top([b'image'])[0]['title_check'],{})

    def test_missing_optional_title_weights_never_load_or_fetch_models(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from src.local_clip import title_pairs
        with TemporaryDirectory() as folder, patch('src.local_clip.session') as loader:
            root = Path(folder)
            self.assertIsNone(title_pairs(root, ['A','B'], ['movie:tt1111111','movie:tt2222222'], [2000,2001]))
            (root/'title.onnx').write_bytes(b'invalid')
            (root/'title_tokenizer.json').write_bytes(b'invalid')
            self.assertIsNone(title_pairs(root, ['A','B'], ['movie:tt1111111','movie:tt2222222'], [2000,2001]))
            loader.assert_not_called()
