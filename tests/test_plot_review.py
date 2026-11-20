import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from apply_plot_review import exact_episode, working_text


class PlotReviewTests(unittest.TestCase):
    def setUp(self):
        self.row = {'series_imdb_id': 'ttShow', 'season': 2, 'episode': 1}
        self.items = {'Q1': {'imdb': {'ttEpisode'}, 'maze': {'42'}}}
        self.show = {'lookup': {'data': {'externals': {'imdb': 'ttShow'}}},
                     'episodes': {'data': [{'id': 42, 'season': 1, 'number': 13}]}}

    def test_external_identity_survives_different_numbering(self):
        result = exact_episode('ttEpisode', self.row, self.items, self.show)
        self.assertEqual(result['episode']['id'], 42)
        self.assertTrue(result['numbering_differs'])
        self.assertEqual(self.row['season'], 2)

    def test_right_episode_id_under_wrong_parent_is_rejected(self):
        self.show['lookup']['data']['externals']['imdb'] = 'ttOtherShow'
        self.assertIsNone(exact_episode('ttEpisode', self.row, self.items, self.show))

    def test_shared_imdb_claim_requires_manual_review(self):
        self.items['Q1']['imdb'].add('ttDifferentEpisode')
        self.assertIsNone(exact_episode('ttEpisode', self.row, self.items, self.show))

    def test_multiple_external_episode_ids_require_review(self):
        self.items['Q1']['maze'].add('43')
        self.assertIsNone(exact_episode('ttEpisode', self.row, self.items, self.show))

    def test_missing_episode_in_parent_catalog_is_rejected(self):
        self.show['episodes']['data'] = []
        self.assertIsNone(exact_episode('ttEpisode', self.row, self.items, self.show))

    def test_title_alone_cannot_replace_external_identity(self):
        self.show['episodes']['data'][0]['name'] = 'The Exact Title'
        self.items = {}
        self.assertIsNone(exact_episode('ttEpisode', self.row, self.items, self.show))

    def test_reviewed_marker_removal_keeps_actor_name_and_dialogue(self):
        record = {'text': 'Она сказала: «Останься». Герой ([[Имя Актёра) уехал. MySpace.com - Greta tail'}
        original = record['text']
        text, spans = working_text(record, 'R005')
        self.assertIn('«Останься»', text)
        self.assertIn('Имя Актёра', text)
        self.assertNotIn('MySpace.com', text)
        self.assertEqual(record['text'], original)
        restored = text
        for span in spans:
            restored = restored[:span['start']] + span['removed_text'] + restored[span['start']:]
        self.assertEqual(restored, original)

    def test_brand_and_fictional_promotional_scene_are_story_content(self):
        for review_id in ('R048', 'R050'):
            original = 'Netflix. В финале герои снимают рекламный ролик и говорят: «Поехали».'
            text, spans = working_text({'text': original}, review_id)
            self.assertEqual(text, original)
            self.assertEqual(spans, [])

    def test_changed_source_fails_instead_of_removing_guessed_tail(self):
        with self.assertRaises(ValueError):
            working_text({'text': 'Другой исходный текст.'}, 'R012')


if __name__ == '__main__':
    unittest.main()
