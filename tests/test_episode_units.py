from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from episode_unit_policy import annotate_plot, annotate_subtitle, context_coverage, group_id


class EpisodeUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reviews = json.loads((ROOT / 'data/manifests/episode-unit-curation-2026-11-21.json').read_text())['cases']
        cls.by_id = {r['media_id']: r for r in cls.reviews}

    def subtitle(self, imdb):
        review = self.by_id[imdb]
        return {'media_id': imdb, 'source_path': review['source_path'], 'subtitle_variant_id': review['subtitle_variant_id'],
                'title': review['title'], 'season': review['catalog_numbers'][0], 'episode': review['catalog_numbers'][1],
                'text': 'Реплика без изменений.', 'dialogue_text': 'Реплика без изменений.',
                'time_spans': [{'start_ms': 1000, 'end_ms': 2000}], 'effective_time_spans': [{'start_ms': 1100, 'end_ms': 2100}]}

    def test_all_thirteen_questions_have_explicit_verdicts(self):
        self.assertEqual(len(self.reviews), 13)
        self.assertTrue(all(r['selected_source_coverage'] and r['component_ids'] for r in self.reviews))

    def test_single_half_does_not_cover_a_combined_broadcast(self):
        r = self.by_id['tt1031470']
        self.assertEqual(context_coverage(r, [47697]), 'partial_context')
        self.assertEqual(context_coverage(r, [47697, 47698]), 'whole_unit_context')
        self.assertEqual(context_coverage(r, [47697, 47697]), 'partial_context')

    def test_story_arc_number_does_not_turn_episode_into_a_cut(self):
        r = self.by_id['tt0502724']
        self.assertEqual(r['story_arc_position'], 3)
        self.assertEqual(context_coverage(r, [101521]), 'whole_unit_context')

    def test_scotsman_candidates_are_not_the_aku_or_princess_episode(self):
        for imdb, correct, wrong in [('tt0837470', 167415, 167417), ('tt0837474', 167416, 167418)]:
            self.assertEqual(context_coverage(self.by_id[imdb], [correct]), 'whole_unit_context')
            self.assertEqual(context_coverage(self.by_id[imdb], [wrong]), 'no_verified_relation')

    def test_source_specific_identity_correction_preserves_all_dialogue_and_times(self):
        before = self.subtitle('tt1848620'); unchanged = deepcopy(before)
        after = annotate_subtitle(before, self.reviews)
        self.assertEqual(after['media_id'], 'tt1848619')
        self.assertEqual(after['title'], 'Dwight K. Schrute, (Acting) Manager')
        self.assertEqual(after['source_identity_metadata']['media_id'], 'tt1848620')
        for key in ('text', 'dialogue_text', 'time_spans', 'effective_time_spans', 'source_path'):
            self.assertEqual(after[key], before[key])
        self.assertEqual(before, unchanged)

    def test_other_subtitle_variant_of_same_imdb_is_not_relabelled(self):
        before = self.subtitle('tt1848620'); before['source_path'] = 'another/version.xml'
        self.assertEqual(annotate_subtitle(before, self.reviews), before)
        before = self.subtitle('tt1848620'); before['subtitle_variant_id'] = 'another'
        self.assertEqual(annotate_subtitle(before, self.reviews), before)

    def test_whole_classy_file_is_not_exact_part_one_supervision(self):
        after = annotate_subtitle(self.subtitle('tt1752584'), self.reviews)
        self.assertFalse(after['eligible_for_exact_part_supervision'])
        self.assertTrue(after['unit_target_id'].startswith('episode-group:'))
        self.assertIsNone(after['part_boundary_ms'])

    def test_correcting_subtitle_does_not_rename_search_committee_plot(self):
        before = {'document_id': 'plot1', 'media_id': 'tt1848620', 'scope': 'episode', 'text': 'Сюжет Search Committee.'}
        after = annotate_plot(before, self.reviews)
        self.assertEqual(after['media_id'], 'tt1848620')
        self.assertEqual(after['text'], before['text'])
        self.assertEqual(after['scope'], 'episode_group')
        self.assertFalse(after['eligible_for_exact_part_supervision'])
        self.assertEqual(after['unit_component_source_ids'], [47790, 47791])
        self.assertNotIn(47789, after['unit_component_source_ids'])

    def test_language_editions_share_story_without_claiming_exact_alignment(self):
        r = self.by_id['tt4544310']
        self.assertEqual(r['english_alternate_numbers'], [2, 2])
        self.assertEqual(r['catalog_numbers'], [2, 1])
        self.assertEqual(context_coverage(r, [236863, 260937]), 'whole_story_edition_alignment_unverified')
        self.assertEqual(context_coverage(r, [236863]), 'partial_context')

    def test_no_part_cut_is_invented_from_runtime(self):
        self.assertTrue(all(r['part_boundary_ms'] is None for r in self.reviews))

    def test_unknown_group_cannot_silently_become_another_episode(self):
        with self.assertRaises(ValueError): group_id({'media_id': 'ttOther', 'series_imdb_id': 'ttParent'})


if __name__ == '__main__':
    unittest.main()
