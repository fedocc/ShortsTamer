"""Regression checks for two adjacent source labels with overlapping IMDb IDs."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from correct_office_subtitle_identity import corrected_rows
from episode_unit_policy import annotate_plot, annotate_subtitle


class OfficeIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review = json.loads((ROOT / 'data/manifests/office-subtitle-identity-curation-2026-11-21.json').read_text())['case']
        cls.prior = json.loads((ROOT / 'data/manifests/episode-unit-curation-2026-11-21.json').read_text())['cases']

    def source(self):
        return {
            'media_id': self.review['media_id'], 'title': self.review['title'],
            'original_title': self.review['title'], 'season': 7, 'episode': 25,
            'source_path': self.review['source_path'], 'subtitle_variant_id': self.review['subtitle_variant_id'],
            'document_id': 'legacy:tt1848619:1953387599:0', 'text': 'Исходная реплика.',
            'dialogue_text': 'Исходная реплика.', 'start_ms': 120, 'end_ms': 1000,
            'time_spans': [{'start_ms': 120, 'end_ms': 1000}],
            'time_repairs': [], 'removed_spans': [], 'content_role': 'dialogue',
        }

    def test_corrected_identity_keeps_original_title_and_episode_as_provenance(self):
        row = self.source(); original = deepcopy(row)
        result = corrected_rows([row], self.review)[0]
        self.assertEqual((result['media_id'], result['title'], result['episode']), ('tt1848618', 'The Inner Circle', 24))
        self.assertEqual(result['source_identity_metadata']['original_title'], row['original_title'])
        self.assertEqual(result['source_identity_metadata']['episode'], 25)
        self.assertEqual(row, original)

    def test_every_dialogue_timing_and_document_identity_field_survives(self):
        row = self.source(); result = corrected_rows([row], self.review)[0]
        for key in set(row) - set(self.review['correction']):
            self.assertEqual(result[key], row[key], key)

    def test_same_imdb_on_another_source_or_variant_is_not_relabelled(self):
        for field in ('source_path', 'subtitle_variant_id'):
            row = self.source(); row[field] = 'different-source'
            self.assertEqual(annotate_subtitle(row, [self.review]), row)

    def test_previous_search_committee_correction_cannot_cascade_to_inner_circle(self):
        review = next(row for row in self.prior if row['media_id'] == 'tt1848620')
        source = {'media_id': review['media_id'], 'source_path': review['source_path'],
                  'subtitle_variant_id': review['subtitle_variant_id'], 'title': review['title'], 'episode': 26}
        dwight = annotate_subtitle(source, self.prior)
        self.assertEqual(dwight['media_id'], 'tt1848619')
        self.assertEqual(annotate_subtitle(dwight, [self.review]), dwight)
        result = annotate_subtitle(self.source(), self.prior + [self.review])
        self.assertEqual(annotate_subtitle(result, self.prior + [self.review]), result)

    def test_dwight_plot_keeps_its_own_identity(self):
        plot = {'media_id': 'tt1848619', 'scope': 'episode', 'document_id': 'dwight-plot', 'text': 'Сюжет серии про Дуайта.'}
        self.assertEqual(annotate_plot(plot, self.prior + [self.review]), plot)


if __name__ == '__main__':
    unittest.main()
