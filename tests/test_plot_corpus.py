import sys
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from collect_plot_sources import PublicClient
from build_plot_corpus import char_chunks, episode_match, gzip_text, plain_html, plot_sections


class PlotDataTests(unittest.TestCase):
    def test_identical_text_produces_identical_gzip_files(self):
        with TemporaryDirectory() as directory:
            paths=[Path(directory)/'first.gz',Path(directory)/'second.gz']
            for path in paths:
                with gzip_text(path) as out:
                    out.write('Текст сюжета.\n')
            self.assertEqual(paths[0].read_bytes(),paths[1].read_bytes())

    def test_http_quota_error_is_not_cached_as_missing(self):
        error = urllib.error.HTTPError('https://fixture.invalid', 429, 'quota', {'Retry-After':'1'}, None)
        with TemporaryDirectory() as directory, patch('collect_plot_sources.urllib.request.urlopen', side_effect=error), patch('collect_plot_sources.time.sleep'):
            result = PublicClient(Path(directory), 0).get('https://fixture.invalid')
            self.assertEqual(result['status'],429)
            self.assertEqual(list(Path(directory).glob('*.json')),[])

    def test_transport_failure_is_not_permanent_missing(self):
        with TemporaryDirectory() as directory, patch('collect_plot_sources.urllib.request.urlopen', side_effect=OSError('offline')), patch('collect_plot_sources.time.sleep'):
            result = PublicClient(Path(directory), 0).get('https://fixture.invalid')
            self.assertIsNone(result['status'])
            self.assertEqual(list(Path(directory).glob('*.json')),[])

    def test_only_plot_keeps_subsections_and_stops_before_cast(self):
        text = 'Intro\n== Сюжет ==\nПервая сцена.\n=== Финал ===\nРазвязка.\n== В ролях ==\nАктёры.'
        result = plot_sections(text)
        self.assertEqual(len(result), 1)
        self.assertIn('Первая сцена.', result[0][1])
        self.assertIn('Развязка.', result[0][1])
        self.assertNotIn('Актёры', result[0][1])

    def test_no_plot_does_not_promote_intro(self):
        self.assertEqual(plot_sections('Фильм 2025 года.\n== Производство ==\nСъёмки.'), [])

    def test_separate_plot_sections(self):
        self.assertEqual(len(plot_sections('== Plot ==\nA.\n== Cast ==\nB.\n== Synopsis ==\nC.')), 2)

    def test_chunks_preserve_all_chars_including_final_tail(self):
        text = ('Русский текст. ' * 500) + 'Конец'
        spans = list(char_chunks(text))
        covered = set()
        for start, end in spans:
            self.assertLessEqual(end - start, 1800)
            covered.update(range(start, end))
        self.assertEqual(len(covered), len(text))
        self.assertEqual(spans[-1][1], len(text))

    def test_html_entities_and_paragraphs(self):
        self.assertEqual(plain_html('<p>Мать &amp; сын.</p><p>Они уехали.</p>'), 'Мать & сын.\n\nОни уехали.')

    def test_correct_number_alone_does_not_verify_different_title(self):
        row = {'season': 1, 'episode': 2, 'title': 'The Door', 'year': 2020}
        ep = {'season': 1, 'number': 2, 'name': 'A Different Story', 'airdate': '2020-01-01'}
        self.assertEqual(episode_match(row, [ep])[1], 'title_needs_review')

    def test_normalized_title_and_number_verify(self):
        row = {'season': 1, 'episode': 2, 'title': 'The Door!', 'year': 2020}
        ep = {'season': 1, 'number': 2, 'name': 'The Door', 'airdate': '2020-01-01'}
        self.assertEqual(episode_match(row, [ep])[1], 'series_imdb_season_number_and_title')

    def test_duplicate_episode_numbers_are_quarantined(self):
        row = {'season': 1, 'episode': 2, 'title': 'Pilot'}
        ep = {'season': 1, 'number': 2, 'name': 'Pilot'}
        self.assertEqual(episode_match(row, [ep, ep])[1], 'ambiguous_number')

    def test_numbered_placeholder_is_not_title_confirmation(self):
        row = {'season': 1, 'episode': 2, 'title': 'Episode #1.2'}
        ep = {'season': 1, 'number': 2, 'name': 'Episode #1.2'}
        self.assertEqual(episode_match(row, [ep])[1], 'title_needs_review')

    def test_wrong_air_year_requires_review(self):
        row = {'season': 1, 'episode': 2, 'title': 'Pilot', 'year': 1990}
        ep = {'season': 1, 'number': 2, 'name': 'Pilot', 'airdate': '2020-01-01'}
        self.assertEqual(episode_match(row, [ep])[1], 'year_needs_review')


if __name__ == '__main__':
    unittest.main()
