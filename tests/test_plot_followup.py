import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from collect_plot_followup import PublicHTMLClient
from resolve_plot_followup import EpisodeTables, bridge_video, informative, possible_split, title_key, valid_cinemeta_parent


class PlotFollowupTests(unittest.TestCase):
    def test_same_name_does_not_override_different_parent_imdb(self):
        self.assertFalse(valid_cinemeta_parent({'id': 'ttOther', 'imdb_id': 'ttOther', 'type': 'series', 'name': 'Secret Garden'}, 'ttParent'))

    def test_conflicting_tvdb_parent_id_is_rejected(self):
        self.assertFalse(valid_cinemeta_parent({'id': 'ttParent', 'type': 'series', 'tvdb_id': 234821}, 'ttParent', 209671))

    def test_movie_cannot_be_used_as_a_series_parent(self):
        self.assertFalse(valid_cinemeta_parent({'id': 'ttParent', 'type': 'movie'}, 'ttParent'))

    def test_legacy_parent_id_is_distinct_from_generated_video_coordinates(self):
        self.assertTrue(valid_cinemeta_parent({'id': 'ttParent', 'type': 'series'}, 'ttParent'))
        self.assertFalse(valid_cinemeta_parent({'id': 'ttParent:1:1', 'type': 'series'}, 'ttParent'))

    def test_generated_video_id_is_not_an_episode_imdb_claim(self):
        video = {'id': 'ttParent:1:1', 'season': 1, 'episode': 1}
        episodes = [{'id': 10, 'name': 'Episode 1', 'season': 1, 'number': 1, 'airdate': '2020-01-01'}]
        self.assertIsNone(bridge_video(video, episodes))

    def test_shared_netflix_date_alone_does_not_choose_a_video(self):
        video = {'released': '2020-01-01'}
        episodes = [{'id': i, 'name': f'Episode {i}', 'season': 1, 'number': i, 'airdate': '2020-01-01'} for i in (1, 2)]
        self.assertIsNone(bridge_video(video, episodes))

    def test_conflicting_title_and_number_bridges_are_rejected(self):
        video = {'name': 'The Door', 'season': 1, 'episode': 1, 'released': '2020-01-01'}
        episodes = [{'id': 1, 'name': 'The Window', 'season': 1, 'number': 1, 'airdate': '2020-01-01'},
                    {'id': 2, 'name': 'The Door', 'season': 1, 'number': 2, 'airdate': '2020-01-01'}]
        self.assertIsNone(bridge_video(video, episodes))

    def test_bogus_cinemeta_date_cannot_confirm_a_title_bridge(self):
        video = {'name': 'Launch Party', 'season': 4, 'number': 5, 'released': '2001-01-31'}
        episodes = [{'id': 1, 'name': 'Launch Party', 'season': 4, 'number': 5, 'airdate': '2007-10-11'}]
        self.assertIsNone(bridge_video(video, episodes))
        self.assertEqual(bridge_video(video, episodes, ['2007-10-11'])['tvmaze_episode_id'], 1)

    def test_same_unique_title_can_keep_distinct_numbering(self):
        video = {'name': 'The Door', 'season': 1, 'episode': 13, 'released': '2020-01-01'}
        episodes = [{'id': 1, 'name': 'The Door', 'season': 2, 'number': 1, 'airdate': '2020-01-01'}]
        self.assertEqual(bridge_video(video, episodes)['tvmaze_episode_id'], 1)

    def test_numbered_placeholders_in_languages_are_not_semantic_titles(self):
        for title in ('Episode #1.1', 'Episode Five', 'Серия 01', 'Avsnitt 4', 'Volume 3: Chapter I', 'Story Two', 'Pilot'):
            self.assertFalse(informative(title), title)
        self.assertTrue(informative('The Wedding Ring'))

    def test_prefix_removal_requires_correct_explicit_number(self):
        self.assertEqual(title_key('Chapter II: The Door', 2), title_key('The Door', 2))
        self.assertNotEqual(title_key('Chapter II: The Door', 1), title_key('The Door', 1))

    def test_split_unit_is_not_confirmed_by_a_similar_title(self):
        self.assertTrue(possible_split({'title': 'Search Committee', 'runtime_minutes': 22},
                                       {'name': 'Search Committee (1)', 'runtime': 30}))
        self.assertTrue(possible_split({'title': 'Christmas', 'runtime_minutes': 45},
                                       {'name': 'Christmas', 'runtime': 22}))
        self.assertFalse(possible_split({'title': 'The Door', 'runtime_minutes': 22},
                                        {'name': 'The Door', 'runtime': 30}))

    def test_episode_table_does_not_promote_infobox_or_plot_description(self):
        html = '<tr><td class="summary">A whole series</td></tr><h3>Season 2</h3>'
        html += '<tr class="module-episode-list-row vevent"><th id="ep1">1</th><td class="summary">The Door</td><td>2020-01-01</td></tr>'
        html += '<tr class="expand-child"><td class="description">A long plot.</td></tr>'
        parser = EpisodeTables(); parser.feed(html)
        self.assertEqual(len(parser.rows), 1)
        self.assertEqual(parser.rows[0]['section'], 'Season 2')
        self.assertNotIn('A whole series', str(parser.rows))
        self.assertEqual(parser.rows[0]['description_text'], 'A long plot.')

    def test_narrative_cannot_jump_over_an_unrelated_row(self):
        html = '<tr class="module-episode-list-row"><th id="ep1">1</th><td class="summary">One</td></tr>'
        html += '<tr><td>An unrelated row</td></tr><tr class="expand-child"><td class="description">Unbound plot</td></tr>'
        parser = EpisodeTables(); parser.feed(html)
        self.assertNotIn('description_text', parser.rows[0])

    def test_combined_episode_row_cannot_become_a_single_episode_narrative(self):
        html = '<tr class="module-episode-list-row"><th id="ep1">1–2</th><td class="summary">Combined</td></tr>'
        html += '<tr class="expand-child"><td class="description">Two episodes</td></tr>'
        parser = EpisodeTables(); parser.feed(html)
        self.assertNotIn('description_text', parser.rows[0])

    def test_narrative_cannot_cross_table_boundary(self):
        html = '<table><tr class="module-episode-list-row"><th id="ep1">1</th><td class="summary">One</td></tr></table>'
        html += '<table><tr class="expand-child"><td class="description">A different table</td></tr></table>'
        parser = EpisodeTables(); parser.feed(html)
        self.assertNotIn('description_text', parser.rows[0])

    def test_html_challenge_stops_further_requests(self):
        class Response(io.BytesIO):
            status = 202
            def geturl(self): return 'https://fixture.invalid/episode/1'
        with TemporaryDirectory() as directory, patch('collect_plot_followup.urllib.request.urlopen', return_value=Response(b'challenge')) as request:
            client = PublicHTMLClient(Path(directory), 0)
            self.assertEqual(client.get('https://fixture.invalid/episode/1')['status'], 202)
            self.assertEqual(client.get('https://fixture.invalid/episode/2')['error'], 'domain_access_denied_earlier')
            self.assertEqual(request.call_count, 1)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
