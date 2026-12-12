"""Printed labels are weak local evidence, never a transcript or an episode."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch, Mock

from scripts import catalog_art as catalog
from src.frame_titles import TitleReader, catalogue, exact_label, series_labels


class TitleTests(TestCase):
    def test_strip_is_distinct_from_a_heading_and_rejects_dialogue_and_remakes(self):
        names = {"ice planet":"movie:tt9999999", "the winter moon":"movie:tt8888888"}
        titles = {"tt1111111":"The Summer Moon", "tt2222222":"Cold Nights", "tt3333333":"Cold Nights",
                  "tt4444444":"A River", "tt5555555":"Everlasting", "tt6666666":"The Winter Moon",
                  "tt7777777":"Beyond The River"}
        chosen = series_labels(names, titles, {"series:"+key for key in titles if key != "tt7777777"})
        self.assertEqual(chosen, {"the summer moon":"series:tt1111111"})
        reader = TitleReader(names, lambda values: values, strips=chosen)
        line = ("THE SUMMER MOON", .98, .10)
        label = reader.match([line])
        self.assertEqual(label.key, "series:tt1111111")
        self.assertTrue(label.strip)
        for sample in [("The Summer Moon", .98, .1), ("THE SUMMER MOON", .82, .1),
                       ("THE SUMMER MOON", 1., .45), ("I LIKE THE SUMMER MOON", 1., .1),
                       ("@THE SUMMER MOON", .99, .1), ("COLD NIGHTS", 1., .1)]:
            self.assertIsNone(reader.match([sample]))
        self.assertIsNone(reader.match([line, ("ICE PLANET", .99, .85)]))
        self.assertFalse(reader.match([("ICE PLANET", .99, .85)]).strip)

    def test_strict_release_year_allows_short_names_but_no_free_text_mentions(self):
        rows = [dict(target_scope='movie', target_id='tt1111111', title='Dusk', year=1960),
                dict(target_scope='movie', target_id='tt2222222', title='Dusk', year=1995),
                dict(target_scope='movie', target_id='tt3333333', title='Sea and Sky', year=2015),
                dict(target_scope='movie', target_id='ruwiki-train:9', title='Река (фильм, 1996)'),
                dict(target_scope='episode', target_id='tt4444444', series_title='Test Show',
                     series_imdb_id='tt9999999', title='Dusk', year=2009)]
        reader = TitleReader.from_catalogue(rows, {'ruwiki-train:9': 'River'}, {}, lambda lines: lines)
        for label, key in [('Dusk (1960)', 'movie:tt1111111'),
                           ('In Dusk (1995), the characters meet.', 'movie:tt2222222'),
                           ('В фильме «Река» (1996), герои встречаются', 'movie:ruwiki-train:9'),
                           ('River (1996)', 'movie:ruwiki-train:9'),
                           ('Sea and Sky (2015)', 'movie:tt3333333')]:
            with self.subTest(label=label):
                result = reader.match([(label, .99, .88)])
                self.assertEqual((result.key, result.with_year), (key, True))
        simple = reader.match([('Sea and Sky', .99, .88)])
        self.assertEqual((simple.key, simple.with_year), ('movie:tt3333333', False))
        for line in ['Dusk (2015)', 'Dusk (2009)', 'DUSK', 'In Dusk, the sun rises.',
                     'Review of Dusk (1995)', 'Not Dusk (1995)', 'Not-Dusk (1995)',
                     'Dusk (1995) vs Dusk (1960)', 'Dusk (1995), trailer for a different movie',
                     'In Dusk (1995), a reference to Dusk (1960)', '@Dusk (1995)', 'Test Show (2009)']:
            with self.subTest(line=line):
                self.assertIsNone(reader.match([(line, .99, .88)]))
        for conf, y in [(.65, .85), (.99, .4)]:
            self.assertIsNone(reader.match([('Dusk (1995)', conf, y)]))
        self.assertIsNone(reader.match([('Dusk (1995)', .99, .8), ('Dusk (1960)', .99, .9)]))
        self.assertIsNone(reader.match([('Dusk (1995)', .99, .8), ('Sea and Sky', .99, .9)]))

    def test_conflicting_years_and_duplicate_pairs_disable_dated_evidence(self):
        rows = [dict(target_scope='movie', target_id=f'tt{i:07d}', title='The City', year=1998)
                for i in [3, 4]]
        rows += [dict(target_scope='movie', target_id='ruwiki-train:9', title='Город (фильм, 1999)')]
        reader = TitleReader.from_catalogue(rows, {'ruwiki-train:9': 'City'}, {'ruwiki-train:9': 1980},
                                            lambda data: [(data, .9, .8)])
        for name in ['The City (1998)', 'City (1980)', 'Город (1999)']:
            self.assertIsNone(reader.match(name))

    def test_leading_preposition_is_part_of_a_standalone_title(self):
        rows = [dict(target_scope='movie', target_id='tt1234567', title='In Orbit', year=1984),
                dict(target_scope='movie', target_id='tt7654321', title='Orbit', year=1984)]
        reader = TitleReader.from_catalogue(rows, {}, {}, lambda text: [(text, .95, .9)])
        self.assertEqual(reader.match('In Orbit (1984)').key, 'movie:tt1234567')
        self.assertEqual(reader.match('In Orbit (1984), a traveler arrives.').key, 'movie:tt7654321')
        self.assertEqual(reader.match('In In Orbit (1984), a traveler arrives.').key, 'movie:tt1234567')

    def test_only_a_complete_unambiguous_heading(self):
        names = {"ice planet":"movie:tt1234567", "северное сияние":"series:tt2345678",
                 "breeze":"movie:tt5555555", "shadow":None}
        self.assertEqual(exact_label([("Ice Planet",.99,.85)],names),'movie:tt1234567')
        self.assertEqual(exact_label([("СЕВЕРНОЕ СИЯНИЕ",.91,.73)],names),'series:tt2345678')
        self.assertEqual(exact_label([("BREEZE",1.,.85)],names),'movie:tt5555555')
        for lines in [[("Rice planet",1.,.9)], [("I LOVE ICE PLANET",1.,.9)],
                      [("Ice Planet",.99,.3)], [("Ice Planet",.52,.9)], [("breeze",1.,.94)],
                      [("SHADOW",1.,.9)], [("Ice Planet",1.,.75),("BREEZE",1.,.82)],
                      [("@Ice Planet",1.,.73)], [("BREEZE!",1.,.86)]]:
            with self.subTest(lines=lines):
                self.assertIsNone(exact_label(lines,names))

    def test_index_merges_episode_siblings_but_abstains_on_remakes(self):
        rows=[dict(target_scope='episode',target_id='tt1234567',series_title='TV Series',
                   series_imdb_id='tt9876543',title='Pilot Title'),
              dict(target_scope='episode',target_id='tt1234568',series_title='TV Series',
                   series_imdb_id='tt9876543',title='Second Episode'),
              dict(target_scope='movie',target_id='ruwiki-train:9',title='Белые ночи (фильм, 1991)'),
              dict(target_scope='movie',target_id='tt1111111',title='Remake Title'),
              dict(target_scope='movie',target_id='tt2222222',title='Remake Title')]
        names=catalogue(rows,{'ruwiki-train:9':'White Nights'})
        self.assertEqual(names['tv series'],'series:tt9876543')
        self.assertNotIn('pilot title',names)
        self.assertFalse(names.get('remake title'))
        self.assertEqual(names['белые ночи'],'movie:ruwiki-train:9')
        self.assertEqual(names['white nights'],'movie:ruwiki-train:9')

    def test_ocr_failure_does_not_break_image_search_or_store_text(self):
        reader=TitleReader({'winter sun':'movie:tt1111111'},Mock(side_effect=RuntimeError('OCR unavailable')))
        self.assertIsNone(reader.match(b'frame'))
        self.assertNotIn(b'frame',vars(reader).values())

    def test_missing_article_cache_preserves_installed_aliases(self):
        with TemporaryDirectory() as d, patch.object(catalog.Client, 'get', side_effect=AssertionError('network')):
            out = Path(d)
            path = out / 'aliases.jsonl'
            path.write_bytes(b'installed aliases')
            items = {'ruwiki-train:99': 'My film'}
            with self.assertRaisesRegex(ValueError, 'article cache'):
                catalog.publish_aliases(out, items, {'ruwiki-train:99': {}})
            self.assertEqual(path.read_bytes(), b'installed aliases')

    def test_english_original_is_bound_to_matching_poster_from_one_article(self):
        title='Мой фильм (фильм, 2007)'
        lead='{{Фильм\n | Изображение = a poster.jpg\n| ОригНаз = {{lang-en|My Movie}}\n| Год = 2007\n}}'
        url='https://thumb.wikimedia.org/wikipedia/ru/thumb/a/ab/A_poster.jpg/250px-A_poster.jpg'
        page=dict(pageid=1, ns=0, title=title, pageprops={"wikibase_item": "Q42"},
                templates=[{"title":"Шаблон:Фильм"}],pageimage="A_poster.jpg",
                revisions=[{"slots":{"main":{"content":lead}}}],thumbnail={"source":url})
        items={'ruwiki-train:99':title}
        refs={'ruwiki-train:99':dict(title=title,source_url=url,sha256='a'*64)}
        with TemporaryDirectory() as d,patch.object(catalog.Client,'get',side_effect=AssertionError('network')):
            out=Path(d)
            path=out/'metadata'/(sha256(catalog.query_url([title]).encode()).hexdigest()+'.json')
            path.parent.mkdir()
            for batch,expected in [([page],True),([page,page],False),([dict(page,redirect=True)],False)]:
                path.write_text(json.dumps(batch))
                names=catalog.cached_aliases(out,items,refs)
                self.assertEqual(bool(names),expected)
                if expected:self.assertEqual(names['ruwiki-train:99'],'My Movie')
            path.write_text(json.dumps([page]))
            catalog.publish_aliases(out, items, refs)
            self.assertEqual(json.loads((out/'aliases.jsonl').read_text())['year'], 2007)
            refs['ruwiki-train:99']['source_url']+='-different'
            self.assertEqual(catalog.cached_aliases(out,items,refs),{})
