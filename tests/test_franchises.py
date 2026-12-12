import json
from unittest import TestCase
from unittest.mock import patch

from scripts import film_art, series_expansion, series_posters, series_scenes
from src import franchises


class FranchiseTests(TestCase):
    def test_all_links_belong_to_named_catalogue_posters(self):
        labels = franchises.labels()
        self.assertEqual(len(labels), 60)
        movies = film_art.selection()
        films = {"movie:" + row.target: movies[row.target][0] for row in film_art.catalogue()
                 if row.kind == "poster"}
        added, scenes = series_expansion.catalogue()
        shows = dict.fromkeys(k for k, _ in series_scenes.references(series_scenes.catalogue() + scenes))
        titles = films | {"series:" + r.target: r.title for r in series_posters.posters() + added
                          if "series:" + r.target in shows}
        self.assertEqual(len(titles), 639)
        for key, (title, label) in labels.items():
            self.assertEqual(title, titles[key])
            self.assertTrue(label)
            self.assertFalse(label.casefold() == title.casefold())

    def test_attach_needs_exact_id_kind_and_name(self):
        key = "series:tt1234567"
        hint = dict(target_id="tt1234567", title="Example II", series_imdb_id="tt1234567")
        with patch.object(franchises, "labels", return_value={key: ("Example II", "Example")}):
            for kind, change in [(key, {}), (key, {"title": "Title"}), (key, {"target_id": "tt1111111"}),
                                 (key, {"series_imdb_id": None}), ("movie:tt1234567", {})]:
                row = dict(key=kind, hint=hint | change)
                franchises.attach(row)
                self.assertEqual(row.get("franchise"), "Example" if kind == key and not change else None)
            self.assertNotIn("franchise", hint)

    def test_ambiguous_malformed_or_unrelated_rows_are_rejected(self):
        row = ["movie", "tt1234567", "Example II", "Q21", "P179", "Q22", "Example", None]

        def data(rows):
            return json.dumps(dict(source="https://www.wikidata.org/", license="CC0-1.0", rows=rows))

        self.assertEqual(franchises.parse(data([row]))["movie:tt1234567"], ("Example II", "Example"))
        with self.assertRaises(ValueError):
            franchises.parse(data([row, row]))
        for i, bad in [(0, "series"), (1, "invalid"), (2, "Unrelated"), (3, "21"), (4, "P31"),
                       (5, "Q21"), (6, "Example II"), (7, "https://invalid.test")]:
            changed = row.copy()
            changed[i] = bad
            with self.assertRaises(ValueError):
                franchises.parse(data([changed]))

    def test_missing_or_unverified_data_disables_supplement(self):
        for obj in (b"{}", OSError()):
            franchises.labels.cache_clear()
            with patch.object(franchises, "MANIFEST") as source:
                if isinstance(obj, bytes):
                    source.read_bytes.return_value = obj
                else:
                    source.read_bytes.side_effect = obj
                self.assertEqual(franchises.labels(), {})
        franchises.labels.cache_clear()
