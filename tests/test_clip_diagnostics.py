from types import SimpleNamespace
from unittest import TestCase

from scripts import clip_diagnostics as diag, check_decoder


class ClipDiagnostics(TestCase):
    def test_vp8_comparisons_validate_sources_counts_and_fingerprints(self):
        data = check_decoder.read(check_decoder.PUBLISHED)
        check_decoder.audit(data)
        rows = data["one"]["rows"]
        self.assertEqual(check_decoder.summarize(rows)["comparisons"], 2544)
        for bad in (dict(first_sha256_prefix="xyz"), dict(frames=14), dict(file_id=rows[1]["file_id"]),
                    dict(differences=[0, 0, -1]), dict(differences=[0, 0])):
            with self.assertRaises(ValueError):
                check_decoder.summarize([{**rows[0], **bad}, *rows[1:]])
        rows[0]["differences"][2] = 1
        data["one"]["summary"] = check_decoder.summarize(rows)
        with self.assertRaisesRegex(ValueError, "pinned decoder"):
            check_decoder.audit(data)

    def test_published_results_match_source_and_all_observed_prefixes(self):
        doc = diag.read(diag.PUBLISHED)
        self.assertEqual(doc["config"], diag.config())
        self.assertEqual(doc["gallery_sha256"], diag.read(diag.BASE / "gallery.json")["gallery"]["sha256"])
        self.assertEqual(doc["summary"], diag.aggregate(doc["rows"]))
        for case in diag.METHODS:
            out = doc["summary"]["results"][case]
            self.assertEqual(out["correct"]+out["incorrect"]+out["abstained"], 26)
            self.assertEqual(out["negative"], 33)
        for case in diag.NEGATIVES:
            self.assertEqual(doc["summary"]["results"][case]["negative"], 26)

    def test_time_is_counted_from_first_observation_and_stops_at_acceptance(self):
        raw = [["a", .9, .06, i, i] for i in [1,2,3]]
        self.assertEqual(diag.first("drop",raw,{"a"}), ("a",3,4))
        self.assertEqual(diag.first("speed",raw,{"a"}), ("a",3,2))
        for bad in (raw[1:], raw[:-1], raw + [raw[-1]], raw[:2] + [["a", .9, .06, 3, 2]]):
            with self.assertRaises(ValueError):
                diag.first("original",bad,{"a"})
        raw[-1][2] = .049
        self.assertEqual(diag.first("drop",raw+[raw[-1]]*3,{"a"}), (None,None,None))

    def test_duplicate_input_drops_its_timestamp_without_shifting_next(self):
        checks = []

        def search(vectors, times):
            checks.append((vectors, times))
            n = len(vectors)
            return SimpleNamespace(order=["a"],score=.85,margin=.1,support=n,verified=n>=3)

        events = diag.detect(SimpleNamespace(search=search), list(enumerate("abcd"))[:1] +
                             [(0, "a"), (1, "b"), (2, "c"), (3, "d")])
        self.assertEqual(checks[-1], (("a","b","c"),(0,2,3)))
        self.assertEqual(len(events),4)
        self.assertEqual(diag.first("original", events, {"a"}), ("a",4,3))

    def test_montage_wraps_and_contains_two_frames_per_work(self):
        groups = [[(i,j) for j in range(12)] for i in range(26)]
        sequence = diag.composite(groups, 25)
        self.assertEqual([i for i,j in sequence], [25,25,0,0,1,1,2,2,3,3,4,4])
        self.assertEqual([j for i,j in sequence], list(range(12)))
        with self.assertRaises(ValueError):
            diag.composite(groups[:5], 0)
