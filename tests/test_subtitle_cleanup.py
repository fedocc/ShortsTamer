from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from subtitle_cleanup import annotate_text, parse_timeline, timing


def source(text, start=1000, end=3000, marker=0):
    return {"text": text, "time_spans": [{"start_ms": start, "end_ms": end,
            "start_marker": marker, "end_marker": marker + 1}],
            "time_repairs": [], "timing_incomplete": False}


class SubtitleCleanupTests(unittest.TestCase):
    def test_punctuation_and_shared_cues_keep_supported_time(self):
        rows = parse_timeline(b'<document><s><time id="T1S" value="00:00:01"/>?!</s>'
                              b'<s>Hello.<time id="T1E" value="00:00:04"/></s></document>')
        self.assertEqual([row["text"] for row in rows], ["?!", "Hello."])
        self.assertTrue(all(row["time_spans"][0]["start_ms"] == 1000 for row in rows))
        self.assertFalse(any(row["timing_incomplete"] for row in rows))

    def test_clock_spacing_is_repaired_with_provenance(self):
        row = parse_timeline(b'<document><s><time id="T1S" value="0 0:03:42"/>Hello.'
                             b'<time id="T1E" value="00:03:44"/></s></document>')[0]
        self.assertEqual(row["time_spans"][0]["start_ms"], 222000)
        self.assertEqual(row["time_repairs"][0]["raw"], "0 0:03:42")

    def test_missing_endpoint_and_zero_duration_are_never_invented(self):
        for xml in (b'<s><time id="T1S" value="00:00:01"/>First.<time id="T2S" value="00:00:03"/>Next.<time id="T2E" value="00:00:04"/></s>',
                    b'<s><time id="T1S" value="00:00:01"/>First.<time id="T1E" value="00:00:01"/></s>'):
            row = parse_timeline(b'<document>' + xml + b'</document>')[0]
            self.assertTrue(row["timing_incomplete"])
            annotate_text([row])
            self.assertIsNone(timing([row])["start_ms"])
            self.assertIn("First.", row["dialogue_text"])

    def test_different_marker_numbers_can_bound_real_text(self):
        row = parse_timeline(b'<document><s><time id="T6S" value="00:00:01"/>Real dialogue.'
                             b'<time id="T7E" value="00:00:03"/></s></document>')[0]
        self.assertFalse(row["timing_incomplete"])
        self.assertEqual(row["time_spans"][0]["end_ms"], 3000)

    def test_credit_annotations_keep_raw_and_ordinary_dialogue(self):
        rows = [source("Переводчики:", marker=0), source("one_user, another_user", marker=0),
                source("РЕДАКТОР БОКСЕРСКИХ НОВОСТЕЙ", marker=2),
                source("Не переводи стрелки.", marker=4), source("Перевод: открой дверь.", marker=6),
                source("♪ I'll be there for you ♪", marker=8), source("Посети www.example.com и ответь мне.", marker=10)]
        originals = [row["text"] for row in rows]
        annotate_text(rows)
        self.assertEqual([row["text"] for row in rows], originals)
        self.assertEqual([row["dialogue_text"] for row in rows[:2]], ["", ""])
        self.assertEqual([row["dialogue_text"] for row in rows[2:]], originals[2:])

    def test_complete_markup_is_removed_without_splitting_words(self):
        row = source('При{\\i1}вет{\\i0} <b>мир</b>!')
        annotate_text([row])
        self.assertEqual(row["dialogue_text"], "Привет мир!")
        self.assertIn("{\\i1}", row["text"])

    def test_foreign_dialogue_and_ambiguous_translation_are_kept(self):
        rows = [source("Переводчики:"), source("See you later.", marker=0),
                source("Перевод: hello", marker=2), source("Перевод DROOD", marker=4)]
        annotate_text(rows)
        self.assertEqual([row["dialogue_text"] for row in rows[1:]],
                         ["See you later.", "Перевод: hello", "Перевод DROOD"])

    def test_disjoint_times_and_long_cue_have_no_misleading_single_range(self):
        rows = [source("Opening.", 1000, 4000), source("Finale.", 7000000, 7005000, 2)]
        annotate_text(rows)
        result = timing(rows)
        self.assertEqual(result["time_ranges"], [[1000, 4000], [7000000, 7005000]])
        self.assertEqual(result["time_status"], "multiple_ranges")
        self.assertIsNone(result["start_ms"])
        row = source("WATT", 7380, 7994780)
        annotate_text([row])
        self.assertEqual(timing([row])["time_status"], "review_long_cue")
        self.assertEqual(row["dialogue_text"], "WATT")

    def test_mixed_credit_and_dialogue_is_retained(self):
        row = source("Субтитры от ExampleTeam. Уходи немедленно!")
        row["time_spans"].append({"start_ms": 30000, "end_ms": 32000, "start_marker": 2, "end_marker": 3})
        annotate_text([row])
        self.assertIn("Уходи немедленно!", row["dialogue_text"])
        self.assertEqual(row["content_role"], "content")


if __name__ == "__main__":
    unittest.main()
