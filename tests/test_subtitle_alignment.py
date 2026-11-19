from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from subtitle_alignment import alignment, consensus, propose


def track(count=120, offset=0):
    return [{"ordinal": i, "text": f"Достаточно длинная неповторяющаяся реплика номер {i} содержит важные слова.",
             "dialogue_text": f"Реплика {i}", "content_role": "content", "timing_incomplete": False,
             "time_spans": [{"start_ms": 10000 + i * 3000 + offset,
                             "end_ms": 12000 + i * 3000 + offset,
                             "start_marker": i * 2, "end_marker": i * 2 + 1}]}
            for i in range(count)]


class SubtitleAlignmentTests(unittest.TestCase):
    def test_missing_time_is_transferred_with_local_clock_calibration(self):
        source, donor = track(), track(offset=-5000)
        source[50]["time_spans"] = []
        source[50]["timing_incomplete"] = True
        profile = alignment(source, donor)
        self.assertTrue(profile["accepted"])
        self.assertNotIn(50, [row["source_ordinal"] for row in profile["anchors"]])
        result = propose(source, donor, profile, 50, {"start_ms": 160000})
        self.assertEqual((result["start_ms"], result["end_ms"], result["offset_ms"]), (160000, 162000, 5000))
        self.assertEqual(result["context_mode"], "bracketed")
        self.assertIsNone(propose(source, donor, profile, 50, {"start_ms": 165000}))

    def test_a_cut_with_different_offsets_is_not_bridged(self):
        source, donor = track(), track(offset=-5000)
        for row in donor[60:]:
            row["time_spans"][0]["start_ms"] -= 10000
            row["time_spans"][0]["end_ms"] -= 10000
        source[60]["time_spans"] = []
        source[60]["timing_incomplete"] = True
        self.assertIsNone(propose(source, donor, alignment(source, donor), 60))

    def test_shared_generic_dialogue_does_not_identify_an_episode(self):
        source, donor = track(), track()
        for row in donor[10:]:
            row["text"] = 'Текст совсем другого эпизода ' + str(row["ordinal"])
        self.assertFalse(alignment(source, donor)["accepted"])

    def test_ambiguous_short_answer_is_not_assigned_arbitrarily(self):
        source, donor = track(), track()
        for rows in (source, donor):
            rows[50]["text"] = rows[51]["text"] = "Да."
        source[50]["time_spans"] = []
        source[50]["timing_incomplete"] = True
        self.assertIsNone(propose(source, donor, alignment(source, donor), 50))

    def test_a_long_broken_cue_can_be_replaced_without_changing_text(self):
        source, donor = track(), track(offset=-5000)
        source[50]["time_spans"][0]["end_ms"] += 200000
        text = source[50]["text"]
        result = propose(source, donor, alignment(source, donor), 50,
                         {"start_ms": 160000, "end_ms": 362000}, long_target=True)
        self.assertEqual((result["start_ms"], result["end_ms"]), (160000, 162000))
        self.assertEqual(source[50]["text"], text)

    def test_conflicting_donor_variants_are_not_voted_away(self):
        first = {"match_kind": "exact_sentence", "anchor_residual_ms": 0,
                 "identity_anchor_count": 100, "donor_id": "a", "start_ms": 1000, "end_ms": 2000}
        second = {**first, "donor_id": "b", "start_ms": 10000, "end_ms": 11000}
        self.assertIsNone(consensus([first, second]))
        self.assertEqual(consensus([first])["agreeing_donor_ids"], ["a"])


if __name__ == "__main__":
    unittest.main()
