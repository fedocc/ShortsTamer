import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_subtitle_corpus as corpus


def sentences(count):
    return [
        {
            "ordinal": index, "source_sentence_id": str(index + 1),
            "text": f"Реплика {index} содержит несколько слов для проверки диалога.",
            "start_ms": index * 3000, "end_ms": index * 3000 + 2500,
            "timing_status": "explicit",
        }
        for index in range(count)
    ]


class SubtitleCorpusTests(unittest.TestCase):
    def test_shared_cue_keeps_all_sentences_and_times(self):
        payload = b'''<document>
          <s id="1"><time id="T1S" value="00:00:01,000"/>First.</s>
          <s id="2">Middle.</s>
          <s id="3">Last.<time id="T1E" value="00:00:07,000"/></s>
          <meta><subtitle><language>Russian</language></subtitle></meta>
        </document>'''
        language, result = corpus.parse_document(payload)
        self.assertEqual(language, "Russian")
        self.assertEqual([item["text"] for item in result], ["First.", "Middle.", "Last."])
        self.assertTrue(all(item["start_ms"] == 1000 and item["end_ms"] == 7000 for item in result))
        self.assertTrue(all(item["timing_status"] == "shared" for item in result))

    def test_bad_time_retains_text(self):
        _, result = corpus.parse_document(b'''<document>
          <s id="1"><time id="T1S" value="0 0:03:42"/>Important dialogue.<time id="T1E" value="00:03:44,000"/></s>
        </document>''')
        self.assertEqual(result[0]["text"], "Important dialogue.")
        self.assertEqual(result[0]["timing_status"], "missing")

    def test_short_foreign_and_untimed_dialogue_is_retained(self):
        _, result = corpus.parse_document('<document><s id="1">Да.</s><s id="2">No.</s><s id="3">!</s></document>'.encode())
        windows = list(corpus.make_windows(result))
        self.assertEqual(windows[0]["text"], "Да. No. !")
        self.assertIsNone(windows[0]["start_ms"])
        self.assertTrue(windows[0]["has_untimed_sentences"])

    def test_every_sentence_and_five_sentence_span_is_covered(self):
        for count in range(1, 40):
            source = sentences(count)
            windows = list(corpus.make_windows(source))
            covered = set()
            for window in windows:
                covered.update(range(window["sentence_start"], window["sentence_end"]))
                self.assertEqual(window["text"], " ".join(item["text"] for item in source[window["sentence_start"]:window["sentence_end"]]))
            self.assertEqual(covered, set(range(count)))
            for start in range(max(0, count - 4)):
                self.assertTrue(any(window["sentence_start"] <= start and window["sentence_end"] >= start + 5 for window in windows))

    def test_repeated_text_keeps_separate_windows(self):
        source = sentences(12)
        for item in source:
            item["text"] = "Одна и та же реплика."
        windows = list(corpus.make_windows(source))
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0]["normalized_sha256"], windows[1]["normalized_sha256"])
        self.assertNotEqual(windows[0]["sentence_start"], windows[1]["sentence_start"])

    def test_invalid_stride_is_rejected(self):
        with self.assertRaises(ValueError):
            list(corpus.make_windows(sentences(10), window_size=4, stride=5))

    def test_runtime_screen_rejects_text_only_at_beginning(self):
        source = sentences(40)
        result = corpus.assess_variant({"name": "sample.xml"}, "Russian", source, {"runtime_minutes": 100})
        self.assertIn("early_end", result["reasons"])
        self.assertIn("sparse_temporal_distribution", result["reasons"])

    def test_sentence_between_end_and_new_start_does_not_inherit_wrong_cue(self):
        _, result = corpus.parse_document(b'''<document>
          <s><time id="T1S" value="00:00:01,000"/>First.<time id="T1E" value="00:00:02,000"/></s>
          <s>Unanchored.</s>
          <s><time id="T2S" value="00:00:05,000"/>Next.<time id="T2E" value="00:00:06,000"/></s>
        </document>''')
        self.assertEqual(result[1]["timing_status"], "missing")
        self.assertEqual(result[2]["start_ms"], 5000)


if __name__ == "__main__":
    unittest.main()
