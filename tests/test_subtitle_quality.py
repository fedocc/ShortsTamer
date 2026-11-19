from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_subtitle_quality import audit
from build_subtitle_corpus import make_windows


class SubtitleQualityTests(unittest.TestCase):
    def test_ambiguity_distinguishes_episodes_from_series_and_preserves_snapshot(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            corpus = root / "corpus"
            corpus.mkdir()
            sentence_rows, fragment_rows, selected = [], [], []
            for media_id, series in (("episode-a", "series-x"), ("episode-b", "series-x"), ("film-c", None)):
                sentences = []
                for index in range(8):
                    text = f"Общий диалог, номер {index}."
                    if media_id == "film-c" and index:
                        text = f"Уникальная реплика третьего фильма {index}."
                    row = {"media_id": media_id, "series_imdb_id": series, "ordinal": index,
                           "text": text, "start_ms": index * 3000, "end_ms": index * 3000 + 2500,
                           "timing_status": "explicit"}
                    sentence_rows.append(row)
                    sentences.append(row)
                fragments = list(make_windows(sentences))
                fragment_rows.extend({**row, "media_id": media_id, "series_imdb_id": series} for row in fragments)
                selected.append({"imdb_id": media_id, "title_type": "tvEpisode" if series else "movie",
                                 "series_imdb_id": series, "series_title": "Synthetic series" if series else None,
                                 "year": 2000, "fragment_count": len(fragments)})
            validation = {}
            for filename, data, field in (("sentences.jsonl.gz", sentence_rows, "sentences_uncompressed_sha256"),
                                         ("fragments.jsonl.gz", fragment_rows, "fragments_uncompressed_sha256")):
                content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data).encode()
                with gzip.open(corpus / filename, "wb") as handle:
                    handle.write(content)
                validation[field] = hashlib.sha256(content).hexdigest()
            (corpus / "selection.jsonl").write_text("".join(json.dumps(row) + "\n" for row in selected))
            (corpus / "validation.json").write_text(json.dumps(validation))
            with redirect_stdout(io.StringIO()):
                result = audit(corpus, root / "audit")
            self.assertEqual(result["single_sentences"]["unique_normalized_texts"], 15)
            self.assertEqual(result["single_sentences"]["ambiguous_across_media"], 8)
            self.assertEqual(result["single_sentences"]["ambiguous_across_series_or_films"], 1)
            self.assertEqual(result["single_sentences"]["occurrences_with_cross_media_match"], 17)
            self.assertEqual(result["full_normalized_source_duplicates"], [["episode-a", "episode-b"]])
            self.assertEqual(result["fragments"]["ambiguous_occurrences"], 2)
            self.assertEqual(result["fragments"]["ambiguous_across_series_or_films"], 0)
            self.assertEqual(result["disjoint_four_sentence_windows"]["occurrences"], 6)
            self.assertEqual(result["disjoint_four_sentence_windows"]["unique_normalized_texts"], 4)
            for size in ("3", "5"):
                self.assertEqual(result["multi_sentence_sample"]["results"][size]["queries"], 3)
                self.assertEqual(result["multi_sentence_sample"]["results"][size]["ambiguous_across_media"], 2)
            self.assertEqual(result["input_fragments_sha256"], validation["fragments_uncompressed_sha256"])
            with self.assertRaises(ValueError):
                audit(corpus, root / "audit")
            validation["sentences_uncompressed_sha256"] = "invalid"
            (corpus / "validation.json").write_text(json.dumps(validation))
            with self.assertRaises(ValueError):
                audit(corpus, root / "bad-snapshot")
            self.assertFalse((root / "bad-snapshot" / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
