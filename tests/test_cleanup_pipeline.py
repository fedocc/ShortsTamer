from argparse import Namespace
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_subtitle_corpus import make_windows, parse_document
from clean_subtitle_corpus import build
from validate_subtitle_cleanup import validate as validate_cleanup
from validate_subtitle_corpus import validate as validate_raw


class CleanupPipelineTests(unittest.TestCase):
    def test_snapshot_keeps_raw_dialogue_and_rejects_invented_time(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            base, output, cache = root / "base", root / "clean", root / "cache"
            base.mkdir()
            cache.mkdir()
            xml = '<document><s id="1"><time id="T1S" value="00:00:01"/>Переводчики:<time id="T1E" value="00:00:03"/></s>'
            for i in range(2, 14):
                text = '?!' if i == 2 else 'При{\\i1}вет{\\i0}.' if i == 3 else f'Реплика {i}.'
                value = '0 0:00:10' if i == 5 else f'00:00:{i * 2:02}'
                xml += f'<s id="{i}"><time id="T{i}S" value="{value}"/>{text}<time id="T{i}E" value="00:00:{i * 2 + 1:02}"/></s>'
            xml += '</document>'
            payload = xml.encode()
            source_path = 'fixture/1.xml'
            (cache / (hashlib.sha256(source_path.encode()).hexdigest() + '.xml')).write_bytes(payload)
            _, sentences = parse_document(payload)
            common = {'media_id': 'fixture', 'title_type': 'movie', 'series_imdb_id': None,
                      'season': None, 'episode': None, 'source_path': source_path, 'subtitle_variant_id': '1'}
            sentence_rows = [{**common, **row} for row in sentences]
            fragments = [{**common, **row} for row in make_windows(sentences)]
            selection = {'imdb_id': 'fixture', 'source_path': source_path, 'source_bytes': len(payload),
                         'source_crc32': zlib.crc32(payload), 'title_type': 'movie', 'subtitle_variant_id': '1',
                         'assessment': {'source_text_sha256': hashlib.sha256('\n'.join(row['text'] for row in sentences).encode()).hexdigest()},
                         'fragment_count': len(fragments)}
            (base / 'selection.jsonl').write_text(json.dumps(selection) + '\n')
            (base / 'curation.json').write_text('{}')
            (base / 'rejected.jsonl').write_text('')
            summary = {'source_sentences': len(sentences), 'fragments': len(fragments),
                       'unique_fragment_texts': len({row['normalized_sha256'] for row in fragments}),
                       'window': {'sentences': 8, 'stride': 4}, 'limitations': []}
            (base / 'summary.json').write_text(json.dumps(summary))
            for name, rows in (('sentences.jsonl.gz', sentence_rows), ('fragments.jsonl.gz', fragments)):
                with gzip.open(base / name, 'wt') as handle:
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
            validate_raw(base, cache)
            with redirect_stdout(io.StringIO()):
                build(Namespace(base=base, output=output, cache=cache))
            validate_raw(output, cache)
            with redirect_stdout(io.StringIO()):
                result = validate_cleanup(base, output, cache)
            self.assertTrue(result['all_source_text_preserved'])
            self.assertEqual(result['sentences'], 13)
            self.assertEqual(result['repaired_clock_markers'], 1)
            with gzip.open(output / 'sentences.jsonl.gz', 'rt') as handle:
                rows = [json.loads(line) for line in handle]
            self.assertEqual(rows[0]['text'], 'Переводчики:')
            self.assertEqual(rows[0]['dialogue_text'], '')
            self.assertEqual(rows[1]['dialogue_text'], '?!')
            self.assertTrue(rows[1]['time_spans'])
            self.assertEqual(rows[2]['dialogue_text'], 'Привет.')
            rows[1]['time_spans'][0]['start_ms'] += 100
            with gzip.open(output / 'sentences.jsonl.gz', 'wt') as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
            with self.assertRaisesRegex(ValueError, 'XML timing evidence'):
                validate_cleanup(base, output, cache)


if __name__ == '__main__':
    unittest.main()
