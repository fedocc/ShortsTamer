"""Independently compare the complete release against frozen source rows."""
import argparse
import hashlib
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path

from corpus_release import file_digest, read_rows


def validate(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['status'] != 'validated': raise ValueError('Unfinished release')
    for entry in manifest['files']:
        assert file_digest(directory / entry['path']) == entry['sha256'], entry['path']
    inputs = manifest['inputs_sha256']
    for path, expected in inputs.items(): assert file_digest(path) == expected, path
    source_catalog = {row['source_path']: row for row in read_rows(directory / 'source-catalog.jsonl')}
    targets = {row['target_id']: row for row in read_rows(directory / 'entities.jsonl')}
    additional = json.loads(Path('data/manifests/corpus-source-addendum-2026-11-24.json').read_text())
    metadata = json.loads(Path(additional['reference_metadata_path']).read_text())['titles']
    extra_reviews = {r['source_path']: r for r in additional['identity_reviews']}
    for review in extra_reviews.values():
        reference = metadata[review['correction']['media_id']]
        assert reference['title'] == review['correction']['title']
        assert reference['year'] == review['correction']['year']
    anchor_checks = set(); unreadable = Counter(); commentary = Counter()
    counts = Counter(); document_ids = set(); corrected = Counter(); groups = Counter()
    pairs = [
        ('artifacts/opensubtitles-ru-recovered-v4/sentences.jsonl.gz', 'subtitle-sentences.jsonl.gz', 'subtitle_sentence'),
        ('artifacts/opensubtitles-ru-recovered-v4/fragments.jsonl.gz', 'subtitle-fragments.jsonl.gz', 'subtitle_fragment'),
        ('artifacts/plots-v3/plots.jsonl.gz', 'plot-summaries.jsonl.gz', 'plot_summary'),
        ('artifacts/plots-v3/plot-chunks.jsonl.gz', 'plot-chunks.jsonl.gz', 'plot_chunk')]
    for original_path, release_path, kind in pairs:
        for original, view in zip_longest(read_rows(original_path), read_rows(directory / release_path)):
            assert original is not None and view is not None, (kind, 'row count mismatch')
            assert view['release_id'] == manifest['release_id'] and view['record_type'] == kind
            assert view['target_id'] in targets and view['target_scope'] == targets[view['target_id']]['target_scope']
            if kind.startswith('subtitle'):
                allowed = {'media_id', 'title', 'original_title', 'season', 'episode', 'year', 'runtime_minutes'}
                source = source_catalog[original['source_path']]
                assert view['media_id'] == source['imdb_id']
                assert view['target_id'] == source.get('unit_target_id', source['imdb_id'])
                extra_review = extra_reviews.get(original['source_path'])
                if extra_review:
                    assert view['media_id'] == extra_review['correction']['media_id']
                    assert view['year'] == extra_review['correction']['year']
                    if kind == 'subtitle_sentence':
                        for anchor in extra_review['anchors']:
                            if original['ordinal'] == anchor['ordinal']:
                                assert hashlib.sha256(original['text'].encode()).hexdigest() == anchor['text_sha256']
                                anchor_checks.add((original['source_path'],anchor['ordinal']))
                if source.get('text_quality_status') == 'unreadable_encoding_review':
                    assert not view['retrieval_eligible']
                    unreadable[kind] += 1
                if source.get('text_quality_status') == 'commentary_track':
                    assert not view['retrieval_eligible']
                    commentary[kind] += 1
                if view['media_id'] != original['media_id']:
                    assert original['source_path'] in {
                        'OpenSubtitles/raw/ru/2011/1848620_386676_7_24/1953387600.xml',
                        'OpenSubtitles/raw/ru/2011/1848619_386676_7_23/1953387599.xml',
                        'OpenSubtitles/raw/ru/2001/241527/1954466696.xml',
                        'OpenSubtitles/raw/ru/1979/78748/138686.xml'}
                    corrected[kind] += 1
            else:
                allowed = {'scope'}
                assert view['media_id'] == original['media_id']
            for key, value in original.items():
                if key not in allowed: assert view[key] == value, (kind, key)
            if 'document_id' in original:
                # Plot summaries and their windows have different document IDs.
                assert view['document_id'] == original['document_id']
                assert view['document_id'] not in document_ids
                document_ids.add(view['document_id'])
            if kind != 'subtitle_sentence':
                expected_text = original.get('dialogue_text', original.get('plot_text', original['text']))
                assert view['retrieval_text'] == expected_text
            if view['target_scope'] == 'episode_group':
                assert view['part_boundary_ms'] is None
                assert not view['eligible_for_exact_episode_supervision']
                assert not view['eligible_for_exact_part_supervision']
                groups[kind] += 1
            counts[kind] += 1
        print(f'{kind}: independently checked {counts[kind]:,} rows', flush=True)
    assert corrected == {'subtitle_sentence': 4634, 'subtitle_fragment': 1156}
    assert groups['plot_summary'] == 2
    assert len(anchor_checks) == 7 and unreadable == {'subtitle_sentence': 501, 'subtitle_fragment': 125}
    assert commentary == {'subtitle_sentence': 2130, 'subtitle_fragment': 532}
    result = {'release_id': manifest['release_id'], 'checked_on': '2026-11-24', 'rows_checked': dict(counts),
              'identity_corrected_rows': dict(corrected), 'episode_group_rows': dict(groups),
              'all_original_fields_preserved_except_approved_identity_and_scope': True,
              'all_file_hashes_verified': True, 'original_sources_unchanged': True,
              'query_or_search_execution': False, 'checks_passed': True,
              'manifest_sha256': file_digest(directory / 'manifest.json')}
    result['unreadable_source_rows_preserved'] = dict(unreadable)
    result['commentary_source_rows_preserved'] = dict(commentary)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, default=Path('artifacts/shortstamer-corpus-v1-2026-11-24'))
    parser.add_argument('--output', type=Path, default=Path('data/manifests/corpus-release-validation-2026-11-24.json'))
    args = parser.parse_args(); result = validate(args.release)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
