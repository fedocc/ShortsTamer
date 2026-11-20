"""Independently verify plot review provenance, mappings and unchanged source text."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import tarfile

from apply_plot_review import evidence_index, exact_episode, read_gzip
from build_plot_corpus import digest, episode_match, load_rows, plain_html, plot_sections


def file_digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def validate(args):
    active = read_gzip(args.plots / 'plots.jsonl.gz')
    quarantine = read_gzip(args.plots / 'quarantine.jsonl.gz')
    baseline = read_gzip(args.base / 'plots.jsonl.gz')
    original = {r['document_id']: r for r in baseline}
    all_records = {r['document_id']: r for r in active + quarantine}
    assert len(all_records) == len(active) + len(quarantine)
    assert set(original) <= set(all_records)
    for document_id, source in original.items():
        current = all_records[document_id]
        for field in ('text', 'text_sha256', 'media_id', 'source', 'source_id', 'scope'):
            assert current[field] == source[field], (document_id, field)
    for row in active:
        assert digest(row['text']) == row['text_sha256']
        assert digest(row['plot_text']) == row['plot_text_sha256']
        spans = row.get('excluded_spans', [])
        cursor, parts = 0, []
        for span in spans:
            assert cursor <= span['start'] < span['end'] <= len(row['text'])
            assert row['text'][span['start']:span['end']] == span['removed_text']
            parts.append(row['text'][cursor:span['start']])
            cursor = span['end']
        parts.append(row['text'][cursor:])
        assert ''.join(parts) == row['plot_text']
        assert row['original_scene_time'] is None
    by_id = {r['document_id']: r for r in active}
    coverage_ends = defaultdict(int)
    chunks = read_gzip(args.plots / 'plot-chunks.jsonl.gz')
    for chunk in chunks:
        parent = by_id[chunk['plot_document_id']]
        start, end = chunk['char_start'], chunk['char_end']
        assert chunk['text_view'] == 'plot_text'
        assert chunk['view_sha256'] == parent['plot_text_sha256']
        assert chunk['text'] == parent['plot_text'][start:end]
        assert start <= coverage_ends[parent['document_id']] < end
        assert chunk['media_id'] == parent['media_id']
        assert chunk['original_scene_time'] is None
        coverage_ends[parent['document_id']] = end
    assert all(coverage_ends[i] == len(r['plot_text']) for i, r in by_id.items())

    plan = json.loads(args.sample.read_text())
    audits = load_rows(args.plots / 'content-review.jsonl')
    assert len(audits) == len({r['review_id'] for r in audits}) == 100
    assert len({r['media_id'] for r in audits}) == 100
    sample = {r['review_id']: r for r in plan['sample']}
    assert set(sample) == {r['review_id'] for r in audits}

    # Reconstruct source text from the actual cached response/archive, not the v2 output.
    cmu = {}
    with tarfile.open(args.sources / 'MovieSummaries.tar.gz') as archive:
        for line in io.TextIOWrapper(archive.extractfile('MovieSummaries/plot_summaries.txt'), encoding='utf8'):
            wiki_id, text = line.rstrip('\n').split('\t', 1)
            cmu[wiki_id] = text.strip()
    wiki = {}
    for lang in ('ru', 'en'):
        for record in load_rows(args.sources / f'wikipedia-{lang}.jsonl'):
            response = record['response']
            if response['status'] != 200 or response.get('data', {}).get('error'):
                continue
            for page in response.get('data', {}).get('query', {}).get('pages', []):
                for section, text in plot_sections(page.get('extract', '')):
                    wiki[(f'wikipedia-{lang}', f"{page['pageid']}:{page.get('lastrevid')}:{section}")] = (text, page, record)
    shows = {r['series_imdb_id']: r for r in load_rows(args.sources / 'tvmaze-series.jsonl')}
    replay_counts = Counter()
    for audit in audits:
        row = original[audit['document_id']]
        assert row['text_sha256'] == audit['source_text_sha256'] == sample[audit['review_id']]['text_sha256']
        assert len(row['text']) == audit['characters_read']
        assert audit['review_depth'] == 'full_text'
        if row['source'] == 'cmu':
            text = cmu[row['source_id']]
        elif row['source'].startswith('wikipedia'):
            text, page, source = wiki[(row['source'], row['source_id'])]
            assert any(t['imdb_id'] == row['media_id'] and t['wikidata_id'] == page['pageprops']['wikibase_item']
                       for t in source['targets'])
            assert row['revision_id'] == page['lastrevid']
        else:
            if row['scope'] == 'series':
                source = shows[row['media_id']]
                assert source['lookup']['data']['externals']['imdb'] == row['media_id']
                text = plain_html(source['lookup']['data']['summary'])
            else:
                source = shows[row['series_imdb_id']]
                assert source['lookup']['data']['externals']['imdb'] == row['series_imdb_id']
                episode = next(e for e in source['episodes']['data'] if f"episode:{e['id']}" == row['source_id'])
                assert episode_match(row, [episode])[1] == 'series_imdb_season_number_and_title'
                text = plain_html(episode['summary'])
        assert text == row['text'], audit['review_id']
        replay_counts[row['source']] += 1

    items = evidence_index(args.review / 'external-id-evidence.jsonl')
    catalog = {r['imdb_id']: r for r in load_rows(args.catalog)}
    mappings = load_rows(args.plots / 'episode-mappings.jsonl')
    assert len(mappings) == len({r['media_id'] for r in mappings})
    for mapping in mappings:
        row = catalog[mapping['media_id']]
        proof = exact_episode(row['imdb_id'], row, items, shows[row['series_imdb_id']])
        assert proof and proof['episode']['id'] == mapping['tvmaze_episode_id']
        assert mapping['imdb_season'] == row['season'] and mapping['imdb_episode'] == row['episode']
    mapped = {r['media_id']: r for r in mappings}
    canonical = {r['media_id']: r['wikidata_id'] for r in json.loads(args.curation.read_text())['canonical_entities']}
    new_docs = [r for r in active if r['document_id'] not in original]
    for row in new_docs:
        if row['source'] == 'tvmaze':
            assert row['source_id'] == f"episode:{mapped[row['media_id']]['tvmaze_episode_id']}"
            assert row['scope'] == 'episode'
            show = shows[row['series_imdb_id']]
            episode = next(e for e in show['episodes']['data'] if f"episode:{e['id']}" == row['source_id'])
            assert row['text'] == plain_html(episode.get('summary'))
        else:
            assert row['wikidata_id'] == canonical[row['media_id']]
            text, page, source = wiki[(row['source'], row['source_id'])]
            assert row['text'] == text and row['wikidata_id'] == page['pageprops']['wikibase_item']
        assert row['content_review'] == 'not_manually_verified'

    decisions = load_rows(args.plots / 'dispute-decisions.jsonl')
    cases = load_rows(args.cases)
    assert len(decisions) == len({r['case_id'] for r in decisions}) == len(cases) == 864
    assert Counter(json.dumps(r['original'], sort_keys=True) for r in decisions) == Counter(json.dumps(r, sort_keys=True) for r in cases)
    actual_coverage = defaultdict(list)
    for row in active:
        actual_coverage[row['media_id']].append(row)
    for row in load_rows(args.plots / 'coverage.jsonl'):
        found = actual_coverage[row['media_id']]
        assert row['plot_count'] == len(found)
        assert row['languages'] == sorted({r['language'] for r in found})
        if row['title_type'] == 'tvEpisode':
            assert all(r['scope'] == 'episode' for r in found)
    subtitle_sha = file_digest(args.subtitles)
    assert subtitle_sha == 'ab1eb94880440654a1009b78d0c2e384e7cf1d8c1d27122cfe80325201fdb84b'
    result = {'snapshot': args.plots.name, 'validated_on': '2026-11-21',
              'original_documents_preserved': len(original), 'active_documents': len(active),
              'new_documents_checked': len(new_docs), 'quarantined_documents': len(quarantine),
              'all_chunks_match_working_text': len(chunks), 'reviewed_source_replays': dict(replay_counts),
              'episode_id_proofs_rechecked': len(mappings), 'original_cases_accounted_for': len(decisions),
              'subtitle_v4_sha256': subtitle_sha, 'subtitle_v4_unchanged': True,
              'checks_passed': True, 'film_viewing_or_retrieval_evaluation': False,
              'artifacts_sha256': {p.name: file_digest(p) for p in sorted(args.plots.iterdir())
                                   if p.is_file() and p.name != 'validation.json'}}
    (args.plots / 'validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plots', type=Path, default=Path('artifacts/plots-v2'))
    parser.add_argument('--base', type=Path, default=Path('artifacts/plots-v1'))
    parser.add_argument('--sources', type=Path, default=Path('artifacts/plot-sources-2026-11-20'))
    parser.add_argument('--review', type=Path, default=Path('artifacts/plot-review-2026-11-21'))
    parser.add_argument('--sample', type=Path, default=Path('data/manifests/plot-review-sample-2026-11-21.json'))
    parser.add_argument('--catalog', type=Path, default=Path('data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl'))
    parser.add_argument('--cases', type=Path, default=Path('data/manifests/plot-mapping-review-2026-11-20.jsonl'))
    parser.add_argument('--curation', type=Path, default=Path('data/manifests/plot-review-curation-2026-11-21.json'))
    parser.add_argument('--subtitles', type=Path, default=Path('artifacts/opensubtitles-ru-recovered-v4/fragments.jsonl.gz'))
    validate(parser.parse_args())
