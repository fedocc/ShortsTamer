"""Verify the additional plot snapshot against the source caches and prior snapshot."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from apply_plot_review import read_gzip
from build_plot_corpus import digest, load_rows, plain_html
from build_plot_followup import file_digest
from resolve_plot_followup import extended_index, possible_split, table_records


def claims(entity, prop):
    return [c['mainsnak']['datavalue']['value'] for c in entity.get('claims', {}).get(prop, [])
            if 'datavalue' in c['mainsnak']]


def validate(args):
    summary = json.loads((args.plots / 'summary.json').read_text())
    assert summary['followup_review']['resolver_sha256'] == file_digest(Path('scripts/resolve_plot_followup.py'))
    assert summary['followup_review']['decisions_sha256'] == file_digest(args.plots / 'followup-decisions.jsonl')
    assert summary['curation_sha256'] == file_digest(args.curation)
    for path, sha in summary['inputs_sha256'].items(): assert file_digest(Path(path)) == sha
    old = read_gzip(args.base / 'plots.jsonl.gz')
    active = read_gzip(args.plots / 'plots.jsonl.gz')
    by_id = {r['document_id']: r for r in active}
    assert len(by_id) == len(active)
    for row in old: assert by_id[row['document_id']] == row, 'Existing record changed'
    assert (args.base / 'quarantine.jsonl.gz').read_bytes() == (args.plots / 'quarantine.jsonl.gz').read_bytes()
    assert (args.base / 'content-review.jsonl').read_bytes() == (args.plots / 'content-review.jsonl').read_bytes()
    catalog = {r['imdb_id']: r for r in load_rows(args.catalog)}
    shows = {r['series_imdb_id']: r for r in load_rows(args.sources / 'tvmaze-series.jsonl')}
    decisions = load_rows(args.plots / 'followup-decisions.jsonl')
    assert len(decisions) == len({r['case_id'] for r in decisions}) == 633
    previous_cases = load_rows(args.base / 'dispute-decisions.jsonl')
    current_cases = load_rows(args.plots / 'dispute-decisions.jsonl')
    assert len(current_cases) == len({r['case_id'] for r in current_cases}) == 864
    current_by_id = {r['case_id']: r for r in current_cases}
    assert {r['case_id'] for r in previous_cases if r['needs_followup']} == {r['case_id'] for r in decisions}
    for r in previous_cases:
        assert current_by_id[r['case_id']]['original'] == r['original']
        if not r['needs_followup']: assert current_by_id[r['case_id']] == r
    accepted = {r['media_id']: r for r in decisions if r['disposition'] == 'confirmed_episode_metadata'}
    evidence_items = extended_index(args.evidence / 'wikidata-extended.jsonl')
    wiki = {(r['parent_imdb_id'], r['page_id'], r['revision_id'], r['row_index']): r
            for r in table_records(args.evidence / 'wikipedia-tables.jsonl')}
    for imdb, decision in accepted.items():
        row = catalog[imdb]
        assert row['title_type'] == 'tvEpisode'
        assert row['series_imdb_id'] == decision['series_imdb_id']
        assert [row['season'], row['episode']] == [decision['imdb_season'], decision['imdb_episode']]
        show = shows[row['series_imdb_id']]
        assert show['lookup']['data']['externals']['imdb'] == row['series_imdb_id']
        episodes = [e for e in show['episodes']['data'] if e['id'] == decision['tvmaze_episode_id']]
        assert len(episodes) == 1 and not possible_split(row, episodes[0])
        assert decision['proofs'] and not decision['needs_followup']
        for proof in decision['proofs']:
            if proof['method'] == 'wikidata_imdb_tvdb_episode_and_metadata_bridge':
                for q in proof['wikidata_ids']:
                    item = evidence_items[q]
                    assert item['imdb'] == {imdb} and str(proof['tvdb_episode_id']) in item['tvdbEpisode']
                    assert item['parentImdb'] <= {row['series_imdb_id']}
    old_ids = {r['document_id'] for r in old}
    new = [r for r in active if r['document_id'] not in old_ids]
    source_replays = Counter()
    for row in new:
        decision = accepted[row['media_id']]
        canonical = catalog[row['media_id']]
        assert row['scope'] == 'episode' and row['title_type'] == 'tvEpisode'
        assert row['series_imdb_id'] == canonical['series_imdb_id']
        assert row['season'] == canonical['season'] and row['episode'] == canonical['episode']
        assert row['mapping_case_id'] == decision['case_id']
        assert row['content_review'] == 'not_manually_verified'
        if row['source'] == 'tvmaze':
            episode = next(e for e in shows[row['series_imdb_id']]['episodes']['data'] if e['id'] == decision['tvmaze_episode_id'])
            assert row['text'] == plain_html(episode.get('summary'))
            assert row['source_id'] == f"episode:{episode['id']}"
        else:
            key = (row['series_imdb_id'], row['page_id'], row['revision_id'], row['episode_table_row'])
            source = wiki[key]
            assert row['text'] == source['description_text'] and row['text']
            assert any((p.get('page_id') or p.get('wiki_page_id')) == row['page_id']
                       and (p.get('row_index') if 'row_index' in p else p.get('wiki_row_index')) == row['episode_table_row'] for p in decision['proofs'])
            assert row['api_body_sha256'] == source['body_sha256']
            assert row['license'] == 'CC-BY-SA-4.0'
        assert row['plot_text'] == row['text']
        source_replays[row['source']] += 1
    chunks = read_gzip(args.plots / 'plot-chunks.jsonl.gz')
    ends = defaultdict(int)
    for chunk in chunks:
        parent = by_id[chunk['plot_document_id']]
        start, end = chunk['char_start'], chunk['char_end']
        assert chunk['text'] == parent['plot_text'][start:end]
        assert chunk['text_view'] == 'plot_text' and chunk['view_sha256'] == parent['plot_text_sha256']
        assert start <= ends[parent['document_id']] < end
        ends[parent['document_id']] = end
        assert chunk['media_id'] == parent['media_id'] and chunk['original_scene_time'] is None
    for row in active:
        assert ends[row['document_id']] == len(row['plot_text'])
        assert digest(row['text']) == row['text_sha256'] and digest(row['plot_text']) == row['plot_text_sha256']
        assert row['original_scene_time'] is None
    for coverage in load_rows(args.plots / 'coverage.jsonl'):
        records = [r for r in active if r['media_id'] == coverage['media_id']]
        assert coverage['plot_count'] == len(records)
        if coverage['title_type'] == 'tvEpisode': assert all(r['scope'] == 'episode' for r in records)
    # Recheck the three exceptional identity decisions directly from Wikidata claims.
    entities = json.loads((args.evidence / 'special-entities.json').read_text())['data']['entities']
    parents = json.loads((args.evidence / 'parent-entities.json').read_text())['data']['entities']
    for q in ('Q129422123', 'Q139415638'):
        assert claims(entities[q], 'P345') == ['tt11076026'] and claims(entities[q], 'P4947') == ['829361']
    assert claims(entities['Q141363740'], 'P179')[0]['id'] == 'Q114566520'
    assert claims(parents['Q114566520'], 'P345') == [catalog['tt13130216']['series_imdb_id']]
    assert claims(parents['Q131384557'], 'P345') != [catalog['tt13130216']['series_imdb_id']]
    assert claims(entities['Q15920878'], 'P31')[0]['id'] == 'Q21198342'
    subtitle_sha = file_digest(args.subtitles)
    assert subtitle_sha == 'ab1eb94880440654a1009b78d0c2e384e7cf1d8c1d27122cfe80325201fdb84b'
    result = {'snapshot': 'plots-v3', 'validated_on': '2026-11-21', 'checks_passed': True,
              'unchanged_v2_active_records': len(old), 'new_records_replayed_from_sources': dict(source_replays),
              'episode_mappings_rechecked': len(accepted), 'followup_cases_accounted_for': len(decisions),
              'full_original_ledger_accounted_for': len(current_cases), 'all_working_text_chunks_verified': len(chunks),
              'quarantine_and_content_reviews_unchanged': True, 'subtitle_v4_unchanged': True,
              'subtitle_v4_sha256': subtitle_sha, 'search_or_model_evaluation': False,
              'artifacts_sha256': {p.name: file_digest(p) for p in sorted(args.plots.iterdir()) if p.is_file() and p.name != 'validation.json'}}
    (args.plots / 'validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plots', type=Path, default=Path('artifacts/plots-v3'))
    p.add_argument('--base', type=Path, default=Path('artifacts/plots-v2'))
    p.add_argument('--evidence', type=Path, default=Path('artifacts/plot-followup-2026-11-21'))
    p.add_argument('--curation', type=Path, default=Path('data/manifests/plot-followup-curation-2026-11-21.json'))
    p.add_argument('--catalog', type=Path, default=Path('data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl'))
    p.add_argument('--sources', type=Path, default=Path('artifacts/plot-sources-2026-11-20'))
    p.add_argument('--subtitles', type=Path, default=Path('artifacts/opensubtitles-ru-recovered-v4/fragments.jsonl.gz'))
    validate(p.parse_args())
