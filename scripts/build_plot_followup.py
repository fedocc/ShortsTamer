"""Build plots-v3 from confirmed metadata joins; preserve plots-v2 and all subtitles."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

from apply_plot_review import read_gzip
from build_plot_corpus import char_chunks, digest, dump_rows, gzip_text, load_rows, plain_html
from resolve_plot_followup import table_records


def file_digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''): sha.update(block)
    return sha.hexdigest()


def proof_urls(mapping):
    urls = {mapping['source_url'], 'https://data.imdb.com/non-commercial-datasets/',
            f"https://v3-cinemeta.strem.io/meta/series/{mapping['series_imdb_id']}.json"}
    for proof in mapping['proofs']:
        urls.update(f'https://www.wikidata.org/wiki/{q}' for q in proof.get('wikidata_ids', []))
        if proof.get('tvdb_parent_url'): urls.add(proof['tvdb_parent_url'])
        revision = proof.get('revision_id') or proof.get('wiki_revision_id')
        if revision:
            urls.add(f"https://{proof.get('language', 'en')}.wikipedia.org/w/index.php?oldid={revision}")
    return sorted(urls)


def build(args):
    config = json.loads(args.curation.read_text())
    for path, sha in config['inputs_sha256'].items():
        assert file_digest(Path(path)) == sha, f'Changed input: {path}'
    assessment = json.loads((args.evidence / 'assessment-summary.json').read_text())
    assert assessment['curation_sha256'] == file_digest(args.curation)
    assert assessment['resolver_sha256'] == file_digest(Path('scripts/resolve_plot_followup.py'))
    assert assessment['decisions_sha256'] == file_digest(args.evidence / 'followup-decisions.jsonl')
    decisions = load_rows(args.evidence / 'followup-decisions.jsonl')
    assert len(decisions) == len({r['case_id'] for r in decisions}) == 633
    previous = read_gzip(args.base / 'plots.jsonl.gz')
    records = {r['document_id']: r for r in previous}
    baseline_ids = set(records)
    selected = load_rows(args.catalog)
    catalog = {r['imdb_id']: r for r in selected}
    for row in selected:
        if row.get('series_imdb_id'):
            catalog.setdefault(row['series_imdb_id'], {'imdb_id': row['series_imdb_id'], 'title': row['series_title'], 'title_type': 'tvSeries'})
    shows = {r['series_imdb_id']: r for r in load_rows(args.sources / 'tvmaze-series.jsonl')}
    mappings = {r['media_id']: r for r in load_rows(args.base / 'episode-mappings.jsonl')}
    wiki_rows = {(r['parent_imdb_id'], r['page_id'], r['revision_id'], r['row_index']): r
                 for r in table_records(args.evidence / 'wikipedia-tables.jsonl')}
    no_description = []
    for result in decisions:
        if result['disposition'] != 'confirmed_episode_metadata': continue
        row = catalog[result['media_id']]
        show = shows[row['series_imdb_id']]
        assert show['lookup']['data']['externals']['imdb'] == row['series_imdb_id']
        matches = [e for e in show['episodes']['data'] if e['id'] == result['tvmaze_episode_id']]
        assert len(matches) == 1 and row['title_type'] == 'tvEpisode'
        ep = matches[0]
        mapping = {k: result[k] for k in ('media_id', 'title', 'series_imdb_id', 'imdb_season', 'imdb_episode',
                   'tvmaze_episode_id', 'source_title', 'source_season', 'source_episode', 'numbering_differs', 'proofs', 'case_id')}
        mapping.update(mapping_method='additional_metadata_evidence', evidence_urls=proof_urls(result), identity_review_only=True)
        if row['imdb_id'] in mappings:
            assert mappings[row['imdb_id']]['tvmaze_episode_id'] == ep['id'], 'Conflicting prior accepted mapping'
        else: mappings[row['imdb_id']] = mapping
        for proof in result['proofs']:
            page_id = proof.get('page_id') or proof.get('wiki_page_id')
            revision = proof.get('revision_id') or proof.get('wiki_revision_id')
            row_index = proof.get('row_index') if 'row_index' in proof else proof.get('wiki_row_index')
            if page_id is None: continue
            wiki = wiki_rows[(row['series_imdb_id'], page_id, revision, row_index)]
            narrative = wiki['description_text']
            if not narrative: continue
            source_id = f'{page_id}:{revision}:episode-row:{row_index}'
            source = f"wikipedia-{wiki['language']}"
            document_id = f"{source}:{source_id}:{row['imdb_id']}:{digest(narrative)[:12]}"
            if document_id in records: continue
            revision_url = f"https://{wiki['language']}.wikipedia.org/w/index.php?oldid={revision}"
            records[document_id] = {'document_id': document_id, 'media_id': row['imdb_id'], 'title': row['title'],
                'title_type': 'tvEpisode', 'scope': 'episode', 'record_type': 'plot_summary', 'source': source,
                'source_id': source_id, 'language': wiki['language'], 'language_basis': 'source_assumed',
                'text': narrative, 'text_sha256': digest(narrative), 'plot_text': narrative, 'plot_text_sha256': digest(narrative),
                'source_url': revision_url + ('#' + wiki['row_anchor'] if wiki['row_anchor'] else ''),
                'revision_url': revision_url, 'page_id': page_id, 'revision_id': revision,
                'episode_table_row': row_index, 'episode_table_anchor': wiki['row_anchor'],
                'license': 'CC-BY-SA-4.0', 'mapping_method': 'individually_identified_episode_table_narrative',
                'mapping_case_id': result['case_id'], 'series_imdb_id': row['series_imdb_id'],
                'season': row['season'], 'episode': row['episode'], 'mapping_reviewed_on': '2026-11-21',
                'api_body_sha256': wiki['body_sha256'], 'original_scene_time': None, 'content_review': 'not_manually_verified'}
        text = plain_html(ep.get('summary'))
        if not text:
            no_description.append(row['imdb_id']); continue
        document_id = f"tvmaze:episode:{ep['id']}:{row['imdb_id']}:{digest(text)[:12]}"
        if document_id in records: continue
        records[document_id] = {'document_id': document_id, 'media_id': row['imdb_id'], 'title': row['title'],
            'title_type': 'tvEpisode', 'scope': 'episode', 'record_type': 'plot_summary', 'source': 'tvmaze',
            'source_id': f"episode:{ep['id']}", 'language': 'en', 'language_basis': 'source_assumed',
            'text': text, 'text_sha256': digest(text), 'plot_text': text, 'plot_text_sha256': digest(text),
            'source_url': ep['url'], 'license': 'CC-BY-SA', 'mapping_method': 'additional_metadata_evidence',
            'series_imdb_id': row['series_imdb_id'], 'season': row['season'], 'episode': row['episode'],
            'source_season': ep.get('season'), 'source_episode': ep.get('number'),
            'numbering_differs': result['numbering_differs'], 'mapping_case_id': result['case_id'],
            'mapping_reviewed_on': '2026-11-21', 'api_body_sha256': show['episodes'].get('body_sha256'),
            'original_scene_time': None, 'content_review': 'not_manually_verified'}
    active = [records[i] for i in sorted(records)]
    args.output.mkdir(parents=True, exist_ok=True)
    with gzip_text(args.output / 'plots.jsonl.gz') as out:
        for r in active: out.write(json.dumps(r, ensure_ascii=False) + '\n')
    shutil.copyfile(args.base / 'quarantine.jsonl.gz', args.output / 'quarantine.jsonl.gz')
    shutil.copyfile(args.base / 'content-review.jsonl', args.output / 'content-review.jsonl')
    chunks = 0
    with gzip_text(args.output / 'plot-chunks.jsonl.gz') as out:
        for r in active:
            for number, (start, end) in enumerate(char_chunks(r['plot_text'])):
                chunks += 1
                out.write(json.dumps({'document_id': r['document_id'] + f':plot-view-v3:{number}',
                    'plot_document_id': r['document_id'], 'media_id': r['media_id'], 'language': r['language'],
                    'source': r['source'], 'text_view': 'plot_text', 'view_sha256': r['plot_text_sha256'],
                    'char_start': start, 'char_end': end, 'text': r['plot_text'][start:end],
                    'original_scene_time': None}, ensure_ascii=False) + '\n')
    updates = {r['case_id']: r for r in decisions}
    old_cases = load_rows(args.base / 'dispute-decisions.jsonl')
    assert {r['case_id'] for r in old_cases if r['needs_followup']} == set(updates)
    merged = [updates.get(r['case_id'], r) for r in old_cases]
    lookup = defaultdict(list)
    for r in active: lookup[r['media_id']].append(r)
    coverage = [{'media_id': imdb, 'title': r['title'], 'title_type': r['title_type'], 'plot_count': len(lookup[imdb]),
                 'languages': sorted({p['language'] for p in lookup[imdb]}), 'sources': sorted({p['source'] for p in lookup[imdb]}),
                 'status': 'covered' if lookup[imdb] else 'no_accepted_plot'} for imdb, r in sorted(catalog.items())]
    summary = {'snapshot': 'plots-v3', 'reviewed_on': '2026-11-21', 'baseline_plot_documents': len(previous),
        'active_plot_documents': len(active), 'added_plot_documents': len(set(records) - baseline_ids),
        'quarantined_plot_documents': len(read_gzip(args.output / 'quarantine.jsonl.gz')),
        'selected_works_with_plot': sum(bool(lookup[r['imdb_id']]) for r in selected), 'plot_chunks': chunks,
        'documents_by_language': dict(Counter(r['language'] for r in active)), 'documents_by_source': dict(Counter(r['source'] for r in active)),
        'unique_original_texts': len({r['text_sha256'] for r in active}), 'unique_working_texts': len({r['plot_text_sha256'] for r in active}),
        'coverage_by_type': {t: {'total': sum(r['title_type'] == t for r in coverage),
                               'covered': sum(r['title_type'] == t and r['plot_count'] > 0 for r in coverage),
                               'covered_ru': sum(r['title_type'] == t and 'ru' in r['languages'] for r in coverage)}
                             for t in sorted({r['title_type'] for r in coverage})},
        'followup_review': assessment, 'accepted_episode_mappings_total': len(mappings),
        'confirmed_mappings_without_description': sorted(no_description),
        'new_documents_by_source': dict(Counter(records[i]['source'] for i in sorted(set(records) - baseline_ids))),
        'confirmed_mappings_without_any_active_plot': sorted(r['media_id'] for r in decisions
            if r['disposition'] == 'confirmed_episode_metadata' and not lookup[r['media_id']]),
        'all_original_cases': len(merged), 'all_remaining_cases': sum(r['needs_followup'] for r in merged),
        'baseline_records_unchanged': all(records[r['document_id']] == r for r in previous),
        'original_texts_preserved': True, 'search_or_model_evaluation': False, 'subtitle_v4_modified': False,
        'curation_sha256': file_digest(args.curation), 'inputs_sha256': config['inputs_sha256']}
    dump_rows(args.output / 'coverage.jsonl', coverage)
    dump_rows(args.output / 'dispute-decisions.jsonl', merged)
    dump_rows(args.output / 'episode-mappings.jsonl', [mappings[i] for i in sorted(mappings)])
    dump_rows(args.output / 'followup-decisions.jsonl', decisions)
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('snapshot', 'active_plot_documents', 'added_plot_documents',
                      'selected_works_with_plot', 'plot_chunks', 'all_remaining_cases', 'confirmed_mappings_without_description')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=Path('artifacts/plots-v2'))
    p.add_argument('--evidence', type=Path, default=Path('artifacts/plot-followup-2026-11-21'))
    p.add_argument('--curation', type=Path, default=Path('data/manifests/plot-followup-curation-2026-11-21.json'))
    p.add_argument('--catalog', type=Path, default=Path('data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl'))
    p.add_argument('--sources', type=Path, default=Path('artifacts/plot-sources-2026-11-20'))
    p.add_argument('--output', type=Path, default=Path('artifacts/plots-v3'))
    build(p.parse_args())
