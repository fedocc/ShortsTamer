"""Recheck 13 curated episode units and write lossless metadata views over frozen data."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from apply_plot_review import read_gzip
from build_plot_corpus import dump_rows, gzip_text, load_rows
from build_plot_followup import file_digest
from episode_unit_policy import annotate_plot, annotate_subtitle, context_coverage


def update_sequence_hash(checksum, record):
    checksum.update((json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n').encode())


def audit(args):
    config = json.loads(args.curation.read_text())
    for path, expected in config['inputs_sha256'].items():
        assert file_digest(Path(path)) == expected, f'Changed source evidence: {path}'
    reviews = config['cases']
    assert len(reviews) == len({r['case_id'] for r in reviews}) == len({r['media_id'] for r in reviews}) == 13
    catalog = {r['imdb_id']: r for r in load_rows(args.catalog)}
    source_keys = {(r['media_id'], r['source_path']): r for r in reviews}
    shows = {r['series_imdb_id']: r for r in load_rows(args.plot_sources / 'tvmaze-series.jsonl')}
    reference = json.loads((args.evidence / 'reference-imdb-records.json').read_text())
    for r in reviews:
        row = catalog[r['media_id']]
        assert row['title_type'] == 'tvEpisode' and row['series_imdb_id'] == r['series_imdb_id']
        show = shows[r['series_imdb_id']]
        assert show['lookup']['data']['externals']['imdb'] == r['series_imdb_id']
        for component in r['components']:
            actual = next(e for e in show['episodes']['data'] if e['id'] == component['id'])
            assert actual['name'] == component['name']
        assert r['part_boundary_ms'] is None
        if r.get('correction'):
            corrected = r['correction']; facts = reference[corrected['media_id']]
            assert facts['title.basics.tsv.gz']['primaryTitle'] == corrected['title']
            assert facts['title.basics.tsv.gz']['titleType'] == 'tvEpisode'
            episode = facts['title.episode.tsv.gz']
            assert episode['parentTconst'] == r['series_imdb_id']
            assert [int(episode['seasonNumber']), int(episode['episodeNumber'])] == [corrected['season'], corrected['episode']]
    # The provider's explicit alternate-list relation proves the Hinterland group.
    alternates = json.loads((args.evidence / 'tvmaze-alternate-lists.json').read_text())
    hinterland = next(r for r in reviews if r['media_id'] == 'tt4544310')
    alternate = next(e for r in alternates if r.get('alternate_list_id') == 4933
                     for e in r['response']['data'] if e['id'] == 49006)
    assert {e['id'] for e in alternate['_embedded']['episodes']} == set(hinterland['component_ids'])
    assert [alternate['season'], alternate['number']] == hinterland['english_alternate_numbers']
    hashes = {r['media_id']: hashlib.sha256() for r in reviews}
    counts = Counter(); cue_ends = defaultdict(int); anchor_checks = Counter(); corrected = 0
    args.output.mkdir(parents=True, exist_ok=True)
    with gzip_text(args.output / 'reviewed-subtitle-view.jsonl.gz') as out:
        import gzip
        with gzip.open(args.subtitles / 'sentences.jsonl.gz', 'rt') as source:
            for line in source:
                # Filter before decoding only to avoid parsing unrelated multi-megabyte sources.
                if not any('"' + i + '"' in line[:100] for i in hashes): continue
                row = json.loads(line)
                review = source_keys.get((row['media_id'], row['source_path']))
                if not review: continue
                update_sequence_hash(hashes[row['media_id']], row); counts[row['media_id']] += 1
                for span in row.get('effective_time_spans', row.get('time_spans', [])):
                    if span.get('end_ms') is not None: cue_ends[row['media_id']] = max(cue_ends[row['media_id']], span['end_ms'])
                for anchor in review['anchors']:
                    if row['ordinal'] == anchor['ordinal']:
                        assert hashlib.sha256(row['text'].encode()).hexdigest() == anchor['text_sha256']
                        anchor_checks[row['media_id']] += 1
                view = annotate_subtitle(row, reviews)
                for key, value in row.items():
                    if key not in ('media_id', 'title', 'season', 'episode'): assert view[key] == value, key
                assert view['text'] == row['text'] and view['dialogue_text'] == row['dialogue_text']
                corrected += view['media_id'] != row['media_id']
                out.write(json.dumps(view, ensure_ascii=False) + '\n')
    results = []
    for review in reviews:
        imdb = review['media_id']
        assert hashes[imdb].hexdigest() == review['v4_rows_sha256']
        assert counts[imdb] == review['sentence_count']
        assert anchor_checks[imdb] == len(review['anchors'])
        results.append({**review, 'reviewed_on': '2026-11-21', 'reviewer': 'AI', 'last_effective_marker_ms': cue_ends[imdb],
                        'all_component_context': context_coverage(review, review['component_ids']),
                        'mapping_question_reviewed': True})
    dump_rows(args.output / 'unit-review.jsonl', results)
    fragment_count = corrected_fragments = 0
    with gzip_text(args.output / 'reviewed-fragment-view.jsonl.gz') as out:
        import gzip
        with gzip.open(args.subtitles / 'fragments.jsonl.gz', 'rt') as source:
            for line in source:
                if not any('"' + i + '"' in line[:100] for i in hashes): continue
                row = json.loads(line)
                if (row['media_id'], row['source_path']) not in source_keys: continue
                view = annotate_subtitle(row, reviews)
                for key, value in row.items():
                    if key not in ('media_id', 'title', 'season', 'episode'): assert view[key] == value, key
                assert view['document_id'] == row['document_id']
                fragment_count += 1
                corrected_fragments += view['media_id'] != row['media_id']
                out.write(json.dumps(view, ensure_ascii=False) + '\n')
    source_catalog = load_rows(args.catalog)
    # Catalog keys differ from sentence keys; preserve the old fields as provenance.
    projected = []
    for row in source_catalog:
        adapter = {**row, 'media_id': row['imdb_id']}
        view = annotate_subtitle(adapter, reviews)
        resolved_id = view.pop('media_id')
        if resolved_id != row['imdb_id']: view['source_imdb_id'] = row['imdb_id']
        view['imdb_id'] = resolved_id
        if row['source_path'] == config['related_followup']['source_path']:
            view['identity_status'] = 'related_source_requires_review'
            view['eligible_for_exact_part_supervision'] = False
            view['eligible_for_exact_episode_supervision'] = False
            view['identity_review_note'] = config['related_followup']['reason']
        projected.append(view)
    dump_rows(args.output / 'source-catalog-view.jsonl', projected)
    plots = read_gzip(args.plots / 'plots.jsonl.gz')
    annotations = []; group_plots = 0
    with gzip_text(args.output / 'plot-metadata-view.jsonl.gz') as out:
        for row in plots:
            view = annotate_plot(row, reviews)
            assert view['text'] == row['text'] and view['plot_text'] == row['plot_text']
            assert view['media_id'] == row['media_id'], 'Subtitle correction must not rename a plot'
            if view != row:
                annotations.append({k: v for k, v in view.items() if k not in row or row[k] != v} | {'document_id': row['document_id']})
            group_plots += view['scope'] == 'episode_group'
            out.write(json.dumps(view, ensure_ascii=False) + '\n')
    dump_rows(args.output / 'plot-unit-annotations.jsonl', annotations)
    previous = load_rows(args.plots / 'dispute-decisions.jsonl')
    reviewed_cases = {r['case_id']: r for r in reviews}
    ledger = []
    for case in previous:
        if case['case_id'] not in reviewed_cases: ledger.append(case); continue
        r = reviewed_cases[case['case_id']]
        ledger.append({**case, 'prior_unit_disposition': case['disposition'], 'needs_followup': False,
                       'disposition': 'episode_unit_review_completed', 'unit_kind': r['catalog_unit_kind'],
                       'previous_candidate_ids': case.get('candidate_tvmaze_episode_ids', []),
                       'candidate_tvmaze_episode_ids': r['component_ids'], 'unaccepted_candidate_proofs': [],
                       'unit_component_ids': r['component_ids'], 'unit_metadata_overlay_required': True,
                       'relation_target': 'selected_subtitle_source',
                       'resolved_media_id': r.get('correction', {}).get('media_id', r['media_id']),
                       'subtitle_identity_correction': r.get('correction')})
    assert len(ledger) == len(previous) == 864
    dump_rows(args.output / 'dispute-decisions.jsonl', ledger)
    subtitle_sha = file_digest(args.subtitles / 'fragments.jsonl.gz')
    assert subtitle_sha == 'ab1eb94880440654a1009b78d0c2e384e7cf1d8c1d27122cfe80325201fdb84b'
    summary = {'reviewed_on': '2026-11-21', 'reviewed_cases': len(reviews), 'unit_kinds': dict(Counter(r['catalog_unit_kind'] for r in reviews)),
               'subtitle_rows_verified_and_preserved': sum(counts.values()), 'metadata_corrected_rows': corrected,
               'reviewed_fragment_rows_preserved': fragment_count, 'metadata_corrected_fragments': corrected_fragments,
               'reviewed_subtitle_views_are_subsets': True,
               'subtitle_source_files': len(reviews), 'plot_records_preserved': len(plots), 'group_only_plot_records': group_plots,
               'related_sources_flagged_for_followup': 1, 'source_catalog_rows_preserved': len(projected),
               'source_catalog_resolved_unique_media_ids': len({r['imdb_id'] for r in projected}),
               'remaining_other_mapping_cases': sum(r['needs_followup'] for r in ledger),
               'raw_subtitle_snapshot_unchanged': True, 'raw_plot_snapshot_unchanged': True,
               'subtitle_fragments_sha256': subtitle_sha, 'curation_sha256': file_digest(args.curation),
               'search_or_model_evaluation': False, 'video_or_audio_alignment_verified': False, 'checks_passed': True}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--curation', type=Path, default=Path('data/manifests/episode-unit-curation-2026-11-21.json'))
    p.add_argument('--catalog', type=Path, default=Path('data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl'))
    p.add_argument('--subtitles', type=Path, default=Path('artifacts/opensubtitles-ru-recovered-v4'))
    p.add_argument('--plots', type=Path, default=Path('artifacts/plots-v3'))
    p.add_argument('--plot-sources', type=Path, default=Path('artifacts/plot-sources-2026-11-20'))
    p.add_argument('--evidence', type=Path, default=Path('artifacts/episode-units-2026-11-21'))
    p.add_argument('--output', type=Path, default=Path('artifacts/episode-units-2026-11-21'))
    audit(p.parse_args())
