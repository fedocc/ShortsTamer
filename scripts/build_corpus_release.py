"""Materialize all approved metadata over the entire frozen corpus, losslessly."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
import gzip
import hashlib
import io
import json
from pathlib import Path

from corpus_release import add_common_fields, file_digest, read_rows, target_scope
from episode_unit_policy import annotate_plot, annotate_subtitle, group_id
from build_subtitle_corpus import normalize


@contextmanager
def writer(path):
    with Path(path).open('wb') as raw:
        if str(path).endswith('.gz'):
            with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=3) as compressed:
                with io.TextIOWrapper(compressed, encoding='utf-8', newline='\n') as stream:
                    yield stream
        else:
            with io.TextIOWrapper(raw, encoding='utf-8', newline='\n') as stream:
                yield stream


def emit(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def load_reviews(config):
    old = json.loads(Path(config['unit_curation']).read_text())
    extra = json.loads(Path(config['identity_curation']).read_text())
    reviews = deepcopy(old['cases'])
    for row in reviews:
        if row['case_id'] == extra['prior_catalog_refinement']['case_id']:
            row['correction'].update(extra['prior_catalog_refinement']['correction'])
    reviews.append(extra['case'])
    if config.get('additional_source_curation'):
        reviews.extend(json.loads(Path(config['additional_source_curation']).read_text())['identity_reviews'])
    return reviews


def build(args):
    config = json.loads(args.config.read_text())
    if args.output.exists():
        raise ValueError('Output already exists; choose a new release directory')
    for path, expected in config['inputs_sha256'].items():
        if file_digest(path) != expected:
            raise ValueError(f'Changed input: {path}')
    reviews = load_reviews(config)
    by_source = {(r['media_id'], r['source_path'], str(r['subtitle_variant_id'])): r for r in reviews}
    catalog = list(read_rows(config['catalog']))
    if config.get('additional_source_curation'):
        additional = json.loads(Path(config['additional_source_curation']).read_text())
        for index, source in enumerate(catalog):
            for review in additional['identity_reviews']:
                if source['source_path'] != review['source_path']: continue
                adapted = annotate_subtitle({**source, 'media_id': source['imdb_id']}, [review])
                adapted['source_imdb_id'] = source['imdb_id']
                adapted['imdb_id'] = adapted.pop('media_id')
                catalog[index] = adapted
            for review in additional['quality_reviews']:
                if source['source_path'] == review['source_path']:
                    catalog[index].update(review['applied_metadata'])
    source_catalog = {r['source_path']: r for r in catalog}
    assert len(catalog) == len(source_catalog) == 5086
    args.output.mkdir(parents=True)
    release_id = config['release_id']; files = []
    stats = {}; subtitle_targets = set(); target_counts = defaultdict(Counter); eligible_documents = 0; eligible_unique = set()
    entities = {}
    for row in catalog:
        identifier = row['imdb_id']
        entities[identifier] = {'target_id': identifier, 'target_scope': target_scope(row['title_type']),
                                'title': row['title'], 'year': row['year'], 'title_type': row['title_type'],
                                'series_imdb_id': row.get('series_imdb_id'), 'series_title': row.get('series_title'),
                                'season': row.get('season'), 'episode': row.get('episode')}
        parent = row.get('series_imdb_id')
        if parent:
            entities.setdefault(parent, {'target_id': parent, 'target_scope': 'series', 'title_type': 'tvSeries',
                                         'title': row.get('series_title'), 'year': None})
    for review in reviews:
        if review['media_id'] in ('tt1752584', 'tt1848620'):
            identifier = group_id(review)
            entities[identifier] = {'target_id': identifier, 'target_scope': 'episode_group',
                                    'title': 'Classy Christmas' if review['media_id'] == 'tt1752584' else 'Search Committee',
                                    'series_imdb_id': review['series_imdb_id'],
                                    'component_source': 'tvmaze', 'component_source_ids': review['plot_group_component_ids'],
                                    'part_boundary_ms': None}

    def register(name, record_type, count):
        files.append({'path': name, 'record_type': record_type, 'rows': count,
                      'sha256': file_digest(args.output / name), 'bytes': (args.output / name).stat().st_size})

    unique_dialogue = set(); unique_original = set(); document_ids = set()
    for input_key, output_name, kind in [
            ('sentences', 'subtitle-sentences.jsonl.gz', 'subtitle_sentence'),
            ('fragments', 'subtitle-fragments.jsonl.gz', 'subtitle_fragment')]:
        counts = Counter(); changed = Counter(); ordinals = defaultdict(lambda: -1)
        incomplete = 0; flagged = 0
        with writer(args.output / output_name) as out:
            for row in read_rows(config[input_key]):
                key = (row['media_id'], row['source_path'], str(row['subtitle_variant_id']))
                review = by_source.get(key)
                view = annotate_subtitle(row, [review]) if review else dict(row)
                allowed = set(review.get('correction', {})) if review else set()
                for field, value in row.items():
                    if field not in allowed and view[field] != value:
                        raise ValueError(f'Changed source field: {field}')
                source = source_catalog[row['source_path']]
                assert view['media_id'] == source['imdb_id'] and view['title'] == source['title']
                view = add_common_fields(view, release_id, kind)
                if source.get('text_quality_status'):
                    view['text_quality_status'] = source['text_quality_status']
                    view['text_quality_review_note'] = source['text_quality_review_note']
                view['retrieval_eligible'] = source.get('retrieval_eligible', True)
                assert view['target_id'] == source.get('unit_target_id', source['imdb_id'])
                counts[row['source_path']] += 1
                changed['identity'] += view['media_id'] != row['media_id']
                changed['unit_metadata'] += bool(review)
                if kind == 'subtitle_sentence':
                    assert row['ordinal'] == ordinals[row['source_path']] + 1
                    ordinals[row['source_path']] = row['ordinal']
                    incomplete += bool(row.get('effective_timing_incomplete', row.get('timing_incomplete')))
                else:
                    assert row['document_id'] not in document_ids
                    document_ids.add(row['document_id'])
                    normalized = normalize(row['dialogue_text'])
                    view['retrieval_eligible'] = view['retrieval_eligible'] and bool(normalized)
                    assert hashlib.sha256(normalized.encode()).hexdigest() == row['dialogue_normalized_sha256']
                    assert hashlib.sha256(normalize(row['text']).encode()).hexdigest() == row['normalized_sha256']
                    if normalized: unique_dialogue.add(row['dialogue_normalized_sha256'])
                    if view['retrieval_eligible']:
                        eligible_documents += 1
                        eligible_unique.add(row['dialogue_normalized_sha256'])
                        target_counts[view['target_id']]['eligible_subtitle_fragments'] += 1
                    unique_original.add(row['normalized_sha256'])
                    flagged += bool(row.get('has_review_sentences'))
                    subtitle_targets.add(view['target_id'])
                    target_counts[view['target_id']]['subtitle_fragments'] += 1
                emit(out, view)
        for path, source in source_catalog.items():
            expected = source['assessment']['sentence_count'] if kind == 'subtitle_sentence' else source['fragment_count']
            assert counts[path] == expected, (path, counts[path], expected)
        stats[kind] = {'rows': sum(counts.values()), 'sources': len(counts), 'metadata': dict(changed)}
        if kind == 'subtitle_sentence': stats[kind]['incomplete_timing_rows'] = incomplete
        else: stats[kind]['fragments_with_review_sentences'] = flagged
        register(output_name, kind, sum(counts.values()))
        print(f'{kind}: {sum(counts.values()):,} rows, every source count verified', flush=True)

    plots = {}; language_counts = Counter(); group_plots = 0
    with writer(args.output / 'plot-summaries.jsonl.gz') as out:
        for row in read_rows(config['plots']):
            view = annotate_plot(row, reviews)
            for field in ('text', 'plot_text', 'media_id', 'document_id', 'text_sha256', 'plot_text_sha256'):
                assert view[field] == row[field]
            view = add_common_fields(view, release_id, 'plot_summary', scope=view['scope'])
            view['retrieval_eligible'] = bool(view['plot_text'].strip())
            plots[row['document_id']] = view
            if view['target_id'] not in entities:
                assert view['target_id'] == view['media_id']
                entities[view['target_id']] = {'target_id': view['target_id'], 'target_scope': view['target_scope'],
                    'title': view['title'], 'title_type': view['title_type'], 'year': view.get('year'), 'plot_only': True}
            language_counts[view['language']] += 1
            group_plots += view['target_scope'] == 'episode_group'
            target_counts[view['target_id']]['plot_summaries'] += 1
            target_counts[view['target_id']]['plots_' + view['language']] += 1
            emit(out, view)
    register('plot-summaries.jsonl.gz', 'plot_summary', len(plots))
    chunk_count = 0
    with writer(args.output / 'plot-chunks.jsonl.gz') as out:
        for row in read_rows(config['plot_chunks']):
            parent = plots[row['plot_document_id']]
            assert row['text'] == parent['plot_text'][row['char_start']:row['char_end']]
            assert row['view_sha256'] == parent['plot_text_sha256']
            assert row['document_id'] not in document_ids
            document_ids.add(row['document_id'])
            view = dict(row)
            for key in ['title', 'title_type', 'scope', 'unit_target_id', 'episode_unit_review_id',
                        'eligible_for_exact_episode_supervision', 'eligible_for_exact_part_supervision',
                        'unit_component_source_ids', 'source_scope_metadata', 'part_boundary_ms']:
                if key in parent: view[key] = parent[key]
            view = add_common_fields(view, release_id, 'plot_chunk', scope=parent['target_scope'])
            view['retrieval_eligible'] = parent['retrieval_eligible'] and bool(view['text'].strip())
            eligible_documents += view['retrieval_eligible']
            assert view['target_id'] == parent['target_id'] and view['text'] == row['text']
            target_counts[view['target_id']]['plot_chunks'] += 1
            emit(out, view); chunk_count += 1
    register('plot-chunks.jsonl.gz', 'plot_chunk', chunk_count)
    with writer(args.output / 'source-catalog.jsonl') as out:
        for row in catalog: emit(out, row)
    register('source-catalog.jsonl', 'source_catalog', len(catalog))
    with writer(args.output / 'entities.jsonl') as out:
        for identifier, entity in sorted(entities.items()):
            emit(out, {**entity, 'release_id': release_id, **target_counts[identifier]})
    register('entities.jsonl', 'entity', len(entities))
    coverage = []
    for row in catalog:
        target = row.get('unit_target_id', row['imdb_id'])
        coverage.append({'source_path': row['source_path'], 'media_id': row['imdb_id'],
                         'target_id': target, 'target_scope': entities[target]['target_scope'],
                         'title': entities[target]['title'], 'year': row['year'], 'title_type': row['title_type'],
                         'series_imdb_id': row.get('series_imdb_id'), **target_counts[target]})
    with writer(args.output / 'coverage.jsonl') as out:
        for row in coverage: emit(out, row)
    register('coverage.jsonl', 'coverage', len(coverage))
    ledger = list(read_rows(config['dispute_decisions']))
    write_pending = [row for row in ledger if row['needs_followup']]
    with writer(args.output / 'pending-mappings.jsonl') as out:
        for row in write_pending: emit(out, row)
    register('pending-mappings.jsonl', 'pending_mapping', len(write_pending))
    quarantine = list(read_rows(config['quarantine']))
    with writer(args.output / 'quarantine.jsonl.gz') as out:
        for row in quarantine: emit(out, row)
    register('quarantine.jsonl.gz', 'quarantine', len(quarantine))
    assert stats['subtitle_sentence']['rows'] == 3918197
    assert stats['subtitle_fragment']['rows'] == 976374 and len(unique_dialogue) == 974669
    assert len(plots) == 6761 and chunk_count == 9351 and group_plots == 2
    assert len(write_pending) == 465 and len(quarantine) == 1
    # Read-only inputs must still have the pinned checksums after materialization.
    for path, expected in config['inputs_sha256'].items():
        assert file_digest(path) == expected, path
    summary = {'release_id': release_id, 'created_on': '2026-11-24', 'subtitle_sources': len(catalog),
               'subtitle_sentences': stats['subtitle_sentence']['rows'], 'subtitle_fragments': stats['subtitle_fragment']['rows'],
               'unique_original_subtitle_texts': len(unique_original), 'unique_working_subtitle_texts': len(unique_dialogue),
               'selected_target_ids': len(subtitle_targets), 'plot_summaries': len(plots), 'plot_chunks': chunk_count,
               'retrieval_documents': len(document_ids), 'group_only_plot_summaries': group_plots,
               'eligible_retrieval_documents': eligible_documents, 'eligible_unique_subtitle_texts': len(eligible_unique),
               'plot_languages': dict(language_counts), 'entities': len(entities),
               'selected_sources_with_direct_plot': sum(bool(row.get('plot_summaries')) for row in coverage),
               'selected_sources_with_direct_ru_plot': sum(bool(row.get('plots_ru')) for row in coverage),
               'parent_series_with_plot': sum(e['target_scope'] == 'series' and bool(target_counts[i]['plot_summaries']) for i,e in entities.items()),
               'pending_mapping_cases': len(write_pending), 'quarantined_plot_records': len(quarantine),
               'preservation': {'all_original_fields_checked': True, 'all_source_row_counts_checked': True,
                                'all_sentence_ordinals_contiguous': True, 'all_plot_chunk_offsets_checked': True,
                                'original_inputs_unchanged': True, 'document_ids_unique': True},
               'subtitle_audit': stats, 'search_implemented': False, 'checks_passed': True}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    register('summary.json', 'summary', 1)
    manifest = {'release_id': release_id, 'status': 'validated', 'created_on': '2026-11-24',
                'build_script_sha256': file_digest(Path(__file__)),
                'authoritative_target_field': 'target_id', 'retrieval_text_field': 'retrieval_text',
                'input_config_sha256': file_digest(args.config), 'inputs_sha256': config['inputs_sha256'],
                'files': files, 'search_implemented': False}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('data/manifests/corpus-release-inputs-2026-11-24.json'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/shortstamer-corpus-v1-2026-11-24'))
    build(parser.parse_args())
