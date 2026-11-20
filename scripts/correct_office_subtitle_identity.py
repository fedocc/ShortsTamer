"""Correct one reviewed Office subtitle source; preserve frozen dialogue and plot data."""
import argparse
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path

from episode_unit_policy import annotate_subtitle


def file_hash(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def load_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def sequence_hash(rows):
    checksum = hashlib.sha256()
    for row in rows:
        checksum.update((json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n').encode())
    return checksum.hexdigest()


def extract_reviewed_rows(path, review):
    """Read the raw snapshot, never cascade corrections from another source."""
    rows = []
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if ('"' + review['media_id'] + '"') not in line[:100]:
                continue
            row = json.loads(line)
            if (row['media_id'], row['source_path'], str(row['subtitle_variant_id'])) == (
                    review['media_id'], review['source_path'], str(review['subtitle_variant_id'])):
                rows.append(row)
    return rows


def corrected_rows(rows, review):
    views = []
    for row in rows:
        view = annotate_subtitle(row, [review])
        assert view['media_id'] == review['correction']['media_id']
        for key, value in row.items():
            if key not in review['correction']:
                assert view[key] == value, f'Changed non-identity field: {key}'
        views.append(view)
    return views


def write_rows(path, rows):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def run(args):
    config = json.loads(args.curation.read_text())
    for path, expected in config['inputs_sha256'].items():
        assert file_hash(path) == expected, f'Changed input: {path}'
    review = config['case']
    references = json.loads(Path(config['reference_imdb_path']).read_text())
    corrected = review['correction']
    basic = references[corrected['media_id']]['title.basics.tsv.gz']
    episode = references[corrected['media_id']]['title.episode.tsv.gz']
    assert basic['titleType'] == 'tvEpisode'
    assert basic['primaryTitle'] == corrected['title'] and basic['originalTitle'] == corrected['original_title']
    assert episode['parentTconst'] == review['series_imdb_id']
    assert [int(episode['seasonNumber']), int(episode['episodeNumber'])] == [corrected['season'], corrected['episode']]
    shows = load_rows(config['tvmaze_series_path'])
    show = next(row for row in shows if row['series_imdb_id'] == review['series_imdb_id'])
    assert show['lookup']['data']['externals']['imdb'] == review['series_imdb_id']
    source_episode = next(row for row in show['episodes']['data'] if row['id'] == review['tvmaze_episode_id'])
    assert source_episode['name'] == corrected['title']
    assert [source_episode['season'], source_episode['number']] == review['tvmaze_numbers']
    sentences = extract_reviewed_rows(args.subtitles / 'sentences.jsonl.gz', review)
    fragments = extract_reviewed_rows(args.subtitles / 'fragments.jsonl.gz', review)
    assert len(sentences) == review['sentence_count'] and len(fragments) == review['fragment_count']
    assert sequence_hash(sentences) == review['v4_rows_sha256']
    for anchor in review['anchors']:
        row = next(row for row in sentences if row['ordinal'] == anchor['ordinal'])
        assert hashlib.sha256(row['text'].encode()).hexdigest() == anchor['text_sha256']
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / 'reviewed-subtitle-view.jsonl.gz', corrected_rows(sentences, review))
    write_rows(args.output / 'reviewed-fragment-view.jsonl.gz', corrected_rows(fragments, review))
    # Rebuild the complete metadata catalog from the frozen source selection once.
    prior = json.loads(Path(config['prior_curation_path']).read_text())
    reviews = deepcopy(prior['cases'])
    refinement = config['prior_catalog_refinement']
    for old in reviews:
        if old['case_id'] == refinement['case_id']:
            assert old['source_path'] == refinement['source_path']
            old['correction'].update(refinement['correction'])
    reviews.append(review)
    catalog = load_rows(args.catalog)
    views = []
    corrected_sources = 0
    for row in catalog:
        view = annotate_subtitle({**row, 'media_id': row['imdb_id']}, reviews)
        target = view.pop('media_id')
        if target != row['imdb_id']:
            view['source_imdb_id'] = row['imdb_id']
            corrected_sources += 1
        view['imdb_id'] = target
        views.append(view)
    assert len(views) == 5086 and corrected_sources == 2
    assert len({row['imdb_id'] for row in views}) == 5086
    assert not any(row.get('identity_status') == 'related_source_requires_review' for row in views)
    source_view = next(row for row in views if row['source_path'] == review['source_path'])
    assert source_view['imdb_id'] == corrected['media_id']
    assert source_view['eligible_for_exact_episode_supervision']
    previous_source = next(row for row in views if row['source_path'] == refinement['source_path'])
    assert previous_source['imdb_id'] == 'tt1848619'
    assert previous_source['original_title'] == 'Dwight K. Schrute, (Acting) Manager'
    write_rows(args.output / 'source-catalog-view.jsonl', views)
    ledger = load_rows(config['prior_dispute_decisions_path'])
    remaining = sum(row['needs_followup'] for row in ledger)
    assert len(ledger) == 864 and remaining == 465
    summary = {
        'reviewed_on': config['reviewed_on'], 'source_path': review['source_path'],
        'original_media_id': review['media_id'], 'resolved_media_id': corrected['media_id'],
        'resolved_title': corrected['title'], 'imdb_numbers': [corrected['season'], corrected['episode']],
        'subtitle_label_numbers': review['subtitle_label_numbers'], 'tvmaze_numbers': review['tvmaze_numbers'],
        'subtitle_sentences_preserved': len(sentences), 'subtitle_fragments_preserved': len(fragments),
        'text_and_timing_unchanged': True, 'document_ids_unchanged': True,
        'working_views_are_one_source_only': True, 'full_catalog_sources': len(views),
        'full_catalog_unique_media_ids': len({row['imdb_id'] for row in views}),
        'source_identity_corrections_in_full_catalog': corrected_sources,
        'related_source_pending': False, 'other_mapping_followups': remaining,
        'plot_records_relabelled': 0, 'search_changed': False,
        'video_alignment_verified': False, 'curation_sha256': file_hash(args.curation),
        'checks_passed': True,
    }
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--curation', type=Path, default=Path('data/manifests/office-subtitle-identity-curation-2026-11-21.json'))
    parser.add_argument('--catalog', type=Path, default=Path('data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl'))
    parser.add_argument('--subtitles', type=Path, default=Path('artifacts/opensubtitles-ru-recovered-v4'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/office-identity-2026-11-21'))
    run(parser.parse_args())
