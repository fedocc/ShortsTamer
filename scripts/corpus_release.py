"""Shared, streaming access to a frozen corpus; no indexing or ranking."""
import gzip
import hashlib
import json
from pathlib import Path


def file_digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def read_rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def load_manifest(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest.get('status') != 'validated':
        raise ValueError('Corpus release has not passed validation')
    return manifest


def iter_documents(directory, kinds=('subtitle_fragment', 'plot_chunk'), verify_hashes=True, include_ineligible=False):
    """Yield the same normalized schema for subtitle windows and plot windows."""
    directory = Path(directory)
    manifest = load_manifest(directory)
    for entry in manifest['files']:
        if entry['record_type'] not in kinds:
            continue
        path = directory / entry['path']
        if verify_hashes and file_digest(path) != entry['sha256']:
            raise ValueError(f'Changed release file: {entry["path"]}')
        count = 0
        for row in read_rows(path):
            if row['release_id'] != manifest['release_id']:
                raise ValueError('Mixed corpus releases')
            count += 1
            if not include_ineligible and not row.get('retrieval_eligible', True): continue
            yield row
        if count != entry['rows']:
            raise ValueError('Release row count mismatch')


def target_scope(title_type):
    return {'tvEpisode': 'episode', 'tvSeries': 'series'}.get(title_type, 'movie')


def add_common_fields(row, release_id, record_type, scope=None):
    result = dict(row)
    result['release_id'] = release_id
    result['record_type'] = record_type
    result['target_id'] = row.get('unit_target_id', row['media_id'])
    result['target_scope'] = scope or ('episode_group' if result['target_id'].startswith('episode-group:')
                                      else target_scope(row.get('title_type')))
    if record_type != 'subtitle_sentence':
        result['retrieval_text'] = row.get('dialogue_text', row.get('plot_text', row['text']))
    result.setdefault('identity_status', 'baseline_metadata_only')
    return result
