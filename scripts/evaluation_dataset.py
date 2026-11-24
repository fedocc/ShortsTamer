"""Load disclosed proxy queries with explicit separation of tuning and evaluation."""
import json
from pathlib import Path
if __package__:
    from .corpus_release import file_digest, read_rows
else:
    from corpus_release import file_digest, read_rows


def iter_queries(directory, partition='validation_proxy', purpose='tuning', include_technical=False, include_labels=False):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['status'] != 'validated': raise ValueError('Dataset review is unfinished')
    if purpose not in ('tuning', 'proxy_evaluation'): raise ValueError('No training or real-world final test is provided')
    if partition not in ('validation_proxy', 'test_proxy'): raise ValueError('Unknown proxy partition')
    if partition == 'test_proxy' and (purpose == 'tuning' or include_technical):
        raise ValueError('Held-out proxy queries cannot be used for tuning or technical checks')
    paths = [partition + '.jsonl'] + (['technical-only.jsonl'] if include_technical else [])
    expected = {r['path']: r['sha256'] for r in manifest['files']}
    for name in paths:
        if file_digest(directory / name) != expected[name]: raise ValueError(f'Changed query file: {name}')
        for row in read_rows(directory / name):
            yield row if include_labels else {k:row[k] for k in ('query_id','text','language')}


def check_group_separation(rows):
    groups = {}
    for row in rows:
        old = groups.setdefault(row['family_id'], row['partition'])
        if old != row['partition']: raise ValueError('A franchise or series appears in both partitions')
        if row['usage'] == 'technical_only' and row['partition'] != 'validation_proxy':
            raise ValueError('Technical examples expose a held-out family')
        if row['eligible_for_final_real_world_test']: raise ValueError('Proxy cannot be a real-world test')
