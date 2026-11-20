"""Prepare 200 explicitly non-independent smoke queries; never report retrieval quality on them."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path


def read_rows(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        for line in stream:
            yield json.loads(line)


def stable_key(value):
    return hashlib.sha256(('plot-smoke-v1:' + value).encode()).hexdigest()


def file_digest(path):
    value=hashlib.sha256()
    with path.open('rb') as source:
        while block:=source.read(1024*1024):
            value.update(block)
    return value.hexdigest()


def prepare(args):
    catalog = {r['imdb_id']: r for r in read_rows(args.catalog)}
    plots = defaultdict(list)
    for record in read_rows(args.plots / 'plots.jsonl.gz'):
        if record['media_id'] in catalog and len(record['text']) >= 160:
            plots[record['media_id']].append(record)
    for candidates in plots.values():
        candidates.sort(key=lambda r: (r['language'] != 'ru', r['source'] != 'wikipedia-ru', -len(r['text']), r['document_id']))
    authored = {r['media_id']: r['query'] for r in json.loads(args.paraphrases.read_text())['examples']}
    assert set(authored) <= set(plots), 'A handwritten example has no accepted source plot'
    movies = [i for i in plots if catalog[i]['title_type'] == 'movie']
    selected = list(sorted(authored))
    # Round-robin decades prevents the small movie sample from selecting only recent films.
    decades = defaultdict(list)
    for imdb in movies:
        if imdb not in selected:
            decades[(int(catalog[imdb]['year'])//10)*10].append(imdb)
    for values in decades.values():
        values.sort(key=stable_key)
    while len(selected) < 50:
        before = len(selected)
        for decade in sorted(decades):
            if decades[decade] and len(selected) < 50:
                selected.append(decades[decade].pop(0))
        assert len(selected) > before, 'Not enough movie examples'
    episodes = [i for i in plots if catalog[i]['title_type'] == 'tvEpisode']
    episodes.sort(key=lambda i: (plots[i][0]['language'] != 'ru', stable_key(i)))
    parents = set()
    for imdb in episodes:
        parent = catalog[imdb]['series_imdb_id']
        if parent not in parents:
            selected.append(imdb)
            parents.add(parent)
        if len(parents) == 50:
            break
    assert len(selected) == 100 and len(parents) == 50
    quotes = {}
    for fragment in read_rows(args.subtitles):
        imdb = fragment['media_id']
        text = fragment.get('dialogue_text', fragment['text'])
        if imdb in selected and imdb not in quotes and 100 <= len(text) <= 800:
            quotes[imdb] = fragment
        if len(quotes) == 100:
            break
    assert len(quotes) == 100, 'Missing subtitle examples'
    output = []
    for imdb in selected:
        row, plot, fragment = catalog[imdb], plots[imdb][0], quotes[imdb]
        base = {'expected_media_ids': [imdb], 'title': row['title'], 'title_type': row['title_type'],
                'group_id': row.get('series_imdb_id') or imdb, 'split': 'smoke_only',
                'eligible_for_final_test': False, 'real_shorts': False,
                'evaluation_caveat': 'Derived from indexed source; no independent quality estimate'}
        output.append({**base, 'query_id': f'smoke:{imdb}:quote',
                       'query_type': 'subtitle_quote', 'query_origin': 'verbatim_index_fragment', 'language': 'ru',
                       'query': fragment.get('dialogue_text', fragment['text']),
                       'support_document_id': fragment['document_id'], 'source_corpus': 'subtitle-v4'})
        if imdb in authored:
            origin, text, language = 'assistant_paraphrase', authored[imdb], 'ru'
        else:
            # A first excerpt is useful only for input/label/provenance checks, not model evaluation.
            end = min(len(plot['text']), 650)
            if end < len(plot['text']):
                end = plot['text'].rfind(' ', 0, end)
            origin, text, language = 'verbatim_index_plot_excerpt', plot['text'][:end], plot['language']
        output.append({**base, 'query_id': f'smoke:{imdb}:plot', 'query_type': 'plot_narrative',
                       'query_origin': origin, 'query': text, 'language': language,
                       'support_document_id': plot['document_id'], 'source_corpus': 'plots-v1',
                       'source_url': plot['source_url'], 'source_license': plot['license']})
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'queries.jsonl').open('w') as out:
        for row in output:
            out.write(json.dumps(row,ensure_ascii=False)+'\n')
    manifest = {'examples': len(output), 'works': len(selected), 'movies': 50, 'episodes': 50, 'distinct_series': 50,
                'by_origin': dict(Counter(r['query_origin'] for r in output)),
                'by_language': dict(Counter(r['language'] for r in output)),
                'real_shorts': 0, 'eligible_for_final_test': False, 'split': 'smoke_only',
                'training_or_search_performed': False,
                'examples_sha256': hashlib.sha256((args.output/'queries.jsonl').read_bytes()).hexdigest(),
                'plot_corpus_sha256': file_digest(args.plots/'plots.jsonl.gz'),
                'subtitle_corpus_sha256': file_digest(args.subtitles),
                'selected_media_ids': selected}
    (args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k!='selected_media_ids'},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,default=Path('data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl'))
    p.add_argument('--plots',type=Path,default=Path('artifacts/plots-v1'))
    p.add_argument('--subtitles',type=Path,default=Path('artifacts/opensubtitles-ru-recovered-v4/fragments.jsonl.gz'))
    p.add_argument('--paraphrases',type=Path,default=Path('data/manifests/plot-mini-paraphrases-2026-11-20.json'))
    p.add_argument('--output',type=Path,default=Path('artifacts/plot-smoke-v1'))
    prepare(p.parse_args())
