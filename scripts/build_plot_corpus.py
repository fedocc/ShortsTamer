"""Join plot sources to canonical catalog IDs; preserve provenance and coverage gaps."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import tarfile
import unicodedata


def load_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def dump_rows(path, rows):
    with path.open('w') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


@contextmanager
def gzip_text(path):
    # Stable gzip headers make a rebuild from the same cached sources byte-reproducible.
    with path.open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding='utf8') as text:
                yield text


def normalized_title(text):
    return ''.join(c for c in unicodedata.normalize('NFKD', text or '').casefold() if c.isalnum())


class PlainHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in ('p', 'br', 'li'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('p', 'li'):
            self.parts.append('\n')


def plain_html(text):
    parser = PlainHTML()
    parser.feed(text or '')
    return re.sub(r'\n{3,}', '\n\n', ''.join(parser.parts)).strip()


def plot_sections(extract):
    """Only named narrative sections; keep subsections, stop at peer headings."""
    headings = list(re.finditer(r'^(={2,6})\s*(.*?)\s*\1\s*$', extract, re.M))
    names = {'сюжет', 'содержание', 'краткое содержание', 'сюжетная линия', 'описание сюжета', 'plot', 'synopsis', 'plot synopsis', 'plot summary', 'summary'}
    output = []
    covered_until = 0
    for i, heading in enumerate(headings):
        if heading.start() < covered_until or heading[2].strip().casefold() not in names:
            continue
        end = next((h.start() for h in headings[i+1:] if len(h[1]) <= len(heading[1])), len(extract))
        body = extract[heading.end():end].strip()
        body = re.sub(r'^={2,6}\s*(.*?)\s*={2,6}\s*$', r'\1', body, flags=re.M).strip()
        if body:
            output.append((heading[2].strip(), body))
        covered_until = end
    return output


def char_chunks(text, maximum=1800, overlap=240):
    """Overlapping character spans with no discarded source characters."""
    start = 0
    while start < len(text):
        end = min(start + maximum, len(text))
        if end < len(text):
            boundaries = [text.rfind('\n', start+maximum//2, end), text.rfind('. ', start+maximum//2, end)]
            boundary = max(boundaries)
            if boundary >= start+maximum//2:
                end = boundary + 1
            else:
                boundary = text.rfind(' ', start+maximum//2, end)
                if boundary >= 0:
                    end = boundary + 1
        yield start, end
        if end == len(text):
            break
        start = max(start+1, end-overlap)


def episode_match(row, episodes):
    candidates = [e for e in episodes if e.get('season') == row.get('season') and e.get('number') == row.get('episode')]
    if not candidates:
        return None, 'number_not_found'
    if len(candidates) != 1:
        return None, 'ambiguous_number'
    candidate = candidates[0]
    titles = {normalized_title(row.get('title')), normalized_title(row.get('original_title'))} - {''}
    name = normalized_title(candidate.get('name'))
    if name not in titles or any(re.fullmatch(r'episode\d+', t) for t in titles):
        return candidate, 'title_needs_review'
    airdate = candidate.get('airdate') or ''
    if airdate[:4].isdigit() and row.get('year') is not None and abs(int(airdate[:4])-int(row['year'])) > 1:
        return candidate, 'year_needs_review'
    return candidate, 'series_imdb_season_number_and_title'


def build(args):
    selected = load_rows(args.catalog)
    catalog = {r['imdb_id']: r for r in selected}
    for row in selected:
        if row.get('series_imdb_id'):
            catalog.setdefault(row['series_imdb_id'], {'imdb_id': row['series_imdb_id'], 'title': row['series_title'], 'title_type': 'tvSeries'})
    records, reviews = [], []

    def add(imdb, source, source_id, text, language, mapping, url, license_name, **extra):
        text = text.strip()
        if not text or imdb not in catalog:
            return
        row = catalog[imdb]
        records.append({'document_id': f'{source}:{source_id}:{imdb}:{digest(text)[:12]}',
                        'media_id': imdb, 'title': row['title'], 'title_type': row['title_type'],
                        'scope': 'episode' if row['title_type'] == 'tvEpisode' else 'series' if row['title_type'] == 'tvSeries' else 'movie',
                        'record_type': 'plot_summary', 'source': source, 'source_id': str(source_id),
                        'language': language, 'text': text, 'text_sha256': digest(text), 'mapping_method': mapping,
                        'source_url': url, 'license': license_name, 'original_scene_time': None,
                        'content_review': 'not_manually_verified', **extra})

    bindings = [b for r in load_rows(args.sources/'wikidata-batches.jsonl')
                for b in r['response'].get('data', {}).get('results', {}).get('bindings', [])]
    by_imdb, by_qid = defaultdict(set), defaultdict(set)
    for b in bindings:
        imdb, qid = b['imdb']['value'], b['item']['value'].rsplit('/',1)[-1]
        by_imdb[imdb].add(qid)
        by_qid[qid].add(imdb)
    ambiguous = {imdb for imdb, ids in by_imdb.items() if len(ids) != 1}
    ambiguous |= {imdb for ids in by_qid.values() if len(ids) > 1 for imdb in ids}
    for imdb in sorted(ambiguous):
        reviews.append({'media_id': imdb, 'source': 'wikidata', 'reason': 'non_unique_identifier_join'})

    freebase = defaultdict(set)
    for b in bindings:
        if b['imdb']['value'] not in ambiguous and 'freebase' in b:
            freebase[b['freebase']['value']].add(b['imdb']['value'])
    cmu_path = args.sources/'MovieSummaries.tar.gz'
    if cmu_path.exists():
        with tarfile.open(cmu_path) as archive:
            metadata = {}
            for line in io.TextIOWrapper(archive.extractfile('MovieSummaries/movie.metadata.tsv'), encoding='utf8'):
                fields = line.rstrip('\n').split('\t')
                if len(fields) >= 3:
                    metadata[fields[0]] = fields
            for line in io.TextIOWrapper(archive.extractfile('MovieSummaries/plot_summaries.txt'), encoding='utf8'):
                wiki_id, text = line.rstrip('\n').split('\t',1)
                meta = metadata.get(wiki_id)
                if not meta:
                    continue
                ids = freebase.get(meta[1], set())
                if len(ids) != 1:
                    continue
                imdb = next(iter(ids))
                add(imdb, 'cmu', wiki_id, text, 'en', 'wikidata_P345_P646_exact',
                    f'https://en.wikipedia.org/?curid={wiki_id}', 'CC-BY-SA-3.0-US',
                    freebase_id=meta[1], source_snapshot='Wikipedia 2012-11-02', cmu_title=meta[2])

    wiki_seen = set()
    for lang in ('ru','en'):
        # A successful response is retained even if a later transport retry failed.
        wiki_rows = {r['article_url']: r for r in load_rows(args.sources/f'wikipedia-{lang}.jsonl')
                     if r['response']['status'] == 200 and not r['response'].get('data', {}).get('error')}
        for article in wiki_rows.values():
            response = article['response']
            for page in response.get('data', {}).get('query', {}).get('pages', []):
                qid = page.get('pageprops', {}).get('wikibase_item')
                for target in article['targets']:
                    imdb = target['imdb_id']
                    if imdb in ambiguous or qid != target['wikidata_id']:
                        reviews.append({'media_id': imdb, 'source': f'wikipedia-{lang}', 'reason': 'page_entity_mismatch', 'article_url': article['article_url']})
                        continue
                    for section_name, text in plot_sections(page.get('extract','')):
                        key = (imdb, lang, page.get('pageid'), section_name)
                        if key in wiki_seen:
                            continue
                        wiki_seen.add(key)
                        revision = page.get('lastrevid')
                        add(imdb, f'wikipedia-{lang}', f"{page['pageid']}:{revision}:{section_name}", text, lang,
                            'wikidata_P345_and_page_wikibase_item', page.get('fullurl',article['article_url']), 'CC-BY-SA-4.0',
                            page_id=page['pageid'], revision_id=revision, section=section_name,
                            revision_url=f'https://{lang}.wikipedia.org/w/index.php?oldid={revision}' if revision else None,
                            api_body_sha256=response.get('body_sha256'), retrieved_at=response.get('retrieved_at'))

    shows = {r['series_imdb_id']: r for r in load_rows(args.sources/'tvmaze-series.jsonl') if r['lookup']['status'] in (200,404)}
    for imdb, response in shows.items():
        if response['lookup']['status'] != 200 or response.get('identity_error'):
            continue
        show = response['lookup']['data']
        add(imdb, 'tvmaze', f"show:{show['id']}", plain_html(show.get('summary')), 'en', 'show_external_imdb_exact',
            show['url'], 'CC-BY-SA', api_body_sha256=response['lookup'].get('body_sha256'))
    for row in selected:
        if row['title_type'] != 'tvEpisode':
            continue
        show_record = shows.get(row['series_imdb_id'], {})
        if show_record.get('episodes', {}).get('status') != 200 or show_record.get('identity_error'):
            continue
        episode, method = episode_match(row, show_record['episodes']['data'])
        if method != 'series_imdb_season_number_and_title':
            reviews.append({'media_id': row['imdb_id'], 'source': 'tvmaze', 'reason': method,
                            'expected_title': row['title'], 'proposed_title': episode.get('name') if episode else None,
                            'tvmaze_episode_id': episode.get('id') if episode else None,
                            'series_imdb_id': row['series_imdb_id'], 'season': row['season'], 'episode': row['episode']})
            continue
        add(row['imdb_id'], 'tvmaze', f"episode:{episode['id']}", plain_html(episode.get('summary')), 'en', method,
            episode['url'], 'CC-BY-SA', series_imdb_id=row['series_imdb_id'], season=row['season'], episode=row['episode'],
            api_body_sha256=show_record['episodes'].get('body_sha256'))

    args.output.mkdir(parents=True,exist_ok=True)
    records.sort(key=lambda r:r['document_id'])
    assert len({r['document_id'] for r in records}) == len(records)
    chunks = []
    with gzip_text(args.output/'plots.jsonl.gz') as out:
        for record in records:
            out.write(json.dumps(record,ensure_ascii=False)+'\n')
            previous_end = 0
            for i,(start,end) in enumerate(char_chunks(record['text'])):
                assert start <= previous_end and end > start
                previous_end=end
                chunks.append({'document_id':record['document_id']+f':chunk:{i}', 'plot_document_id':record['document_id'],
                               'media_id':record['media_id'],'language':record['language'],'source':record['source'],
                               'char_start':start,'char_end':end,'text':record['text'][start:end], 'original_scene_time':None})
            assert previous_end == len(record['text'])
    with gzip_text(args.output/'plot-chunks.jsonl.gz') as out:
        for record in chunks:
            out.write(json.dumps(record,ensure_ascii=False)+'\n')
    lookup=defaultdict(list)
    for record in records:
        lookup[record['media_id']].append(record)
    review_counts=Counter(r['media_id'] for r in reviews)
    coverage=[]
    for imdb,row in sorted(catalog.items()):
        own=lookup[imdb]
        coverage.append({'media_id':imdb,'title':row['title'],'title_type':row['title_type'],
                         'plot_count':len(own),'languages':sorted({r['language'] for r in own}),
                         'sources':sorted({r['source'] for r in own}),
                         'parent_series_has_plot':bool(lookup[row['series_imdb_id']]) if row.get('series_imdb_id') else None,
                         'review_candidates':review_counts[imdb], 'status':'covered' if own else 'no_accepted_plot'})
    summary={'catalog_selected_works':len(selected),'parent_series':len(catalog)-len(selected),
             'entities_audited':len(catalog),'plot_documents':len(records),'plot_chunks':len(chunks),
             'selected_works_with_plot':sum(bool(lookup[r['imdb_id']]) for r in selected),
             'coverage_by_type':{t:{'total':sum(r['title_type']==t for r in catalog.values()),
                                    'covered':sum(r['title_type']==t and bool(lookup[r['imdb_id']]) for r in catalog.values()),
                                    'covered_ru':sum(r['title_type']==t and any(p['language']=='ru' for p in lookup[r['imdb_id']]) for r in catalog.values())}
                                 for t in sorted({r['title_type'] for r in catalog.values()})},
             'documents_by_source':dict(Counter(r['source'] for r in records)),
             'documents_by_language':dict(Counter(r['language'] for r in records)),
             'review_reasons':dict(Counter(r['reason'] for r in reviews)),
             'unique_plot_texts':len({r['text_sha256'] for r in records}),
             'search_or_model_evaluation':False}
    ingestion = {}
    for filename, key in [('tvmaze-series.jsonl','series_imdb_id'), ('wikipedia-ru.jsonl','article_url'), ('wikipedia-en.jsonl','article_url')]:
        attempts = load_rows(args.sources/filename)
        latest = {r[key]: r.get('response',r.get('lookup')) for r in attempts}
        ingestion[filename] = {'distinct_targets':len(latest), 'latest_http_status':dict(Counter(str(r['status']) for r in latest.values())),
                               'api_errors':sum(bool(r.get('data',{}).get('error')) for r in latest.values())}
    summary['ingestion'] = ingestion
    dump_rows(args.output/'coverage.jsonl',coverage)
    (args.output/'uncovered-imdb.json').write_text(json.dumps([r['media_id'] for r in coverage if not r['plot_count']])+'\n')
    dump_rows(args.output/'mapping-review.jsonl',reviews)
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,default=Path('data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl'))
    parser.add_argument('--sources',type=Path,default=Path('artifacts/plot-sources-2026-11-20'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/plots-v1'))
    build(parser.parse_args())
