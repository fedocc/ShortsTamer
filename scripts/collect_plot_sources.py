"""Collect public plot metadata with resumable caches; no search or model code."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = 'ShortsTamerResearch/0.1 (educational metadata study; https://github.com/fedocc/ShortsTamer)'


class PublicClient:
    def __init__(self, cache: Path, interval: float):
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.interval = interval
        self.lock = threading.Lock()
        self.last_request = 0.0
        self.blocked_until = 0.0

    def get(self, url: str) -> dict:
        key = hashlib.sha256(url.encode()).hexdigest()
        target = self.cache / f'{key}.json'
        if target.exists():
            return json.loads(target.read_text())
        for attempt in range(3):
            with self.lock:
                delay = max(0.0, self.interval - (time.monotonic() - self.last_request), self.blocked_until-time.monotonic())
                if delay:
                    time.sleep(delay)
                self.last_request = time.monotonic()
            headers = {'User-Agent': USER_AGENT, 'Accept': 'application/json'}
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
                    raw = response.read()
                    record = {'url': url, 'final_url': response.geturl(), 'status': response.status,
                              'retrieved_at': datetime.now(timezone.utc).isoformat(),
                              'body_sha256': hashlib.sha256(raw).hexdigest(),
                              'data': json.loads(raw)}
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    retry_after = exc.headers.get('Retry-After', '')
                    delay = (10 if exc.code == 429 else 3) * (attempt + 1)
                    if retry_after.isdigit():
                        delay = float(retry_after)
                    elif retry_after:
                        try:
                            delay = max(0, (parsedate_to_datetime(retry_after)-datetime.now(timezone.utc)).total_seconds())
                        except (ValueError, TypeError):
                            pass
                    with self.lock:
                        self.blocked_until = max(self.blocked_until, time.monotonic()+delay)
                    continue
                record = {'url': url, 'status': exc.code, 'error': str(exc),
                          'retrieved_at': datetime.now(timezone.utc).isoformat()}
                break
            except (OSError, ValueError) as exc:
                if attempt < 2:
                    time.sleep(attempt + 1)
                    continue
                record = {'url': url, 'status': None, 'error': str(exc),
                          'retrieved_at': datetime.now(timezone.utc).isoformat()}
        # A failing transport remains retryable on the next run, not a permanent missing title.
        data = record.get('data')
        api_error = isinstance(data, dict) and bool(data.get('error'))
        if record['status'] in (200, 404) and not api_error:
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(record, ensure_ascii=False))
            tmp.replace(target)
        return record


def read_catalog(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def tvmaze(args):
    rows = read_catalog(args.catalog)
    series = {r['series_imdb_id']: r['series_title'] for r in rows if r.get('series_imdb_id')}
    client = PublicClient(args.output / 'cache-tvmaze', 0.6)
    target = args.output / 'tvmaze-series.jsonl'
    completed = {}
    if target.exists():
        completed = {r['series_imdb_id']: r for r in read_catalog(target)
                     if r['lookup']['status'] in (200, 404)
                     and (r['lookup']['status'] == 404 or r.get('episodes', {}).get('status') == 200)}

    def collect(item):
        imdb, title = item
        lookup = client.get('https://api.tvmaze.com/lookup/shows?' + urllib.parse.urlencode({'imdb': imdb}))
        result = {'series_imdb_id': imdb, 'catalog_title': title, 'lookup': lookup}
        if lookup['status'] == 200:
            show = lookup['data']
            if show.get('externals', {}).get('imdb') != imdb:
                result['identity_error'] = 'lookup IMDb differs from requested series'
            else:
                result['episodes'] = client.get(f"https://api.tvmaze.com/shows/{show['id']}/episodes?specials=1")
        return result

    todo = [(imdb, title) for imdb, title in sorted(series.items()) if imdb not in completed]
    print(json.dumps({'source': 'tvmaze', 'series_total': len(series), 'cached_complete': len(completed), 'pending': len(todo)}), flush=True)
    # Append-only checkpoints keep completed work if the process is interrupted.
    with target.open('a') as out, ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(collect, item) for item in todo]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            out.write(json.dumps(result, ensure_ascii=False) + '\n')
            out.flush()
            if i % 25 == 0 or i == len(todo):
                print(json.dumps({'source': 'tvmaze', 'completed_this_run': i, 'pending': len(todo)-i,
                                  'last': result['series_imdb_id'], 'status': result['lookup']['status']}), flush=True)


def wikidata(args):
    rows = read_catalog(args.catalog)
    ids = sorted({r['imdb_id'] for r in rows if args.include_episodes or r['title_type'] != 'tvEpisode'}
                 | {r['series_imdb_id'] for r in rows if r.get('series_imdb_id')})
    client = PublicClient(args.output / 'cache-wikidata', 1.0)
    target = args.output / 'wikidata-batches.jsonl'
    completed = {imdb for row in read_catalog(target) for imdb in row['requested_imdb_ids']
                 if row['response']['status'] == 200 and 'results' in row['response'].get('data', {})} if target.exists() else set()
    pending = [imdb for imdb in ids if imdb not in completed]
    with target.open('a') as out:
        for start in range(0, len(pending), 40):
            batch = pending[start:start+40]
            values = ' '.join(json.dumps(i) for i in batch)
            query = '''SELECT ?imdb ?item ?freebase ?ru ?en WHERE {
              VALUES ?imdb { VALUES_HERE }
              ?item <http://www.wikidata.org/prop/direct/P345> ?imdb .
              OPTIONAL { ?item <http://www.wikidata.org/prop/direct/P646> ?freebase }
              OPTIONAL { ?ru <http://schema.org/about> ?item; <http://schema.org/isPartOf> <https://ru.wikipedia.org/> }
              OPTIONAL { ?en <http://schema.org/about> ?item; <http://schema.org/isPartOf> <https://en.wikipedia.org/> }
            }'''.replace('VALUES_HERE', values)
            url = 'https://query.wikidata.org/sparql?' + urllib.parse.urlencode({'query': query, 'format': 'json'})
            response = client.get(url)
            out.write(json.dumps({'requested_imdb_ids': batch, 'response': response}, ensure_ascii=False) + '\n')
            out.flush()
            print(json.dumps({'source': 'wikidata', 'processed': len(completed)+min(start+40,len(pending)), 'total': len(ids), 'status': response['status']}), flush=True)


def cmu(args):
    url = 'https://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz'
    target = args.output / 'MovieSummaries.tar.gz'
    if not target.exists():
        request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response, target.with_suffix('.part').open('wb') as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        target.with_suffix('.part').replace(target)
    record = {'source': 'CMU Movie Summary Corpus', 'url': url, 'bytes': target.stat().st_size,
              'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
              'recorded_at': datetime.now(timezone.utc).isoformat(),
              'license_url': 'https://creativecommons.org/licenses/by-sa/3.0/us/legalcode'}
    (args.output / 'cmu-download.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record), flush=True)


def wikipedia(args):
    bindings = [item for row in read_catalog(args.output / 'wikidata-batches.jsonl')
                for item in row['response'].get('data', {}).get('results', {}).get('bindings', [])]
    urls = {}
    wanted = set(json.loads(args.imdb_list.read_text())) if args.imdb_list else None
    for item in bindings:
        if args.language not in item or (args.without_ru and 'ru' in item):
            continue
        if wanted is not None and item['imdb']['value'] not in wanted:
            continue
        url = item[args.language]['value']
        urls.setdefault(url, []).append({'imdb_id': item['imdb']['value'], 'wikidata_id': item['item']['value'].rsplit('/', 1)[-1]})
    client = PublicClient(args.output / f'cache-wikipedia-{args.language}', 0.8)
    target = args.output / f'wikipedia-{args.language}.jsonl'
    completed = set()
    if target.exists():
        completed = {r['article_url'] for r in read_catalog(target) if r['response']['status'] == 200
                     and not r['response'].get('data', {}).get('error')}

    def collect(item):
        article, targets = item
        title = urllib.parse.unquote(article.split('/wiki/', 1)[1]).replace('_', ' ')
        params = {'action': 'query', 'format': 'json', 'formatversion': 2, 'titles': title,
                  'prop': 'extracts|pageprops|info', 'inprop': 'url', 'explaintext': 1,
                  'exsectionformat': 'wiki', 'exlimit': 1, 'redirects': 1, 'maxlag': 5}
        response = client.get(f'https://{args.language}.wikipedia.org/w/api.php?' + urllib.parse.urlencode(params))
        return {'article_url': article, 'language': args.language, 'targets': targets, 'response': response}

    todo = [(url, targets) for url, targets in sorted(urls.items()) if url not in completed]
    print(json.dumps({'source': f'wikipedia-{args.language}', 'articles': len(urls), 'cached_complete': len(set(urls)&completed), 'pending': len(todo)}), flush=True)
    with target.open('a') as out, ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(collect, item) for item in todo]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            out.write(json.dumps(result, ensure_ascii=False) + '\n')
            out.flush()
            if i % 50 == 0 or i == len(todo):
                print(json.dumps({'source': f'wikipedia-{args.language}', 'completed_this_run': i,
                                  'pending': len(todo)-i, 'status': result['response']['status']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['tvmaze', 'wikidata', 'wikipedia', 'cmu'])
    parser.add_argument('--catalog', type=Path, default=Path('data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/plot-sources-2026-11-20'))
    parser.add_argument('--language', choices=['ru', 'en'], default='ru')
    parser.add_argument('--without-ru', action='store_true', help='For English fallback, only titles without a Russian sitelink')
    parser.add_argument('--include-episodes', action='store_true')
    parser.add_argument('--imdb-list', type=Path, help='JSON array of canonical IDs for a targeted coverage supplement')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {'tvmaze': tvmaze, 'wikidata': wikidata, 'wikipedia': wikipedia, 'cmu': cmu}[args.source](args)


if __name__ == '__main__':
    main()
