"""Collect metadata evidence for unresolved mappings; never request video streams."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
import re
import time
import urllib.parse
import urllib.error
import urllib.request

from build_plot_corpus import dump_rows, load_rows, normalized_title
from collect_plot_sources import PublicClient, USER_AGENT


class MetadataHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.titles = []
        self.imdb_ids = set()
        self.series_paths = set()
        self.fields = []
        self.current_field = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get('data-title'):
            self.titles.append({'language': attrs.get('data-language'), 'title': attrs['data-title']})
        href = attrs.get('href', '')
        self.imdb_ids.update(re.findall(r'imdb\.com/title/(tt\d+)', href))
        path = urllib.parse.urlsplit(href).path
        if re.fullmatch(r'/series/[^/]+', path):
            self.series_paths.add(path)
        if tag == 'li' and 'list-group-item' in attrs.get('class', '').split():
            self.current_field = []

    def handle_data(self, data):
        if self.current_field is not None:
            self.current_field.append(data)

    def handle_endtag(self, tag):
        if tag == 'li' and self.current_field is not None:
            self.fields.append(' '.join(' '.join(self.current_field).split()))
            self.current_field = None


class PublicHTMLClient(PublicClient):
    """Rate-limited public HTML, cached separately; no challenge bypass or login."""
    def __init__(self, cache, interval):
        super().__init__(cache, interval)
        self.access_denied = False

    def get(self, url):
        target = self.cache / (hashlib.sha256(url.encode()).hexdigest() + '.json.gz')
        if target.exists():
            with gzip.open(target, 'rt') as source:
                return json.load(source)
        for attempt in range(3):
            with self.lock:
                if self.access_denied:
                    return {'url': url, 'status': None, 'error': 'domain_access_denied_earlier'}
                delay = max(0, self.interval - (time.monotonic() - self.last_request), self.blocked_until - time.monotonic())
                if delay: time.sleep(delay)
                self.last_request = time.monotonic()
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Accept': 'text/html'}), timeout=30) as response:
                    raw = response.read()
                    record = {'url': url, 'final_url': response.geturl(), 'status': response.status,
                              'retrieved_at': datetime.now(timezone.utc).isoformat(),
                              'body_sha256': hashlib.sha256(raw).hexdigest(), 'html': raw.decode('utf8')}
                if record['status'] == 202:
                    self.access_denied = True
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    self.access_denied = True
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    retry = exc.headers.get('Retry-After', '')
                    with self.lock:
                        self.blocked_until = max(self.blocked_until, time.monotonic() + (float(retry) if retry.isdigit() else 10 * (attempt + 1)))
                    continue
                record = {'url': url, 'status': exc.code, 'error': str(exc)}; break
            except (OSError, ValueError) as exc:
                if attempt < 2:
                    time.sleep(attempt + 1); continue
                record = {'url': url, 'status': None, 'error': str(exc)}
        if record['status'] in (200, 404):
            with gzip.open(target, 'wt') as out: json.dump(record, out, ensure_ascii=False)
        return record


def compact_html_record(response):
    parser = MetadataHTML()
    parser.feed(response.get('html', ''))
    numbers = None
    crumbs = re.search(r'<div class="crumbs">(.*?)</div>', response.get('html', ''), re.S)
    if crumbs:
        from build_plot_corpus import plain_html
        number_match = re.search(r'Aired Order.*?Season\s+(\d+).*?Episode\s+(\d+)', plain_html(crumbs[1]), re.S)
        if number_match: numbers = {'season': int(number_match[1]), 'episode': int(number_match[2])}
    return {**{k: v for k, v in response.items() if k != 'html'},
            'imdb_ids': sorted(parser.imdb_ids), 'titles': parser.titles,
            'series_paths': sorted(parser.series_paths), 'fields': parser.fields, 'aired_numbers': numbers}


def episode_candidate_plan(args):
    catalog = {r['imdb_id']: r for r in load_rows(args.catalog)}
    aliases = {}
    for r in load_rows(args.output / 'imdb-aliases.jsonl'):
        aliases.setdefault(r['titleId'], set()).add(normalized_title(r['title']))
    cinemeta = {r['media_id']: r for r in load_rows(args.output / 'cinemeta.jsonl')}
    plan = []
    for case in targets(args):
        row = catalog.get(case['media_id'], {})
        if row.get('title_type') != 'tvEpisode': continue
        parent = row['series_imdb_id']
        response = cinemeta.get(parent, {}).get('response', {})
        meta = response.get('data', {}).get('meta', {})
        ids = []
        if meta.get('imdb_id') == parent and meta.get('type') == 'series':
            names = aliases.get(row['imdb_id'], set()) | {normalized_title(row['title']), normalized_title(row.get('original_title')),
                                                        normalized_title(case['original'].get('proposed_title'))}
            names.discard('')
            for video in meta.get('videos', []):
                if ((video.get('season'), video.get('episode')) == (row.get('season'), row.get('episode'))
                    or normalized_title(video.get('name')) in names):
                    if video.get('tvdb_id'): ids.append(int(video['tvdb_id']))
        plan.append({'case_id': case['case_id'], 'media_id': case['media_id'], 'series_imdb_id': parent,
                     'candidate_tvdb_episode_ids': sorted(set(ids)), 'cinemeta_body_sha256': response.get('body_sha256')})
    dump_rows(args.output / 'tvdb-candidate-plan.jsonl', plan)
    return plan


def collect_wikidata(args):
    plan = episode_candidate_plan(args)
    imdbs = sorted({r['media_id'] for r in targets(args)})
    tvdbs = sorted({str(i) for r in plan for i in r['candidate_tvdb_episode_ids']})
    client = PublicClient(args.output / 'cache-wikidata', 1.0)
    with (args.output / 'wikidata-extended.jsonl').open('w') as out:
        for kind, values in [('imdb', imdbs), ('tvdb_episode', tvdbs)]:
            for start in range(0, len(values), 40):
                batch = values[start:start + 40]
                literals = ' '.join(json.dumps(v) for v in batch)
                selector = (f'VALUES ?requested {{ {literals} }} ?item wdt:P345 ?requested .' if kind == 'imdb'
                            else f'VALUES ?tvdbEpisode {{ {literals} }} ?item wdt:P7043 ?tvdbEpisode .')
                query = '''PREFIX wdt: <http://www.wikidata.org/prop/direct/>
                PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
                SELECT ?requested ?item ?imdb ?tvdbEpisode ?mazeEpisode ?date ?label ?class ?parentImdb WHERE {
                  SELECTOR
                  OPTIONAL { ?item wdt:P345 ?imdb }
                  OPTIONAL { ?item wdt:P7043 ?tvdbEpisode }
                  OPTIONAL { ?item wdt:P11294 ?mazeEpisode }
                  OPTIONAL { ?item wdt:P577 ?date }
                  OPTIONAL { ?item wdt:P31 ?class }
                  OPTIONAL { ?item rdfs:label ?label FILTER(LANG(?label) IN ("en","ru","ja","ko","es","fr","de")) }
                  OPTIONAL { ?item wdt:P179/wdt:P345 ?parentImdb }
                }'''.replace('SELECTOR', selector)
                url = 'https://query.wikidata.org/sparql?' + urllib.parse.urlencode({'query': query, 'format': 'json'})
                response = client.get(url)
                if response['status'] != 200 or 'results' not in response.get('data', {}):
                    raise RuntimeError(f'Incomplete Wikidata batch: {kind} {start}')
                out.write(json.dumps({'kind': kind, 'requested': batch, 'response': response}, ensure_ascii=False) + '\n'); out.flush()
                print(json.dumps({'source': 'wikidata_extended', 'kind': kind, 'done': min(start + 40, len(values)), 'total': len(values)}), flush=True)


def collect_wikipedia(args):
    catalog = {r['imdb_id']: r for r in load_rows(args.catalog)}
    from collections import Counter
    counts = Counter(catalog.get(r['media_id'], {}).get('series_imdb_id') for r in targets(args))
    bindings = [b for row in load_rows(Path('artifacts/plot-sources-2026-11-20/wikidata-batches.jsonl'))
                for b in row['response']['data']['results']['bindings']]
    work = {}
    for b in bindings:
        imdb = b['imdb']['value']
        if counts[imdb] >= 6 and 'en' in b:
            title = urllib.parse.unquote(b['en']['value'].split('/wiki/', 1)[1]).replace('_', ' ')
            work[(imdb, 'en', title)] = {'parent_imdb_id': imdb, 'language': 'en', 'title': title,
                                        'expected_parent_wikidata_id': b['item']['value'].rsplit('/', 1)[-1]}
    extra = [('tt0450911', 'en', "E's"), ('tt0853200', 'en', 'Sensual Phrase'),
             ('tt0466352', 'en', 'List of The Prince of Tennis episodes'),
             ('tt0278238', 'en', 'List of Samurai Jack episodes'),
             ('tt0135114', 'es', 'La vuelta al mundo de Willy Fog'),
             ('tt10919420', 'en', 'Squid Game season 1')]
    for imdb, lang, title in extra:
        work[(imdb, lang, title)] = {'parent_imdb_id': imdb, 'language': lang, 'title': title,
                                    'discovery': 'manually_selected_episode_table_candidate'}
    client = PublicClient(args.output / 'cache-wikipedia', 1.5)
    def fetch(item):
        url = f"https://{item['language']}.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
            'action': 'parse', 'page': item['title'], 'prop': 'text|links|properties|revid', 'format': 'json', 'formatversion': 2})
        return {**item, 'response': client.get(url)}
    with (args.output / 'wikipedia-tables.jsonl').open('w') as out, ThreadPoolExecutor(max_workers=2) as pool:
        for index, f in enumerate(as_completed([pool.submit(fetch, r) for r in work.values()]), 1):
            out.write(json.dumps(f.result(), ensure_ascii=False) + '\n'); out.flush()
            print(json.dumps({'source': 'wikipedia_tables', 'done': index, 'total': len(work)}), flush=True)


def collect_tvdb(args, episodes=False):
    catalog = {r['imdb_id']: r for r in load_rows(args.catalog)}
    shows = {r['series_imdb_id']: r for r in load_rows(Path('artifacts/plot-sources-2026-11-20/tvmaze-series.jsonl'))}
    wanted_parents = {catalog.get(r['media_id'], {}).get('series_imdb_id') or r['media_id'] for r in targets(args)}
    work = []
    if not episodes:
        for imdb in sorted(wanted_parents):
            tvdb = shows.get(imdb, {}).get('lookup', {}).get('data', {}).get('externals', {}).get('thetvdb')
            if tvdb:
                work.append({'media_id': imdb, 'tvdb_id': tvdb})
    else:
        episode_ids = {i for r in episode_candidate_plan(args) for i in r['candidate_tvdb_episode_ids']}
        work = [{'tvdb_id': i} for i in sorted(episode_ids)]
    client = PublicHTMLClient(args.output / 'cache-tvdb', 0.9)
    kind = 'episode' if episodes else 'series'
    def fetch(item):
        response = client.get(f"https://thetvdb.com/dereferrer/{kind}/{item['tvdb_id']}")
        return {**item, 'response': compact_html_record(response)}
    output = args.output / f'tvdb-{kind}.jsonl'
    with output.open('w') as out, ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fetch, r) for r in work]
        for index, f in enumerate(as_completed(futures), 1):
            out.write(json.dumps(f.result(), ensure_ascii=False) + '\n'); out.flush()
            if index % 50 == 0 or index == len(work):
                print(json.dumps({'source': 'tvdb_' + kind, 'done': index, 'total': len(work)}), flush=True)


def targets(args):
    return [r for r in load_rows(args.decisions) if r['needs_followup']]


def collect_cinemeta(args):
    catalog = {r['imdb_id']: r for r in load_rows(args.catalog)}
    ids = {(catalog.get(r['media_id'], {}).get('series_imdb_id') or r['media_id']) for r in targets(args)}
    client = PublicClient(args.output / 'cache-cinemeta', 0.8)
    def fetch(imdb):
        kind = 'movie' if catalog.get(imdb, {}).get('title_type') == 'movie' else 'series'
        url = f'https://v3-cinemeta.strem.io/meta/{kind}/{imdb}.json'
        return {'media_id': imdb, 'requested_type': kind, 'response': client.get(url)}
    records = []
    with (args.output / 'cinemeta.jsonl').open('w') as out, ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(fetch, imdb) for imdb in sorted(ids)]
        for f in as_completed(futures):
            r = f.result(); records.append(r)
            out.write(json.dumps(r, ensure_ascii=False) + '\n'); out.flush()
            if len(records) % 25 == 0:
                print(json.dumps({'source': 'cinemeta_metadata', 'done': len(records), 'total': len(ids)}), flush=True)


def collect_aliases(args):
    raw = Path('data/raw/imdb/2026-11-21/title.akas.tsv.gz')
    raw.parent.mkdir(parents=True, exist_ok=True)
    url = 'https://datasets.imdbws.com/title.akas.tsv.gz'
    if not raw.exists():
        request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
        temporary = raw.with_suffix('.part')
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open('wb') as out:
            length = int(response.headers.get('Content-Length', 0))
            size = 0
            while block := response.read(1024 * 1024):
                out.write(block); size += len(block)
                if size % (50 * 1024 * 1024) == 0:
                    print(json.dumps({'source': 'imdb_aliases', 'downloaded_bytes': size, 'expected_bytes': length}), flush=True)
            if length and size != length:
                raise RuntimeError('Incomplete IMDb alias download')
            metadata = {'url': url, 'retrieved_at': datetime.now(timezone.utc).isoformat(),
                        'last_modified': response.headers.get('Last-Modified'), 'size_bytes': size}
        temporary.replace(raw)
        sha = hashlib.sha256()
        with raw.open('rb') as source:
            for block in iter(lambda: source.read(1024 * 1024), b''): sha.update(block)
        metadata['sha256'] = sha.hexdigest()
        raw.with_suffix(raw.suffix + '.json').write_text(json.dumps(metadata, indent=2) + '\n')
    catalog = load_rows(args.catalog)
    parents = {r['series_imdb_id'] for r in catalog if r.get('series_imdb_id')}
    # Include every selected sibling, so an alias shared by two episodes is not accepted as unique.
    wanted = {r['imdb_id'] for r in catalog} | parents
    aliases = []
    with gzip.open(raw, 'rt') as source:
        header = next(source).rstrip('\n').split('\t')
        for line in source:
            if line.split('\t', 1)[0] in wanted:
                aliases.append(dict(zip(header, line.rstrip('\n').split('\t'))))
    dump_rows(args.output / 'imdb-aliases.jsonl', aliases)
    print(json.dumps({'source': 'imdb_aliases', 'rows': len(aliases), 'titles': len({r['titleId'] for r in aliases})}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['cinemeta', 'aliases', 'tvdb-series', 'tvdb-episodes', 'wikidata', 'wikipedia'])
    parser.add_argument('--decisions', type=Path, default=Path('data/manifests/plot-dispute-decisions-2026-11-21.jsonl'))
    parser.add_argument('--catalog', type=Path, default=Path('data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/plot-followup-2026-11-21'))
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if args.source == 'cinemeta': collect_cinemeta(args)
    elif args.source == 'aliases': collect_aliases(args)
    elif args.source == 'wikidata': collect_wikidata(args)
    elif args.source == 'wikipedia': collect_wikipedia(args)
    else: collect_tvdb(args, episodes=args.source == 'tvdb-episodes')
