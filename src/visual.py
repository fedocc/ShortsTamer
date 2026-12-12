import base64
import binascii
import json
import os
import re
import unicodedata
from html import unescape
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


ENDPOINT = 'https://vision.googleapis.com/v1/images:annotate'
MAX_FRAME = 512 * 1024
MAX_RESPONSE = 2 * 1024 * 1024
IMDB = {'imdb.com', 'www.imdb.com', 'm.imdb.com'}
KINOPOISK = {'kinopoisk.ru', 'www.kinopoisk.ru'}
STOP = set(('a an the in on at for and of about to as it is was were with that this they their who film movie '
            'video scene screenshot poster trailer series episode drama comedy tv show netflix actress actor '
            'imdb kinopoisk кинопоиск instagram youtube '
            'и в на с у о к по из во это за или от до как его она они когда который что чтобы фильм кино '
            'сериал серия видео кадр сцена трейлер комедия драма постер эпизод актёр').split())
YEAR = r'(?:18|19|20)[0-9]{2}'


class VisionError(OSError):
    pass


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _url(value):
    if not isinstance(value, str) or len(value) > 2048 or any(ord(char) < 33 for char in value):
        return None
    try:
        parts = urlsplit(value)
        if (parts.scheme not in ('http', 'https') or not parts.hostname or parts.username is not None
                or parts.password is not None or parts.port not in (None, 80 if parts.scheme == 'http' else 443)):
            return None
        return parts
    except ValueError:
        return None


def direct_url(value):
    parts = _url(value)
    if parts is None:
        return None
    if parts.hostname in IMDB and re.fullmatch(r'/title/tt[0-9]{7,12}/?', parts.path):
        return f'https://www.imdb.com{parts.path.rstrip("/")}/'
    if parts.hostname in KINOPOISK and re.fullmatch(r'/(?:film|series)/[1-9][0-9]{0,13}/?', parts.path):
        return f'https://www.kinopoisk.ru{parts.path.rstrip("/")}/'
    return None


def _domain(host):
    parts = host.rstrip('.').split('.')
    suffix = '.'.join(parts[-2:])
    if suffix in {'co.uk', 'org.uk', 'com.au', 'com.br', 'co.jp', 'co.nz', 'co.in'}:
        return '.'.join(parts[-3:])
    return suffix


def title_key(value):
    return tuple(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', value).casefold().replace('ё', 'е')))


_key = title_key


def _title(value):
    if not isinstance(value, str):
        return '', None
    value = ' '.join(unescape(re.sub(r'<[^>]*>', '', value[:800])).split())
    title = re.split(r'\s[|–—-]\s', value, maxsplit=1)[0].strip(' «»"“”')
    year = re.search(rf'(?:\s*\([^)]*?\b({YEAR})\b[^)]*\)|,\s*({YEAR}))\s*$', title)
    if year:
        title = title[:year.start()].strip()
    title = re.sub(r'\s*\((?:film|movie|tv series|фильм|сериал)\)\s*$', '', title, flags=re.I)
    year = int(year.group(1) or year.group(2)) if year else None
    title_key = _key(title)
    if not title_key or len(title) > 140 or (year is None and not any(token not in STOP and not token.isdecimal()
                                                                    for token in title_key)):
        return '', None
    return title, year


def _same(title, year, row):
    return bool(title) and _key(title) == _key(row['title']) and (year is None or row['year'] in (None, year))


def _objects(value):
    if not isinstance(value, list):
        return ()
    return (item for item in value[:10] if isinstance(item, dict))


def _evidence(data, inputs):
    empty = {'frames': 0, 'pages': [], 'labels': [], 'titles': []}
    if not isinstance(data, dict) or not isinstance(data.get('responses'), list):
        raise VisionError('Visual search service returned an invalid response')
    responses = data['responses']
    if len(responses) != inputs:
        raise VisionError('Visual search service returned an incomplete batch')
    seen_pages, seen_labels = set(), set()
    for frame, response in enumerate(responses):
        if not isinstance(response, dict) or response.get('error'):
            continue
        empty['frames'] += 1
        visual = response.get('webDetection')
        if not isinstance(visual, dict):
            continue
        for item in _objects(visual.get('pagesWithMatchingImages')):
            parts = _url(item.get('url'))
            if parts is None:
                continue
            url = direct_url(item['url'])
            domain = _domain(parts.hostname)
            title, year = _title(item.get('pageTitle'))
            key = frame, domain, _key(title), year, url
            if key not in seen_pages and (url or title):
                seen_pages.add(key)
                empty['pages'].append({'frame': frame, 'domain': domain, 'title': title,
                                       'year': year, 'url': item['url'], 'direct_url': url})
        for field, kind, value in (('webEntities', 'entity', 'description'), ('bestGuessLabels', 'guess', 'label')):
            for item in _objects(visual.get(field)):
                title, year = _title(item.get(value))
                key = frame, _key(title), year, kind
                if title and key not in seen_labels:
                    seen_labels.add(key)
                    empty['labels'].append({'frame': frame, 'kind': kind, 'title': title, 'year': year})
    if not empty['frames']:
        raise VisionError('Visual search service rejected all frames')
    empty['titles'] = _rank_titles(empty['pages'], empty['labels'])
    return empty


def _rank_titles(pages, labels):
    groups = {}
    for row in [*pages, *labels]:
        if row['title']:
            groups.setdefault((_key(row['title']), row['year']), row['title'])
    ranked = []
    for (_, year), title in groups.items():
        matched = [page for page in pages if _same(title, year, page)]
        label_frames = {row['frame'] for row in labels if _same(title, year, row)}
        direct_frames = {page['frame'] for page in matched if page['direct_url']}
        domains = {page['domain'] for page in matched}
        score = 4 * bool(direct_frames) + min(2, len(direct_frames)) + min(2, len(domains)) + min(2, len(label_frames))
        if direct_frames or len(domains) >= 2 or (domains and label_frames):
            ranked.append({'title': title, 'year': year, 'score': score})
    return sorted(ranked, key=lambda row: -row['score'])[:8]


class Vision:
    def __init__(self, key):
        self._key = key
        self._opener = build_opener(_NoRedirect())

    @classmethod
    def from_environment(cls):
        key = os.environ.get('GOOGLE_VISION_API_KEY', '').strip()
        return cls(key) if key else None

    def lookup(self, frames):
        requests, seen = [], set()
        if not 1 <= len(frames) <= 3:
            raise ValueError('Visual lookup requires one to three JPEG frames')
        for frame in frames:
            if isinstance(frame, str) and len(frame) <= 4 * ((MAX_FRAME + 2) // 3):
                try:
                    frame = base64.b64decode(frame, validate=True)
                except (ValueError, binascii.Error):
                    raise ValueError('Visual frame is not valid base64') from None
            if not isinstance(frame, bytes) or len(frame) > MAX_FRAME or not frame.startswith(b'\xff\xd8\xff'):
                raise ValueError('Visual frame must be a JPEG no larger than 512 KiB')
            if frame not in seen:
                seen.add(frame)
                requests.append({'image': {'content': base64.b64encode(frame).decode('ascii')},
                                 'features': [{'type': 'WEB_DETECTION', 'maxResults': 10}]})
        request = Request(ENDPOINT, json.dumps({'requests': requests}).encode('utf-8'),
                          {'Content-Type': 'application/json', 'X-Goog-Api-Key': self._key}, method='POST')
        try:
            with self._opener.open(request, timeout=4.5) as response:
                raw = response.read(MAX_RESPONSE + 1)
            if len(raw) > MAX_RESPONSE:
                raise VisionError('Visual search response exceeds its size limit')
            data = json.loads(raw)
        except (URLError, TimeoutError, UnicodeError, json.JSONDecodeError):
            raise VisionError('Visual search service is unavailable') from None
        return _evidence(data, len(requests))


def _text_score(hit, query):
    title = _key(hit['title'])
    query_title, year = _title(query)
    if title == _key(query_title) and (year is None or year == hit['year']):
        return 7 if year is not None else 5
    terms = set(_key(query)) - STOP
    present = terms.intersection(_key(hit.get('text') or ''))
    if len(terms) >= 4 and len(present) >= 4 and len(present) >= 0.7 * len(terms):
        return 4 + len(present) / len(terms)
    return 0


def _visual_score(candidate, pages, labels):
    title, year, url = candidate['title'], candidate['year'], candidate['url']
    direct = {page['frame'] for page in pages if page['direct_url'] == url
              and (not page['title'] or _same(title, year, page))}
    own_domain = _domain(urlsplit(url).hostname)
    others = [page for page in pages if page['domain'] != own_domain and _same(title, year, page)
              and (not page['direct_url'] or (year is not None and page['year'] == year))]
    domains = {page['domain'] for page in others}
    title_frames = {page['frame'] for page in others}
    labels = {row['frame'] for row in labels if _same(title, year, row)}
    score = 3 * bool(direct) + min(2, len(direct)) + 2 * min(2, len(domains)) + min(2, len(labels))
    corroborated = (len(direct) >= 2 and bool(domains or labels)) or (bool(direct) and len(domains) >= 2)
    corroborated |= bool(direct and domains and (labels or any(page['frame'] not in direct for page in others)))
    corroborated |= bool(candidate.get('catalog') and len(domains) >= 2 and len(title_frames) >= 2 and labels)
    return score, corroborated


def choose_match(text_hits, evidence, query=None):
    evidence = evidence or {}
    pages, labels = evidence.get('pages', ()), evidence.get('labels', ())
    candidates = {}
    for page in pages:
        url = direct_url(page['direct_url'])
        if url and page['title']:
            candidates.setdefault(url, {'title': page['title'], 'year': page['year'], 'url': url, 'text': 0})
    for item in text_hits:
        url = direct_url(item.get('imdb_url')) or direct_url(item.get('kinopoisk_url')) or direct_url(item.get('url'))
        title = item.get('title')
        year = item.get('year')
        if not isinstance(title, str) or not title.strip():
            continue
        if type(year) is not int:
            year = int(year) if isinstance(year, str) and re.fullmatch(YEAR, year) else None
        for target in [url] if url else [target for target, candidate in candidates.items() if _same(title, year, candidate)]:
            strength = _text_score({**item, 'year': year}, query or '')
            if target not in candidates or strength >= candidates[target]['text']:
                candidates[target] = {'title': title, 'year': year, 'url': target, 'text': strength,
                                      'catalog': bool(item.get('catalog')) or candidates.get(target, {}).get('catalog', False)}

    ranked = []
    for candidate in candidates.values():
        score, corroborated = _visual_score(candidate, pages, labels)
        if corroborated or candidate['text'] >= 4:
            ranked.append((score + candidate['text'], candidate))
    ranked.sort(key=lambda result: (-result[0], 'imdb.com' not in result[1]['url'], result[1]['url']))
    if not ranked:
        return None
    score, best = ranked[0]
    for next_score, candidate in ranked[1:]:
        if score - next_score > 1:
            break
        same_work = best['year'] is not None and best['year'] == candidate['year'] and _key(best['title']) == _key(candidate['title'])
        if not same_work:
            return None
    return {key: best[key] for key in ('title', 'year', 'url')}
