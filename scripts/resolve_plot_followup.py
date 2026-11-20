"""Assess metadata joins for plot sources, without implementing content search."""
from collections import defaultdict
import argparse
from datetime import date
from html.parser import HTMLParser
import json
import hashlib
from pathlib import Path
import re

from build_plot_corpus import digest, dump_rows, load_rows, normalized_title
from apply_plot_review import evidence_index


class EpisodeTables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None
        self.section = ''
        self.heading = None
        self.tr_index = 0
        self.last_episode = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ('table', 'h2', 'h3', 'h4'):
            self.last_episode = None
        if tag in ('h2', 'h3', 'h4'):
            self.heading = []
        if tag == 'tr':
            self.tr_index += 1
            self.row = {'attributes': attrs, 'cells': [], 'section': self.section, 'tr_index': self.tr_index}
        elif tag in ('td', 'th') and self.row is not None:
            self.cell = {'tag': tag, 'attributes': attrs, 'strings': []}

    def handle_data(self, data):
        if self.heading is not None and data.strip(): self.heading.append(data.strip())
        if self.cell is not None and data.strip():
            self.cell['strings'].append(data.strip())

    def handle_endtag(self, tag):
        if tag in ('h2', 'h3', 'h4') and self.heading is not None:
            self.section = ' '.join(self.heading); self.heading = None
        if tag in ('td', 'th') and self.cell is not None:
            self.cell['text'] = ' '.join(self.cell['strings'])
            if self.row is not None: self.row['cells'].append(self.cell)
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            if ('module-episode-list-row' in self.row['attributes'].get('class', '').split()
                    and any('summary' in c['attributes'].get('class', '').split() for c in self.row['cells'])):
                self.rows.append(self.row)
                self.last_episode = self.row
            elif ('expand-child' in self.row['attributes'].get('class', '').split() and self.last_episode
                  and self.row['tr_index'] == self.last_episode['tr_index'] + 1):
                descriptions = [c for c in self.row['cells'] if 'description' in c['attributes'].get('class', '').split()]
                numbers = [c['text'] for c in self.last_episode['cells'] if c['tag'] == 'th']
                if (descriptions and all(c['attributes'].get('rowspan', '1') == '1' for c in descriptions)
                        and numbers and all(re.fullmatch(r'\d+', n) for n in numbers)):
                    self.last_episode['description_text'] = ' '.join(c['text'] for c in descriptions).strip()
            self.row = None


def extended_index(path):
    items = {}
    for record in load_rows(path):
        if record['response']['status'] != 200: raise ValueError('Unsuccessful evidence batch')
        for binding in record['response']['data']['results']['bindings']:
            qid = binding['item']['value'].rsplit('/', 1)[-1]
            item = items.setdefault(qid, defaultdict(set))
            for key in ('imdb', 'tvdbEpisode', 'mazeEpisode', 'date', 'label', 'class', 'parentImdb'):
                if key in binding: item[key].add(binding[key]['value'])
    return items


def roman_number(text):
    if text.isdigit(): return int(text)
    if not re.fullmatch('[IVXLCDM]+', text): return None
    result = previous = 0
    for char in reversed(text):
        value = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}[char]
        result += -value if value < previous else value
        previous = value
    return result


def title_key(text, episode_number=None):
    # Remove a structural prefix only when its explicit number agrees with this episode.
    match = re.match(r'^(?:Chapter|Episode)\s+([IVXLCDM]+|\d+)\s*[:.-]\s*(.+)$', text or '', re.I)
    if match and roman_number(match[1].upper()) == episode_number:
        text = match[2]
    return normalized_title(text)


def informative(text):
    key = normalized_title(text)
    if not key or key in {'pilot', 'finale', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight'}:
        return False
    if re.fullmatch(r'(episode|ep|avsnitt|seriya|серия|episodio|chapter|part|часть)?[\divxlcm]+', key):
        return False
    number = r'(?:\d+|[ivxlcm]+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)'
    if re.fullmatch(r'(?:(?:episode|ep|avsnitt|seriya|серия|episodio|chapter|part|часть|volume|season|series|story|act)' + number + r')+', key):
        return False
    return True


def calendar_day(value):
    try: return date.fromisoformat((value or '')[:10])
    except ValueError: return None


def source_video_number(video):
    return video.get('episode') if video.get('episode') is not None else video.get('number')


def valid_cinemeta_parent(meta, imdb, tvdb_id=None):
    if meta.get('type') != 'series' or meta.get('id') != imdb or meta.get('imdb_id', imdb) != imdb:
        return False
    return not (meta.get('tvdb_id') and tvdb_id and str(meta['tvdb_id']) != str(tvdb_id))


def bridge_video(video, episodes, reference_dates=()):
    """Cross-catalog bridge; generated Stremio video.id is never an IMDb episode ID."""
    number = source_video_number(video)
    name = video.get('name') or video.get('title') or ''
    dates = {d for d in map(calendar_day, reference_dates) if d}
    video_day = calendar_day(video.get('released') or video.get('firstAired'))
    if not dates and video_day: dates.add(video_day)
    candidates = defaultdict(set)
    named = [e for e in episodes if informative(name) and title_key(e['name'], e.get('number')) == title_key(name, number)]
    if len(named) == 1:
        ep = named[0]
        ep_day = calendar_day(ep.get('airdate'))
        # Contradictory dates cannot be silently ignored in an automatic bridge.
        if not dates or ep_day in dates:
            candidates[ep['id']].add('unique_title_and_nonconflicting_date')
    for ep in episodes:
        if (ep.get('season'), ep.get('number')) == (video.get('season'), number) and calendar_day(ep.get('airdate')) in dates:
            candidates[ep['id']].add('source_position_and_exact_airdate')
    if len(candidates) != 1: return None
    episode_id, reasons = next(iter(candidates.items()))
    return {'tvmaze_episode_id': episode_id, 'checks': sorted(reasons)}


def table_records(path):
    records = []
    for source in load_rows(path):
        parsed = source['response'].get('data', {}).get('parse', {})
        parser = EpisodeTables(); parser.feed(parsed.get('text', ''))
        for index, row in enumerate(parser.rows):
            titles = [c for c in row['cells'] if 'summary' in c['attributes'].get('class', '').split()]
            records.append({'parent_imdb_id': source['parent_imdb_id'], 'article_title': parsed.get('title'),
                            'language': source['language'], 'page_id': parsed.get('pageid'), 'revision_id': parsed.get('revid'),
                            'body_sha256': source['response'].get('body_sha256'), 'row_index': index,
                            'row_anchor': next((c['attributes']['id'] for c in row['cells'] if c['attributes'].get('id')), None),
                            'section': row['section'],
                            'title_strings': [s for c in titles for s in c['strings']],
                            'title_text': ' '.join(c['text'] for c in titles),
                            'description_text': row.get('description_text', ''),
                            'numbers': [c['text'] for c in row['cells'] if c['tag'] == 'th'],
                            'dates': re.findall(r'\d{4}-\d{2}-\d{2}', ' '.join(c['text'] for c in row['cells']))})
    return records


def possible_split(row, episode):
    canonical, source = row.get('runtime_minutes'), episode.get('runtime')
    source_part = bool(re.search(r'\(\d+\)$|\bpart\s+[\div]+\b', episode.get('name', ''), re.I))
    canonical_part = bool(re.search(r'\(\d+\)$|\bpart\s+[\div]+\b', row.get('title', ''), re.I))
    return ((source_part and not canonical_part)
            or bool(canonical and source and canonical >= 40 and canonical > 1.35 * source))


def year_agrees(row, episode):
    day = calendar_day(episode.get('airdate'))
    return bool(day and row.get('year') and day.year == row['year'])


def assess(args):
    root = args.evidence
    config = json.loads(args.curation.read_text())
    for name, expected in config['inputs_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, f'Review input changed: {name}'
    cases = [r for r in load_rows(args.decisions) if r['needs_followup']]
    assert len(cases) == len({r['case_id'] for r in cases}) == 633
    catalog = {r['imdb_id']: r for r in load_rows(args.catalog)}
    aliases = defaultdict(set)
    for r in load_rows(root / 'imdb-aliases.jsonl'): aliases[r['titleId']].add(r['title'])
    shows = {r['series_imdb_id']: r for r in load_rows(args.sources / 'tvmaze-series.jsonl')}
    cmeta = {r['media_id']: r['response'] for r in load_rows(root / 'cinemeta.jsonl')}
    parents = {r['media_id']: r for r in load_rows(root / 'tvdb-series.jsonl')}
    items = extended_index(root / 'wikidata-extended.jsonl')
    old_items = evidence_index(Path('artifacts/plot-review-2026-11-21/external-id-evidence.jsonl'))
    conflicting_maze = defaultdict(set)
    for item in old_items.values():
        for maze in item['maze']: conflicting_maze[int(maze)].update(item['imdb'])
    rows = table_records(root / 'wikipedia-tables.jsonl')
    approved = {(r['parent_imdb_id'], r['page_id'], r['revision_id']): r for r in config['approved_table_sources']}
    valid_rows = []
    for r in rows:
        approval = approved.get((r['parent_imdb_id'], r['page_id'], r['revision_id']))
        if not approval: continue
        bounds = approval.get('allowed_year_range')
        years = {int(d[:4]) for d in r['dates']}
        if bounds and not (years and all(bounds[0] <= y <= bounds[1] for y in years)): continue
        valid_rows.append(r)
    specials = {r['media_id']: r for r in config['special_cases']}
    manual = {r['media_id']: r for r in config.get('reviewed_mappings', [])}
    decisions = []
    for case in cases:
        imdb = case['media_id']; row = catalog.get(imdb, {})
        result = {'case_id': case['case_id'], 'media_id': imdb, 'prior_disposition': case['disposition'],
                  'original': case['original'], 'reviewer': 'AI', 'reviewed_on': '2026-11-21',
                  'needs_followup': True, 'disposition': 'insufficient_cross_source_evidence', 'proofs': [], 'warnings': []}
        if imdb in specials:
            result.update(specials[imdb]); result['needs_followup'] = False
            decisions.append(result); continue
        if row.get('title_type') != 'tvEpisode':
            decisions.append(result); continue
        parent = row['series_imdb_id']
        result.update(title=row['title'], series_imdb_id=parent, series_title=row['series_title'],
                      imdb_season=row['season'], imdb_episode=row['episode'])
        raw_show = shows.get(parent, {})
        cm_response = cmeta.get(parent, {})
        cm = cm_response.get('data', {}).get('meta') or {}
        parent_response = parents.get(parent, {}).get('response', {})
        result['source_checks'] = {'imdb_alias_rows': len(aliases[imdb]), 'cinemeta_status': cm_response.get('status'),
                                   'tvdb_parent_status': parent_response.get('status'),
                                   'wikipedia_episode_rows': sum(r['parent_imdb_id'] == parent for r in valid_rows),
                                   'wikidata_items': sorted(q for q, item in items.items() if imdb in item['imdb'])}
        if raw_show.get('lookup', {}).get('data', {}).get('externals', {}).get('imdb') != parent:
            result['disposition'] = 'parent_identity_not_confirmed'; decisions.append(result); continue
        episodes = raw_show.get('episodes', {}).get('data', [])
        by_id = {e['id']: e for e in episodes}
        imdb_parent_confirmed = parent_response.get('imdb_ids') == [parent]
        cm_tvdb = cm.get('tvdb_id')
        source_tvdb = raw_show['lookup']['data'].get('externals', {}).get('thetvdb')
        videos = cm.get('videos', []) if valid_cinemeta_parent(cm, parent, source_tvdb) else []
        parent_conflict = bool(cm_tvdb and source_tvdb and str(cm_tvdb) != str(source_tvdb))
        if parent_conflict:
            videos = []
            result['warnings'].append('conflicting_cinemeta_parent_tvdb_id')
        result['source_checks']['cinemeta_parent_tvdb_id'] = cm_tvdb
        result['source_checks']['tvmaze_parent_tvdb_id'] = source_tvdb
        proofs = defaultdict(list)

        # IMDb episode ID -> Wikidata TVDB episode ID -> corresponding Cinemeta entry.
        linked = [(q, item) for q, item in items.items() if imdb in item['imdb'] and item['tvdbEpisode']]
        external_ids = {i for q, item in linked for i in item['tvdbEpisode']}
        if len(external_ids) == 1 and all(item['imdb'] == {imdb} and item['parentImdb'] <= {parent} for q, item in linked):
            external_id = next(iter(external_ids))
            matches = [v for v in videos if str(v.get('tvdb_id')) == external_id]
            dates = {d for q, item in linked for d in item['date']}
            if len(matches) == 1:
                bridge = bridge_video(matches[0], episodes, dates)
                if bridge:
                    proofs[bridge['tvmaze_episode_id']].append({'method': 'wikidata_imdb_tvdb_episode_and_metadata_bridge',
                        'wikidata_ids': sorted(q for q, item in linked), 'tvdb_episode_id': int(external_id),
                        'reference_dates': sorted(dates), 'bridge_checks': bridge['checks'],
                        'cinemeta_body_sha256': cm_response.get('body_sha256')})

        # Only an explicit field qualifies; video.id contains generated season/episode coordinates.
        direct = [v for v in videos if v.get('imdb_id') == imdb]
        if len(direct) == 1:
            bridge = bridge_video(direct[0], episodes)
            if bridge:
                proofs[bridge['tvmaze_episode_id']].append({'method': 'explicit_cinemeta_episode_imdb_field',
                    'bridge_checks': bridge['checks'], 'cinemeta_body_sha256': cm_response.get('body_sha256')})

        # Exact, informative aliases require a unique match in both complete episode lists.
        names = aliases[imdb] | {row['title'], row.get('original_title') or ''}
        keys = {title_key(n, row['episode']) for n in names if informative(n)}
        canonical_videos = [v for v in videos if informative(v.get('name') or v.get('title'))
                            and title_key(v.get('name') or v.get('title'), source_video_number(v)) in keys]
        if len(canonical_videos) == 1 and imdb_parent_confirmed:
            bridge = bridge_video(canonical_videos[0], episodes)
            if bridge and year_agrees(row, by_id[bridge['tvmaze_episode_id']]):
                proofs[bridge['tvmaze_episode_id']].append({'method': 'specific_imdb_title_in_cinemeta_and_position_airdate_bridge',
                    'matched_title': canonical_videos[0].get('name') or canonical_videos[0].get('title'),
                    'bridge_checks': bridge['checks'], 'cinemeta_body_sha256': cm_response.get('body_sha256'),
                    'tvdb_parent_url': parent_response.get('final_url'), 'tvdb_parent_body_sha256': parent_response.get('body_sha256')})
        named = [e for e in episodes if informative(e['name']) and title_key(e['name'], e.get('number')) in keys]
        if len(named) == 1 and imdb_parent_confirmed:
            ep = named[0]
            matching_videos = [v for v in videos if title_key(v.get('name') or v.get('title'), source_video_number(v)) == title_key(ep['name'], ep.get('number'))]
            if len(matching_videos) == 1 and year_agrees(row, ep):
                v = matching_videos[0]
                same_position = (v.get('season'), source_video_number(v)) == (ep.get('season'), ep.get('number'))
                same_date = calendar_day(v.get('released')) == calendar_day(ep.get('airdate'))
                if same_position or same_date:
                    proofs[ep['id']].append({'method': 'unique_informative_imdb_title_and_two_catalogs',
                        'matched_aliases': sorted(n for n in names if title_key(n, row['episode']) == title_key(ep['name'], ep.get('number'))),
                        'cinemeta_body_sha256': cm_response.get('body_sha256'),
                        'tvdb_parent_url': parent_response.get('final_url'), 'tvdb_parent_body_sha256': parent_response.get('body_sha256'),
                        'cinemeta_date_agrees': same_date,
                        'confirmation_uses_cinemeta_date': not same_position,
                        'numbered_title_prefix_only': normalized_title(ep['name']) not in {normalized_title(n) for n in names}})

        # An individual table row can verify an episode; an aggregate plot is never transferred.
        for wiki in [r for r in valid_rows if r['parent_imdb_id'] == parent]:
            title_keys = {title_key(s, row['episode']) for s in wiki['title_strings']}
            matching_aliases = [n for n in names if informative(n) and len(normalized_title(n)) >= 4 and title_key(n, row['episode']) in title_keys]
            if not matching_aliases: continue
            dates = set(wiki['dates'])
            dated_episodes = [e for e in episodes if e.get('airdate') in dates]
            title_hits = [e for e in dated_episodes if informative(e['name']) and title_key(e['name'], e.get('number')) in title_keys]
            candidates = title_hits if len(title_hits) == 1 else dated_episodes if len(dated_episodes) == 1 else []
            if len(candidates) == 1 and year_agrees(row, candidates[0]):
                ep = candidates[0]
                proofs[ep['id']].append({'method': 'wikipedia_multilingual_episode_row_and_airdate',
                    'page_id': wiki['page_id'], 'revision_id': wiki['revision_id'], 'row_index': wiki['row_index'],
                    'row_anchor': wiki['row_anchor'], 'language': wiki['language'], 'article_title': wiki['article_title'],
                    'matched_aliases': sorted(matching_aliases), 'body_sha256': wiki['body_sha256'],
                    'matched_dates': sorted(dates), 'title_or_unique_date': 'title' if title_hits else 'unique_date'})

        if imdb in manual:
            reviewed = manual[imdb]
            ep = by_id[reviewed['tvmaze_episode_id']]
            assert row['title_type'] == 'tvEpisode' and ep['name'] == reviewed['source_title']
            assert row['title'] == reviewed['canonical_title']
            assert [row['season'], row['episode']] == reviewed['imdb_numbers']
            assert [ep.get('season'), ep.get('number')] == reviewed['source_numbers']
            assert ep.get('airdate') == reviewed['source_airdate']
            if reviewed.get('wiki_page_id'):
                matching_rows = [w for w in valid_rows if w['parent_imdb_id'] == parent
                                 and w['page_id'] == reviewed['wiki_page_id'] and w['revision_id'] == reviewed['wiki_revision_id']
                                 and w['row_index'] == reviewed['wiki_row_index']]
                assert len(matching_rows) == 1
                assert matching_rows[0]['title_text'] == reviewed['wiki_title']
                assert matching_rows[0]['dates'] == reviewed['wiki_dates']
            elif not any(v.get('imdb_id') == imdb for v in videos):
                raise ValueError('Manual reference lacks an explicit episode ID')
            proofs[ep['id']].append({'method': 'individually_reviewed_multilingual_metadata', **reviewed})
        result['candidate_tvmaze_episode_ids'] = sorted(proofs)
        if len(proofs) == 1:
            ep_id = next(iter(proofs)); ep = by_id[ep_id]
            if conflicting_maze[ep_id] and imdb not in conflicting_maze[ep_id]:
                result.update(disposition='conflicting_external_episode_id', warnings=['conflicting_wikidata_imdb_claim'])
            elif possible_split(row, ep):
                result.update(disposition='possible_split_or_combined_episode', warnings=['canonical_and_source_unit_differ'])
            else:
                result.update(disposition='confirmed_episode_metadata', needs_followup=False, tvmaze_episode_id=ep_id,
                              source_title=ep['name'], source_season=ep.get('season'), source_episode=ep.get('number'),
                              numbering_differs=(ep.get('season'), ep.get('number')) != (row['season'], row['episode']),
                              source_url=ep['url'], proofs=proofs[ep_id])
        elif len(proofs) > 1:
            result['disposition'] = 'conflicting_metadata_candidates'
        if result['needs_followup']:
            result['unaccepted_candidate_proofs'] = [{'tvmaze_episode_id': i, 'proofs': p} for i, p in sorted(proofs.items())]
            if result['disposition'] == 'insufficient_cross_source_evidence':
                if parent_conflict: result['disposition'] = 'conflicting_parent_catalog_ids'
                elif not informative(row['title']): result['disposition'] = 'unnamed_episode_order_unverified'
                elif case['disposition'] == 'unresolved_numbering':
                    result['disposition'] = 'episode_order_or_special_unverified'
                else: result['disposition'] = 'translated_or_variant_title_unverified'
        decisions.append(result)
    dump_rows(args.output / 'followup-decisions.jsonl', decisions)
    from collections import Counter
    summary = {'original_followup_cases': len(cases), 'resolved_cases': sum(not r['needs_followup'] for r in decisions),
               'remaining_cases': sum(r['needs_followup'] for r in decisions), 'dispositions': dict(Counter(r['disposition'] for r in decisions)),
               'confirmed_episode_mappings': sum(r['disposition'] == 'confirmed_episode_metadata' for r in decisions),
               'proof_methods': dict(Counter(p['method'] for r in decisions for p in r['proofs'])),
               'curation_sha256': hashlib.sha256(args.curation.read_bytes()).hexdigest(),
               'resolver_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'decisions_sha256': hashlib.sha256((args.output / 'followup-decisions.jsonl').read_bytes()).hexdigest()}
    (args.output / 'assessment-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, default=Path('artifacts/plot-followup-2026-11-21'))
    p.add_argument('--curation', type=Path, default=Path('data/manifests/plot-followup-curation-2026-11-21.json'))
    p.add_argument('--decisions', type=Path, default=Path('data/manifests/plot-dispute-decisions-2026-11-21.jsonl'))
    p.add_argument('--catalog', type=Path, default=Path('data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl'))
    p.add_argument('--sources', type=Path, default=Path('artifacts/plot-sources-2026-11-20'))
    p.add_argument('--output', type=Path, default=Path('artifacts/plot-followup-2026-11-21'))
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    assess(args)
