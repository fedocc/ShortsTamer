"""Build a disclosed synthetic evaluation proxy and separate corpus-quote checks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from corpus_release import file_digest, read_rows

EVIDENCE = Path('artifacts/evaluation-proxy-2026-11-24')
RELEASE = Path('artifacts/shortstamer-corpus-v1-2026-11-24')


def normalized(text):
    return ' '.join(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).casefold().replace('ё', 'е')))


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write_rows(path, rows):
    with Path(path).open('w') as out:
        for row in rows: out.write(json.dumps(row, ensure_ascii=False) + '\n')


def build(args):
    existing = args.output / 'manifest.json'
    if existing.exists() and json.loads(existing.read_text()).get('status') == 'validated':
        raise ValueError('Frozen dataset already exists; choose a new output directory')
    config = json.loads(args.curation.read_text())
    for path, expected in config['inputs_sha256'].items():
        if file_digest(path) != expected: raise ValueError(f'Changed reviewed evidence: {path}')
    authored = json.loads(Path('data/evaluation/authored-cases-2026-11-24.json').read_text())
    cases = authored['cases']; case_index = {c['case_id']: c for c in cases}
    splits = json.loads((EVIDENCE / 'case-splits.json').read_text())
    entities = {r['target_id']: r for r in read_rows(RELEASE / 'entities.jsonl')}
    plots = {r['document_id']: r for r in read_rows(EVIDENCE / 'plot-summaries-selected.jsonl')}
    fragments = list(read_rows(EVIDENCE / 'subtitle-fragments-selected.jsonl'))
    fragment_index = {r['document_id']: r for r in fragments}
    sentences = list(read_rows(EVIDENCE / 'subtitle-sentences-selected.jsonl'))
    chunks = list(read_rows(RELEASE / 'plot-chunks.jsonl.gz'))
    absent_facts = json.loads((EVIDENCE / 'absent-imdb-records.json').read_text())
    external = {r['case_id']: r for r in json.loads((EVIDENCE / 'negative-witnesses.json').read_text())}
    identity = json.loads((EVIDENCE / 'external-identity-claims.json').read_text())
    correction = json.loads((EVIDENCE / 'external-reference-corrections.json').read_text())
    claims = identity['response']['data']['entities']
    for review in config['absent_work_reviews']:
        ident = review['case_id']; source = external[ident]
        assert ident not in entities, f'Out-of-catalog work is present: {ident}'
        assert absent_facts[ident]['titleType'] == 'movie'
        assert source['wikidata_id'] == review['wikidata_id']
        entity = (correction['identity_response']['data']['entities'][review['wikidata_id']]
                  if ident == correction['case_id'] else claims[review['wikidata_id']])
        assert ident in [c.get('mainsnak', {}).get('datavalue', {}).get('value') for c in entity['claims'].get('P345', [])]
        assert digest(source['text']) == review['plot_sha256']
        for witness in review['witnesses']:
            assert digest(source['text'][witness['char_start']:witness['char_end']]) == witness['sha256']
    reviews = {(r['case_id'], r['query_index']): r for r in config['positive_witnesses']}
    revisions = {(r['case_id'], r['query_index']): r for r in config['query_revisions_after_evidence_review']}
    queries = []; qrels = []; evidence_rows = []
    for case in cases:
        for index, original in enumerate(case['queries']):
            qid = f'stq-{len(queries)+1:04d}'
            revision = revisions.get((case['case_id'], index))
            text = revision['text'] if revision else original['text']
            category = case['category']
            row = {'query_id': qid, 'text': text, 'language': 'ru', 'partition': splits[case['case_id']],
                   'usage': 'synthetic_proxy', 'case_id': case['case_id'], 'family_id': case['family_id'],
                   'kind': original['kind'], 'category': category, 'query_origin': 'AI_original_synthetic',
                   'original_draft_sha256': digest(original['text']), 'revised_after_evidence_review': bool(revision),
                   'prior_project_context_exposure': case['prior_project_context_exposure'],
                   'eligible_for_final_real_world_test': False, 'corpus_release_id': config['corpus_release_id']}
            if category == 'present':
                target = case['target_id']; assert target in entities
                row.update(expected_behavior='retrieve', acceptable_target_ids=[target],
                           target_scope=entities[target]['target_scope'], intended_media_id=case['media_id'])
                review = reviews[(case['case_id'], index)]
                source = plots[review['document_id']] if review['source_type'] == 'plot' else fragment_index[review['document_id']]
                assert source['target_id'] == target
                witness = source[review['field']][review['char_start']:review['char_end']]
                assert digest(witness) == review['witness_sha256']
                if review['source_type'] == 'plot':
                    relevant = [r for r in chunks if r['plot_document_id'] == source['document_id']
                                and r['char_start'] <= review['anchor_start'] and r['char_end'] >= review['anchor_end']]
                else: relevant = [source]
                assert relevant
                for doc in relevant:
                    full = review['source_type'] != 'plot' or (doc['char_start'] <= review['char_start'] and doc['char_end'] >= review['char_end'])
                    qrels.append({'query_id': qid, 'document_id': doc['document_id'], 'target_id': target,
                                  'relevance': review['relevance'] if full else 1,
                                  'judgment': 'reviewed_positive_clue', 'pool_is_exhaustive': False})
                evidence_rows.append({'query_id': qid, **review})
            elif category == 'absent':
                row.update(expected_behavior='abstain_out_of_catalog', acceptable_target_ids=[], intended_media_id=case['media_id'])
                evidence_rows.append({'query_id': qid, 'external_reference': next(r for r in config['absent_work_reviews'] if r['case_id'] == case['case_id'])})
            else:
                row.update(expected_behavior='abstain_insufficient_evidence', acceptable_target_ids=[],
                           label_scope='insufficient_specificity_not_an_exhaustive_list_of_films')
            queries.append(row)
    assert len(queries) == 160 and Counter(r['partition'] for r in queries) == {'validation_proxy': 80, 'test_proxy': 80}
    # Technical quotes expose validation families only and never enter proxy metrics.
    technical = []; selected_quote_keys = []; seen = {normalized(r['text']) for r in queries}
    for case in cases:
        if case['category'] != 'present' or splits[case['case_id']] != 'validation_proxy': continue
        if case['case_id'] in config.get('excluded_technical_cases', {}): continue
        candidates = []
        source_sentences = [r for r in sentences if r['target_id'] == case['target_id']]
        last = max(r['ordinal'] for r in source_sentences)
        for source in source_sentences:
            text = source['text']; words = text.split()
            if not (4 <= len(words) <= 8 and 20 <= len(text) <= 110 and last*.1 < source['ordinal'] < last*.9): continue
            if not re.match(r'^[«"\-—–]?[А-Яа-яЁёA-Za-z]', text): continue
            if not source.get('retrieval_eligible', True): continue
            if source['ordinal'] in config.get('technical_sentence_exclusions', {}).get(case['case_id'], []): continue
            if source['content_role'] != 'content' or source['review_reasons']: continue
            if re.search(r'https?|перевод|субтитр|по[её]т|песня|♪|♫|\[|\]', text, re.I): continue
            if not re.search('[А-Яа-яЁё]', text): continue
            key = f"{config['seed']}:{source['source_path']}:{source['ordinal']}"
            candidates.append((digest(key), source))
        candidates.sort(key=lambda pair: pair[0])
        picked = 0; quota = config.get('technical_case_quotas', {}).get(case['case_id'], 2)
        for _, source in candidates:
            if normalized(source['text']) in seen: continue
            seen.add(normalized(source['text'])); picked += 1
            qid = f'stq-t{len(technical)+1:03d}'
            quote_key = {'source_path': source['source_path'], 'ordinal': source['ordinal'], 'text_sha256': digest(source['text'])}
            selected_quote_keys.append(quote_key)
            technical.append({'query_id': qid, 'text': source['text'], 'language': 'ru', 'partition': 'validation_proxy',
                              'usage': 'technical_only', 'kind': 'corpus_quote', 'category': 'source_membership',
                              'family_id': case['family_id'], 'case_id': case['case_id'], 'query_origin': 'corpus_extract',
                              'expected_behavior': 'source_membership_only', 'acceptable_target_ids': [case['target_id']],
                              'target_scope': entities[case['target_id']]['target_scope'],
                              'eligible_for_final_real_world_test': False, 'allowed_for_quality_metrics': False,
                              'answer_uniqueness_verified': False, 'derived_from': quote_key,
                              'corpus_release_id': config['corpus_release_id']})
            for doc in fragments:
                if doc['source_path'] == source['source_path'] and doc['sentence_start'] <= source['ordinal'] < doc['sentence_end']:
                    assert source['text'] in doc['text']
                    qrels.append({'query_id': qid, 'document_id': doc['document_id'], 'target_id': doc['target_id'],
                                  'relevance': 1, 'judgment': 'technical_source_membership', 'pool_is_exhaustive': False})
            if picked == quota: break
        assert picked == quota, case['case_id']
    assert len(technical) == 40
    approved = config.get('approved_technical_quotes')
    status = 'validated' if approved == selected_quote_keys else 'pending_quote_review'
    args.output.mkdir(parents=True, exist_ok=True)
    for partition in ('validation_proxy', 'test_proxy'):
        write_rows(args.output / (partition + '.jsonl'), [r for r in queries if r['partition'] == partition])
    write_rows(args.output / 'technical-only.jsonl', technical)
    write_rows(args.output / 'queries-all.jsonl', queries + technical)
    write_rows(args.output / 'query-inputs.jsonl', [{k:r[k] for k in ('query_id','text','language')} for r in queries + technical])
    write_rows(args.output / 'answers.jsonl', [{k:v for k,v in r.items() if k!='text'} for r in queries + technical])
    write_rows(args.output / 'qrels.jsonl', qrels)
    write_rows(args.output / 'evidence.jsonl', evidence_rows)
    (args.output / 'technical-quote-selection.json').write_text(json.dumps(selected_quote_keys, ensure_ascii=False, indent=2) + '\n')
    summary = {'dataset_id': config['dataset_id'], 'corpus_release_id': config['corpus_release_id'],
               'queries': 200, 'synthetic_proxy_queries': 160, 'validation_proxy': 80, 'test_proxy': 80,
               'technical_only_queries': 40, 'categories': dict(Counter(r['category'] for r in queries)),
               'positive_works': 40, 'absent_works': 20, 'positive_witnesses_reviewed': len(reviews),
               'qrel_rows': len(qrels), 'source_informed_fact_corrections': len(revisions),
               'real_Shorts_queries': 0, 'final_real_world_test_queries': 0, 'train_queries': 0,
               'search_run': False, 'status': status}
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    paths = ['validation_proxy.jsonl', 'test_proxy.jsonl', 'technical-only.jsonl', 'queries-all.jsonl', 'query-inputs.jsonl', 'answers.jsonl', 'qrels.jsonl', 'evidence.jsonl', 'summary.json']
    manifest = {'dataset_id': config['dataset_id'], 'status': status, 'created_on': '2026-11-24',
                'build_script_sha256': file_digest(Path(__file__)),
                'corpus_release_id': config['corpus_release_id'], 'corpus_manifest_sha256': file_digest(RELEASE / 'manifest.json'),
                'curation_sha256': file_digest(args.curation), 'files': [{'path': p, 'sha256': file_digest(args.output / p)} for p in paths],
                'final_real_world_test_eligible': False, 'training_eligible': False,
                'qrels_unjudged_documents_are_not_negatives': True}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--curation', type=Path, default=Path('data/evaluation/evaluation-curation-2026-11-24.json'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/shortstamer-evaluation-proxy-v1-2026-11-24'))
    build(parser.parse_args())
