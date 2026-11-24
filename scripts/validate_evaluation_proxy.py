"""Validate labels, group splits and sparse qrels without running a search model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from build_evaluation_proxy import normalized
from corpus_release import file_digest, iter_documents, read_rows
from evaluation_dataset import check_group_separation


def validate(directory, release):
    manifest = json.loads((directory / 'manifest.json').read_text())
    assert manifest['status'] == 'validated'
    assert file_digest(release / 'manifest.json') == manifest['corpus_manifest_sha256']
    for row in manifest['files']: assert file_digest(directory / row['path']) == row['sha256']
    rows = list(read_rows(directory / 'queries-all.jsonl'))
    assert len(rows) == len({r['query_id'] for r in rows}) == 200
    check_group_separation(rows)
    assert len({normalized(r['text']) for r in rows}) == 200
    queries = {r['query_id']: r for r in rows}
    inputs=list(read_rows(directory/'query-inputs.jsonl'));answers=list(read_rows(directory/'answers.jsonl'))
    assert {r['query_id'] for r in inputs}==set(queries)=={r['query_id'] for r in answers}
    assert all(set(r)=={'query_id','text','language'} and r['text']==queries[r['query_id']]['text'] for r in inputs)
    assert all('text' not in r for r in answers)
    authored = json.loads(Path('data/evaluation/authored-cases-2026-11-24.json').read_text())['cases']
    drafts = {(r['case_id'],q['kind']):q['text'] for r in authored for q in r['queries']}
    curation = json.loads(Path('data/evaluation/evaluation-curation-2026-11-24.json').read_text())
    revisions = {}
    for r in curation['query_revisions_after_evidence_review']:
        case = next(c for c in authored if c['case_id']==r['case_id'])
        revisions[(r['case_id'],case['queries'][r['query_index']]['kind'])] = r['text']
    entities = {r['target_id']: r for r in read_rows(release / 'entities.jsonl')}
    proxy = [r for r in rows if r['usage'] == 'synthetic_proxy']
    assert Counter(r['partition'] for r in proxy) == {'validation_proxy': 80, 'test_proxy': 80}
    assert Counter(r['category'] for r in proxy) == {'present': 80, 'absent': 40, 'underspecified': 40}
    technical = [r for r in rows if r['usage'] == 'technical_only']
    assert len(technical) == 40
    quote_words = Counter()
    source_sentences = {(r['source_path'],r['ordinal']):r for r in read_rows('artifacts/evaluation-proxy-2026-11-24/subtitle-sentences-selected.jsonl')}
    for row in rows:
        if row['usage']=='synthetic_proxy':
            key=(row['case_id'],row['kind']);draft=drafts[key]
            assert hashlib.sha256(draft.encode()).hexdigest()==row['original_draft_sha256']
            assert row['text']==revisions.get(key,draft)
            assert row['revised_after_evidence_review']==(key in revisions)
        for target in row['acceptable_target_ids']: assert target in entities
        if row['category'] == 'absent': assert row['intended_media_id'] not in entities
        if row['category'] == 'underspecified': assert not row['acceptable_target_ids']
        if row['usage'] == 'technical_only':
            ref = row['derived_from']; source = source_sentences[(ref['source_path'],ref['ordinal'])]
            assert source['text'] == row['text'] and source['retrieval_eligible']
            assert hashlib.sha256(row['text'].encode()).hexdigest() == ref['text_sha256']
            assert not row['allowed_for_quality_metrics']
            quote_words[ref['source_path']] += len(row['text'].split())
    assert max(quote_words.values()) <= 25
    qrels = list(read_rows(directory / 'qrels.jsonl')); needed = {r['document_id'] for r in qrels}
    docs = {}
    for doc in iter_documents(release):
        if doc['document_id'] in needed: docs[doc['document_id']] = doc
    assert set(docs) == needed
    for judgment in qrels:
        query = queries[judgment['query_id']]; doc = docs[judgment['document_id']]
        assert doc['target_id'] == judgment['target_id']
        assert doc['target_id'] in query['acceptable_target_ids']
        assert judgment['relevance'] in (1,2) and not judgment['pool_is_exhaustive']
        assert doc['target_scope'] == query['target_scope']
    judged = {r['query_id'] for r in qrels}
    assert all(r['query_id'] in judged for r in rows if r['category'] in ('present','source_membership'))
    # A diagnostic for copied wording across partitions, not a retrieval model.
    def grams(text):
        value = normalized(text); return {value[i:i+5] for i in range(max(0,len(value)-4))}
    val = [(r['query_id'],grams(r['text'])) for r in proxy if r['partition']=='validation_proxy']
    test = [(r['query_id'],grams(r['text'])) for r in proxy if r['partition']=='test_proxy']
    maximum = (0.0,None,None)
    for a,x in val:
        for b,y in test:
            score = len(x & y)/len(x | y) if x | y else 0
            if score > maximum[0]: maximum=(score,a,b)
    assert maximum[0] < 0.65, maximum
    result = {'dataset_id': manifest['dataset_id'], 'checked_on':'2026-11-24','queries_checked':len(rows),
              'proxy_validation':80,'proxy_test':80,'technical_only':40,
              'family_overlap_between_partitions':0,'normalized_duplicate_queries':0,
              'max_cross_partition_character_5gram_jaccard':round(maximum[0],4),
              'most_similar_cross_partition_pair':list(maximum[1:]),
              'qrel_rows_checked':len(qrels),'qrels_have_existing_eligible_documents':True,
              'all_absent_reference_ids_absent':True,'technical_quotes_have_exact_source_witnesses':True,
              'labels_are_separate_from_model_inputs':True,
              'max_quoted_words_per_subtitle_source':max(quote_words.values()),
              'real_Shorts_quality_measured':False,'independent_human_annotation':False,
              'search_or_model_execution':False,'checks_passed':True,
              'dataset_manifest_sha256':file_digest(directory/'manifest.json')}
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('artifacts/shortstamer-evaluation-proxy-v1-2026-11-24'))
    parser.add_argument('--release',type=Path,default=Path('artifacts/shortstamer-corpus-v1-2026-11-24'))
    parser.add_argument('--output',type=Path,default=Path('data/evaluation/evaluation-validation-2026-11-24.json'))
    args=parser.parse_args();result=validate(args.dataset,args.release)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
