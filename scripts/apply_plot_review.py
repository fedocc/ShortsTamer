"""Apply evidence-backed plot review to a new snapshot, preserving original texts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re

from build_plot_corpus import char_chunks, digest, dump_rows, gzip_text, load_rows, normalized_title, plain_html, plot_sections


def read_gzip(path):
    with gzip.open(path,'rt') as source:
        return [json.loads(line) for line in source]


def evidence_index(path):
    items={}
    for batch in load_rows(path):
        for row in batch['response']['data']['results']['bindings']:
            qid=row['item']['value'].rsplit('/',1)[-1]
            item=items.setdefault(qid,{'imdb':set(),'maze':set(),'shows':set(),'classes':set(),'labels':set()})
            for field,key in [('claimedImdb','imdb'),('mazeEpisode','maze'),('mazeSeries','shows'),('class','classes'),('label','labels')]:
                if field in row:item[key].add(row[field]['value'])
    return items


def exact_episode(imdb, row, items, show):
    """Require one external episode ID, exclusive IMDb claim and correct parent show."""
    linked=[(q,item)for q,item in items.items()if imdb in item['imdb'] and item['maze']]
    ids={i for q,item in linked for i in item['maze']}
    if len(ids)!=1 or any(item['imdb']!={imdb} for q,item in linked):return None
    if show.get('lookup',{}).get('data',{}).get('externals',{}).get('imdb')!=row['series_imdb_id']:return None
    maze_id=next(iter(ids))
    matches=[e for e in show.get('episodes',{}).get('data',[])if str(e['id'])==maze_id]
    if len(matches)!=1:return None
    return {'episode':matches[0],'wikidata_ids':sorted(q for q,item in linked),
            'numbering_differs':(matches[0].get('season'),matches[0].get('number'))!=(row.get('season'),row.get('episode'))}


def working_text(record, review_id):
    """Only exact reviewed spans are removed; the original record.text stays intact."""
    text=record['text'];spans=[]
    if review_id in {'R005','R009','R015'}:
        spans.extend({'start':m.start(),'end':m.end(),'reason':'reviewed_broken_link_marker'} for m in re.finditer(re.escape('([['),text))
    tails={'R005':'MySpace.com - Greta','R012':'Billard, Pierre.','R035':'\n\nВ фильме, рассказывающем'}
    if review_id in tails:
        start=text.index(tails[review_id]);spans.append({'start':start,'end':len(text),'reason':'reviewed_non_plot_tail'})
    if review_id=='R096':
        start=text.index('The actors and creators');end=text.index('real life.',start)+len('real life.')
        spans.append({'start':start,'end':end,'reason':'reviewed_marketing_sentence'})
    spans.sort(key=lambda s:s['start']);cursor=0;parts=[]
    for span in spans:
        assert cursor<=span['start']<span['end']<=len(text)
        parts.append(text[cursor:span['start']]);span['removed_text']=text[span['start']:span['end']];cursor=span['end']
    parts.append(text[cursor:]);return ''.join(parts),spans


def build(args):
    baseline=read_gzip(args.base/'plots.jsonl.gz');baseline_by_id={r['document_id']:r for r in baseline}
    selected=load_rows(args.catalog);catalog={r['imdb_id']:r for r in selected}
    for row in selected:
        if row.get('series_imdb_id'):catalog.setdefault(row['series_imdb_id'],{'imdb_id':row['series_imdb_id'],'title':row['series_title'],'title_type':'tvSeries'})
    cases=load_rows(args.cases);config=json.loads(args.curation.read_text())
    assert hashlib.sha256(args.cases.read_bytes()).hexdigest()==config['baseline_cases_sha256']
    for path, key in [(args.base/'plots.jsonl.gz', 'baseline_plots_sha256'),
                      (args.review/'external-id-evidence.jsonl', 'external_id_evidence_sha256')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==config[key], f'Changed review input: {path}'
    canonical={r['media_id']:r['wikidata_id']for r in config['canonical_entities']}
    rejected_pages={(r['media_id'],r['article_url']):r for r in config.get('rejected_pages',[])}
    items=evidence_index(args.review/'external-id-evidence.jsonl')
    for imdb,q in canonical.items():assert q in items and imdb in items[q]['imdb'],f'Unproven canonical entity: {imdb}'
    shows={r['series_imdb_id']:r for r in load_rows(args.sources/'tvmaze-series.jsonl')}
    confirmed={}
    for imdb in {r['media_id']for r in cases}:
        row=catalog.get(imdb,{})
        if row.get('title_type')=='tvEpisode':
            match=exact_episode(imdb,row,items,shows.get(row['series_imdb_id'],{}))
            if match:confirmed[imdb]=match
    records=dict(baseline_by_id)

    def add(imdb,source,source_id,text,language,url,license_name,method,**extra):
        text=text.strip()
        if not text:return
        document_id=f'{source}:{source_id}:{imdb}:{digest(text)[:12]}'
        if document_id in records:return
        row=catalog[imdb]
        records[document_id]={'document_id':document_id,'media_id':imdb,'title':row['title'],'title_type':row['title_type'],
            'scope':'episode'if row['title_type']=='tvEpisode'else'series'if row['title_type']=='tvSeries'else'movie',
            'record_type':'plot_summary','source':source,'source_id':str(source_id),'language':language,'text':text,'text_sha256':digest(text),
            'source_url':url,'license':license_name,'mapping_method':method,'original_scene_time':None,
            'content_review':'not_manually_verified','mapping_reviewed_on':'2026-11-21',**extra}

    for imdb,match in confirmed.items():
        row=catalog[imdb];ep=match['episode'];raw=shows[row['series_imdb_id']]['episodes']
        add(imdb,'tvmaze',f"episode:{ep['id']}",plain_html(ep.get('summary')),'en',ep['url'],'CC-BY-SA',
            'wikidata_P345_P11294_and_tvmaze_parent_exact',series_imdb_id=row['series_imdb_id'],season=row['season'],episode=row['episode'],
            source_season=ep.get('season'),source_episode=ep.get('number'),numbering_differs=match['numbering_differs'],
            wikidata_ids=match['wikidata_ids'],api_body_sha256=raw.get('body_sha256'))

    wiki={}
    for lang in ('ru','en'):
        for article in load_rows(args.sources/f'wikipedia-{lang}.jsonl'):
            if article['response']['status']!=200:continue
            wiki[(article['article_url'],lang)]=article
            for page in article['response'].get('data',{}).get('query',{}).get('pages',[]):
                page_q=page.get('pageprops',{}).get('wikibase_item')
                for target in article['targets']:
                    imdb=target['imdb_id']
                    if canonical.get(imdb)!=page_q or target['wikidata_id']!=page_q:continue
                    for section,text in plot_sections(page.get('extract','')):
                        add(imdb,f'wikipedia-{lang}',f"{page['pageid']}:{page.get('lastrevid')}:{section}",text,lang,
                            page.get('fullurl',article['article_url']),'CC-BY-SA-4.0','reviewed_canonical_wikidata_entity',
                            page_id=page['pageid'],revision_id=page.get('lastrevid'),section=section,
                            revision_url=f"https://{lang}.wikipedia.org/w/index.php?oldid={page.get('lastrevid')}",
                            wikidata_id=page_q,api_body_sha256=article['response'].get('body_sha256'))

    base_bindings=[b for r in load_rows(args.sources/'wikidata-batches.jsonl')for b in r['response']['data']['results']['bindings']]
    q_to_imdb=defaultdict(set)
    for b in base_bindings:q_to_imdb[b['item']['value'].rsplit('/',1)[-1]].add(b['imdb']['value'])
    reverse=defaultdict(set)
    for item in items.values():
        for maze in item['maze']:reverse[maze].update(item['imdb'])
    decisions=[]
    for case in cases:
        imdb=case['media_id'];row=catalog[imdb]
        result={'case_id':digest(json.dumps(case,sort_keys=True))[:20],'original':case,'media_id':imdb,
                'reviewer':'AI','reviewed_on':'2026-11-21','needs_followup':False}
        if case['source']=='tvmaze':
            candidate_id=case.get('tvmaze_episode_id')
            if candidate_id and reverse[str(candidate_id)] and imdb not in reverse[str(candidate_id)]:
                result['original_candidate_rejected']=True
                result['original_candidate_conflicting_imdb_ids']=sorted(reverse[str(candidate_id)])
            match=confirmed.get(imdb)
            if match:
                ep=match['episode'];result.update(disposition='confirmed_external_episode_id',resolved_tvmaze_episode_id=ep['id'],
                    source_season=ep.get('season'),source_episode=ep.get('number'),numbering_differs=match['numbering_differs'],
                    wikidata_ids=match['wikidata_ids'],evidence_urls=[ep['url']]+[f'https://www.wikidata.org/wiki/{q}'for q in match['wikidata_ids']])
            elif case.get('tvmaze_episode_id') and reverse[str(case['tvmaze_episode_id'])] and imdb not in reverse[str(case['tvmaze_episode_id'])]:
                result.update(disposition='rejected_other_episode_candidate',needs_followup=True,
                              conflicting_imdb_ids=sorted(reverse[str(case['tvmaze_episode_id'])]))
            else:
                eps=shows.get(row.get('series_imdb_id'),{}).get('episodes',{}).get('data',[])
                names={normalized_title(row.get('title')),normalized_title(row.get('original_title'))}-{''}
                candidates=[e for e in eps if normalized_title(e.get('name'))in names]
                result.update(disposition='unresolved_numbering'if case['reason']=='number_not_found'else'unresolved_title_or_translation',needs_followup=True,
                              alternative_exact_title_ids=[e['id']for e in candidates])
        elif case['source']=='wikidata':
            if imdb in canonical:result.update(disposition='canonical_reference_selected',wikidata_id=canonical[imdb],evidence_urls=[f'https://www.wikidata.org/wiki/{canonical[imdb]}'])
            else:result.update(disposition='unresolved_multiple_entities',needs_followup=True,
                               evidence_urls=[f'https://www.wikidata.org/wiki/{q}'for q,item in items.items()if imdb in item['imdb']])
        else:
            article=wiki.get((case['article_url'],case['source'].split('-')[-1]),{})
            pages=article.get('response',{}).get('data',{}).get('query',{}).get('pages',[])
            actual=[p.get('pageprops',{}).get('wikibase_item')for p in pages]
            result['actual_page_wikidata_ids']=actual
            rejection=rejected_pages.get((imdb,case['article_url']))
            if rejection:
                assert rejection['actual_wikidata_id'] in actual, 'Reviewed page identity changed'
                result.update(disposition=rejection['disposition'],reason=rejection['reason'])
            elif imdb in canonical:
                result['wikidata_id']=canonical[imdb]
                result['disposition']='confirmed_canonical_page'if canonical[imdb]in actual else'rejected_noncanonical_reference_page'
            elif row.get('series_imdb_id')and any(row['series_imdb_id']in q_to_imdb[q]for q in actual):
                result['disposition']='rejected_parent_series_page'
            elif any(re.search(r'\bseason\s|сезон\s|\blist of\b.*\bepisodes\b|список эпизодов',p.get('title','').casefold())for p in pages):
                result['disposition']='rejected_aggregate_episode_page'
            else:result.update(disposition='unresolved_article_identity',needs_followup=True)
            result['evidence_urls']=[case['article_url']]+[f'https://www.wikidata.org/wiki/{q}'for q in actual if q]
        decisions.append(result)

    plan=json.loads(args.sample.read_text())
    sample={r['review_id']:r for r in plan['sample']}
    annotations=load_rows(args.annotations)
    assert len(annotations)==100 and len({r['review_id']for r in annotations})==100
    audits=[];active=[];quarantine=[];changed=[]
    by_document={}
    for annotation in sorted(annotations, key=lambda r:r['review_id']):
        pinned=sample[annotation['review_id']]
        original=baseline_by_id[pinned['document_id']]
        assert original['text_sha256']==pinned['text_sha256']==annotation['source_text_sha256']
        assert original['document_id']==annotation['document_id']
        audit={**annotation,'document_id':original['document_id'],'media_id':original['media_id'],'scope':original['scope'],
               'source':original['source'],'source_url':original['source_url'],'source_text_sha256':original['text_sha256'],
               'characters_read':len(original['text']),'review_depth':'full_text','reviewer':'AI','reviewed_on':'2026-11-21',
               'factual_limit':'text and source assessment; not a viewing of the complete film'}
        audits.append(audit);by_document[original['document_id']]=audit
    for document_id,record in sorted(records.items()):
        record=dict(record);audit=by_document.get(document_id)
        record['plot_text']=record['text'];record['language_basis']='source_assumed'
        if audit:
            record['content_review']='assistant_full_text_review';record['quality_flags']=audit['flags'];record['content_review_id']=audit['review_id']
            record['language_basis']='assistant_full_text_review'
            if 'language_override'in audit:record['language']=audit['language_override']
            if audit['review_id']=='R008':
                record['quarantine_reason']='reviewed_discontinuous_source';quarantine.append(record);continue
            record['plot_text'],spans=working_text(record,audit['review_id'])
            if spans:record['excluded_spans']=spans;changed.append(document_id)
            if audit['review_id']=='R028':record['extraction_completeness']='four_verse_blocks_omitted_in_TextExtracts'
        record['plot_text_sha256']=digest(record['plot_text']);active.append(record)
    args.output.mkdir(parents=True,exist_ok=True)
    with gzip_text(args.output/'plots.jsonl.gz')as out:
        for r in active:out.write(json.dumps(r,ensure_ascii=False)+'\n')
    chunks=0
    with gzip_text(args.output/'plot-chunks.jsonl.gz')as out:
        for r in active:
            end_checked=0
            for i,(start,end)in enumerate(char_chunks(r['plot_text'])):
                assert start<=end_checked;end_checked=end;chunks+=1
                out.write(json.dumps({'document_id':r['document_id']+f':plot-view-v2:{i}','plot_document_id':r['document_id'],
                    'media_id':r['media_id'],'language':r['language'],'source':r['source'],'text_view':'plot_text',
                    'view_sha256':r['plot_text_sha256'],'char_start':start,'char_end':end,'text':r['plot_text'][start:end],
                    'original_scene_time':None},ensure_ascii=False)+'\n')
            assert end_checked==len(r['plot_text'])
    with gzip_text(args.output/'quarantine.jsonl.gz')as out:
        for r in quarantine:out.write(json.dumps(r,ensure_ascii=False)+'\n')
    lookup=defaultdict(list)
    for r in active:lookup[r['media_id']].append(r)
    coverage=[{'media_id':imdb,'title':r['title'],'title_type':r['title_type'],'plot_count':len(lookup[imdb]),
               'languages':sorted({p['language']for p in lookup[imdb]}),'sources':sorted({p['source']for p in lookup[imdb]}),
               'status':'covered'if lookup[imdb]else'no_accepted_plot'}for imdb,r in sorted(catalog.items())]
    summary={'snapshot':'plots-v2','reviewed_on':'2026-11-21','baseline_plot_documents':len(baseline),'active_plot_documents':len(active),
        'added_plot_documents':len(set(records)-set(baseline_by_id)),'quarantined_plot_documents':len(quarantine),'working_texts_cleaned':len(changed),
        'selected_works_with_plot':sum(bool(lookup[r['imdb_id']])for r in selected),'plot_chunks':chunks,
        'documents_by_language':dict(Counter(r['language']for r in active)),
        'documents_by_source':dict(Counter(r['source']for r in active)),
        'unique_original_texts':len({r['text_sha256']for r in active}),
        'unique_working_texts':len({r['plot_text_sha256']for r in active}),
        'coverage_by_type':{t:{'total':sum(r['title_type']==t for r in catalog.values()),'covered':sum(r['title_type']==t and bool(lookup[r['imdb_id']])for r in catalog.values()),
                            'covered_ru':sum(r['title_type']==t and any(p['language']=='ru'for p in lookup[r['imdb_id']])for r in catalog.values())}for t in sorted({r['title_type']for r in catalog.values()})},
        'content_sample':{'count':100,'verdicts':dict(Counter(r['verdict']for r in audits)),'scope':dict(Counter(r['scope']for r in audits)),
                          'maximum_characters':max(r['characters_read']for r in audits),'representative_of_all_plots':False},
        'original_cases':len(cases),'decision_counts':dict(Counter(r['disposition']for r in decisions)),
        'cases_needing_followup':sum(r['needs_followup']for r in decisions),'exact_external_episode_mappings':len(confirmed),
        'different_numbering':sum(m['numbering_differs']for m in confirmed.values()),
        'original_numeric_candidates_rejected':sum(r.get('original_candidate_rejected',False)for r in decisions),
        'inputs_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest()for path in
                        [args.base/'plots.jsonl.gz',args.cases,args.curation,args.sample,args.annotations,
                         args.review/'external-id-evidence.jsonl',args.sources/'tvmaze-series.jsonl',
                         args.sources/'wikipedia-ru.jsonl',args.sources/'wikipedia-en.jsonl']},
        'search_or_model_evaluation':False,'subtitle_v4_modified':False}
    mappings=[]
    for imdb,match in sorted(confirmed.items()):
        row=catalog[imdb];ep=match['episode']
        mappings.append({'media_id':imdb,'title':row['title'],'series_imdb_id':row['series_imdb_id'],
            'imdb_season':row['season'],'imdb_episode':row['episode'],
            'tvmaze_episode_id':ep['id'],'source_title':ep['name'],
            'source_season':ep.get('season'),'source_episode':ep.get('number'),
            'numbering_differs':match['numbering_differs'],'wikidata_ids':match['wikidata_ids'],
            'mapping_method':'wikidata_P345_P11294_and_tvmaze_parent_exact',
            'evidence_urls':[ep['url']]+[f'https://www.wikidata.org/wiki/{q}'for q in match['wikidata_ids']]})
    dump_rows(args.output/'episode-mappings.jsonl',mappings)
    dump_rows(args.output/'coverage.jsonl',coverage);dump_rows(args.output/'dispute-decisions.jsonl',decisions);dump_rows(args.output/'content-review.jsonl',audits)
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=Path('artifacts/plots-v1'))
    p.add_argument('--sources',type=Path,default=Path('artifacts/plot-sources-2026-11-20'))
    p.add_argument('--review',type=Path,default=Path('artifacts/plot-review-2026-11-21'))
    p.add_argument('--cases',type=Path,default=Path('data/manifests/plot-mapping-review-2026-11-20.jsonl'))
    p.add_argument('--catalog',type=Path,default=Path('data/manifests/ru-diverse-corpus-selection-2026-11-19.jsonl'))
    p.add_argument('--curation',type=Path,default=Path('data/manifests/plot-review-curation-2026-11-21.json'))
    p.add_argument('--sample',type=Path,default=Path('data/manifests/plot-review-sample-2026-11-21.json'))
    p.add_argument('--annotations',type=Path,default=Path('data/manifests/plot-content-review-2026-11-21.jsonl'))
    p.add_argument('--output',type=Path,default=Path('artifacts/plots-v2'))
    build(p.parse_args())
