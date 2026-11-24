"""Select already-labelled source records for annotation; do not identify films from queries."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from corpus_release import read_rows


def assign(cases, desired):
    groups=defaultdict(list)
    for row in cases:groups[row['family_id']].append(row['case_id'])
    ordered=sorted(groups,key=lambda g:hashlib.sha256(('20261124:'+g).encode()).hexdigest())
    possible={0:[]}
    for group in ordered:
        for n,chosen in list(possible.items()):
            total=n+len(groups[group])
            if total<=desired and total not in possible:possible[total]=chosen+[group]
    if desired not in possible:raise ValueError('Cannot create requested disjoint split')
    validation=set(possible[desired])
    return {r['case_id']:('validation_proxy' if r['family_id'] in validation else 'test_proxy') for r in cases}


if __name__=='__main__':
    base=Path('artifacts/evaluation-proxy-2026-11-24');base.mkdir(exist_ok=True)
    config=json.loads(Path('data/evaluation/authored-cases-2026-11-24.json').read_text())
    selected=[r for r in config['cases'] if r['category']=='present'];wanted={r['target_id'] for r in selected}
    for kind in ['plot-summaries','subtitle-fragments','subtitle-sentences']:
        count=0
        with (base/(kind+'-selected.jsonl')).open('w') as out:
            for row in read_rows('artifacts/shortstamer-corpus-v1-2026-11-24/'+kind+'.jsonl.gz'):
                if row['target_id'] in wanted:
                    out.write(json.dumps(row,ensure_ascii=False)+'\n');count+=1
        print(kind,count,flush=True)
    splits={}
    for cases in [[r for r in selected if not r.get('series_imdb_id')],
                  [r for r in selected if r.get('series_imdb_id')],
                  [r for r in config['cases'] if r['category']=='absent'],
                  [r for r in config['cases'] if r['category']=='underspecified']]:
        splits.update(assign(cases,len(cases)//2))
    (base/'case-splits.json').write_text(json.dumps(splits,ensure_ascii=False,indent=2)+'\n')
