"""Collect exact external-ID evidence for disputed plot mappings; no retrieval model."""
import argparse
import json
from pathlib import Path
import urllib.parse

from collect_plot_sources import PublicClient


def collect(args):
    cases=[json.loads(l) for l in args.cases.open()]
    imdb_ids=sorted({r['media_id'] for r in cases})
    episode_ids=sorted({str(r['tvmaze_episode_id']) for r in cases if r.get('tvmaze_episode_id')})
    args.output.mkdir(parents=True,exist_ok=True)
    client=PublicClient(args.output/'cache-wikidata',1.0)
    target=args.output/'external-id-evidence.jsonl'
    with target.open('w') as out:
        for kind,values in [('imdb',imdb_ids),('tvmaze_episode',episode_ids)]:
            for start in range(0,len(values),40):
                batch=values[start:start+40]
                literal=' '.join(json.dumps(v) for v in batch)
                selector=(f'VALUES ?requested {{ {literal} }} ?item wdt:P345 ?requested .' if kind=='imdb'
                          else f'VALUES ?mazeEpisode {{ {literal} }} ?item wdt:P11294 ?mazeEpisode .')
                query='''PREFIX wdt: <http://www.wikidata.org/prop/direct/>
                  PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
                  SELECT ?requested ?item ?claimedImdb ?mazeEpisode ?mazeSeries ?class ?label ?parentImdb WHERE {
                    SELECTOR
                    OPTIONAL { ?item wdt:P345 ?claimedImdb }
                    OPTIONAL { ?item wdt:P11294 ?mazeEpisode }
                    OPTIONAL { ?item wdt:P8600 ?mazeSeries }
                    OPTIONAL { ?item wdt:P31 ?class }
                    OPTIONAL { ?item rdfs:label ?label FILTER(LANG(?label)="en") }
                    OPTIONAL { ?item wdt:P179/wdt:P345 ?parentImdb }
                  }'''.replace('SELECTOR',selector)
                url='https://query.wikidata.org/sparql?'+urllib.parse.urlencode({'query':query,'format':'json'})
                response=client.get(url)
                if response['status']!=200 or 'results' not in response.get('data',{}):
                    raise RuntimeError(f'Incomplete evidence batch: {kind}, {start}, {response.get("error")}')
                out.write(json.dumps({'kind':kind,'requested':batch,'response':response},ensure_ascii=False)+'\n')
                out.flush()
                print(json.dumps({'kind':kind,'done':min(start+40,len(values)),'total':len(values)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=Path,default=Path('data/manifests/plot-mapping-review-2026-11-20.jsonl'))
    p.add_argument('--output',type=Path,default=Path('artifacts/plot-review-2026-11-21'))
    collect(p.parse_args())
