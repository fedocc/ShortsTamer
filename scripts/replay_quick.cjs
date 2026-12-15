'use strict';
// Replay two successive caption observations through the actual extension
// ranking and a local V4 service. No network video, titles, frames or ASR.
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');

const source = name => readFileSync(join(__dirname,'..','extension-quick',name+'.js'),'utf8');
const clip = {key:'youtube:fixture',video:{},scope:{},source:'fixture'};
const capture = runInNewContext(source('capture')+'\nShortsCapture;');

async function run(path, flags) {
  const unknown = flags.filter(option => !['--no-focus','--public'].includes(option));
  if (!path || unknown.length) throw Error('Use replay_quick.cjs FILE [--no-focus] [--public]');
  const allowFocus = !flags.includes('--no-focus');
  const cases = readFileSync(path,'utf8').trim().split('\n').map(line=>JSON.parse(line));
  const service = flags.includes('--public') ? 'http://127.0.0.1:7358' : 'http://127.0.0.1:7344';
  const health = await (await fetch(service+'/health',{redirect:'error'})).json();
  if (health.retrieval_version!==4) throw Error('Start the V4 server on '+service);
  if (flags.includes('--public') && (health.dialogue_windows || health.episode_count))
    throw Error('Use an article-only server for the public comparison');
  const observations=[];
  let now=0;
  const runtime = {sendMessage:async message => {
    if (!message.catalog) return {error:true};
    if (message.type==='health') return health;
    const {source,text,dialogue}=message;
    const refine = allowFocus ? message.refine : undefined;
    const result = await fetch(service+'/search',{redirect:'error',method:'POST',
      headers:{'X-ShortsTamer':'1','Content-Type':'application/json'},
      body:JSON.stringify({source,text,dialogue,refine})});
    if (!result.ok) throw Error('Search failed: '+result.status);
    const data=await result.json();
    observations.push({review:data.hits[0]?.dialogue?.source_ambiguous===true,
      refine:!!refine, extra:data.retrieval.passes===2, exact:data.hits[0]?.target_id,
      identified:data.hits[0]?.target_scope==='episode' && Boolean(data.hits[0].episode),
      first:data.hits[0]?.series_imdb_id || data.hits[0]?.target_id});
    return data;
  }};
  const lookup = runInNewContext(source('ranking')+'\n'+source('lookup')+'\nShortsLookup;',
    {chrome:{runtime},ShortsCapture:{current:()=>clip,merge:capture.merge},DOMException,Date:{now:()=>now}});
  const report={catalog:health.catalog_count,windows:health.dialogue_windows,ranker:health.dialogue_ranker,groups:{}};
  if (!allowFocus) report.focusDisabled=true;
  for (const [i,row] of cases.entries()) {
    if (!row.target || !row.short || !row.more?.startsWith(row.short))
      throw Error('Expected target and two nested observations at line '+(i+1));
    const totals = report.groups[row.scope] ??= {n:0,short:0,more:0,top3:0,server:0,refine:0,extra:0,
      improved:0,lost:0,confirmed:0,wrongConfirmation:0};
    // The card collapses several episodes to one show. Report explicit numbers separately.
    const correct = [row.group || row.target,...(row.aliases || [])];
    if (row.scope==='episode' && !totals.episodes) totals.episodes={exactInternal:0,shown:0,correct:0};
    const session = await lookup.open(clip,new AbortController().signal);
    observations.length=0;
    now=0;
    const early = await session.analyze({text:row.short});
    now=3000;
    const late = await session.analyze({text:row.more});
    if (early.error || late.error || observations.length!==2) throw Error('Missing results at line '+(i+1));
    const first = correct.includes(early.items[0].key), last = correct.includes(late.items[0].key);
    const proof = late.items[0].proof>=2;
    totals.n++;
    totals.short+=first;
    totals.more+=last;
    totals.top3+=late.items.some(item=>correct.includes(item.key));
    totals.server+=correct.includes(observations[1].first);
    const numbered = late.items[0].meta.includes('Серия ');
    if (numbered && !totals.episodes && row.scope==='movie')
      totals.unexpectedEpisode=(totals.unexpectedEpisode || 0)+1;
    if (totals.episodes) {
      totals.episodes.exactInternal+=observations[1].exact===row.target;
      if (numbered && late.items[0].meta.startsWith('Возможно'))
        totals.episodes.tentative=(totals.episodes.tentative || 0)+1;
      totals.episodes.shown+=numbered;
      totals.episodes.correct+=numbered && late.items[0].url==='https://www.imdb.com/title/'+row.target+'/';
    }
    totals.refine+=observations[1].refine;
    totals.extra+=observations[1].extra;
    if (observations[1].review) totals.ambiguousSource=(totals.ambiguousSource || 0)+1;
    totals.improved+=!first && last;
    totals.lost+=first && !last;
    totals.confirmed+=proof;
    totals.wrongConfirmation+=proof && !last;
  }
  console.log(JSON.stringify(report,null,2));
}

run(process.argv[2],process.argv.slice(3)).catch(error=>{console.error(error.message);process.exitCode=1;});
