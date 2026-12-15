'use strict';

// All state (including images, transcripts and ranking) belongs to one Short.
const ShortsLookup = (() => {
  const clean = s => typeof s === 'string' ? s.replace(/<[^<>]*>/g, ' ').replace(/\s+/g,' ').trim() : '';
  const imdb = /^tt\d{7,12}$/;
  function candidates(data, cmu = false, query = '', newDialogue = false) {
    const seen = new Set(), list = [];
    let i = 0;
    for (const hit of data?.hits || []) {
      if (!hit || typeof hit !== 'object') continue;
      const series = clean(hit.series_title);
      const title = series || clean(hit.title);
      if (!title) continue;
      const year = !series && /^\d{4}$/.test(hit.year) ? String(hit.year) : '';
      const seriesId = imdb.test(hit.series_imdb_id) ? hit.series_imdb_id : '';
      const id = seriesId || clean(hit.target_id);
      const ref = clean(hit.imdb_url).match(/^https:\/\/(?:www\.)?imdb\.com\/title\/(tt\d{7,12})\/?$/i);
      const external = series ? seriesId : ref?.[1] || (imdb.test(id) ? id : '');
      const name = ShortsRanking.norm(title) + (series ? '#tv' : '#' + year);
      const key = external || (series ? '' : id) || name;
      if (seen.has(key)) continue;
      seen.add(key);
      const wiki = cmu && /^wiki:[1-9]\d{0,9}$/.test(id);
      const photo = seriesId || (hit.thumbnail || hit.preview ? id : '');
      const tvmaze = /^https:\/\/www\.tvmaze\.com\/episodes\/\d+\/[a-z0-9_-]+$/i.test(hit.source_url) ?
        hit.source_url : '';
      const hypothesis = Boolean(tvmaze && hit.episode_evidence?.specific === true);
      const tentative = !i && hit.dialogue?.possible_episode === true && !hit.dialogue.source_ambiguous;
      const episode = Boolean(series && hit.target_scope === 'episode' &&
        (hit.dialogue?.verified === true || hypothesis || tentative) &&
        Number.isSafeInteger(hit.season) && hit.season >= 0 && hit.season < 1000 &&
        Number.isSafeInteger(hit.episode) && hit.episode > 0 && hit.episode < 100000);
      const number = (tentative ? 'Возможно · ' : '') + 'Сезон ' + hit.season + ' · Серия ' + hit.episode;
      const kind = hit.franchise ? 'Франшиза' : episode ? number :
        series || hit.target_scope === 'series' ? 'Сериал' : hit.target_scope === 'tv_article' ? 'Телевидение' :
        hit.target_scope === 'article' ? '' : hit.target_scope === 'movie' || wiki ? 'Фильм' : '';
      const linkId = episode && imdb.test(hit.target_id) ? hit.target_id : external;
      list.push({key, name, title, year, showId:seriesId, meta:[year, kind].filter(Boolean).join('  ·  '),
        photo, cmu, ...ShortsRanking.weigh(hit,i++,data,cmu,query,newDialogue),
        url:(hypothesis && tvmaze) || (linkId ? 'https://www.imdb.com/title/' + linkId + '/' :
          wiki ? 'https://en.wikipedia.org/?curid=' + id.slice(5) :
          'https://www.imdb.com/find/?s=tt&q=' + encodeURIComponent(title)),
        link:hypothesis ? 'TVmaze ↗' : linkId ? 'Открыть в IMDb ↗' : wiki ? 'Википедия ↗' : 'Найти в IMDb ↗'});
      if (list.length === 3) break;
    }
    return list;
  }

  // The gallery uses playback positions. Never substitute wall-clock time or
  // stitch together a rewind, a loop and the tail of the previous playback.
  function timeline() {
    const buffer = [];
    return media => {
      const positions = media.positions;
      if (!positions?.length || positions.length !== media.frames.length ||
          !positions.every(t => Number.isSafeInteger(t) && t >= 0)) {
        buffer.length = 0;
        return {frames:media.frames,times:media.times};
      }
      for (let i=0; i<positions.length; ++i) {
        const t = positions[i], last = buffer.at(-1);
        if (last && (t <= last.t || t-last.t > 4500)) buffer.length = 0;
        buffer.push({t,frame:media.frames[i]});
        while (buffer.length > 9 || t - buffer[0].t > 12000) buffer.shift();
      }
      if (buffer.length < 3) return {frames:media.frames};
      return {frames:buffer.map(r => r.frame), times:buffer.map(r => r.t - buffer[0].t)};
    };
  }

  async function open(clip, signal) {
    function check(round) {
      const now = ShortsCapture.current();
      if (signal.aborted || round?.aborted || now?.key !== clip.key || now.video !== clip.video ||
          now.source !== clip.source || now.scope !== clip.scope)
        throw new DOMException('Short changed', 'AbortError');
    }
    async function send(cmu, message, round) {
      check(round);
      let reply;
      try {
        reply = await chrome.runtime.sendMessage({videoKey:clip.key, ...(cmu ? {catalog:'cmu'} : {}), ...message});
      } catch { /* A worker can be unavailable during an extension update. */ }
      check(round);
      return reply?.error ? null : reply;
    }
    const hosts = (await Promise.all([false,true].map(async cmu => {
      const status = await send(cmu,{type:'health'});
      if (status?.status !== 'ok' || (cmu && status.corpus_mode !== 'cmu')) return null;
      return {cmu, audio:status.audio === true, images:status.local_clip === true,
        gallery:cmu && status.reference_movies !== 0, cascade:cmu && status.retrieval_version === 4};
    }))).filter(Boolean);
    const audio = hosts.find(h => h.audio);
    const service = {audio:Boolean(audio), local_clip:hosts.some(h => h.images), continuous:true};
    const names = new Map(), ids = new Map();
    let ranking = ShortsRanking.create();
    let lastContext = '', weak = false, retries = 0;
    let sequence = timeline(), revision = 0;
    let dialogue = '', lastInput = '', lastNamed = '';
    function nameHits(description) {
      return typeof ShortsTitles === 'undefined' ? [] : candidates({hits:ShortsTitles.match(description)});
    }
    function rank(items, more = false) {
      // Prefer a stable identity across catalogs, years and language variants.
      for (const item of items) {
        const id = item.key;
        const key = ids.get(id) || names.get(item.name) || id;
        ids.set(id,key);
        names.set(item.name,key);
        item.key = key;
      }
      const ordered = ranking.update(items);
      return ordered.length ? {items:ordered,photo,more:more && !ordered[0].proof} : {error:'none'};
    }
    function suggest(description) {
      check();
      const names = nameHits(description);
      const signature = names.map(item => item.key).join('|');
      if (signature === lastNamed) return null;
      lastNamed = signature;
      ++revision;
      return names.length ? rank(names) : null;
    }
    async function photo(targetId, cmu = false) {
      if (!hosts.some(h => h.cmu === cmu)) return '';
      const reply = await send(cmu,{type:'preview',targetId});
      const src = reply?.dataUrl;
      return typeof src === 'string' && src.length <= 350000 && /^data:image\/jpeg;base64,\/9j\/[a-zA-Z0-9+/]+=*$/.test(src) ? src : '';
    }

    async function analyze(media, description = {}, round) {
      check(round);
      const start = revision;
      const named = nameHits(description);
      if (!hosts.length) return named.length ? rank(named) : {error:'offline'};
      let speech = '';
      if (media.audio && audio) {
        const response = await send(audio.cmu,{type:'transcribe',localConsent:true,audio:media.audio},round);
        speech = clean(response?.text);
        media.audio = '';
      }
      const cc = clean(media.text);
      const line = speech && cc && !speech.toLowerCase().includes(cc.toLowerCase()) ?
        speech + ' ' + cc : speech || cc;
      if (start !== revision) return {unchanged:true};
      if (line) dialogue = ShortsCapture.merge(dialogue,line).slice(-500).trim();
      const blurb = clean(description.text || description.title).slice(0,399);
      const text = [blurb,dialogue].filter(Boolean).join(' ');
      // Each live round already gathers 2–3 seconds. A weak top ten can spend
      // an extra retrieval pass only when genuinely new words have arrived.
      const words = value => new Set(ShortsRanking.norm(value).split(' ').filter(w => w.length >= 3));
      const previous = words(lastContext);
      const fresh = [...words(dialogue)].filter(w => !previous.has(w));
      const changed = fresh.length >= 2 || fresh.some(w => w.length >= 8);
      const newDialogue = Boolean(lastInput) && changed;
      const refine = weak && retries < 3 && changed;
      const frames = media.frames || [];
      if (!text && !frames.length) return named.length ? rank(named) : {error:'empty'};
      const timed = frames.length && hosts.some(h => h.gallery && h.images) ? sequence(media) : null;
      const signature = JSON.stringify([text,frames]);
      if (signature === lastInput) return {unchanged:true};
      const source = speech ? 'speech' : dialogue ? 'caption' : 'description';
      const results = await Promise.all(hosts.map(async host => {
        const {cmu,images} = host;
        const request = {type:'search', source:text ? source : 'video', text};
        if (host.cascade && dialogue) {
          request.dialogue = dialogue;
          if (named.length === 1 && named[0].showId) request.seriesId = named[0].showId;
          if (refine) request.refine = true;
        }
        if (!images || !frames.length) {
          if (!text) return null;
          return send(cmu, request,round);
        }
        const combined = {...request,localFrames:frames,localConsent:true};
        if (cmu && timed?.times) {
          combined.source = 'video';
          combined.frameTimesMs = timed.times;
          combined.localFrames = timed.frames;
        }
        const response = await send(cmu,combined,round);
        return response || (text ? send(cmu,request,round) : null);
      }));
      check(round);
      if (start !== revision) return {unchanged:true};
      if (!results.some(r => Array.isArray(r?.hits))) return named.length ? rank(named) : {error:'search'};
      lastInput = signature;
      const items = [...named];
      results.forEach((data,i) => {
        if (!Array.isArray(data?.hits)) return;
        const cmu = hosts[i].cmu;
        if (hosts[i].cascade) {
          if (refine) ++retries;
          lastContext = dialogue;
          weak = data.retrieval?.needs_more === true || !data.hits.length;
        }
        items.push(...candidates(data,cmu,text,newDialogue));
        if (!cmu) for (const {hit,score} of ShortsRanking.hints(data.hits[0])) {
          const [item] = candidates({hits:[hit]});
          if (item) items.push({...item,score});
        }
      });
      return rank(items,weak);
    }
    function rewind() {
      ++revision;
      sequence = timeline();
      ranking = ShortsRanking.create();
      names.clear();
      ids.clear();
      dialogue = lastInput = lastContext = lastNamed = '';
      weak = false;
      retries = 0;
    }
    return {online:hosts.length > 0, service, suggest, analyze, rewind};
  }
  return {open, candidates, timeline};
})();
