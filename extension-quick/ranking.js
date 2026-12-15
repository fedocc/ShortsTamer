'use strict';

// Ranking points are relative evidence, never percentages. Do not compare
// embedding distances, BM25 scores or classifier logits across the two servers.
const ShortsRanking = (() => {
  const norm = s => String(s || '').toLowerCase().replace(/ё/g,'е').replace(/[^\p{L}\d]+/gu,' ').trim();
  function overlap(query, passage) {
    const words = new Set(norm(query).split(' ').filter(w => w.length > 3));
    if (words.size < 3) return 0;
    const target = new Set(norm(passage).split(' '));
    let n = 0;
    for (const w of words) if (target.has(w)) n++;
    return n / words.size;
  }

  function weigh(hit, i, data, cmu, query) {
    const via = Array.isArray(hit.via) ? hit.via : [];
    const sequence = cmu && !i && data.local_visual?.verified === true &&
      data.local_visual.support >= 3 && via.includes('reference');
    if (sequence) return {score:155, proof:3, reason:'Совпала сцена'};
    if (hit.near_duplicate || hit.poster_copy) return {score:123, proof:2, reason:'Совпал кадр'};
    if (hit.explicit) return {score:109 - 6*i, proof:1, reason:'В описании ролика'};
    const text = query && (!via.length || via.includes('text'));
    const together = text && via.includes('clip');
    let score = cmu ? 19 : 23;
    if (text) {
      const match = overlap(query, hit.text);
      score = (cmu ? 46 : 33) + 35 * match;
      if (!cmu && hit.series_title && match > .45) score += 12;
      if (together) score += 9;
      if (!i && data.local_visual?.same_leader) score += 14;
    }
    // The trailer matcher also checks the margin against the next film,
    // unlike a still retrieved just by similarity to a single image.
    if (hit.reference) score = Math.max(score, 41);
    if (cmu && via.includes('reference')) score = Math.max(score, 72);
    return {score:score * [1,.75,.56][Math.min(2,i)], proof:0, anchor:cmu && via.includes('reference'),
      reason:together ? 'По сцене и тексту' : 'Возможное совпадение'};
  }

  function hints(lead) {
    const out = [];
    if (!lead || lead.near_duplicate) return out;
    for (const name of ['movie_check','movie_pair','series_check','scene_check','title_check']) {
      const check = lead[name];
      if (!check?.hint) continue;
      const printed = check.key && (lead.printed_title === check.key || lead.series_strip === check.key);
      if (printed || check.clear || check.strong || check.poster || (check.named && check.supported))
        out.push({hit:check.hint, score:printed ? 91 : check.clear || check.strong ? 69 : 55});
    }
    if (lead.title_hint && (lead.title_still_agree || lead.title_plot_agree ||
        (lead.title_vote && lead.title_check?.key === lead.title_vote))) {
      out.push({hit:lead.title_hint, score:63});
    }
    return out;
  }

  function create() {
    const history = new Map();
    let order = [], changed = 0, leaderSince = 0, challenger = '', streak = 0;
    function update(batch, now = Date.now()) {
      // Max-pool duplicates from episodes, one description and repeated hints.
      // Only a second independent catalog is allowed a corroboration bonus.
      const current = new Map();
      for (const item of batch) {
        const previous = current.get(item.key);
        const best = previous && previous.score >= item.score ? previous : item;
        const both = previous && (previous.both || (previous.cmu !== item.cmu && !previous.proof && !item.proof));
        current.set(item.key,{...best,both});
      }
      if (!current.size) return order.filter(k => history.has(k)).map(k => history.get(k).item);
      for (const [k,row] of history) {
        if (row.item.proof === 1 && !current.get(k)?.proof) history.delete(k);
        else if (row.item.proof < 2) {
          row.score *= .54;
          // A good trailer match can disappear during a cut to a generic scene.
          // Retain a decaying floor, without treating it as verification.
          row.floor *= .86;
        }
      }
      for (const [k,item] of current) {
        const prev = history.get(k);
        if (prev && prev.item.proof > item.proof) continue;
        const score = item.score + (item.both ? 12 : 0);
        // No accumulation from a static title or a looped reference frame.
        const floor = Math.max(prev?.floor || 0, item.anchor ? score * .85 : 0);
        history.set(k,{item,floor,score:item.proof ? score : score * .55 + (prev?.score || 0)});
      }
      const value = k => Math.max(history.get(k)?.score || 0,history.get(k)?.floor || 0);
      const priority = k => value(k) + (order.includes(k) ? 4 - order.indexOf(k) : 0);
      const sorted = [...history.keys()].sort((a,b) => priority(b) - priority(a));
      const first = order[0], candidate = sorted[0];
      let leader = first;
      if (!history.has(first)) leader = candidate;
      else if (candidate !== first && value(candidate) > value(first) + 6) {
        streak = candidate === challenger ? streak + 1 : 1;
        challenger = candidate;
        const proof = history.get(candidate).item.proof;
        if (proof > history.get(first).item.proof || (streak >= 2 && now - leaderSince >= 4500))
          leader = candidate;
      } else {
        challenger = '';
        streak = 0;
      }
      const switched = leader !== first;
      if (switched || now - changed >= 4500 || order.length < 3 || order.some(k => !history.has(k))) {
        // Keep runner-up cards in the same slot if their scores are close.
        const next = [leader];
        for (let i=1; i<3; ++i) {
          const best = sorted.find(k => !next.includes(k));
          if (!best) break;
          const old = order[i];
          next.push(history.has(old) && !next.includes(old) && value(old)+6 >= value(best) ? old : best);
        }
        if (next.join('|') !== order.join('|')) changed = now;
        order = next;
        if (switched) { challenger = ''; streak = 0; leaderSince = now; }
      }
      for (const k of sorted.slice(12)) if (!order.includes(k)) history.delete(k);
      return order.filter(k => history.has(k)).map(k => history.get(k).item);
    }
    return {update};
  }
  return {create, weigh, hints, norm};
})();
