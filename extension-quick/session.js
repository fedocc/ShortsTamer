'use strict';

// One trusted click owns one Short. A foreground change cancels the current
// samples without losing good cards. No click carries over to another URL.
const ShortsSession = (() => {
  function start(clip, controller, publish, fail) {
    const {signal} = controller;
    const {video} = clip;
    let live, opening = false, capturing = false, analyzing = false, pending = null;
    let round = new AbortController();
    let lastTime = -1, nextAt = 0, lastMeta = '', description = {}, failures = 0;
    const sampled = new Set();
    let pausedCaptions = '';

    function valid() {
      if (signal.aborted) return false;
      const active = ShortsCapture.current();
      return active?.key === clip.key && active.video === clip.video &&
        active.source === clip.source && active.scope === clip.scope;
    }
    function suspend() {
      round.abort();
      pending = null;
      round = new AbortController();
    }
    function error(e) {
      if (!signal.aborted && e.name !== 'AbortError') fail('search');
    }
    async function consume() {
      if (analyzing || !pending || !valid()) return;
      analyzing = true;
      const {media, token, position, slot} = pending;
      const meta = lastMeta;
      pending = null;
      try {
        const response = await live.analyze(media,description,token);
        if (!valid() || token.aborted || meta !== lastMeta) return;
        if (response.error === 'search') {
          if (++failures >= 3) fail('search');
          else lastTime = -1;
          return;
        }
        failures = 0;
        if (!response.error && !video.paused && position <= video.currentTime) sampled.add(slot);
        if (!response.unchanged) publish(response);
      } catch (e) { error(e); }
      finally {
        analyzing = false;
        if (pending) consume();
      }
    }
    async function tick() {
      if (signal.aborted || opening) return;
      if (!valid()) {
        if (capturing || analyzing || pending) suspend();
        return;
      }
      try {
        if (!live) {
          opening = true;
          try { live = await ShortsLookup.open(clip,signal); }
          finally { opening = false; }
          if (!valid()) return;
        }
        const updated = ShortsDescription.read(clip);
        const signature = JSON.stringify(updated);
        const changed = signature !== lastMeta && (updated.text || !lastMeta);
        if (changed) {
          description = updated;
          lastMeta = signature;
          const direct = live.suggest(description);
          if (direct) publish(direct);
          else if (!live.online) return fail('offline');
          lastTime = -1;
          sampled.clear();
        }
        if (!live.online || capturing || pending || Date.now() < nextAt) return;
        const position = video.currentTime;
        if (lastTime > position + 1.25) seek();
        const slot = Math.floor(position);
        // A subtitle track can finish loading while playback is paused. Read
        // new visible text once without sampling the same frame repeatedly.
        const captions = video.paused ? ShortsCapture.captions(clip) : '';
        const changedCC = captions && captions !== pausedCaptions;
        if (!changedCC && lastTime >= 0 && (Math.abs(position-lastTime) < .15 ||
            (!video.paused && sampled.has(slot)))) return;
        pausedCaptions = captions;
        const token = round.signal;
        capturing = true;
        lastTime = position;
        nextAt = Date.now() + (video.paused ? 450 : 2900);
        try {
          const media = await ShortsCapture.collect(clip,live.service,token);
          if (!valid() || token.aborted) return;
          if (video.paused) lastTime = video.currentTime;
          pending = {media,token,position,slot};
          consume();
        } finally { capturing = false; }
      } catch (e) {
        if (e.name === 'AbortError') lastTime = -1;
        else error(e);
      }
    }
    const timer = setInterval(tick, 300);
    function seek() {
      suspend();
      live?.rewind();
      nextAt = 0;
      // A seek starts a fresh evidence window. The old dialogue and votes
      // must not be joined to a different moment, including a player loop.
      lastTime = -1;
      sampled.clear();
      pausedCaptions = '';
      failures = 0;
      if (live) publish({restart:true});
    }
    video.addEventListener('seeking',seek);
    signal.addEventListener('abort',() => {
      clearInterval(timer);
      video.removeEventListener('seeking',seek);
      suspend();
    },{once:true});
    tick();
    return {suspend};
  }
  return {start};
})();
