'use strict';

// This runs in the extension's isolated world. Only collect() touches the media,
// after the UI has handled a trusted click and checked the local capabilities.
const ShortsCapture = (() => {
  const reels = 'ytd-reel-video-renderer, ytm-reel-video-renderer, ytd-reel-video-renderer-view-model';
  const skip = '.ad-showing, .ad-interrupting, ytd-ad-slot-renderer, ytd-miniplayer, .ytp-player-minimized';
  const words = /[\p{L}\p{N}]+/gu;

  function visibleArea(element) {
    const {visibility, display, opacity} = getComputedStyle(element);
    if (display === 'none' || visibility !== 'visible' || opacity === '0' ||
        element.checkVisibility?.({checkOpacity:true, checkVisibilityCSS:true}) === false) return 0;
    const r = element.getBoundingClientRect();
    return Math.max(0, Math.min(innerWidth, r.right) - Math.max(0, r.left)) *
      Math.max(0, Math.min(innerHeight, r.bottom) - Math.max(0, r.top));
  }

  function current() {
    if (window !== window.top || location.protocol !== 'https:' ||
        !/^(?:www\.|m\.)?youtube\.com$/.test(location.hostname) ||
        document.visibilityState !== 'visible' || !document.hasFocus()) return null;
    const id = location.pathname.match(/^\/shorts\/([\w-]{1,95})\/?$/)?.[1];
    if (!id) return null;
    let best = null, score = 0;
    for (const video of document.querySelectorAll('video')) {
      if (video.mediaKeys || video.closest(skip) || video.ended || video.seeking ||
          video.readyState < 2 || !video.videoWidth || !video.videoHeight) continue;
      const source = video.srcObject || video.currentSrc || video.src;
      const scope = video.closest(reels) || video.closest('#shorts-player, ytd-shorts, ytm-shorts, .html5-video-player');
      if (!scope || !source) continue;
      const owner = scope.getAttribute('video-id') || scope.getAttribute('data-video-id');
      if (owner && owner !== id) continue;
      const area = visibleArea(video);
      const {width, height} = video.getBoundingClientRect();
      if (area < 3000 || area < width * height / 2) continue;
      const rank = area * (scope.matches('[is-active], [active]') ? 2 : 1) * (video.paused ? 1 : 1.5);
      if (rank > score) {
        best = {key:'youtube:' + id, video, scope, source};
        score = rank;
      }
    }
    return best;
  }

  function captions({scope, video}) {
    const player = video.closest('.html5-video-player') || scope;
    const segments = Array.from(player.querySelectorAll('.ytp-caption-segment'))
      .filter(visibleArea).map(el => el.innerText);
    // Only the showing track represents onscreen captions. Hidden tracks can
    // contain a second language or a transcript the viewer never enabled.
    const track = !segments.length && Array.from(video.textTracks || []).find(t =>
      t.mode === 'showing' && (t.kind === 'captions' || t.kind === 'subtitles') && t.activeCues?.length);
    if (track) for (const cue of track.activeCues) segments.push(cue.text);
    return segments.join(' ').replace(/<[^<>]*>/g, ' ').replace(/\s+/gu, ' ').trim().slice(-900);
  }

  // A single, consented search owns at most one CC change. Never pick controls
  // from the feed, auto-advance, open player menus or override a manual toggle.
  function enableCaptions(clip, signal) {
    const {video, scope, source} = clip;
    let timer, attempts = 0, restore;
    const player = video.closest('.html5-video-player') || scope;
    const sameSource = () => (video.srcObject || video.currentSrc || video.src) === source;
    function close() {
      clearTimeout(timer);
      try { restore?.(); } catch { /* The player may already be detached. */ }
      restore = null;
    }
    function tryOnce() {
      const now = current();
      if (signal.aborted || now?.key !== clip.key || now.video !== video ||
          now.scope !== scope || !sameSource()) return;
      const tracks = Array.from(video.textTracks || []).filter(t => ['captions','subtitles'].includes(t.kind));
      if (tracks.some(t => t.mode === 'showing') || captions(clip)) return;
      const button = player.querySelector?.('.ytp-subtitles-button[aria-pressed]');
      if (button?.getAttribute('aria-pressed') === 'true') return;
      if (button && !button.disabled && button.getAttribute('aria-disabled') !== 'true' &&
          button.getAttribute('aria-pressed') === 'false' && player.contains(video) &&
          player.querySelectorAll('video').length === 1) {
        let manual = false;
        const changed = () => { manual = true; };
        button.click();
        button.addEventListener('click',changed);
        restore = () => {
          button.removeEventListener('click',changed);
          if (!manual && sameSource() && button.isConnected && player.contains(button) &&
              player.contains(video) && button.getAttribute('aria-pressed') === 'true') button.click();
        };
        return;
      }
      const track = tracks.find(t => /^ru\b/i.test(t.language)) || tracks[0];
      if (track) {
        const previous = track.mode;
        track.mode = 'showing';
        let manual = false;
        const changed = () => { if (track.mode !== 'showing') manual = true; };
        video.textTracks.addEventListener?.('change',changed);
        restore = () => {
          video.textTracks.removeEventListener?.('change',changed);
          if (!manual && track.mode === 'showing' && sameSource() && Array.from(video.textTracks).includes(track))
            track.mode = previous;
        };
        return;
      }
      if (++attempts < 12) timer = setTimeout(attempt, 350);
    }
    function attempt() {
      try { tryOnce(); } catch { close(); } // Captions are optional. Keep the ASR fallback available.
    }
    if (signal.aborted) return;
    signal.addEventListener('abort',close,{once:true});
    attempt();
    return close;
  }

  function merge(previous, line) {
    if (!line || previous === line || previous.endsWith(' ' + line)) return previous;
    if (!previous || line.startsWith(previous)) return line;
    // Rolling subtitles repeat the last words of one line on the next.
    const before = previous.split(' '), after = line.split(' ');
    const key = text => text.toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
    const tail = before.map(key), head = after.map(key);
    for (let n = Math.min(before.length, after.length); n > 0; --n) {
      if (tail.slice(-n).every((word, i) => word === head[i])) {
        before.length -= n;
        break;
      }
    }
    return [...before, ...after].join(' ').slice(-900);
  }

  function picture(video) {
    const canvas = document.createElement('canvas');
    const scale = Math.min(1, 512 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    try {
      canvas.getContext('2d', {alpha:false}).drawImage(video, 0, 0, canvas.width, canvas.height);
      const value = canvas.toDataURL('image/jpeg', 0.81);
      const prefix = 'data:image/jpeg;base64,';
      if (value.startsWith(prefix + '/9j/') && value.length - prefix.length <= 180 * 1024 * 4 / 3) {
        return value.slice(prefix.length);
      }
    } catch { /* Cross-origin video can still have readable captions. */ }
    finally { canvas.width = canvas.height = 0; }
    return '';
  }

  async function encode(parts) {
    const blob = new Blob(parts, {type:'audio/webm'});
    if (!blob.size || blob.size > 1024 * 1024) return '';
    const bytes = new Uint8Array(await blob.arrayBuffer());
    if (bytes[0] !== 0x1a || bytes[1] !== 0x45 || bytes[2] !== 0xdf || bytes[3] !== 0xa3) return '';
    let raw = '';
    for (let i = 0; i < bytes.length; i += 8192) raw += String.fromCharCode(...bytes.subarray(i, i + 8192));
    return btoa(raw);
  }

  function record(video) {
    let tracks = [], recorder, done;
    const parts = [];
    const result = new Promise(resolve => { done = resolve; });
    function release() {
      for (const track of tracks) track.stop();
      tracks = [];
    }
    function stop() {
      if (recorder && recorder.state !== 'inactive') {
        try { recorder.stop(); } catch { done(''); }
      }
      release();
      return result;
    }
    function cancel() {
      if (recorder) recorder.ondataavailable = recorder.onstop = recorder.onerror = null;
      parts.length = 0;
      done('');
      stop();
    }
    try {
      if (!video.captureStream || typeof MediaRecorder !== 'function') return null;
      const mimeType = ['audio/webm;codecs=opus', 'audio/webm'].find(t => MediaRecorder.isTypeSupported(t));
      if (!mimeType) return null;
      // captureStream() can return the very tracks owned by a MediaStream
      // player. Stopping those would freeze playback. Only own a fresh clone.
      const source = video.srcObject;
      const stream = source || video.captureStream();
      tracks = source ? [] : stream.getTracks();
      const input = stream.getAudioTracks().find(track => track.readyState === 'live');
      const audio = source ? input?.clone() : input;
      if (!audio) { release(); return null; }
      for (const track of tracks) if (track !== audio) track.stop();
      tracks = [audio];
      recorder = new MediaRecorder(new MediaStream([audio]), {mimeType, audioBitsPerSecond:64000});
      recorder.ondataavailable = event => { if (event.data.size) parts.push(event.data); };
      recorder.onerror = cancel;
      recorder.onstop = () => {
        release();
        encode(parts).then(done, () => done(''));
        parts.length = 0;
      };
      recorder.start();
      return {stop, cancel};
    } catch { cancel(); return null; }
  }

  function collect(clip, {audio, local_clip, corpus_mode, continuous}, signal) {
    return new Promise((resolve, reject) => {
      const start = Date.now(), frames = [], positions = [];
      let text = '', lastLine = '', recording, timer, deadline, finished = false;
      let images = local_clip === true, samples = 0;
      function valid() {
        const active = current();
        return !signal?.aborted && active && active.key === clip?.key && active.video === clip.video &&
          active.source === clip.source && active.scope === clip.scope;
      }
      function abort() { finish(null); }
      function finish(sound = '') {
        if (finished) return;
        finished = true;
        clearTimeout(timer);
        clearTimeout(deadline);
        signal?.removeEventListener('abort', abort);
        recording?.cancel();
        if (sound === null || !valid()) {
          reject(new DOMException('Short changed or capture cancelled', 'AbortError'));
        } else {
          const times = positions.map(t => t - positions[0]);
          const timed = times.length >= 3 && times.every((t,i) => Number.isSafeInteger(t) &&
            t >= 0 && t <= 12000 && (!i || t > times[i-1]));
          resolve({frames, text, audio:sound, positions, times:timed ? times : undefined});
        }
      }
      function sample(initial = false) {
        if (finished) return;
        if (!valid()) return abort();
        const elapsed = Date.now() - start;
        const line = captions(clip);
        if (line && line !== lastLine) {
          text = merge(text, line);
          lastLine = line;
        }
        if (images && samples < 3 && elapsed >= samples * (recording && corpus_mode !== 'cmu' && !continuous ? 2000 : 1000)) {
          const frame = picture(clip.video);
          ++samples;
          if (!frame) images = false;
          else if (!frames.includes(frame)) {
            positions.push(Math.round(clip.video.currentTime * 1000));
            frames.push(frame);
          }
        }
        // Enough dialogue for a direct text query. Discard any audio already
        // collected and never wait for the rest of the allotted six seconds.
        const enough = text.length >= 40 && (text.match(words) || []).length >= 8;
        if (enough) {
          recording?.cancel();
          recording = null;
          if (!continuous || !images || samples >= 3) return finish();
        }
        if (initial && !enough && !clip.video.paused && audio === true) recording = record(clip.video);
        if (clip.video.paused || elapsed >= (recording ? (continuous ? 2800 : 5600) : 2200)) {
          if (recording) recording.stop().then(finish);
          else finish();
          return;
        }
        timer = setTimeout(sample, 200);
      }
      signal?.addEventListener('abort', abort, {once:true});
      // Bound the entire request, including a stalled MediaRecorder.onstop.
      deadline = setTimeout(finish, 6000);
      sample(true);
    });
  }

  return {current, collect, enableCaptions, captions, merge};
})();
