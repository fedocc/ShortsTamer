(() => {
  if (window !== window.top || document.getElementById('shortstamer-panel')) return;

  const youtube = /^(www\.|m\.)?youtube\.com$/.test(location.hostname);
  const instagram = /^(www\.)?instagram\.com$/.test(location.hostname);
  const tiktok = /^(www\.|m\.)?tiktok\.com$/.test(location.hostname);
  if (!youtube && !instagram && !tiktok) return;

  const platform = youtube ? 'youtube' : instagram ? 'instagram' : 'tiktok';
  const shortScope = 'ytd-reel-video-renderer, ytm-reel-video-renderer, ytd-shorts, ytm-shorts';
  const tiktokScope = '[data-e2e="recommend-list-item-container"], [data-e2e="feed-video"], [data-e2e="browse-video"], [data-e2e="video-detail"], article';
  const unsafeDescription = 'button, a, nav, [role="button"], [aria-label*="comment" i], [aria-label*="комментар" i], [data-testid*="comment" i], [data-e2e*="comment" i], ytd-comments, ytd-comment-thread-renderer';
  const mediaIds = new WeakMap();
  let serial = 0;
  let state = null;
  let announced;
  let hiddenForCapture = null;

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text) element.textContent = text;
    return element;
  }

  const panel = node('aside');
  panel.id = 'shortstamer-panel';
  panel.setAttribute('aria-label', 'ShortsTamer');
  panel.hidden = true;
  const body = node('div', 'st-body');
  const heading = node('header', 'st-heading');
  const close = node('button', 'st-close', '×');
  close.type = 'button';
  close.setAttribute('aria-label', 'Свернуть ShortsTamer');
  heading.append(node('strong', '', 'ShortsTamer'), close);
  const status = node('p', 'st-status');
  status.setAttribute('role', 'status');
  const result = node('div', 'st-result');
  const manual = node('details', 'st-manual');
  const form = node('form');
  const input = node('textarea');
  input.placeholder = 'Реплика или пересказ';
  input.setAttribute('aria-label', input.placeholder);
  input.rows = 2;
  input.maxLength = 900;
  input.required = true;
  const submit = node('button', 'st-submit', 'Найти');
  submit.type = 'submit';
  form.append(input, submit);
  manual.append(node('summary', '', 'Ввести текст'), form);
  const toggle = node('button', 'st-toggle', 'ShortsTamer');
  toggle.type = 'button';
  toggle.hidden = true;
  const frames = node('button', 'st-frames', 'Проверить кадры в Google Vision');
  frames.type = 'button';
  frames.hidden = true;
  frames.addEventListener('click', async event => {
    const clip = reconcile();
    if (!event.isTrusted || !clip || !clip.video || frames.disabled) return;
    if (!window.confirm('Отправить до двух кадров этого ролика в Google Vision через локальный сервер?')) return;
    if (reconcile() !== clip) return;
    frames.disabled = true;
    try {
      await chrome.runtime.sendMessage({type:'inspect', videoKey:clip.key});
    } catch {
      if (state === clip) { clip.visualStatus = 'error'; render(); }
    } finally {
      if (state === clip) frames.disabled = false;
    }
  });
  body.append(heading, status, result, manual, frames);
  panel.append(body, toggle);
  document.documentElement.append(panel);

  function collapse(value) {
    body.hidden = value;
    toggle.hidden = !value;
  }

  close.addEventListener('click', () => {
    collapse(true);
    toggle.focus();
  });
  toggle.addEventListener('click', () => {
    collapse(false);
    close.focus();
  });
  form.addEventListener('submit', event => {
    event.preventDefault();
    const clip = reconcile();
    const text = clean(input.value);
    if (!clip || !text) return;
    clip.manual = true;
    search(clip, text, 'manual');
  });

  function routeId(path) {
    if (youtube) return path.match(/^\/shorts\/([\w-]+)\/?$/)?.[1];
    if (instagram) return path.match(/^\/reels?\/([\w-]+)\/?$/)?.[1];
    return path.match(/^\/(?:@[^/]+\/)?video\/(\d+)\/?$/)?.[1];
  }

  function viewportRect(box) {
    const x = Math.max(box.left, 0);
    const y = Math.max(box.top, 0);
    const width = Math.min(box.right, innerWidth) - x;
    const height = Math.min(box.bottom, innerHeight) - y;
    return width > 0 && height > 0 ? {x, y, width, height} : null;
  }

  function visibleArea(element) {
    const {visibility, display, opacity} = getComputedStyle(element);
    if (display === 'none' || visibility !== 'visible' || opacity === '0') return 0;
    const area = viewportRect(element.getBoundingClientRect());
    return area ? area.width * area.height : 0;
  }

  function feedScope(video) {
    const nearest = video.closest(instagram ? 'article' : tiktokScope);
    const selector = instagram ? 'a[href^="/reel/"], a[href^="/reels/"]' : 'a[href*="/video/"]';
    let scope = video.parentElement;
    for (let ancestor = video.parentElement, depth = 0;
      ancestor && ancestor !== document.body && depth < 9; ancestor = ancestor.parentElement, depth++) {
      if (ancestor.matches('main') || ancestor.querySelectorAll('video').length !== 1) break;
      scope = ancestor;
      const links = Array.from(ancestor.querySelectorAll(selector));
      const ids = new Set(links.filter(link => link.host === location.host && visibleArea(link))
        .map(link => routeId(link.pathname)).filter(Boolean));
      if (ids.size === 1) return {scope: nearest?.contains(ancestor) ? nearest : ancestor, id: ids.values().next().value};
      if (ids.size > 1 || ancestor.matches('article')) break;
    }
    return {scope: nearest || scope};
  }

  function activeVideo() {
    const path = location.pathname;
    const route = routeId(path);
    const feed = instagram ? /^\/reels?\/?$/.test(path) : tiktok && /^\/(?:foryou|following|friends|explore|discover)?\/?$/.test(path);
    if (!route && !feed) return null;
    let best = null;
    let bestScore = 0;
    for (const video of document.querySelectorAll('video')) {
      const scope = youtube ? video.closest(shortScope) : video.parentElement;
      if (!scope) continue;
      const area = visibleArea(video);
      if (area < 3000) continue;
      const active = youtube && scope.matches('[is-active], [active]');
      const playing = !video.paused && !video.ended;
      const score = area * (active ? 2 : 1) * (playing ? 1.5 : 1);
      if (score > bestScore) {
        bestScore = score;
        best = {video, scope};
      }
    }
    if (!best) return route ? {key: `${platform}:${route}`} : null;

    let {video, scope} = best;
    let id = scope.getAttribute('video-id') || scope.getAttribute('data-video-id');
    if (!youtube) ({scope, id} = feedScope(video));
    const source = video.srcObject || video.currentSrc || video.src || '';
    let media = mediaIds.get(video);
    if (!media || media.source !== source) {
      media = {source, serial: ++serial};
      mediaIds.set(video, media);
    }
    if (route && id && route !== id) return {key: `${platform}:${route}`};
    return {key: `${platform}:${route || id || `local:${media.serial}`}`, media, scope, video, identified: Boolean(id)};
  }

  function reconcile() {
    const clip = activeVideo();
    if (state?.key !== clip?.key || state?.media !== clip?.media) {
      const old = state;
      const sameClip = old?.key === clip?.key;
      const blockedMedia = sameClip ? old?.blockedMedia : old?.media || old?.blockedMedia;
      state = clip && {...clip, blockedMedia, readyAt: Date.now() + 700, captions: [], lastText: '', lastSent: 0,
        match: null, hits: [], visualEnabled: sameClip && old?.visualEnabled};
      if (!sameClip) {
        hiddenForCapture = null;
        collapse(false);
        input.value = '';
        manual.open = false;
      }
      panel.hidden = !state || hiddenForCapture === state.key;
      frames.disabled = false;
      if (state) render();
    } else if (clip?.scope && state) {
      state.scope = clip.scope;
      state.identified = clip.identified;
    }

    const key = state?.key || null;
    if (announced !== key) {
      announced = key;
      chrome.runtime.sendMessage({type: 'video', videoKey: key}).catch(() => {});
    }
    return state;
  }

  function clean(value) {
    return String(value || '').replace(/<[^<>]*>/g, ' ').replace(/\s+/g, ' ').trim();
  }

  function hasClue(text) {
    return text.length >= 12 && (text.replace(/[#@]\S+/gu, '').match(/[\p{L}\p{N}]+/gu) || []).length >= 3;
  }

  function captions({scope, video}) {
    const selector = youtube ? '.ytp-caption-segment' : instagram
      ? '[data-testid="reel-subtitles"], [data-testid="video-subtitles"]'
      : '[data-e2e="video-subtitle"], [data-e2e="video-subtitles"], [data-e2e="closed-caption"]';
    const visible = Array.from(scope.querySelectorAll(selector)).filter(visibleArea).map(segment => segment.innerText);
    if (visible.length) return clean([...new Set(visible)].join(' '));
    const tracks = Array.from(video.textTracks || []).filter(track =>
      (track.kind === 'captions' || track.kind === 'subtitles') && track.activeCues?.length &&
      (!track.language || /^(en|ru)(-|$)/i.test(track.language)));
    const track = tracks.find(item => item.mode === 'showing') || tracks[0];
    return clean(Array.from(track?.activeCues || [], cue => cue.text).join(' '));
  }

  function description(scope) {
    if (scope.querySelectorAll('video').length !== 1) return '';
    const selector = youtube ? '#description yt-formatted-string, #description-text, [data-testid="shorts-description"]'
      : instagram ? '[data-testid="post-caption"], [data-testid="reel-caption"], [itemprop="caption"], article h1'
        : '[data-e2e="video-desc"], [data-e2e="browse-video-desc"]';
    for (const element of scope.querySelectorAll(selector)) {
      if (element.closest(unsafeDescription) || element.querySelector(unsafeDescription) || !visibleArea(element)) continue;
      const text = clean(element.innerText).slice(0, 700);
      if (hasClue(text)) return text;
    }
    return '';
  }

  function matchUrl(value) {
    if (typeof value !== 'string') return null;
    const imdb = value.match(/^https:\/\/(?:www\.)?imdb\.com\/title\/(tt\d+)\/?$/i);
    if (imdb) return `https://www.imdb.com/title/${imdb[1].toLowerCase()}/`;
    const kinopoisk = value.match(/^https:\/\/(?:www\.)?kinopoisk\.ru\/(film|series)\/([1-9]\d*)\/?$/i);
    return kinopoisk ? `https://www.kinopoisk.ru/${kinopoisk[1].toLowerCase()}/${kinopoisk[2]}/` : null;
  }

  function titleLink(url, text) {
    const label = node(url ? 'a' : 'span', 'st-title', text);
    if (url) {
      label.href = url;
      label.target = '_blank';
      label.rel = 'noopener noreferrer';
    }
    return label;
  }

  function render() {
    frames.hidden = !state.visualEnabled || !state.video;
    result.replaceChildren();
    const busy = ['capturing', 'processing', 'analyzing', 'searching'].includes(state.visualStatus);
    const hits = state.hits || [];
    const pilot = state.corpusMode === 'pilot' ? 'Пилот · ' : '';
    if (state.pending) {
      status.textContent = 'Ищу совпадение…';
      return;
    }
    const label = state.match ? 'Вероятное совпадение' : hits.length ? 'Недостаточно данных. Возможные варианты'
      : state.searched ? 'Попробуйте добавить деталь сцены.' : 'Жду субтитры или описание.';
    status.textContent = state.error || (busy ? 'Проверяю кадры…' : pilot + label);
    if (state.match && state.match.url !== matchUrl(hits[0]?.imdb_url)) {
      result.append(titleLink(state.match.url, state.match.title + (state.match.year ? ' (' + state.match.year + ')' : '')));
    }
    for (const [i, hit] of hits.entries()) {
      const row = node('div', 'st-hit');
      const name = [...new Set([hit.series_title, hit.title].filter(Boolean).map(clean))].join(' · ');
      const facts = [hit.year, hit.season != null && 'Сезон ' + hit.season, hit.episode != null && 'Серия ' + hit.episode,
        hit.target_scope === 'episode_group' && 'Группа эпизодов',
        hit.record_type === 'subtitle_fragment' ? 'Субтитры' : 'Сюжет'];
      if (hit.record_type === 'subtitle_fragment' && hit.subtitle_interval_ms) {
        const sec = Math.floor(hit.subtitle_interval_ms[0] / 1000);
        facts.push(Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0'));
      }
      row.append(titleLink(matchUrl(hit.imdb_url), (i + 1) + '. ' + (name || clean(hit.target_id))),
        node('div', 'st-meta', facts.filter(Boolean).join(' · ')),
        node('div', 'st-quote', clean(hit.text).slice(0, 360)));
      result.append(row);
    }
    if (state.ms != null) {
      const model = {bm25:'BM25',hybrid:'Гибрид',final:'Гибрид + переранжирование'}[state.ranking];
      result.append(node('div', 'st-meta', (model || 'Поиск') + ' · ' + state.ms.toLocaleString('ru-RU') + ' мс'));
    }
    if (['error', 'unavailable'].includes(state.visualStatus)) {
      result.append(node('div','st-meta','Проверка кадров недоступна.'));
    }
  }

  function applyResult(response) {
    if (response?.stale) return;
    if (!response || response.error) {
      state.hits = [];
      state.ms = state.match = null;
      state.error = 'Поиск недоступен.';
    } else {
      const url = matchUrl(response.match?.url);
      const title = clean(response.match?.title).slice(0, 120);
      state.match = url && title ? {url, title, year: response.match.year} : null;
      state.corpusMode = response.corpus_mode;
      state.hits = Array.isArray(response.hits) ? response.hits.slice(0, 3) : [];
      state.ms = Number.isFinite(response.search_ms) ? response.search_ms : null;
      state.ranking = response.ranking;
      state.visualEnabled = response.visual?.available === true;
      state.error = '';
      state.searched = true;
      state.visualStatus = response.visual?.frames ? 'complete' : state.visualStatus;
    }
    render();
  }

  async function search(clip, text, source) {
    const request = {};
    clip.request = request;
    clip.lastText = text;
    clip.lastSent = Date.now();
    clip.pending = true;
    render();
    let response;
    try {
      response = await chrome.runtime.sendMessage({type: 'search', videoKey: clip.key, text, source});
    } catch {
      response = {error: true};
    }
    if (reconcile() !== clip || clip.request !== request) return;
    clip.pending = false;
    if (response?.error && !clip.manual) {
      clip.lastText = '';
      clip.lastSent = Date.now() + 3000;
    }
    applyResult(response);
  }

  function scan() {
    const clip = reconcile();
    const now = Date.now();
    if (document.visibilityState === 'hidden' || !clip?.video || clip.manual || now < clip.readyAt ||
        (!clip.identified && clip.media === clip.blockedMedia)) return;
    const line = captions(clip).slice(0, 350);
    if (line && !clip.captions.includes(line)) {
      const previous = clip.captions.at(-1);
      if (previous && line.startsWith(previous)) clip.captions.pop();
      clip.captions.push(line);
      if (clip.captions.length > 6) clip.captions.shift();
    }
    if (clip.pending || (clip.lastSent && now - clip.lastSent < 2000)) return;
    const caption = clip.captions.join(' ').slice(-900);
    const useCaption = hasClue(caption);
    const text = useCaption ? caption : now >= clip.readyAt + 1400 ? description(clip.scope) : '';
    if (hasClue(text) && text !== clip.lastText) search(clip, text, useCaption ? 'caption' : 'description');
  }

  function frameRect(clip) {
    const video = clip?.video;
    if (document.visibilityState === 'hidden' || !video || video.paused || video.ended || video.seeking || video.readyState < 2 ||
        !video.videoWidth || !video.videoHeight || !visibleArea(video) || (!clip.identified && clip.media === clip.blockedMedia)) return null;
    const box = video.getBoundingClientRect();
    const style = getComputedStyle(video);
    const edge = name => (parseFloat(style[`border${name}Width`]) || 0) + (parseFloat(style[`padding${name}`]) || 0);
    let left = box.left + edge('Left');
    let top = box.top + edge('Top');
    let width = box.width - edge('Left') - edge('Right');
    let height = box.height - edge('Top') - edge('Bottom');
    if (['contain', 'scale-down', 'none'].includes(style.objectFit)) {
      const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
      const fit = style.objectFit === 'none' ? 1 : style.objectFit === 'scale-down' ? Math.min(scale, 1) : scale;
      const [x = '50%', y = '50%'] = (style.objectPosition || '').split(/\s+/).filter(Boolean);
      const offset = (value, space) => {
        if (value === 'left' || value === 'top') return 0;
        if (value === 'right' || value === 'bottom') return space;
        if (value.endsWith('%')) return space * parseFloat(value) / 100;
        return value.endsWith('px') ? parseFloat(value) : space / 2;
      };
      const imageWidth = video.videoWidth * fit;
      const imageHeight = video.videoHeight * fit;
      const imageLeft = left + offset(x, width - imageWidth);
      const imageTop = top + offset(y, height - imageHeight);
      const right = Math.min(left + width, imageLeft + imageWidth);
      const bottom = Math.min(top + height, imageTop + imageHeight);
      left = Math.max(left, imageLeft);
      top = Math.max(top, imageTop);
      width = right - left;
      height = bottom - top;
    }
    let right = left + width;
    let bottom = top + height;
    const clipped = /^(auto|scroll|hidden|clip)$/;
    for (let parent = video.parentElement; parent && parent !== document.documentElement; parent = parent.parentElement) {
      const {overflowX, overflowY} = getComputedStyle(parent);
      if (!clipped.test(overflowX) && !clipped.test(overflowY)) continue;
      const boundary = parent.getBoundingClientRect();
      if (clipped.test(overflowX)) {
        left = Math.max(left, boundary.left);
        right = Math.min(right, boundary.right);
      }
      if (clipped.test(overflowY)) {
        top = Math.max(top, boundary.top);
        bottom = Math.min(bottom, boundary.bottom);
      }
    }
    return viewportRect({left, top, right, bottom});
  }

  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    if (message?.type === 'get-video') {
      const clip = reconcile();
      const rect = frameRect(clip);
      sendResponse({videoKey: clip?.key || null, rect, viewport: {width: innerWidth, height: innerHeight}, visible: Boolean(rect)});
      return;
    }
    if (message?.type === 'hide-panel') {
      const clip = reconcile();
      const key = message.videoKey || clip?.key;
      if (clip && key === clip.key) {
        if (message.hidden === true) hiddenForCapture = key;
        if (message.hidden === false && hiddenForCapture === key) hiddenForCapture = null;
        panel.hidden = hiddenForCapture === key;
      }
      sendResponse({hidden: panel.hidden, videoKey: clip?.key || null});
      return;
    }
    if (message?.type !== 'result' && message?.type !== 'visual-status') return;
    if (!reconcile() || (message.videoKey && message.videoKey !== state.key)) return;
    if (message.type === 'result' && message.videoKey === state.key) applyResult(message);
    if (message.type === 'visual-status') {
      state.visualStatus = message.status;
      if (message.status === 'ready') state.visualEnabled = true;
      render();
    }
  });
  document.addEventListener('yt-navigate-finish', scan);
  document.addEventListener('visibilitychange', scan);
  document.addEventListener('play', event => {
    const clip = reconcile();
    if (clip?.video === event.target) chrome.runtime.sendMessage({type: 'video', videoKey: clip.key}).catch(() => {});
  }, true);
  window.addEventListener('popstate', scan);
  window.addEventListener('pageshow', scan);
  setInterval(scan, 350);
  scan();
})();
