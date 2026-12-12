(() => {
  if (window !== window.top || document.getElementById('shortstamer-panel')) return;

  if (!/^(www\.|m\.)?youtube\.com$/.test(location.hostname)) return;
  const shortScope = 'ytd-reel-video-renderer, ytm-reel-video-renderer, ytd-reel-video-renderer-view-model, ytd-shorts, ytm-shorts, #shorts-player, .html5-video-player';
  const mediaIds = new WeakMap();
  let serial = 0;
  let state = null;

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
  // This choice is scoped to the current Shorts view. It never grants capture consent.
  let cinema = false;
  const catalogue = node('button', 'st-catalogue');
  const catalogueInfo = node('p', 'st-catalogue-info');
  const summary = node('summary');
  catalogueInfo.setAttribute('role', 'status');
  catalogue.type = 'button';
  manual.append(summary, form, catalogue, catalogueInfo);
  function showCatalogue(value) {
    cinema = value;
    catalogue.setAttribute('aria-pressed', String(value));
    catalogue.textContent = value ? 'Вернуть фильмы и сериалы' : 'Выбрать базу из 42 207 фильмов';
    summary.textContent = value ? 'Ввести текст · 42 207 фильмов' : 'Ввести текст или сменить базу';
    catalogueInfo.textContent = value
      ? 'База CMU на этом Mac. Автопоиск сверяет до 12 кадров с 26 трейлерами. Нажмите «Автопоиск» для запуска.'
      : 'Обычная база ищет фильмы и сериалы. Для базы CMU откройте Open-Defense.command. При смене базы автопоиск остановится.';
  }
  showCatalogue(false);
  function relay(message) {
    return chrome.runtime.sendMessage(cinema ? {videoKey:state?.key, ...message, catalog:'cmu'} : message);
  }
  catalogue.addEventListener('click', async event => {
    if (!event.isTrusted || catalogue.disabled || body.hidden || panel.hidden || manual.hidden ||
        document.visibilityState !== 'visible') return;
    const clip = reconcile();
    if (!clip) return;
    const useCinema = !cinema;
    if (useCinema) {
      catalogue.disabled = true;
      catalogueInfo.textContent = 'Проверяю базу на этом Mac…';
      let ready;
      try {
        const info = await chrome.runtime.sendMessage({type:'health', catalog:'cmu', videoKey:clip.key});
        ready = info?.status === 'ok' && info.corpus_mode === 'cmu' && info.movie_count === 42207 &&
          info.movie_pictures && info.reference_movies === 26;
      } catch { /* Continue with the current catalog. No frame has been shared. */ }
      catalogue.disabled = false;
      if (reconcile() !== clip || body.hidden || panel.hidden || document.visibilityState !== 'visible') {
        showCatalogue(cinema);
        return;
      }
      if (!ready) {
        catalogueInfo.textContent = 'База CMU с 26 трейлерами не запущена. Откройте Open-Defense.command и повторите.';
        return;
      }
    }
    stopFrames();
    stopAV();
    showCatalogue(useCinema);
    Object.assign(clip, {request:null, pending:false, source:'', lastText:'', lastSent:0, manual:false,
      captions:[], choice:null, hits:[], match:null, ms:null, error:'', searched:false});
    render();
  });
  const toggle = node('button', 'st-toggle', 'ShortsTamer');
  toggle.type = 'button';
  toggle.hidden = true;
  const resume = node('button', 'st-resume', 'Вернуться к субтитрам');
  resume.type = 'button';
  resume.hidden = true;
  function resumeScan() {
    const clip = reconcile();
    if (!clip) return;
    Object.assign(clip, {captionLeader:null, captionLocked:false, request: null, manual: false, lastText: '', lastSent: 0, pending:false,
      source:'', error:'', hits:[], match:null, ms:null, searched:false, captions:[]});
    input.value = '';
    manual.open = false;
    render();
    scan();
  }
  resume.addEventListener('click', event => {
    if (event.isTrusted) resumeScan();
  });
  const clue = node('div', 'st-clue');
  const frameButton = node('button', 'st-frame', 'По кадру');
  frameButton.type = 'button';
  frameButton.title = 'Один снимок без звука, работает и на паузе';
  // Only an explicit click in this page enables recurring analysis. Navigation
  // away from Shorts, panel collapse and page dismissal revoke that choice.
  let enabled = false; // The separate, six-second speech + frames mode.
  let auto = null;
  const autoButton = node('button', 'st-auto', 'Автопоиск · 1 кадр/с');
  autoButton.type = 'button';
  autoButton.setAttribute('aria-pressed', 'false');
  const autoInfo = node('div', 'st-auto-info');
  autoInfo.id = 'shortstamer-auto-info';
  autoButton.setAttribute('aria-describedby', autoInfo.id);
  const avButton = node('button', 'st-av');
  avButton.type = 'button';
  const avInfo = node('div', 'st-av-info');
  avInfo.setAttribute('role', 'status');
  const sizeButton = node('button', 'st-size');
  sizeButton.type = 'button';
  sizeButton.hidden = true;
  heading.append(node('strong', '', 'ShortsTamer'), autoButton, sizeButton, close);

  // The compact layout is a view of the existing card. Never re-render
  // the photo, change capture consent or restart the clock on resize.
  function updateLayout() {
    const live = Boolean(auto && state && !state.manual);
    const small = innerWidth <= 800 || innerHeight <= 620;
    const compact = live && (auto.compact ?? (small && !manual.open));
    const view = compact ? 'compact' : live ? 'full' : 'default';
    const action = auto ? 'Остановить автопоиск' : 'Автопоиск · 1 кадр/с';
    const label = compact ? 'Стоп' : action;
    if (autoButton.textContent !== label) autoButton.textContent = label;
    const name = compact ? label + ' · ' + action : action;
    if (autoButton.getAttribute('aria-label') !== name) autoButton.setAttribute('aria-label', name);
    if (body.dataset.view === view) return;
    body.dataset.view = view;
    body.scrollTop = 0;
    sizeButton.hidden = !live;
    sizeButton.textContent = compact ? 'Развернуть' : 'Сжать';
    sizeButton.title = compact ? 'Развернуть панель и показать все инструменты' : 'Сжать панель без паузы';
    sizeButton.setAttribute('aria-expanded', String(!compact));
    frameButton.hidden = avButton.hidden = manual.hidden = compact;
  }
  sizeButton.addEventListener('click', event => {
    if (!event.isTrusted || !auto || state?.manual || body.hidden || panel.hidden || sizeButton.hidden) return;
    auto.compact = body.dataset.view !== 'compact';
    updateLayout();
  });
  window.addEventListener('resize', updateLayout);

  function updateAV() {
    resume.textContent = enabled || auto ? 'Продолжить автопоиск' : 'Вернуться к субтитрам';
    autoButton.setAttribute('aria-pressed', String(Boolean(auto)));
    updateLayout();
    autoInfo.textContent = auto
      ? (state?.manual ? 'Автопоиск на паузе до следующего ролика.' :
        state?.frameNote || 'Жду воспроизведения · 1 кадр/с')
      : cinema ? 'База CMU · сверка с 26 трейлерами по кадру в секунду. Без звука, только на этом Mac.'
      : 'По кадру в секунду с каждого Short. Без звука и субтитров. Только на этом Mac.';
    avInfo.hidden = Boolean(auto);
    autoInfo.hidden = enabled;
    avButton.setAttribute('aria-pressed', String(enabled));
    avButton.textContent = enabled ? 'Остановить кадры и речь' : 'Включить кадры и речь';
    avInfo.textContent = enabled
      ? (state?.manual ? 'Автопоиск на паузе до следующего ролика.' : state?.avNote || 'Жду воспроизведения на этой вкладке.')
      : 'С речью · до 3 кадров и 6 с звука каждого Short. Без микрофона.';
  }

  function cancelAV(clip) {
    if (!clip?.job) return;
    const job = clip.job;
    clip.job = null;
    job.cancelled = true;
    if (job.timer) clearTimeout(job.timer);
    clip.avResult = false;
    job.frames.length = 0;
    job.audio?.cancel();
    clip.avNote = '';
    if (job.request && job.request === clip.request) {
      clip.request = null;
      clip.pending = false;
      clip.lastText = '';
    }
  }

  function stopAV() {
    enabled = false;
    cancelAV(state);
    if (state) {
      state.avDone = false;
      state.captionLeader = null;
      state.captionLocked = false;
      state.avNote = '';
      const hadAV = state.avResult;
      state.avResult = false;
      if (!state.manual && (hadAV || ['video', 'speech'].includes(state.source))) {
        state.lastText = '';
        state.lastSent = 0;
        state.hits = [];
        state.match = null;
        state.ms = null;
        state.searched = false;
      }
      render();
    }
    updateAV();
  }

  avButton.addEventListener('click', event => {
    if (!event.isTrusted || body.hidden || panel.hidden) return;
    if (enabled) return stopAV();
    const clip = reconcile();
    if (!clip || document.visibilityState !== 'visible') return;
    stopFrames();
    enabled = true;
    if (clip.manual) return resumeScan();
    updateAV();
    scan();
  });

  function visibleFrame(clip) {
    const video = clip?.video;
    if (!video || document.visibilityState !== 'visible' ||
        (document.hasFocus && !document.hasFocus()) || video.ended ||
        video.seeking || video.readyState < 2 || !video.videoWidth || !video.videoHeight ||
        video.mediaKeys || video.closest('.ad-showing, .ad-interrupting')) return false;
    if (!clip.identified && clip.media === clip.oldMedia) return false;
    const bounds = video.getBoundingClientRect();
    const total = bounds.width * bounds.height;
    return total > 0 && visibleArea(video) >= total * .5;
  }

  function visiblePlayer(clip) {
    return enabled && !clip.manual && visibleFrame(clip) && !clip.video.paused;
  }

  function currentJob(job) {
    if (job.cancelled || !enabled || state !== job.clip || state.job !== job ||
        state.media !== job.media || state.video !== job.video || state.manual ||
        document.visibilityState !== 'visible' || (document.hasFocus && !document.hasFocus())) return false;
    const live = activeVideo();
    return live?.key === state.key && live.media === job.media && live.video === job.video;
  }

  function note(job, text) {
    job.clip.avNote = text;
    updateAV();
  }

  // Two draws can produce different JPEGs. Keep only signs of local
  // brightness changes. A taller grid lets the local
  // model select the picture rows after the video canvas has been released.
  function edgeRows(data, width, height, rows, samples) {
    const cells = [], output = [];
    const sign = d => d > 4 ? '+' : d < -4 ? '-' : '0';
    for (let y=0; y<rows; ++y) {
      let signs = '';
      for (let x=0; x<12; ++x) {
        let sum=0;
        for (let j=0; j<samples; ++j) {
          const row = Math.floor((y + (j+.5)/samples) * height/rows) * width;
          for (let i=0; i<8; ++i) {
            const pos = 4 * (row + Math.floor((x + (i+.5)/8) * width/12));
            sum += data[pos] + 2*data[pos+1] + data[pos+2];
          }
        }
        const value = sum / (32 * samples);
        if (x) signs += sign(value - cells[cells.length-1]);
        if (y) signs += sign(value - cells[cells.length-12]);
        cells.push(value);
      }
      output.push(signs);
    }
    return output;
  }

  function frameKey(ctx, width, height, jpeg) {
    if (width >= 12 && height >= 12 && ctx.getImageData) {
      try {
        const {data} = ctx.getImageData(0, 0, width, height);
        const full = edgeRows(data, width, height, 12, 8).join('');
        const lines = width >= 96 && height >= width * 1.12 && height <= width * 2.5
          ? edgeRows(data, width, height, 36, 3) : null;
        return {full, lines};
      } catch { /* JPEG export succeeded, fall back to exact duplicates. */ }
    }
    let hash = 2166136261;
    for (let i=0; i<jpeg.length; ++i) hash = Math.imul(hash ^ jpeg.charCodeAt(i), 16777619);
    return {full:'#' + jpeg.length + ':' + hash};
  }

  function sameFrame(a, b) {
    if (a === b) return true;
    if (a.length !== b.length || a[0] === '#') return false;
    // Replaying the same picture through a video stream changed up to
    // 16 of 264 comparisons locally. Allow a small margin for encoding noise.
    let changes=0;
    for (let i=0; i<a.length; ++i) {
      if (a[i] !== b[i] && ++changes > .08 * a.length) return false;
    }
    return true;
  }

  function pictureKey(frame, hit) {
    const {full, lines} = frame;
    const band = hit?.picture_band;
    if (!lines || hit?.scene_evaluated !== true || !Array.isArray(band) || band.length !== 2 ||
        !band.every(Number.isSafeInteger) || band[0] < 55 || band[1] > 945 ||
        Math.abs(band[0] + band[1] - 1000) > 145) return {full};
    // The first complete row compares with pixels just outside the picture.
    const start = Math.ceil(lines.length * band[0] / 1000) + 1;
    const end = Math.floor(lines.length * band[1] / 1000);
    return end - start >= 3 ? {full, start, end, lines:lines.slice(start, end)} : {full};
  }

  function repeatedPicture(a, b) {
    if (sameFrame(a.full, b.full)) return true;
    if (!a.lines || !b.lines || Math.abs(a.start - b.start) > 1 || Math.abs(a.end - b.end) > 1) return false;
    const start = Math.max(a.start, b.start), end = Math.min(a.end, b.end);
    const overlap = v => v.lines.slice(start - v.start, end - v.start).join('');
    return end - start >= 3 && sameFrame(overlap(a), overlap(b));
  }

  function takeFrame(video, capture) {
    const scale = Math.min(1, 512 / Math.max(video.videoWidth, video.videoHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    try {
      // Only the video itself. The browser rejects reads of cross-origin pixels.
      const ctx = canvas.getContext('2d', {alpha:false});
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const jpeg = canvas.toDataURL('image/jpeg', 0.81);
      if (jpeg.startsWith('data:image/jpeg;base64,')) {
        const payload = jpeg.slice(jpeg.indexOf(',') + 1);
        if (payload.length <= 180 * 1024 * 4 / 3) {
          if (capture && !capture.clip.choice) {
            capture.fingerprint = frameKey(ctx, canvas.width, canvas.height, payload);
          }
          return payload;
        }
      }
    } catch (error) {
      // A tainted canvas will stay unreadable for this media source.
      if (error?.name === 'SecurityError') {
        const media = mediaIds.get(video);
        if (media) media.blocked = true;
      }
    }
    finally { canvas.width = canvas.height = 0; }
    return '';
  }

  // One clock per tab, independent of inference time and the 350 ms routing poll.
  // Never accumulate a backlog of pictures when the local model is busy.
  function resetFrames(clip, keepChoice = false) {
    if (!auto) return;
    auto.next = null;
    auto.frames = [];
    if (!clip) return;
    const choice = keepChoice ? clip.choice : null;
    const openedGuess = Boolean(choice && clip.openedGuess);
    Object.assign(clip, {captionLeader:null, captionLocked:false, request:null, pending:false, source:'', lastText:'', lastSent:0,
      captions:[], frameNote:'', frameCount:0, recent:[], choice, openedGuess, suggestion:null, hits:choice ? [choice] : [], ms:null,
      match:null, error:'', searched:false});
  }

  function stopFrames() {
    if (!auto) return;
    clearInterval(auto.timer);
    resetFrames(state);
    auto = null;
    if (state) render();
    else updateAV();
  }

  function canSample(clip) {
    return auto && clip && !clip.manual && !body.hidden && !panel.hidden &&
      auto.navigating !== clip.key && visibleFrame(clip) && !clip.video.paused &&
      Boolean(clip.media?.source) && !clip.media.blocked;
  }

  function frameNote(clip, text) {
    if (clip.frameNote === text) return;
    clip.frameNote = text;
    autoInfo.textContent = text;
  }

  function pauseFrames(clip) {
    if (!auto) return;
    auto.next = null;
    auto.frames = [];
    if (!clip || clip.manual || clip.media?.blocked) return;
    frameNote(clip, clip.video?.paused ? 'Пауза · продолжу при воспроизведении.' :
      'Жду активный ролик · 1 кадр/с');
  }

  async function sendLatest(run) {
    if (run !== auto || run.busy || !run.next) return;
    const {clip, media, frame, fingerprint, position} = run.next;
    run.next = null;
    if (reconcile() !== clip || clip.media !== media || !canSample(clip)) return;
    if (cinema && clip.choice) return;
    run.busy = true;
    try {
      let frames = [frame], times;
      if (cinema) {
        // The trailer matcher needs relative media time, not the age of an HTTP response.
        // Forget stale frames at a seek, a loop, a pause, a switch or a discontinuity.
        const last = run.frames.at(-1)?.position;
        if (!Number.isSafeInteger(position) || position < 0) { run.frames = []; return; }
        if (last !== undefined && (position <= last || position - last > 2500)) run.frames = [];
        run.frames.push({position, frame});
        while (run.frames.length > 12 || position - run.frames[0].position > 12000) run.frames.shift();
        frames = run.frames.map(v => v.frame);
        times = run.frames.map(v => v.position - run.frames[0].position);
      }
      await search(clip, '', 'video', {frames, times, loop:run, fingerprint});
    } finally {
      run.busy = false;
      if (run === auto && run.next) sendLatest(run);
    }
  }

  function captureSecond(run) {
    if (run !== auto) return;
    const clip = reconcile();
    if (!canSample(clip)) return pauseFrames(clip);
    if (cinema && clip.choice) return;
    const capture = {clip, media:clip.media, position:Math.round(1000 * clip.video.currentTime)};
    capture.frame = takeFrame(clip.video, capture);
    if (!capture.frame) {
      run.next = null;
      run.frames = [];
      clip.request = null;
      clip.pending = false;
      clip.error = 'Плеер не отдаёт кадр. Попробуйте другой Short или скриншот.';
      if (!clip.choice) clip.hits = [];
      clip.ms = null;
      frameNote(clip, clip.media.blocked ? 'Кадры недоступны · жду следующий ролик.' :
        'Кадр недоступен · повторю через секунду.');
      render();
      return;
    }
    clip.frameCount = (clip.frameCount || 0) + 1;
    frameNote(clip, '1 кадр/с · снято ' + clip.frameCount + ' · без звука' +
      (run.busy ? ' · жду поиск' : ''));
    run.next = capture;
    sendLatest(run);
  }

  autoButton.addEventListener('click', event => {
    if (!event.isTrusted || panel.hidden || body.hidden || document.visibilityState !== 'visible') return;
    if (auto) return stopFrames();
    const clip = reconcile();
    if (!clip) return;
    if (enabled) stopAV();
    const run = auto = {busy:false, next:null};
    clip.manual = false;
    manual.open = false;
    input.value = '';
    resetFrames(clip);
    render();
    run.timer = setInterval(() => captureSecond(run), 1000);
    captureSecond(run);
  });

  function startAudio(video) {
    let tracks = [];
    let recorder;
    const parts = [];
    let done;
    const finish = new Promise(resolve => { done = resolve; });
    function release() {
      for (const track of tracks) track.stop();
      tracks = [];
    }
    function cancel() {
      if (recorder) {
        recorder.ondataavailable = recorder.onstop = recorder.onerror = null;
        if (recorder.state !== 'inactive') {
          try { recorder.stop(); } catch { /* already stopped */ }
        }
      }
      parts.length = 0;
      release();
      done(null);
    }
    try {
      if (!video.captureStream || typeof MediaRecorder !== 'function') return null;
      const mimeType = ['audio/webm;codecs=opus', 'audio/webm'].find(t => MediaRecorder.isTypeSupported(t));
      if (!mimeType) return null;
      const stream = video.captureStream();
      tracks = stream.getTracks();
      const audio = stream.getAudioTracks().find(track => track.readyState === 'live');
      for (const track of tracks) if (track !== audio) track.stop();
      if (!audio) { release(); return null; }
      tracks = [audio];
      recorder = new MediaRecorder(new MediaStream([audio]), {mimeType, audioBitsPerSecond:64000});
      recorder.ondataavailable = event => { if (event.data.size) parts.push(event.data); };
      recorder.onerror = cancel;
      recorder.onstop = () => {
        release();
        const blob = new Blob(parts, {type:'audio/webm'});
        parts.length = 0;
        done(blob.size && blob.size <= 1024 * 1024 ? blob : null);
      };
      recorder.start();
      return {cancel, stop() {
        if (recorder.state !== 'inactive') {
          try { recorder.stop(); } catch { cancel(); }
        }
        release();
        return finish;
      }};
    } catch { cancel(); return null; }
  }

  async function audioText(job) {
    if (!job.audio) return '';
    const timeout = setTimeout(() => job.audio.cancel(), 1600);
    try {
      const recording = await job.audio.stop();
      if (!recording || !currentJob(job)) return '';
      const bytes = new Uint8Array(await recording.arrayBuffer());
      let raw = '';
      for (let i = 0; i < bytes.length; i += 8192) {
        raw += String.fromCharCode(...bytes.subarray(i, i + 8192));
      }
      if (!currentJob(job)) return '';
      const result = await relay({type:'transcribe', videoKey:job.clip.key,
        localConsent:true, audio:btoa(raw)});
      return clean(result?.text).slice(0, 650);
    } catch { return ''; }
    finally { clearTimeout(timeout); }
  }

  function sampleFrame(job) {
    if (!job.images || job.count >= 3) return;
    const value = takeFrame(job.video);
    job.count++;
    if (!value) job.images = false;
    else if (!job.frames.includes(value)) job.frames.push(value);
  }

  async function beginAV(clip) {
    const job = {clip, video:clip.video, media:clip.media, frames:[], count:0};
    clip.job = job;
    note(job, 'Проверяю локальные модели…');
    let health;
    try { health = await relay({type:'health'}); }
    catch { /* regular caption search remains available */ }
    if (!currentJob(job) || !visiblePlayer(clip)) {
      if (clip.job === job) cancelAV(clip);
      return;
    }
    job.images = !!health?.local_clip;
    if (job.images) sampleFrame(job);
    job.audio = health?.audio && startAudio(job.video);
    if (!job.frames.length && !job.audio) {
      clip.avDone = true;
      clip.job = null;
      note(job, !health?.audio && !health?.local_clip
        ? 'Модели недоступны. Проверьте запуск ShortsTamer на Mac.'
        : 'Плеер не отдаёт кадры и звук. Попробуйте субтитры или ручной ввод.');
      return;
    }
    job.start = Date.now();
    job.capturing = true;
    note(job, job.audio ? (job.images ? 'Беру кадры и звук · 6 с' : 'Доступен только звук · 6 с')
      : 'Доступны только кадры · 3 с');
    // Do not rely on a polling interval to limit audio duration.
    job.timer = setTimeout(() => {
      if (currentJob(job) && visiblePlayer(clip)) finishAV(job);
      else if (job === clip.job) cancelAV(clip);
    }, job.audio ? 6000 : 3000);
  }

  async function finishAV(job) {
    if (!job.capturing) return;
    clearTimeout(job.timer);
    job.capturing = false;
    const clip = job.clip;
    clip.avDone = true;
    sampleFrame(job);
    note(job, job.audio ? 'Распознаю речь на Mac…' : 'Сравниваю кадры на Mac…');
    const speech = await audioText(job);
    if (!currentJob(job)) {
      if (clip.job === job) cancelAV(clip);
      return;
    }
    const cc = clip.captions.join(' ').slice(-700);
    const caption = hasClue(cc) ? cc : '';
    let text = speech || caption || description(clip.scope);
    if (speech && caption && !caption.toLowerCase().includes(speech.toLowerCase()) &&
        !speech.toLowerCase().includes(caption.toLowerCase())) text = (speech + ' ' + caption).slice(0,900);
    const source = speech ? 'speech' : caption ? 'caption' : text ? 'description' : 'video';
    if (!speech && !job.frames.length) {
      clip.job = null;
      note(job, 'Речь не разобрана, кадры недоступны. Ищу по тексту.');
      return;
    }
    note(job, 'Ищу совпадения на Mac…');
    clip.avResult = true;
    const response = await search(clip, text, source, {job});
    if (clip.job !== job) return;
    job.frames.length = 0;
    clip.job = null;
    if (!response || response.error) {
      clip.avResult = false;
      note(job, 'Проверка ролика не удалась. Ищу по тексту.');
      return;
    }
    const count = response.local_visual?.frames || 0;
    const details = [count ? 'CLIP · кадров ' + count : 'Без кадров',
      speech ? 'Whisper · речь' : job.audio ? 'Речь не разобрана' : 'Без звука'];
    note(job, details.join('  /  '));
  }

  function avTick(clip) {
    if (!enabled || !clip) return;
    const job = clip.job;
    if (job && (!currentJob(job) || (job.capturing && !visiblePlayer(clip)))) {
      cancelAV(clip);
      updateAV();
      return;
    }
    if (job?.capturing && job.count < 3 && Date.now() - job.start >= job.count * (job.audio ? 2100 : 1250)) {
      sampleFrame(job);
    }
    if (!job && !clip.avDone && Date.now() >= clip.readyAt && visiblePlayer(clip)) beginAV(clip);
  }

  body.append(heading, autoInfo, frameButton, avButton, avInfo, status, result, resume, clue, manual);
  panel.append(body, toggle);
  document.documentElement.append(panel);

  function collapse(value) {
    body.hidden = value;
    toggle.hidden = !value;
  }

  close.addEventListener('click', () => {
    stopFrames();
    stopAV();
    collapse(true);
    toggle.focus();
  });
  toggle.addEventListener('click', () => {
    collapse(false);
    close.focus();
  });
  function beginManual(clip, mode) {
    resetFrames(clip);
    cancelAV(clip);
    Object.assign(clip, {manual:mode, avDone:false, avResult:false, avNote:'',
      request:null, pending:false, source:'', lastText:'', hits:[], match:null, ms:null, error:'', searched:false});
  }

  frameButton.addEventListener('click', event => {
    if (!event.isTrusted || panel.hidden || body.hidden || document.visibilityState !== 'visible') return;
    const clip = reconcile();
    if (!clip) return;
    beginManual(clip, 'frame');
    manual.open = false;
    // Read the pixels synchronously, before playback advances or the player switches.
    const frame = visibleFrame(clip) && takeFrame(clip.video);
    if (!frame) {
      clip.error = clip.video ? 'Не удалось прочитать кадр. Попробуйте ещё раз или вставьте скриншот.'
        : 'Не вижу видео. Откройте ролик или вставьте скриншот.';
      render();
      return;
    }
    search(clip, '', 'video', {frames:[frame]});
  });

  form.addEventListener('submit', event => {
    event.preventDefault();
    const clip = reconcile();
    const text = clean(input.value);
    if (!clip || !text) return;
    beginManual(clip, 'text');
    search(clip, text, 'manual');
  });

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

  function activeVideo() {
    const route = location.pathname.match(/^\/shorts\/([\w-]{1,95})\/?$/)?.[1];
    if (!route) return null;
    const key = 'youtube:' + route;
    let best;
    let bestScore = 0;
    for (const video of document.querySelectorAll('video')) {
      const area = visibleArea(video);
      if (area < 3000) continue;
      const scope = video.closest('ytd-reel-video-renderer, ytm-reel-video-renderer, ytd-reel-video-renderer-view-model')
        || video.closest(shortScope);
      if (!scope) continue;
      const id = scope.getAttribute('video-id') || scope.getAttribute('data-video-id');
      if (id && id !== route) continue;
      const active = scope.matches('[is-active], [active]');
      const score = area * (active ? 2 : 1) * (!video.paused && !video.ended ? 1.5 : 1);
      if (score > bestScore) {
        bestScore = score;
        best = {video, scope, identified: Boolean(id)};
      }
    }
    if (!best) return {key};
    const video = best.video;
    const source = video.srcObject || video.currentSrc || video.src || '';
    let media = mediaIds.get(video);
    if (!media || media.source !== source) {
      media = {source, serial: ++serial};
      mediaIds.set(video, media);
    }
    return {key, media, ...best};
  }

  function reconcile() {
    const clip = activeVideo();
    if (!clip) {
      stopFrames();
      if (enabled) stopAV();
      if (cinema) showCatalogue(false);
      state = null;
      panel.hidden = true;
      return null;
    }
    if (state?.key !== clip.key) {
      const old = state;
      cancelAV(old);
      resetFrames(old);
      state = {...clip, readyAt: Date.now() + 700, captions: [], lastText: '', lastSent: 0,
        match:null, hits:[], oldLine: old?.lastLine, oldMedia: old?.media};
      input.value = '';
      manual.open = false;
      panel.hidden = false;
      body.scrollTop = 0;
      render();
    } else {
      if (clip.media !== state.media) {
        // YouTube can replace the source or video element without changing the route.
        if (state.manual === 'frame' && state.source === 'video') {
          beginManual(state, 'frame');
          state.error = 'Видео сменилось. Нажмите «По кадру» ещё раз.';
          render();
        } else if (auto && !state.manual) {
          resetFrames(state, true);
          render();
        } else cancelAV(state);
        state.readyAt = Date.now() + 700;
        state.captions = [];
      }
      Object.assign(state, {media:clip.media, scope:clip.scope, video:clip.video, identified:clip.identified});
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
    const selector = '.ytp-caption-segment';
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
    const selector = '#description yt-formatted-string, #description-text, [data-testid="shorts-description"], yt-shorts-video-title-view-model, .ytShortsVideoTitleViewModelShortsVideoTitle, #overlay #video-title';
    for (const element of scope.querySelectorAll(selector)) {
      if (element.closest('nav, ytd-comments, ytd-comment-thread-renderer, [contenteditable="true"]') || !visibleArea(element)) continue;
      const text = clean(element.innerText).replace(/(?:https?:\/\/|[#@])\S+/gu, '').trim().slice(0, 700);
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

  function evidenceLabel(hit, frameOnly) {
    if (!frameOnly) return hit.record_type === 'subtitle_fragment' ? 'Субтитры' : 'Сюжет';
    if (hit.familyOnly && hit.example) return 'Франшиза · Постер для примера «' + hit.example + '»';
    if (hit.familyOnly) return hit.thumbnail ? 'Франшиза · Постер для примера' : 'Франшиза · Точная часть неизвестна';
    if (hit.trailerMatch) return 'Совпала последовательность кадров трейлера';
    if (cinema) return 'Подсказка по кадру';
    if (hit.printed) return hit.dated ? 'Название и год в кадре' : 'Название в кадре';
    if (hit.pairedFilm) return 'По названию и постеру';
    if (hit.filmArt) return 'По кадрам и постеру';
    if (hit.titlePlot) return 'По названию и сюжету';
    if (hit.titleOnly) return 'По названию · догадка';
    if (hit.poster_copy) return 'Совпадение с постером';
    if (hit.near_duplicate) return 'Очень похожая иллюстрация';
    return hit.reference ? 'Похожая иллюстрация' : 'По описанию сцены';
  }

  function workVote(value) {
    return typeof value === 'string' && /^(?:movie|series):tt[0-9]{7,12}$/.test(value) ? value : null;
  }

  function movieKey(value) {
    return typeof value === 'string' && /^movie:(?:tt[0-9]{7,12}|ruwiki-train:[0-9]{1,8})$/.test(value)
      ? value : null;
  }

  function frameVote(winner) {
    if (!winner || typeof winner.target_id !== 'string' || !winner.target_id) return {};
    const series = /^tt[0-9]{7,12}$/.test(winner.series_imdb_id) && clean(winner.series_title);
    const id = winner.target_scope + ':' + winner.target_id;
    const key = series ? 'series:' + winner.series_imdb_id : id;
    const title = workVote(winner.title_vote);
    const still = workVote(winner.still_vote);
    const visual = Boolean(winner.reference || winner.near_duplicate);
    return {id, key, title, still, visual, winner, series,
      clearStill:still && winner.clear_still,
      titleStill:title === key && visual && winner.title_still_agree,
      titlePlot:title === key && winner.title_plot_agree && winner.title_in_plots,
      inPlots:Boolean(winner.title_in_plots), hint:title && winner.title_hint};
  }

  function workCard(row) {
    return row.series ? showOnly(row.winner) : row.winner;
  }

  function visualSupport(recent, key) {
    const leads = recent.filter(v => v.key === key && v.visual);
    if (!leads.length) return false;
    if (leads.some(v => v.winner.near_duplicate || v.titleStill)) return true;
    // Older servers only provide the reference flag.
    if (!recent.some(v => v.still || v.title || v.check || v.gallery || v.broad ||
        v.winner?.scene_evaluated === true)) return true;
    if (!leads.some(v => v.still === key && v.clearStill)) return false;
    // A close-up of one actor can dominate three frames even when a
    // different shot strongly supports another work. Wait for more evidence.
    const rival = recent.some(v => v.clearStill && v.still !== key && v.key === v.still && v.visual);
    return !rival || recent.filter(v => v.still === key).length >= 4;
  }

  // Only for the optional button. Two visual wins are too few to pin a
  // result, but can improve on a conflicting title-only suggestion.
  function visualGuess(recent, title) {
    const wins = recent.filter(v => v.visual);
    const repeated = new Set(wins.filter(v => wins.some(x => x !== v && x.key === v.key)).map(v => v.key));
    if (repeated.size !== 1 || repeated.has(title)) return null;
    const [key] = repeated;
    if (!recent.some(v => v.title === key) ||
        recent.filter(v => v.references.has(key)).length < 3) return null;
    if (!supportedCandidate(recent, key)) return null;
    const best = wins.find(v => v.key === key && v.winner.thumbnail);
    return best ? workCard(best) : null;
  }

  function titleCard(key, hint) {
    if (!key || !clean(hint?.title) || !/^tt[0-9]{7,12}$/.test(hint.target_id)) return null;
    const isSeries = key.startsWith('series:');
    const imdb = key.split(':')[1];
    if ((isSeries ? hint.series_imdb_id : hint.target_id) !== imdb) return null;
    return {title:hint.title, target_id:hint.target_id, thumbnail:true,
      seriesOnly:isSeries, year:isSeries ? null : hint.year, titleOnly:true,
      imdb_url:'https://www.imdb.com/title/' + imdb + '/'};
  }

  function titleSuggestion(key, hint) {
    if (hint?.series_imdb_id && hint.target_id === hint.series_imdb_id) {
      return showPoster([{hint}], key);
    }
    return titleCard(key, hint);
  }

  // A shared universe can dominate both title and plot scores when the pilot
  // includes a single instalment. Do not assert its exact year or link.
  function familyOnly(hit) {
    if (hit.seriesOnly || hit.familyOnly || !(hit.titleOnly || hit.target_scope === 'movie')) return null;
    const title = clean(hit.title).slice(0, 200);
    const part = title.match(/^(.{4,110}?)[\s:.,–—-]+(?:episode|part|chapter|volume|эпизод|часть|глава)\s+(?:[1-9]\d?|[ivx]{1,6})(?:$|[\s:.,–—-])/iu) ||
      title.match(/^(.{4,110}?)\s+(?:II|III|IV|VI|VII|VIII|IX)\s*[:–—-]\s+[\p{L}\d]/u);
    if (!part || !/[\p{L}]{2}/u.test(part[1])) return null;
    return {title:part[1].trim(), familyOnly:true, target_id:hit.target_id, thumbnail:hit.thumbnail};
  }

  // Two prompts for the same frame give at most one vote. Even unanimous
  // title votes are suggestions, never evidence for a particular episode.
  function checkedGuess(recent) {
    for (const v of recent) {
      if (!v.checked || !allowTitleGuess(recent, v.checked)) continue;
      const votes = recent.filter(x => x.checked === v.checked);
      if (votes.length < 3 || !votes.some(x => x.check.clear === true)) continue;
      if (votes.length < 4 && recent.filter(x => x.title === v.checked).length < 2) continue;
      return titleSuggestion(v.checked, v.check.hint);
    }
    return null;
  }

  // Use only IDs present in real candidates, never a caption or a URL from OCR.
  function printedChoice(recent) {
    const printed = recent.filter(v => v.printed);
    if (!printed.length || recent.length < 3) return null;
    const key = printed[0].printed;
    if (printed.some(v => v.printed !== key)) return null;
    const support = recent.map(v => v.candidates.find(hit => hit.thumbnail && frameVote(hit).key === key));
    // Two dated credits and a third shot with a matching movie, or an
    // undated heading with two separate top-three appearances. Never let a
    // repeated caption on its own identify a film or determine an episode.
    const credits = printed.filter(v => key.startsWith('movie:') && v.winner.printed_with_year === true);
    const dated = support.some((hit, i) => hit && credits.filter(v => v !== recent[i]).length >= 2);
    if (!dated && !printed.some(v => support.filter((hit, i) => hit && recent[i] !== v).length >= 2)) return null;
    return {...workCard(frameVote(support.find(Boolean))), printed:true, dated};
  }

  function conflictingTitles(recent, key) {
    if (recent.some(v => v.key === key && (v.titleStill || v.winner.near_duplicate))) return false;
    // A close visual analogue can dominate a short, e.g. similar costumes.
    // Repeated agreement of both title encoders on a rival is reason to wait.
    const rivals = recent.filter(v => v.key === key && v.clearStill && v.still === key &&
      v.checked && v.checked !== key && v.checked === v.title && v.check.clear === true);
    return rivals.some((v, i) => rivals.some((x, j) => j < i && x.checked === v.checked));
  }

  // The larger title list includes shows without any pilot episode. It can
  // flag a competing show, but cannot supply an episode or a card by itself.
  function seriesConsensus(recent) {
    const strong = recent.find(v => v.broad && v.winner.series_check.clear === true &&
      recent.filter(x => x.broad === v.broad).length >= 3);
    return strong?.broad;
  }

  // Two independent frames can contradict the small pilot gallery. One must
  // agree across all four title prompts. On another, both mean rankings
  // must agree with the poster. This can only postpone a decision.
  function seriesCaution(recent) {
    return recent.find(v => v.broad && recent.some(x => v !== x && x.caution === v.broad))?.broad;
  }

  function supportedCopy(recent) {
    if (recent.length < 5) return null;
    const match = recent.find(v => v.winner?.near_duplicate && !v.winner.poster_copy &&
      v.winner.thumbnail && v.winner.reference && v.clearStill && v.key === v.still);
    if (!match) return null;
    if (recent.some(v => v.printed && v.printed !== match.key ||
        v.key !== match.key && (v.winner?.near_duplicate || v.titleStill))) return null;
    const support = recent.filter(v => !v.winner?.near_duplicate && v.title === match.key);
    if (support.length < 2 || !support.some(v => v.winner.title_reference === true)) return null;
    return workCard(match);
  }

  function showPoster(votes, key) {
    const hint = votes[0]?.hint;
    if (!hint || 'series:' + hint.target_id !== key || votes.some(v => v.hint?.target_id !== hint.target_id ||
      v.hint.series_imdb_id !== hint.target_id || v.hint.title !== hint.title)) return null;
    const pick = titleCard(key, hint);
    const owner = hint.tvmaze_show_id;
    if (pick && Number.isInteger(owner) && owner > 0 && owner < 1_000_000_000 &&
        votes.every(v => v.hint.tvmaze_show_id === owner)) pick.showSource = owner;
    return pick;
  }

  function picturedSeries(recent, key) {
    if (recent.length < 5 || recent.some(v => v.printed && v.printed !== key)) return null;
    const votes = recent.filter(v => v.broad === key).map(v => v.winner.series_check);
    const pick = showPoster(votes, key);
    if (!pick) return null;
    // Broad title evidence can open the button, never pin a result by itself.
    // Require two distinct visual leads against the entire poster catalogue.
    const confirmed = votes.length >= 4 && votes.filter(v => v.clear === true).length >= 2 &&
      votes.filter(v => v.poster === true).length >= 2;
    return {...pick, byPoster:confirmed};
  }

  // An exact title printed on several shots still needs independent visual
  // support. A poster always comes from the same verified catalogue row.
  function labelledSeries(recent, constraint) {
    if (recent.length < 5) return null;
    const labels = recent.filter(v => v.strip);
    if (labels.length < 3) return null;
    const key = labels[0].strip;
    if (constraint && constraint !== key || labels.some(v => v.strip !== key) ||
        recent.some(v => v.printed && v.printed !== key ||
          v.scene && v.scene !== key && v.winner.scene_check.clear === true)) return null;
    const matches = recent.filter(v => v.scene === key).map(v => v.winner.scene_check);
    const clear = matches.some(v => v.clear === true && v.named === true);
    const repeated = matches.filter(v => v.named === true).length >= 3 &&
      matches.some(v => v.named === true && v.visual === true && v.supported === true) &&
      recent.filter(v => v.movie && v.winner.movie_check.clear === true).length < 2;
    if (!clear && !repeated) return null;
    const pick = showPoster(matches, key);
    return pick && {...pick, labelledSeries:true};
  }

  // A distinct lead in both image models can fall short of the absolute
  // scene threshold. Ask for the same show again in the wider poster list.
  function matchingShowArt(recent, key, pick) {
    const covers = recent.filter(v => v.broad === key).map(v => v.winner.series_check);
    if (covers.length < 3 || !covers.some(v => v.clear === true) ||
        covers.filter(v => v.poster === true).length < 2 ||
        recent.filter(v => v.movie && v.winner.movie_check.clear === true).length >= 2) return false;
    return showPoster(covers, key)?.title === pick.title;
  }

  // A repeated top title, close to the leading scenes in the larger gallery,
  // can break a tie. Without a strong scene match, only a unanimous window
  // plus three corroborating scene votes can offer a picture on request.
  function titledScene(recent, constraint) {
    if (recent.length < 5) return null;
    const labels = recent.filter(v => v.sceneTitle);
    const key = labels[0]?.sceneTitle;
    if (labels.length < 3 || labels.some(v => v.sceneTitle !== key) || constraint && constraint !== key ||
        recent.some(v => v.printed && v.printed !== key || v.strip && v.strip !== key ||
          v.movie && v.winner.movie_check.clear === true ||
          v.broad && v.broad !== key && recent.filter(x => x.broad === v.broad).length >= 2)) return null;
    const rivals = recent.filter(v => v.scene && v.scene !== key).map(v => v.winner.scene_check);
    if (rivals.some(v => v.named === true || v.visual === true)) return null;
    const rows = recent.filter(v => v.scene === key);
    const named = rows.filter(v => v.sceneTitle === key && v.winner.scene_check.named === true);
    const matches = named.filter(v => v.winner.scene_check.clear === true);
    if (!matches.length && (labels.length !== 5 || named.length < 3 || rivals.length ||
        recent.some(v => v.movie || v.broad && v.broad !== key))) return null;
    const pick = showPoster(rows.map(v => v.winner.scene_check), key);
    if (!pick) return null;
    const paired = labels.length >= 4 && matches.filter(v => v.winner.scene_check.visual === true &&
      v.winner.scene_check.supported === true).length >= 2;
    const conflict = rivals.some(v => v.clear === true);
    if (conflict && !paired || rivals.filter(v => v.clear === true).length > 1) return null;
    return {key, pin:paired && !conflict, card:{...pick, gallery:true}};
  }

  // A film and a spin-off show can share the entire visual vocabulary.
  // Repeated agreement on a different film in the smaller encoder can
  // delay a scene-only result. That film is not itself a recommendation.
  function disputedScene(recent, key) {
    if (recent.some(v => v.broad === key || v.strip === key || v.printed === key ||
        v.scene === key && v.winner.scene_check.visual === true) ||
        recent.filter(v => v.scene === key && v.winner.scene_check.supported === true).length >= 2) return false;
    const checks = recent.filter(v => v.winner?.scene_evaluated === true && movieKey(v.checked));
    const rival = checks.find(v => v.check.clear === true && checks.filter(x => x.checked === v.checked).length >= 3);
    return rival && checks.filter(v => v.checked === rival.checked && v.title === rival.checked).length >= 2;
  }

  // Remakes can share a name that the larger title index rightly refuses
  // to distinguish. Require four clear scenes and agreement across the
  // narrow still gallery and both title checks on three of those frames.
  function confirmedScenes(recent, key) {
    const clear = recent.filter(v => v.winner?.scene_evaluated === true && v.scene === key &&
      v.winner.scene_check.clear === true);
    if (clear.length < 4 || clear.filter(v => v.winner.scene_check.visual === true &&
        v.winner.scene_check.supported === true).length < 2 ||
        recent.some(v => v.scene && v.scene !== key || v.movie && v.winner.movie_check.clear === true ||
          v.sceneTitle && v.sceneTitle !== key || v.broad && v.broad !== key) ||
        recent.filter(v => v.pair && v.winner.movie_pair.strong === true).length >= 2) return false;
    const shared = clear.filter(v => v.gallery === key && v.title === key && v.checked === key);
    return shared.length >= 3 && shared.filter(v => v.check.clear === true).length >= 2;
  }

  // A short loop may never reach five distinct pictures. Give the viewer
  // a button, never an early lock, on three independently named scenes.
  function earlySceneGuess(recent, key) {
    if (recent.length !== 4 || recent.some(v => v.winner?.scene_evaluated !== true ||
        v.movie || v.pair || v.strip || v.printed || v.scene && v.scene !== key ||
        v.broad && v.broad !== key || v.sceneTitle && v.sceneTitle !== key)) return false;
    const same = recent.filter(v => v.scene === key && v.sceneTitle === key && v.checked === key &&
      v.winner.scene_check.named === true);
    return same.length >= 3 && same.filter(v => v.gallery === key).length >= 2 &&
      same.filter(v => v.winner.scene_check.clear === true).length >= 2 &&
      same.some(v => v.check.clear === true && v.winner.scene_check.visual === true &&
        v.winner.scene_check.supported === true && v.winner.scene_check.clear === true);
  }

  // The expanded gallery can contradict the nearest pilot still. Two
  // different frames are needed to delay a competing result. Each frame
  // contributes just one observation even when several encoders agree.
  function sceneEvidence(recent, constraint) {
    const keys = new Set(recent.map(v => v.scene).filter(Boolean));
    const repeated = [...keys].filter(k => recent.filter(v => v.scene === k).length >= 2);
    if (repeated.length !== 1) return null;
    const key = repeated[0];
    if (constraint && constraint !== key || recent.some(v =>
        v.printed && v.printed !== key || v.strip && v.strip !== key)) return null;
    const votes = recent.filter(v => v.scene === key).map(v => v.winner.scene_check);
    const pick = showPoster(votes, key);
    if (!pick) return null;
    const clear = votes.filter(v => v.clear === true).length;
    const named = votes.filter(v => v.named === true).length;
    const supported = votes.filter(v => v.named === true || v.supported === true).length;
    const full = recent.length === 5;
    const visual = votes.filter(v => v.visual === true && v.supported === true).length;
    if (!clear && full && named >= 4 && visual && votes.filter(v => v.supported === true).length >= 2 &&
        matchingShowArt(recent, key, pick)) return {key, pin:true, card:{...pick, gallery:true}};
    // Similar shows in a franchise can leave the margins small throughout.
    // Only offer the exact series on demand when both image encoders and the
    // large title list repeatedly point at it, and no strong rival persists.
    if (!clear && full && named >= 4 &&
        recent.filter(v => v.scene === key && v.context === key &&
          v.winner.scene_check.named === true && v.winner.scene_check.supported === true).length >= 3 &&
        recent.some(v => v.scene === key && v.sceneTitle === key) &&
        !recent.some(v => v.scene && v.scene !== key || v.sceneTitle && v.sceneTitle !== key ||
          v.movie && recent.filter(x => x.movie === v.movie).length >= 3) &&
        recent.filter(v => v.movie && v.winner.movie_check.clear === true).length < 2) {
      return {key, pin:false, card:{...pick, gallery:true}};
    }
    if (!clear || !supported) return null;
    if (!named && clear >= 4 && confirmedScenes(recent, key))
      return {key, pin:true, card:{...pick, gallery:true}};
    const unanimous = clear === 4 && supported === 4 && named >= 2;
    const both = full && visual > 0 && votes.filter(v => v.supported === true).length >= 3 &&
      votes.filter(v => v.clear === true && v.supported === true).length >= 2 &&
      !recent.some(v => v.movie && v.winner.movie_check.clear === true || v.scene && v.scene !== key &&
        (v.winner.scene_check.named === true || v.winner.scene_check.clear === true ||
          v.winner.scene_check.supported === true));
    const pin = (full || unanimous) && votes.length >= 3 && supported >= 2 && (named > 0 || visual >= 3 || both);
    // A single colour or texture match can repeat across a whole scene.
    // With no matching name, require a second corroborated frame even to
    // offer the show on request. Keep the key to gate weaker fallbacks.
    const suggest = full && (named > 0 || supported >= 2) &&
      (votes.length >= 3 || clear === 2 && supported === 2 && named > 0) ||
      earlySceneGuess(recent, key);
    return {key, pin, card:pin || suggest ? {...pick, gallery:true} : null};
  }

  function pendingSeries(recent, key) {
    if (recent.length >= 5 || !key.startsWith('series:')) return false;
    return recent.some(v => (v.gallery && v.gallery !== key &&
      (v.checked === v.gallery || v.title === v.gallery) &&
      recent.filter(x => x.gallery === v.gallery).length >= 2) ||
      (v.broad && v.broad !== key && recent.filter(x => x.broad === v.broad).length >= 2));
  }

  function movieCard(key, votes, requireYear = false) {
    const hint = votes[0]?.hint;
    if (typeof hint?.target_id !== 'string' || 'movie:' + hint.target_id !== key ||
        typeof hint.title !== 'string' || !clean(hint.title) ||
        (requireYear || hint.year != null) &&
          (!Number.isInteger(hint.year) || hint.year < 1800 || hint.year > 2099) ||
        votes.some(v => v.hint?.target_id !== hint.target_id || v.hint.title !== hint.title ||
          v.hint.year !== hint.year)) return null;
    const id = hint.target_id;
    return {title:hint.title, target_scope:'movie', target_id:id, year:hint.year,
      thumbnail:true, imdb_url:id.startsWith('tt') ? 'https://www.imdb.com/title/' + id + '/' : null};
  }

  // When the two leading names are the original and a numbered sequel,
  // only identify the family. The displayed picture belongs to the base
  // film and is explicitly labelled as an example.
  function relatedMovies(recent) {
    if (recent.length < 5 || recent.some(v => v.strip || v.printed || v.titleStill ||
        v.scene && (v.winner.scene_check.clear === true || v.winner.scene_check.named === true ||
          v.winner.scene_check.supported === true || recent.filter(x => x.scene === v.scene).length > 1) ||
        v.broad && recent.filter(x => x.broad === v.broad || x.scene === v.broad).length > 1)) return null;
    const votes = recent.filter(v => v.pair && movieKey(v.winner.movie_pair.family))
      .map(v => v.winner.movie_pair);
    if (votes.length < 3) return null;
    const root = votes[0].family;
    const keys = new Set(votes.map(v => v.key));
    if (votes.some(v => v.family !== root) || recent.some(v => v.pair && !keys.has(v.pair) &&
        v.winner.movie_pair.strong === true || v.movie && !keys.has(v.movie) && v.movie !== root)) return null;
    const base = movieCard(root, votes.map(v => ({hint:v.base})), true);
    if (!base) return null;
    for (const key of keys) {
      const card = movieCard(key, votes.filter(v => v.key === key), true);
      if (!card || (key === root ? card.title !== base.title || card.year !== base.year : card.year <= base.year)) return null;
    }
    return {title:base.title, familyOnly:true, thumbnail:true, target_id:base.target_id};
  }

  // Catalogue relationships can lower the specificity of a disputed
  // result. They never nominate a film, episode or series on their own.
  function franchiseExample(pick, rows) {
    const title = rows[0]?.franchise;
    if (!pick || typeof title !== 'string' || title.trim() !== title || title === pick.title ||
        !/^[\p{L}\d][\p{L}\d &(),.:\-«»×]{1,95}$/u.test(title) ||
        rows.some(v => v.franchise !== title || v.hint?.target_id !== pick.target_id ||
          v.hint.title !== pick.title)) return null;
    return {title, familyOnly:true, thumbnail:true, target_id:pick.target_id,
      showSource:pick.showSource, example:pick.title};
  }

  function disputedFranchise(recent, show) {
    if (recent.length < 5 || recent.some(v => v.strip || v.printed || v.broad && v.broad !== show.key ||
        v.scene && v.scene !== show.key || v.movie && v.winner.movie_check.clear === true ||
        v.pair && v.winner.movie_pair.strong === true)) return null;
    const rows = recent.filter(v => v.scene === show.key && v.winner?.scene_evaluated === true);
    if (rows.filter(v => v.sceneTitle === show.key && v.winner.scene_check.named === true).length < 4 ||
        rows.filter(v => v.winner.scene_check.clear === true).length < 3) return null;
    return franchiseExample(show.card, rows.map(v => v.winner.scene_check));
  }

  // Even a unanimous film poster can be for a different instalment.
  // Suppress an unnamed show suggestion when both film comparisons
  // repeatedly disagree with it. Only a verified collection can replace it.
  function disputedShowGuess(recent, show) {
    if (!show?.card || show.pin || show.card.familyOnly || recent.length < 5 ||
        recent.some(v => v.printed || v.strip || v.sceneTitle || v.title === show.key ||
          v.broad === show.key || v.checked === show.key || v.gallery === show.key ||
          v.scene && v.winner.scene_check.named === true)) return null;
    // A single weak vote for a third candidate can prevent an exact film
    // match. It need not block the wider, explicitly labelled family.
    const narrow = recent.filter(v => v.titleStill);
    if (narrow.length > 1 || narrow.some(v => v.clearStill || v.key === show.key)) return null;
    const key = recent[0].pair;
    if (!key || !recent.every(v => v.pair === key && v.winner.movie_pair.supported === true &&
        !v.winner.movie_pair.family && (!v.movie || v.movie === key)))
      return null;
    const pairs = recent.map(v => v.winner.movie_pair);
    const evidence = recent.filter(v => v.movie === key && v.winner.movie_check.named === true &&
      v.winner.movie_check.supported === true && v.winner.movie_pair.ahead === true &&
      v.winner.movie_pair.separated === true).map(v => v.winner.movie_check);
    if (evidence.length < 3 || evidence.filter(v => v.clear === true).length < 2 ||
        pairs.filter(v => v.strong === true).length < 2 || !pairs.some(v => v.strong === true && v.clear === true))
      return null;
    const rows = [...pairs,...evidence];
    const pick = movieCard(key, rows, true);
    return pick && {card:franchiseExample(pick, rows)};
  }

  // Compare the same frames, not totals from two correlated movie
  // rankings. A weak TV lead can come from the name alone, or from the
  // style of an unrelated cartoon in the much smaller still gallery.
  function resolveSceneConflict(recent, show) {
    if (recent.length !== 5 || !show?.card || show.card.familyOnly ||
        recent.some(v => v.winner?.scene_evaluated !== true || v.strip || v.printed ||
          v.broad === show.key || v.gallery || v.title === show.key || v.checked === show.key)) return null;
    const covers = recent.filter(v => v.broad);
    if (covers.length > 2 || covers.some(v => v.winner.series_check.clear === true ||
        v.winner.series_check.poster === true)) return null;
    const pairs = recent.filter(v => v.pair);
    const key = pairs[0]?.pair;
    if (pairs.length < 4 || pairs.some(v => v.pair !== key || v.winner.movie_pair.strong !== true ||
        v.winner.movie_pair.family || v.winner.movie_pair.franchise) ||
        recent.some(v => v.movie && (v.movie !== key || v.winner.movie_check.franchise)) ||
        rivalStills(recent, key)) return null;
    const clear = pairs.filter(v => v.winner.movie_pair.clear === true && v.winner.movie_pair.supported === true);
    const backed = clear.filter(v => v.movie === key && v.winner.movie_check.clear === true &&
      v.winner.movie_check.named === true && v.winner.movie_check.supported === true);
    if (clear.length < 3 || backed.length < 2 || !backed.some(v => v.winner.movie_pair.ahead === true)) return null;
    const card = movieCard(key, [...pairs.map(v => v.winner.movie_pair),
      ...recent.filter(v => v.movie).map(v => v.winner.movie_check)], true);
    if (!card || familyOnly(card)) return null;
    const scenes = recent.filter(v => v.scene === show.key).map(v => v.winner.scene_check);
    const stills = recent.filter(v => v.titleStill && v.key !== key);
    if (show.pin) {
      // The title fits but neither independent scene check backs this
      // show. A movie with no clear lead across catalogues stays optional.
      if (stills.length || covers.length || recent.filter(v => v.sceneTitle).length > 1 ||
          scenes.some(s => s.visual === true || s.supported === true) ||
          scenes.filter(s => s.clear === true).length > 1) return null;
    } else {
      // Discount at most two weak matches to a third work. Require a
      // verified background and a joint movie lead on every frame.
      if (stills.length > 2 || stills.some(v => v.clearStill || v.key === show.key) ||
          recent.some(v => v.sceneTitle || v.scene && v.winner.scene_check.named === true) ||
          backed.length !== 5 || backed.some(v => v.winner.movie_check.visual !== true ||
            v.winner.movie_pair.ahead !== true) ||
          backed.filter(v => v.winner.movie_pair.separated === true).length < 3) return null;
    }
    return {pin:!show.pin, card:{...card, pairedFilm:true}};
  }

  // Film and TV catalogues can both rank the same visual style first.
  // Use three distinct joint winners with two backdrop checks. Without
  // those checks require all five frames and no name support for the show.
  function filmOverShow(recent, film, show) {
    if (recent.length < 5 || !film?.card || film.card.familyOnly || !show?.card ||
        recent.some(v => v.strip || v.printed || v.titleStill ||
          v.gallery === show.key || v.title === show.key || v.checked === show.key) ||
        recent.filter(v => v.broad === show.key).length >= 2) return null;
    const key = 'movie:' + film.card.target_id;
    if (recent.some(v => v.pair && v.pair !== key && v.winner.movie_pair.strong === true ||
        v.movie && v.movie !== key && v.winner.movie_check.clear === true)) return null;
    const rows = recent.filter(v => v.pair === key && v.winner.movie_pair.strong === true &&
      v.winner.movie_pair.clear === true && v.winner.movie_pair.ahead === true && !v.winner.movie_pair.family);
    if (rows.length < 3 || !rows.some(v => v.winner.movie_pair.separated === true)) return null;
    const backed = rows.filter(v => v.movie === key && v.winner.movie_pair.supported === true &&
      v.winner.movie_check.named === true && v.winner.movie_check.supported === true);
    const clear = backed.filter(v => v.winner.movie_check.clear === true);
    if (clear.length < 2) return null;
    const unanimous = rows.length === 5 && backed.length >= 3 &&
      rows.every(v => v.winner.movie_pair.supported === true && v.winner.movie_pair.separated === true) &&
      !recent.some(v => v.sceneTitle || v.scene && v.winner.scene_check.named === true);
    if (!unanimous && clear.filter(v => v.winner.movie_check.visual === true).length < 2) return null;
    const card = movieCard(key, [...rows.map(v => v.winner.movie_pair),
      ...backed.map(v => v.winner.movie_check)], true);
    return card && {...card, pairedFilm:true};
  }

  // Avoid choosing between two conflicting film matches. Series have a
  // separate cross-gallery check, including the larger catalogue of scenes.
  function rivalStills(recent, key) {
    return recent.some(v => v.still?.startsWith('movie:') && v.still !== key && recent.filter(x =>
      x.still === v.still && x.clearStill && x.key === v.still && x.visual).length >= 3);
  }

  // The joint score can recover a film with a second-place poster. It
  // shares inputs with the original check, so do not sum the two vote counts.
  function pairedMovie(recent) {
    if (recent.length < 5 || recent.some(v => v.strip || v.pair && v.winner.movie_pair.family)) return null;
    const keys = new Set(recent.filter(v => v.pair && v.winner.movie_pair.strong === true).map(v => v.pair));
    if (keys.size !== 1) return null;
    const [key] = keys;
    if (recent.some(v => v.printed && v.printed !== key || v.titleStill && v.key !== key ||
        v.movie && v.movie !== key && v.winner.movie_check.clear === true)) return null;
    const votes = recent.filter(v => v.pair === key).map(v => v.winner.movie_pair);
    const card = movieCard(key, votes, true);
    if (!card || rivalStills(recent, key)) return null;
    const strong = votes.filter(v => v.strong === true);
    const clear = strong.filter(v => v.clear === true).length;
    const backed = strong.filter(v => v.supported === true).length;
    const matches = recent.filter(v => v.movie === key && v.winner.movie_check.hint?.target_id === card.target_id &&
      v.winner.movie_check.named === true);
    if (!clear || strong.length < 2) return null;
    const family = familyOnly(card);
    if (family) {
      // Similar artwork and costumes can identify the franchise without
      // distinguishing a sequel or spin-off. Never assert its year or ID.
      if (votes.length < 4 || strong.length < 3 || !backed || !matches.some(v =>
          v.winner.movie_check.clear === true && v.title === key && v.checked === key)) return null;
      return {pin:false, card:family};
    }
    if (recent.some(v =>
        v.scene && recent.filter(x => x.scene === v.scene).length >= 2 ||
        v.broad && recent.filter(x => x.broad === v.broad).length >= 2 ||
        v.context && recent.filter(x => x.context === v.context).length >= 3)) return null;
    if (backed < 2) {
      // The separate title prompts can support a strong poster lead, but
      // only a unanimous winner over both catalogues can pin the film.
      if (votes.length < 4 || strong.length < 3) return null;
      const aligned = recent.filter(v => v.pair === key && v.winner.movie_pair.strong === true &&
        v.checked === key && v.check.hint?.target_id === card.target_id &&
        v.check.hint.title === card.title && v.check.hint.year === card.year);
      if (aligned.length < 2) return null;
      const ahead = votes.every(v => v.ahead === true);
      if (clear < 2 && !(ahead && aligned.some(v =>
          v.title === key && v.winner.movie_pair.clear === true))) return null;
      const pin = ahead && strong.length === 5 && clear >= 4 && aligned.length >= 3 &&
        strong.filter(v => v.separated === true).length >= 2;
      return {pin, card:{...card, pairedFilm:true}};
    }
    const pin = votes.length >= 4 && clear >= 2 && backed >= 3 &&
      (matches.length > 0 || votes.length === 5 && clear >= 3);
    return {pin, card:{...card, pairedFilm:true}};
  }

  // One observation per distinct frame. A good poster match needs evidence
  // from a separate backdrop or the two title rankings. Never reuse a
  // different movie's picture or derive a link from an unverified hint.
  function movieEvidence(recent) {
    if (recent.length < 5 || recent.some(v => v.strip)) return null;
    const repeated = [...new Set(recent.filter(v => v.movie &&
      recent.filter(x => x.movie === v.movie).length >= 2).map(v => v.movie))];
    if (repeated.length !== 1) return null;
    const [key] = repeated;
    if (recent.some(v => v.printed && v.printed !== key || v.titleStill && v.key !== key)) return null;
    const votes = recent.filter(v => v.movie === key).map(v => v.winner.movie_check);
    const card = movieCard(key, votes);
    if (!card || rivalStills(recent, key) ||
        votes.some(v => !(v.named === true || v.visual === true && v.clear === true))) return null;
    const clear = votes.filter(v => v.clear === true).length;
    const named = votes.filter(v => v.named === true).length;
    const visual = votes.filter(v => v.visual === true && v.clear === true);
    // A modest lead on every distinct frame can be useful when the other
    // title model independently backs the same catalogue ID three times.
    const steady = named === 5 && votes.filter(v => v.supported === true).length >= 4 &&
      recent.filter(v => v.checked === key && v.check.hint?.target_id === card.target_id).length >= 3;
    const strong = steady || votes.length >= 3 && clear > 0 && (named >= 2 ||
      visual.length >= 3 && visual.filter(v => v.supported === true).length >= 2);
    if (!strong && !(clear >= 2 && named >= 2)) return null;
    const family = familyOnly(card);
    const confirmed = strong && clear >= 2 && named >= 2 &&
      votes.filter(v => v.supported === true).length >= 2;
    return {pin:strong && !family, confirmed, card:family || {...card, filmArt:true}};
  }

  // A repeated close-up can fool both small pilot rankings. If the large
  // scene gallery repeatedly favours a single show, wait for a second clear
  // still or independent movie evidence. Context is never a nomination.
  function disputedPilotMovie(recent, key) {
    if (recent.some(v => v.movie === key || v.printed === key || v.winner?.near_duplicate) ||
        recent.filter(v => v.still === key && v.clearStill).length >= 2) return false;
    return recent.some(v => v.context && recent.filter(x => x.context === v.context).length >= 3);
  }

  // A close match to one of the pilot's few stills can identify a prop
  // instead of the film. Count frames once and never nominate the rival.
  function disputedStill(recent, key) {
    if (recent.some(v => v.winner?.near_duplicate || v.printed === key || v.movie === key ||
        v.pair === key && v.winner.movie_pair.strong === true)) return false;
    const strong = recent.filter(v => v.pair && v.pair !== key && v.winner.movie_pair.strong === true);
    return strong.some(v => {
      const votes = strong.filter(x => x.pair === v.pair);
      if (votes.length < 2) return false;
      const checks = votes.filter(x => x.movie === v.pair && x.winner.movie_check.named === true &&
        x.winner.movie_check.clear === true);
      if (!checks.length) return false;
      return Boolean(movieCard(v.pair, [...votes.map(x => x.winner.movie_pair),
        ...checks.map(x => x.winner.movie_check)], true));
    });
  }

  // The original stills and title list cover only nine shows. Their
  // strongest match can be misleading for a scene from a different show.
  // When the second gallery was actually consulted, require more evidence
  // on two separate shots, including for a guess opened by the viewer.
  function supportedCandidate(recent, key, manual = false) {
    if (key.startsWith('movie:')) return !disputedPilotMovie(recent, key) && !disputedStill(recent, key);
    if (!key.startsWith('series:') || recent.some(v => v.winner?.near_duplicate) ||
        recent.filter(v => v.winner?.scene_evaluated === true).length < 3) return true;
    // Both narrow title prompts can pick the same lookalike even on every
    // frame. Require some support beyond that list before locking it in.
    if (recent.some(v => v.strip && v.strip !== key || v.printed && v.printed !== key)) return false;
    // Two small galleries can disagree even when each looks conclusive
    // on its own. Wait for wider evidence before offering the weaker show.
    if (!recent.some(v => v.scene === key || v.broad === key || v.strip === key || v.printed === key)) {
      const aligned = recent.filter(v => v.still?.startsWith('series:') && v.still !== key && v.title === v.still);
      if (aligned.some(v => aligned.filter(x => x.still === v.still).length >= 3)) return false;
    }
    if (!recent.some(v => v.scene === key || v.broad === key || v.strip === key || v.printed === key) &&
        recent.filter(v => v.gallery === key).length < (manual ? 1 : 2)) return false;
    const rival = recent.some(v => v.scene && v.scene !== key && recent.filter(x =>
      x.scene === v.scene && (x.winner.scene_check.named === true ||
        x.winner.scene_check.supported === true || x.winner.scene_check.clear === true)).length >= 2);
    if (rival && !recent.some(v => v.scene === key && v.winner.scene_check.clear === true)) return false;
    return recent.filter(v => v.scene === key || v.gallery === key || v.broad === key ||
      v.checked === key || v.printed === key || v.strip === key).length >= 2;
  }

  function widerSupport(recent, key) {
    return recent.filter(v => v.winner?.scene_evaluated === true).length < 3 ||
      recent.some(v => v.movie === key || v.scene === key || v.gallery === key || v.broad === key ||
        v.strip === key || v.printed === key);
  }

  // Both title prompts use the same short list of shows. Without even a
  // single wider match they cannot vouch for a guess about a close-up.
  function allowTitleGuess(recent, key) {
    return supportedCandidate(recent, key, true) && (!key.startsWith('series:') || widerSupport(recent, key));
  }

  // A single weak image can sway the small title ranking. Wait if the
  // second ranking repeatedly prefers a different work. Do not promote it.
  function disputedTitle(recent, key) {
    if (!key.startsWith('movie:') || recent.some(v => v.checked === key || v.movie === key ||
        v.printed === key || v.still === key && v.clearStill || v.winner?.near_duplicate) ||
        recent.filter(v => v.still === key).length >= 2) return false;
    return recent.some(v => v.checked && recent.filter(x => x.checked === v.checked).length >= 3);
  }

  function disputedShow(leads, key) {
    // A reference flag can mean only weak resemblance. When there is no
    // matching nearest still, look for a consistent conflicting title.
    if (!key.startsWith('series:') || leads.some(v =>
      v.still === key || v.title === key || v.checked === key && v.check.clear === true)) return false;
    return leads.filter(v => v.check).length >= 3 &&
      leads.some(v => v.title && leads.filter(x => x.title === v.title).length >= 3);
  }

  function disputedMovie(recent, key) {
    // Close-ups can match one still several times by tiny margins. If
    // neither title ranking supports that film, wait for the full window.
    if (!key.startsWith('movie:') || recent.some(v => v.title === key || v.checked === key ||
        v.still === key && v.clearStill || v.key === key && v.winner.near_duplicate)) return false;
    const rivals = recent.filter(v => v.checked && v.checked !== key);
    if (recent.length < 5) return rivals.length > 0;
    return rivals.some(v => v.check.clear === true &&
      rivals.filter(x => x.checked === v.checked).length >= 3);
  }

  // A repeated but weak resemblance in the pilot can disagree with three
  // different frames in the title ranking. Neither candidate is safe to
  // suggest without a matching still, an independent title or a wider vote.
  function splitMovieGuess(recent, key) {
    if (!movieKey(key) || recent.filter(v => v.winner?.scene_evaluated === true).length < 3 ||
        recent.some(v => v.movie || v.pair || v.printed || v.winner?.near_duplicate ||
          v.still === key || v.title === key || v.checked === key)) return false;
    return recent.some(v => movieKey(v.title) && recent.filter(x => x.title === v.title).length >= 3 &&
      !recent.some(x => x.checked === v.title || x.still === v.title || x.title === v.title && x.titlePlot));
  }

  // Wait for the whole window. Similar artwork can dominate the first few
  // frames even when both title encoders identify a different show later.
  function seriesChoice(recent) {
    if (recent.length < 5) return null;
    const key = recent.find(v => v.gallery && recent.filter(x => x.gallery === v.gallery).length >= 3)?.gallery;
    if (!key || !supportedCandidate(recent, key) || recent.some(v => v.printed && v.printed !== key)) return null;
    const checks = recent.filter(v => v.checked === key);
    if (checks.length < 3 || !checks.some(v => v.check.clear === true)) return null;
    const votes = recent.filter(v => v.gallery === key);
    if (votes.filter(v => v.checked === key || v.title === key).length < 2) return null;
    const support = votes.map(v => v.candidates.find(hit => hit.reference && hit.thumbnail &&
      frameVote(hit).key === key)).filter(Boolean);
    return support.length >= 2 ? {...showOnly(support[0]), gallery:true} : null;
  }

  // One vote per frame in each ranking. Never count multiple episode
  // candidates in a single frame as multiple observations of a show.
  function vote(hits, fingerprint) {
    if (state.choice || !fingerprint) return;
    const picture = pictureKey(fingerprint, hits[0]);
    if (state.recent?.some(v => repeatedPicture(v.fingerprint, picture))) return;
    const row = frameVote(hits[0]);
    row.check = row.winner?.title_check;
    row.checked = workVote(row.check?.key);
    const gallery = workVote(row.winner?.series_vote);
    row.gallery = gallery?.startsWith('series:') ? gallery : null;
    const broad = workVote(row.winner?.series_check?.key);
    row.broad = broad?.startsWith('series:') ? broad : null;
    const scene = workVote(row.winner?.scene_check?.key);
    row.scene = scene?.startsWith('series:') ? scene : null;
    const sceneTitle = workVote(row.winner?.scene_title);
    row.sceneTitle = row.winner?.scene_evaluated === true && sceneTitle?.startsWith('series:') ? sceneTitle : null;
    const context = workVote(row.winner?.scene_context);
    row.context = row.winner?.scene_evaluated === true && context?.startsWith('series:') ? context : null;
    row.movie = movieKey(row.winner?.movie_check?.key);
    row.pair = row.winner?.scene_evaluated === true ? movieKey(row.winner.movie_pair?.key) : null;
    const strip = workVote(row.winner?.series_strip);
    row.strip = strip?.startsWith('series:') ? strip : null;
    const caution = workVote(row.winner?.series_caution);
    row.caution = caution?.startsWith('series:') ? caution : null;
    row.printed = workVote(row.winner?.printed_title) || movieKey(row.winner?.printed_title);
    row.candidates = hits.slice(0, 3);
    row.fingerprint = picture;
    row.references = new Set(hits.filter(hit => hit.reference).map(hit => frameVote(hit).key));
    const recent = [...(state.recent || []), row].slice(-5);
    state.recent = recent;
    // Recompute the unopened guess from this window. A majority can still
    // be valid when the newest frame disagrees, but eventually expires.
    state.suggestion = null;
    // Three everyday-scene hints can suppress an optional guess. They cannot
    // veto a corroborated card, change a manual search, or unlock a choice.
    const allowGuess = recent.filter(v => v.winner?.nonfilm_hint === true).length < 3;
    const factual = v => v.winner?.documentary_hint === true;
    const documentary = recent.filter(factual).length >= 3;
    const copy = recent.some(v => v.winner?.near_duplicate);
    // A figurine may resemble a character on every frame of a product video.
    // Use this only before a card has been opened and never on a close copy.
    const object = recent.filter(v => v.winner?.object_hint === true).length >= 3;
    // Cars and streets can match the title, plot and even the poster of
    // the same film. Count traffic cues separately from toy footage.
    const street = recent.filter(v => v.winner?.street_hint === true).length >= 3;
    if (!copy && (object || street)) return;
    if (copy && !object && allowGuess && !documentary) {
      const supported = supportedCopy(recent);
      if (supported) {
        state.choice = supported;
        return;
      }
    }
    const consensus = !copy && seriesConsensus(recent);
    const wide = consensus || (!copy && seriesCaution(recent));
    let sceneMatch = null;
    if (!copy && allowGuess && !documentary) {
      sceneMatch = sceneEvidence(recent, wide);
      if (!sceneMatch?.pin) sceneMatch = titledScene(recent, wide || sceneMatch?.key) || sceneMatch;
      if (sceneMatch?.card && disputedScene(recent, sceneMatch.key))
        sceneMatch = {key:sceneMatch.key, pin:false, card:disputedFranchise(recent, sceneMatch)};
    }
    const constraint = wide || sceneMatch?.key;
    // Two unnamed show similarities can simply reflect the same animation
    // technique. Only override that delay when the show has no card or name
    // support, and at least three pictures agree on the film.
    const film = !copy && !wide && allowGuess && !documentary && movieEvidence(recent);
    const related = !copy && !wide && allowGuess && !documentary && relatedMovies(recent);
    const paired = !copy && !wide && allowGuess && !documentary && !film ? pairedMovie(recent) : null;
    const weakScene = sceneMatch && !sceneMatch.card && !recent.some(v =>
      v.scene === sceneMatch.key && v.winner.scene_check.named === true ||
      v.broad === sceneMatch.key || v.checked === sceneMatch.key || v.title === sceneMatch.key);
    if (allowGuess && !copy) {
      // Scene matches are evaluated only for non-documentary video.
      // Never replace a printed title, a broad poster match or a choice
      // which has already been presented to the viewer.
      const verifiedFilm = film && filmOverShow(recent, film, sceneMatch);
      const conflict = !verifiedFilm && !wide && resolveSceneConflict(recent, sceneMatch);
      if (conflict) {
        if (conflict.pin) state.choice = conflict.card;
        else state.suggestion = conflict.card;
        return;
      }
      const corroborated = printedChoice(recent) || (!documentary && labelledSeries(recent, constraint)) ||
        verifiedFilm ||
        (sceneMatch?.pin && sceneMatch.card) || (!documentary &&
        (!constraint || recent.filter(v => v.gallery === constraint).length >= 3) && seriesChoice(recent)) ||
        (!related && film?.pin && (!constraint || weakScene && film.confirmed) && film.card) ||
        (paired?.pin && !constraint && paired.card);
      if (corroborated) {
        state.choice = corroborated;
        return;
      }
    }
    const disputed = disputedShowGuess(recent, sceneMatch);
    if (disputed) {
      state.suggestion = disputed.card;
      return;
    }
    if (related) {
      state.suggestion = related;
      return;
    }
    const leader = recent.find(v => v.key && recent.filter(x => x.key === v.key).length >= 3);
    if (constraint && leader?.key !== constraint) {
      const pick = consensus && allowGuess && !documentary && picturedSeries(recent, consensus);
      if (pick?.byPoster) state.choice = pick;
      else if (sceneMatch?.card) state.suggestion = sceneMatch.card;
      else if (pick) state.suggestion = pick;
      else if (paired?.card.familyOnly) state.suggestion = paired.card;
      return;
    }
    if (leader && supportedCandidate(recent, leader.key)) {
      if (!film && !paired && splitMovieGuess(recent, leader.key)) return;
      if (!copy && pendingSeries(recent, leader.key)) return;
      if (conflictingTitles(recent, leader.key)) return;
      const leads = recent.filter(v => v.key === leader.key);
      const latest = leads.at(-1);
      // A repeated shot of the same cast or set cannot determine an episode.
      const duplicate = leads.find(v => v.id === latest.id && v.winner.near_duplicate);
      const pick = duplicate && leads.filter(v => v.id === latest.id).length >= 3
        ? duplicate.winner : workCard(latest);
      if (row.key === leader.key && visualSupport(recent, row.key)) {
        state.choice = pick;
        return;
      }
      const plotOnly = !leads.some(v => v.visual || v.title === leader.key || v.checked === leader.key);
      // Repeated plot details can match an unrelated film. A poster that
      // we can display does not mean it resembled any frame in the video.
      const unverified = plotOnly && !widerSupport(recent, leader.key);
      if (!unverified && pick.thumbnail === true && allowGuess &&
          !disputedShow(leads, leader.key) && !disputedMovie(recent, leader.key) &&
          !(documentary && plotOnly && leads.filter(factual).length >= 2)) state.suggestion = pick;
    }
    if (recent.length < 5 || constraint) return;
    // A nearest-still majority must overlap the retrieved candidates on
    // multiple frames. Three clear margins can compensate for one rank miss.
    for (const v of recent) {
      if (!v.clearStill || v.key !== v.still || !v.visual || !supportedCandidate(recent, v.still)) continue;
      const same = recent.filter(x => x.still === v.still);
      if (same.length < 3 || same.filter(x => x.references.has(v.still)).length < 2) continue;
      if (!visualSupport(recent, v.still)) continue;
      if (same.filter(x => x.key === v.still && x.visual).length >= 2 ||
          same.filter(x => x.clearStill).length >= 3) {
        state.choice = workCard(v);
        return;
      }
    }
    // A title majority needs support from an illustration or agreement with
    // distinct plot rankings on more than one frame. Otherwise it stays optional.
    for (const v of recent) {
      if (!v.title || !supportedCandidate(recent, v.title)) continue;
      const votes = recent.filter(x => x.title === v.title);
      if (votes.length < 3) continue;
      if (disputedTitle(recent, v.title)) return;
      const supported = votes.find(x => x.titleStill);
      if (supported) {
        state.choice = workCard(supported);
        return;
      }
      const aligned = votes.find(x => x.titlePlot);
      if (aligned && votes.filter(x => x.inPlots).length >= 2) {
        const hit = workCard(aligned);
        const family = familyOnly(hit);
        if (family) {
          if (family.thumbnail === true && allowGuess && !documentary) state.suggestion = family;
        } else state.choice = {...hit, titlePlot:true};
        return;
      }
      if (!allowGuess || documentary || state.suggestion) continue;
      const backed = recent.filter(x => x.check).length < 3 ||
        recent.filter(x => x.checked === v.title).length >= 2 ||
        votes.filter(x => x.inPlots).length >= 2;
      state.suggestion = visualGuess(recent, v.title) ||
        (backed && allowTitleGuess(recent, v.title) ? titleSuggestion(v.title, v.hint) : null);
    }
    if (allowGuess && !documentary && !state.suggestion) {
      state.suggestion = film?.card || paired?.card || checkedGuess(recent);
    }
  }

  function showOnly(hit) {
    const art = hit.series_art;
    if (art && hit.thumbnail === true && art.target_id === hit.series_imdb_id &&
        art.series_imdb_id === hit.series_imdb_id && clean(art.title) === clean(hit.series_title)) {
      const pick = showPoster([{hint:art}], 'series:' + hit.series_imdb_id);
      if (pick) return pick;
    }
    return {title:hit.series_title, imdb_url:'https://www.imdb.com/title/' + hit.series_imdb_id + '/',
      target_id:hit.target_id, thumbnail:hit.thumbnail, seriesOnly:true};
  }

  const reveal = node('button', 'st-reveal', 'Показать догадку');
  reveal.type = 'button';
  reveal.addEventListener('click', event => {
    if (!event.isTrusted || !auto) return;
    const clip = reconcile();
    if (!clip?.suggestion || clip.manual || clip.choice) return;
    clip.choice = familyOnly(clip.suggestion) || clip.suggestion;
    clip.openedGuess = true;
    clip.suggestion = null;
    clip.hits = [clip.choice];
    render();
  });
  let renderedChoice = null;
  let suggestionClip = null;
  let revision = 0;
  function pictureSource(photo) {
    const src = photo?.dataUrl;
    if (typeof src !== 'string' || src.length > 350000 ||
        !/^data:image\/jpeg;base64,\/9j\/[a-zA-Z0-9+/]+={0,2}$/.test(src)) throw Error('Invalid image');
    return src;
  }

  // Only an explicit action changes the picture. Capture, recognition and
  // later video frames do not move the selection, zoom or keyboard focus.
  function addPhotoControls(slot, zoom, hit, name, clip, version, count) {
    if (hit.familyOnly || !/^tt[0-9]{7,12}$/.test(hit.target_id) || ![2, 3].includes(count)) return;
    const nav = node('div', 'st-gallery');
    const prev = node('button', 'st-prev', '‹');
    const next = node('button', 'st-next', '›');
    const label = node('span', 'st-position');
    label.setAttribute('aria-live', 'polite');
    const page = node('span', 'st-page');
    page.setAttribute('aria-hidden', 'true');
    prev.type = next.type = 'button';
    prev.setAttribute('aria-label', 'Предыдущее фото «' + name + '»');
    next.setAttribute('aria-label', 'Следующее фото «' + name + '»');
    let number = 1, busy = false;
    const current = () => state === clip && reconcile() === clip && version === revision;
    function describe() {
      const type = hit.seriesOnly ? (number === 1 ? 'Постер' : 'Кадр из сериала') : 'Фото';
      label.textContent = type + ' · ' + number + ' из ' + count;
      page.textContent = number + '/' + count;
    }
    async function move(event, step) {
      if (!event.isTrusted || busy || !current()) return;
      const target = 1 + (number - 1 + step + count) % count;
      busy = true;
      nav.setAttribute('aria-busy', 'true');
      try {
        const reply = await relay({type:'preview', targetId:hit.target_id,
          videoKey:clip.key, number:target});
        if (!current()) return;
        if (reply?.count !== count) throw Error('Gallery changed');
        const img = node('img', 'st-photo');
        img.alt = 'Иллюстрация к «' + name + '», ' + target + ' из ' + count;
        img.src = pictureSource(reply);
        if (img.decode) await img.decode();
        if (!current()) return;
        zoom.replaceChildren(img);
        number = target;
        describe();
      } catch {
        if (current()) {
          label.textContent = 'Нет фото · ' + number + ' из ' + count;
          page.textContent = 'Нет';
        }
      } finally {
        busy = false;
        nav.setAttribute('aria-busy', 'false');
      }
    }
    prev.addEventListener('click', event => move(event, -1));
    next.addEventListener('click', event => move(event, 1));
    slot.addEventListener('keydown', event => {
      if (!event.isTrusted || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey ||
          !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      event.preventDefault();
      event.stopPropagation();
      move(event, event.key === 'ArrowLeft' ? -1 : 1);
    });
    describe();
    nav.append(prev, label, page, next);
    slot.dataset.gallery = 'true';
    slot.append(nav);
  }

  async function loadPhoto(slot, hit, name, clip, version) {
    try {
      const photo = await relay({type:'preview', targetId:hit.target_id, videoKey:clip.key});
      if (state !== clip || version !== revision) return;
      const src = pictureSource(photo);
      const img = node('img', 'st-photo');
      img.alt = 'Иллюстрация к «' + name + '»';
      img.addEventListener('load', () => {
        if (img.naturalWidth > img.naturalHeight && hit === clip.choice) img.dataset.format = 'wide';
      });
      img.addEventListener('error', () => {
        if (state === clip && version === revision && zoom.firstChild === img) {
          slot.replaceChildren(node('span', 'st-meta', 'Фото недоступно'));
        }
      });
      const zoom = node('button', 'st-zoom');
      zoom.type = 'button';
      zoom.setAttribute('aria-label', 'Увеличить фото «' + name + '»');
      zoom.setAttribute('aria-expanded', 'false');
      zoom.addEventListener('click', () => {
        const open = zoom.getAttribute('aria-expanded') !== 'true';
        zoom.setAttribute('aria-expanded', String(open));
        zoom.setAttribute('aria-label', (open ? 'Уменьшить' : 'Увеличить') + ' фото «' + name + '»');
      });
      zoom.append(img);
      slot.replaceChildren(zoom);
      addPhotoControls(slot, zoom, hit, name, clip, version, photo.count);
      img.src = src;
    } catch {
      if (state === clip && version === revision) slot.replaceChildren(node('span', 'st-meta', 'Фото недоступно'));
    }
  }

  function card(hit, frameOnly, pinned) {
    if (frameOnly && !pinned && !hit.near_duplicate && /^tt[0-9]{7,12}$/.test(hit.series_imdb_id)
        && clean(hit.series_title)) hit = showOnly(hit);
    const row = node('div', 'st-hit');
    const name = [...new Set([hit.series_title, hit.title].filter(Boolean).map(clean))].join(' · ') || clean(hit.target_id);
    const facts = [hit.year, hit.season != null && 'Сезон ' + hit.season, hit.episode != null && 'Серия ' + hit.episode,
      hit.target_scope === 'episode_group' && 'Группа эпизодов',
      hit.gallery && 'По кадрам сериала',
      hit.labelledSeries && 'Название и кадры сериала',
      hit.byPoster && 'По названию и обложке',
      hit.seriesOnly ? 'Серия не определена' : evidenceLabel(hit, frameOnly),
      !frameOnly && hit.via?.includes('clip') && 'Кадры'];
    if (hit.record_type === 'subtitle_fragment' && hit.subtitle_interval_ms) {
      const sec = Math.floor(hit.subtitle_interval_ms[0] / 1000);
      facts.push(Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0'));
    }
    const info = node('div', 'st-info');
    const sourceWiki = cinema && /^wiki:[1-9][0-9]{0,9}$/.test(hit.target_id)
      ? 'https://en.wikipedia.org/?curid=' + hit.target_id.slice(5) : null;
    info.append(titleLink(sourceWiki || matchUrl(hit.imdb_url), name), node('div', 'st-meta', facts.filter(Boolean).join(' · ')));
    if ((hit.seriesOnly || hit.familyOnly && hit.example) &&
        Number.isInteger(hit.showSource) && hit.showSource > 0 && hit.showSource < 1_000_000_000) {
      const source = node('a', 'st-source', hit.familyOnly ? 'Постер на TVmaze' : 'Фото и серии на TVmaze');
      source.href = 'https://www.tvmaze.com/shows/' + hit.showSource;
      source.target = '_blank';
      source.rel = 'noopener noreferrer';
      info.append(source);
    }
    if (hit.thumbnail && hit.target_id) {
      const slot = node('div', 'st-art');
      slot.append(node('span', 'st-meta', 'Загружаю фото…'));
      row.append(slot);
      loadPhoto(slot, hit, hit.familyOnly && hit.example || name, state, revision);
    } else {
      info.append(node('div', 'st-meta', 'Пока без фото'));
    }
    if (pinned) {
      const retry = node('button', 'st-retry', 'Проверить заново');
      retry.type = 'button';
      retry.addEventListener('click', event => {
        if (!event.isTrusted || !auto || reconcile()?.choice !== hit) return;
        resetFrames(state);
        render();
      });
      info.append(retry);
    }
    row.append(info);
    result.append(row);
  }

  function render() {
    updateAV();
    resume.hidden = !state.manual;
    const liveFrames = auto && !state.manual;
    const frameOnly = liveFrames || state.manual === 'frame';
    const source = {caption:'Субтитры', description:'Описание', manual:'Ввод вручную', speech:'Whisper', video:'CLIP'}[state.source];
    clue.textContent = state.lastText && source ? source + ' · ' + state.lastText.slice(-135) : '';
    clue.hidden = !clue.textContent || !state.manual;
    const pick = liveFrames && state.choice;
    if (pick) {
      const guess = pick.familyOnly && pick.example ? 'Догадка · точная часть неизвестна'
        : pick.gallery || pick.filmArt || pick.pairedFilm
        ? 'Догадка · сравните с фото' : 'Догадка · без подтверждения по фото';
      const label = state.openedGuess
        ? (state.error ? 'Поиск прерван · догадка сохранена' : guess)
        : (state.error ? 'Поиск прерван · версия сохранена' : 'Версия до конца ролика');
      const caption = pick.trailerMatch ? 'Совпал трейлер · версия закреплена' : label;
      if (status.textContent !== caption) status.textContent = caption;
      if (pick === renderedChoice) return; // Keep the loaded photo, focus and zoom in place.
    }
    // Keep focus on the same button when its as-yet invisible answer changes.
    if (liveFrames && !state.error && !pick && state.suggestion && suggestionClip === state) return;
    suggestionClip = null;
    renderedChoice = pick;
    revision++;
    result.replaceChildren();
    if (pick) return card(pick, true, true);
    if (liveFrames && !state.error) {
      if (cinema) {
        status.textContent = 'Сверяю с 26 трейлерами · кадров ' + auto.frames.length + ' из 12';
        return;
      }
      if (state.suggestion) {
        status.textContent = 'Есть догадка. Продолжаю искать по фото.';
        suggestionClip = state;
        result.append(reveal);
        return;
      }
      const n = state.recent?.length || 0;
      status.textContent = n >= 5 ? 'Пока нет устойчивой версии. Продолжаю поиск.' :
        n || state.pending ? 'Сравниваю кадры · ' + n + ' из 5' : '';
      return;
    }
    const hits = state.hits || [];
    if (state.pending) {
      status.textContent = frameOnly ? 'Ищу по кадру…' : 'Ищу совпадение…';
      return;
    }
    const pictureStatus = !hits.length ? 'Попробуйте другой кадр.' : cinema ? 'Подсказки по одному кадру' : hits[0].reference
      ? 'Возможные варианты по кадру' : 'Точного совпадения нет. Версии по сюжету.';
    const label = frameOnly ? pictureStatus
      : state.match ? 'Вероятное совпадение' : hits.length ? (hits.length === 1 ? 'Возможный вариант' : 'Возможные варианты')
      : state.searched ? 'Попробуйте добавить деталь сцены.' : 'Жду субтитры. Можно искать по кадру или ввести реплику.';
    status.textContent = state.error || label;
    if (frameOnly && !hits.length) {
      result.append(titleLink(cinema ? 'http://127.0.0.1:7344/lab#image' : 'http://127.0.0.1:7340/lab#image', 'Вставить скриншот или выбрать файл ↗'));
    }
    if (state.match && state.match.url !== matchUrl(hits[0]?.imdb_url)) {
      result.append(titleLink(state.match.url, state.match.title + (state.match.year ? ' (' + state.match.year + ')' : '')));
    }
    for (const hit of hits) card(hit, frameOnly, false);
  }

  function applyResult(response, fingerprint) {
    if (response?.stale) return;
    if (!response || response.error) {
      if (!state.choice) state.hits = [];
      state.ms = state.match = null;
      state.error = cinema ? 'Нет связи с базой CMU. Откройте Open-Defense.command.'
        : (auto && !state.manual) || state.manual === 'frame'
        ? 'Поиск по кадру недоступен. Запустите Open-ShortsTamer.command и повторите поиск.'
        : 'Нет связи. Запустите Open-ShortsTamer.command и обновите вкладку.';
    } else {
      const url = matchUrl(response.match?.url);
      const title = clean(response.match?.title).slice(0, 120);
      state.match = url && title ? {url, title, year: response.match.year} : null;
      state.corpusMode = response.corpus_mode;
      state.hits = Array.isArray(response.hits) ? response.hits.slice(0, 3) : [];
      if (auto && !state.manual) {
        if (cinema) {
          const proof = response.local_visual;
          const pick = state.hits[0];
          if (!state.choice && response.corpus_mode === 'cmu' && proof?.verified === true &&
              proof.reference_movies === 26 && proof.frames === auto.frames.length &&
              Number.isInteger(proof.support) && proof.support >= 3 && proof.support <= proof.frames &&
              state.hits.length === 1 && pick?.via?.includes('reference') && /^wiki:[1-9][0-9]{0,9}$/.test(pick.target_id)) {
            state.choice = {...pick, trailerMatch:true};
            auto.frames = [];
            auto.next = null;
            frameNote(state, 'Трейлер узнан. Продолжу со следующего Short.');
          }
        } else vote(state.hits, fingerprint);
        state.match = null;
        state.hits = state.choice ? [state.choice] : [];
      }
      state.ms = Number.isFinite(response.search_ms) ? response.search_ms : null;
      state.ranking = response.ranking;
      state.error = '';
      state.searched = true;
    }
    render();
  }

  async function search(clip, text, source, {job, frames = job?.frames, times, loop, fingerprint} = {}) {
    const request = {};
    clip.request = request;
    if (job) job.request = request;
    clip.lastText = text;
    clip.source = source;
    clip.lastSent = Date.now();
    clip.pending = true;
    // Keep the last prediction visible until the next one arrives.
    const subtitles = !loop && !job && !clip.manual;
    if (loop ? !clip.searched && !clip.error : !subtitles || !clip.hits?.length) render();
    let response;
    try {
      const message = {type:'search', videoKey:clip.key, text, source};
      if (frames?.length) {
        message.localFrames = frames;
        if (times) message.frameTimesMs = times;
        message.localConsent = true;
      }
      response = await relay(message);
      if (job?.frames.length && text && (!response || response.error) && currentJob(job)) {
        response = await relay({type:'search', videoKey:clip.key, text, source});
      }
    } catch {
      response = {error: true};
    }
    if (reconcile() !== clip || clip.request !== request || (loop && auto !== loop)) return;
    clip.pending = false;
    if (response?.error && !clip.manual) {
      clip.lastText = '';
      clip.lastSent = Date.now() + 3000;
    }
    if (subtitles && response && !response.error && !response.stale) {
      // A Short may have just one caption. Show its top suggestion immediately.
      // Later lines can correct it once, after two consecutive agreeing results.
      const first = response.hits?.[0];
      const id = first?.target_id && first.target_scope + ':' + first.target_id;
      clip.captionLocked = Boolean(id && clip.captionLeader === id);
      clip.captionLeader = id;
      if (clip.hits?.length && !clip.captionLocked) return response;
      response = {...response, hits:first ? [first] : []};
    }
    applyResult(response, fingerprint);
    return response;
  }

  function scan() {
    const clip = reconcile();
    const now = Date.now();
    if (auto) {
      if (!canSample(clip)) pauseFrames(clip);
      return;
    }
    avTick(clip);
    if (document.visibilityState === 'hidden' || !clip?.video || clip.manual || now < clip.readyAt) return;
    const line = captions(clip).slice(0, 350);
    if (!clip.identified && clip.media === clip.oldMedia && line && line === clip.oldLine) return;
    clip.lastLine = line;
    if (line && !clip.captions.includes(line)) {
      const previous = clip.captions.at(-1);
      if (previous && line.startsWith(previous)) clip.captions.pop();
      clip.captions.push(line);
      if (clip.captions.length > 6) clip.captions.shift();
    }
    if (clip.avResult || clip.captionLocked || clip.pending || (clip.lastSent && now - clip.lastSent < 2000)) return;
    const caption = clip.captions.join(' ').slice(-900);
    const useCaption = hasClue(caption);
    const text = useCaption ? caption : now >= clip.readyAt + 1400 ? description(clip.scope) : '';
    if (hasClue(text) && text !== clip.lastText) search(clip, text, useCaption ? 'caption' : 'description');
  }

  function interrupt() {
    pauseFrames(state);
    cancelAV(state);
    updateAV();
  }
  document.addEventListener('yt-navigate-start', () => {
    if (auto) auto.navigating = state?.key;
    interrupt();
  });
  document.addEventListener('yt-navigate-finish', () => {
    if (auto) auto.navigating = null;
    scan();
  });
  window.addEventListener('blur', interrupt);
  window.addEventListener('pagehide', () => { stopFrames(); stopAV(); if (cinema) showCatalogue(false); });
  document.addEventListener('visibilitychange', scan);
  window.addEventListener('popstate', scan);
  window.addEventListener('pageshow', scan);
  setInterval(scan, 350);
  scan();
})();
