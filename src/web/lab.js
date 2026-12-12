'use strict';

const $ = id => document.getElementById(id);
const video = $('player'), image = $('picture'), query = $('query');
const vision = $('vision'), speech = $('speech');
const acceptVideo = $('file').accept;
const acceptImage = 'image/jpeg,image/png,image/webp,.jpeg,.jpg,.png,.webp';
const number = value => Number(value).toLocaleString('ru-RU');
const thumbnailId = /^(?:tt[0-9]{7,12}|wiki:[0-9]{1,10}|ruwiki-train:[0-9]{1,8}|episode-group:tt0386676:classy-christmas)$/;
const previewUrl = id => typeof id === 'string' && /^tt[0-9]{7,12}$/.test(id) ? '/preview/' + id + '.jpg' : '';
const shortcut = /Mac|iPad|iPhone/.test(navigator.platform) ? '⌘ V' : 'Ctrl V';
let capabilities = {}, media = null, active = null;
let pictureMode = location.hash === '#image';
let crop = null, drag = null;

function drawMode() {
  const img = pictureMode;
  $('modeName').textContent = img ? 'Поиск по картинке' : 'Поиск по видео';
  document.title = 'ShortsTamer · ' + $('modeName').textContent;
  for (const link of document.querySelectorAll('nav a')) {
    if (link.hash === (img ? '#image' : '#video')) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  $('subject').textContent = img ? 'этот кадр?' : 'эта сцена?';
  $('lead').textContent = img ? 'Вставьте скриншот (' + shortcut + ') или загрузите фото.' :
    'Выберите ролик или кадр. Поиск работает на вашем компьютере.';
  $('pickLabel').textContent = img ? 'Выбрать картинку' : 'Выбрать файл';
  $('pick').querySelectorAll('svg').forEach((icon, i) => icon.toggleAttribute('hidden', i !== Number(img)));
  $('formats').textContent = (img ? '' : 'Видео · ') + 'JPEG · PNG · WebP';
  $('file').accept = img ? acceptImage : acceptVideo;
  $('switches').hidden = img;
  $('send').textContent = img ? 'Найти по картинке' : 'Найти фильм';
  $('shortcut').textContent = shortcut;
  query.placeholder = img ? 'Например, имя героя или реплика' : 'Реплика или описание сцены';
  if (img && !$('stills').childElementCount && capabilities.local_clip) {
    for (const row of capabilities.image_samples || []) {
      const url = capabilities.movie_pictures && /^wiki:[0-9]{1,10}$/.test(row.target_id)
        ? '/thumb/' + row.target_id + '.jpg' : previewUrl(row.target_id);
      if (!url) continue;
      const button = document.createElement('button');
      button.type = 'button';
      button.setAttribute('aria-label', 'Найти по примеру · ' + row.title);
      const thumb = document.createElement('img');
      thumb.alt = row.title;
      thumb.onerror = () => { button.remove(); update(); };
      thumb.src = url;
      button.append(thumb);
      button.onclick = () => analyze(url);
      $('stills').append(button);
    }
  }
}

function update() {
  const busy = Boolean(active);
  for (const id of ['pick', 'file', 'remove', 'query', 'paste', 'uncrop']) $(id).disabled = busy;
  $('still').setAttribute('aria-busy', String(busy));
  for (const button of $('stills').children) button.disabled = busy;
  $('pictures').hidden = !pictureMode || !$('stills').childElementCount;
  vision.disabled = busy || !capabilities.local_clip;
  speech.disabled = busy || !capabilities.audio || pictureMode;
  $('sample').hidden = pictureMode || busy || !capabilities.sample || !(capabilities.audio || capabilities.local_clip);
  const examples = capabilities.video_examples || [];
  $('trailers').hidden = pictureMode || !examples.length;
  $('known').hidden = !examples.includes('a');
  $('outside').hidden = !examples.includes('b');
  $('known').disabled = $('outside').disabled = busy;
  $('cancel').hidden = !busy;
  $('paste').hidden = busy || !pictureMode || !navigator.clipboard?.read;
  const ready = pictureMode ? media?.image && capabilities.local_clip :
    query.value.trim() || (media && (vision.checked || speech.checked));
  $('send').disabled = busy || !ready || !capabilities.status;
  const unavailable = [!capabilities.local_clip && 'CLIP', !capabilities.audio && 'Whisper'].filter(Boolean);
  if (pictureMode) {
    $('scope').textContent = capabilities.status && !capabilities.local_clip ?
      'Поиск по картинке выключен. Запустите python3 run.py и обновите страницу.' :
      crop ? 'В поиск попадёт только выделенная область.' :
      media ? 'Если в кадре есть лишнее, выделите нужную область на картинке.' :
      'Для поиска хватит одной картинки без звука и субтитров.';
  } else {
    $('scope').textContent = unavailable.length ? 'Сейчас недоступно · ' + unavailable.join(' и ') :
      capabilities.reference_movies ? 'Берём кадр в секунду и звук из первых 12 секунд. В галерее ' +
        number(capabilities.reference_movies) + ' трейлеров.' :
      'Берём до трёх кадров и звук из первых 8 секунд ролика.';
  }
}

function reset() {
  for (const id of ['status', 'timer', 'message', 'transcript', 'details']) $(id).textContent = '';
  $('cards').replaceChildren();
  $('frames').replaceChildren();
  $('evidence').hidden = true;
  $('message').className = '';
}

function report(text) {
  $('message').textContent = text;
  $('message').className = 'warn';
}

// Coordinates stay relative to the displayed image so resizing never shifts the crop.
function mark(rect) {
  crop = rect;
  const box = $('selection');
  box.hidden = $('uncrop').hidden = !rect;
  if (!rect) return;
  for (const key of ['left', 'top', 'width', 'height']) box.style[key] = (rect[key] * 100) + '%';
}

function point(event) {
  const r = image.getBoundingClientRect();
  const bound = value => Math.max(0, Math.min(1, value));
  return {x:bound((event.clientX - r.left) / r.width), y:bound((event.clientY - r.top) / r.height)};
}
function dragged(event) {
  if (!drag || drag.id !== event.pointerId) return;
  const end = point(event);
  const width = Math.abs(end.x - drag.x), height = Math.abs(end.y - drag.y);
  if (width * image.clientWidth < 10 || height * image.clientHeight < 10) return mark(drag.before);
  mark({left:Math.min(end.x, drag.x), top:Math.min(end.y, drag.y), width, height});
}
$('still').onpointerdown = event => {
  if (active || drag || event.button !== 0 || !image.naturalWidth) return;
  event.preventDefault();
  $('still').setPointerCapture(event.pointerId);
  drag = {...point(event), id:event.pointerId, before:crop};
};
$('still').onpointermove = dragged;
$('still').onpointerup = event => {
  if (!drag || drag.id !== event.pointerId) return;
  dragged(event);
  if (crop !== drag.before) reset();
  drag = null;
  update();
};
$('still').onlostpointercapture = event => {
  if (drag?.id === event.pointerId) { mark(drag.before); drag = null; update(); }
};
$('uncrop').onclick = () => { mark(null); reset(); update(); };

function select(file, name) {
  reset();
  drag = null;
  mark(null);
  if (media) {
    video.pause();
    video.removeAttribute('src');
    video.load();
    image.removeAttribute('src');
    URL.revokeObjectURL(media.url);
    media = null;
  }
  $('file').value = '';
  if (file) {
    const mime = file.type.split(';')[0];
    const isImage = /^image\/(jpeg|png|webp)$/.test(mime) || /\.(jpe?g|png|webp)$/i.test(file.name || name || '');
    const isVideo = /^video\/(mp4|webm|quicktime)$/.test(mime) || /\.(mp4|webm|mov)$/i.test(file.name || name || '');
    if (!file.size || !(isImage || isVideo)) {
      report('Выберите непустой MP4, WebM, MOV, JPEG, PNG или WebP.');
    } else {
      if (pictureMode !== isImage) {
        pictureMode = isImage;
        history.replaceState(null, '', isImage ? '#image' : '#video');
        drawMode();
      }
      media = {file, image:isImage, url:URL.createObjectURL(file)};
      $('name').textContent = name || file.name;
      (isImage ? image : video).src = media.url;
    }
  }
  $('fileInfo').hidden = !media;
  $('pick').hidden = Boolean(media);
  $('still').hidden = !media?.image;
  video.hidden = !media || media.image;
  update();
}

function switchMode() {
  const img = location.hash === '#image';
  if (pictureMode === img) return;
  if (active) { active.abort(); return; }
  pictureMode = img;
  query.value = '';
  drawMode();
  select(null);
}
window.addEventListener('hashchange', switchMode);
document.addEventListener('paste', event => {
  if (active) return;
  const file = Array.from(event.clipboardData?.files || []).find(f => f.type.startsWith('image/'));
  if (!file) return; // Normal paste into the text field must still work.
  event.preventDefault();
  select(file, 'Скриншот из буфера');
});
$('paste').onclick = async () => {
  const before = media;
  try {
    const items = await navigator.clipboard.read();
    for (const item of items) {
      const type = item.types.find(t => ['image/png','image/jpeg','image/webp'].includes(t));
      if (!type) continue;
      const data = await item.getType(type);
      if (pictureMode && !active && media === before) select(data, 'Картинка из буфера');
      return;
    }
    if (pictureMode && !active && media === before) report('В буфере нет картинки. Скопируйте скриншот или выберите файл.');
  } catch {
    if (pictureMode && !active && media === before) report('Нажмите ' + shortcut + ' на этой странице или выберите файл.');
  }
};

async function request(path, signal, body, type) {
  const response = await fetch(path, {
    method: body ? 'POST' : 'GET', signal, body,
    headers: body ? {'Content-Type':type, 'X-ShortsTamer':'1'} : undefined,
    credentials:'omit', mode:'same-origin', redirect:'error', cache:'no-store'
  });
  if (!response.ok) throw Error('Нет ответа от ' + path + ' · HTTP ' + response.status);
  return path === '/sample.mp4' || /^\/example-[ab]\.webm$/.test(path) ||
    path.startsWith('/thumb/') || path.startsWith('/preview/') ? response.blob() : response.json();
}

// A new selection cannot inherit a pending read or seek from the previous clip.
function waitFor(element, event, signal, timeout = 10000) {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(fail, timeout);
    function done() {
      clearTimeout(timer);
      element.removeEventListener(event, complete);
      element.removeEventListener('error', fail);
      signal.removeEventListener('abort', fail);
    }
    function complete() { done(); resolve(); }
    function fail() { done(); reject(Error('Не удалось прочитать файл.')); }
    element.addEventListener(event, complete);
    element.addEventListener('error', fail);
    signal.addEventListener('abort', fail);
  });
}

function snapshot(source, area = null) {
  const w = source.videoWidth || source.naturalWidth;
  const h = source.videoHeight || source.naturalHeight;
  const left = area ? Math.floor(area.left * w) : 0;
  const top = area ? Math.floor(area.top * h) : 0;
  const width = area ? Math.min(w - left, Math.round(area.width * w)) : w;
  const height = area ? Math.min(h - top, Math.round(area.height * h)) : h;
  if (!(width > 0 && height > 0)) throw Error('Пустой кадр.');
  const scale = Math.min(1, 640 / Math.max(width, height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  canvas.getContext('2d').drawImage(source, left, top, width, height, 0, 0, canvas.width, canvas.height);
  for (const quality of [.84, .64, .44, .25]) {
    const url = canvas.toDataURL('image/jpeg', quality);
    const data = url.split(',')[1];
    if (url.startsWith('data:image/jpeg;') && data.length <= 180 * 1024 * 4 / 3) return {canvas, data};
  }
  throw Error('Слишком большой кадр.');
}

async function extractFrames(item, signal) {
  if (item.image) {
    await image.decode();
    signal.throwIfAborted();
    return [snapshot(image, crop)];
  }
  const frames = [];
  const duration = Math.min(capabilities.reference_movies ? 12 : 8, video.duration);
  const targets = capabilities.reference_movies
    ? Array.from({length:Math.max(1, Math.ceil(duration - .5))}, (_, i) => duration < 1 ? duration / 2 : i + .5)
    : [.14, .50, .86].map(x => duration * x);
  for (const target of targets) {
    signal.throwIfAborted();
    if (Math.abs(video.currentTime - target) > .005) {
      const seeking = waitFor(video, 'seeked', signal);
      video.currentTime = target;
      await seeking;
    }
    const frame = snapshot(video);
    frame.timeMs = Math.round(target * 1000);
    if (!frames.some(entry => entry.data === frame.data)) frames.push(frame);
  }
  return frames;
}

// Encode only the beginning of the audio track as 16 kHz, mono signed PCM.
function wav(audio) {
  const rate = audio.sampleRate;
  const samples = Math.min(audio.length, rate * (capabilities.reference_movies ? 12 : 8));
  if (!samples || !audio.numberOfChannels) throw Error('Нет звуковой дорожки.');
  const buffer = new ArrayBuffer(44 + samples * 2);
  const bytes = new DataView(buffer);
  const put = (start, str) => [...str].forEach((ch, i) => bytes.setUint8(start + i, ch.charCodeAt(0)));
  put(0, 'RIFF');
  bytes.setUint32(4, buffer.byteLength - 8, true);
  put(8, 'WAVEfmt ');
  bytes.setUint32(16, 16, true);
  for (const [offset, value] of [[20,1], [22,1], [32,2], [34,16]]) bytes.setUint16(offset, value, true);
  bytes.setUint32(24, rate, true);
  bytes.setUint32(28, rate * 2, true);
  put(36, 'data');
  bytes.setUint32(40, samples * 2, true);
  const channels = Array.from({length:audio.numberOfChannels}, (_, i) => audio.getChannelData(i));
  for (let i = 0; i < samples; i++) {
    let v = 0;
    for (const channel of channels) v += channel[i] / channels.length;
    bytes.setInt16(44 + 2 * i, Math.round(Math.max(-1, Math.min(1, v)) * 32767), true);
  }
  return new Blob([buffer], {type:'application/octet-stream'});
}

// Bound long-file capture to the local model's input window.
async function recordAudio(item, signal) {
  const player = document.createElement('video');
  player.muted = true;
  player.playsInline = true;
  player.src = item.url;
  let stream, recorder;
  try {
    await player.play();
    signal.throwIfAborted();
    stream = player.captureStream();
    const tracks = stream.getAudioTracks();
    if (!tracks.length) throw Error('Нет звуковой дорожки.');
    const chunks = [];
    recorder = new MediaRecorder(new MediaStream(tracks), {mimeType:'audio/webm;codecs=opus'});
    recorder.ondataavailable = event => chunks.push(event.data);
    recorder.start();
    await new Promise(resolve => {
      const timer = setTimeout(finish, capabilities.reference_movies ? 11850 : 7850);
      function finish() {
        clearTimeout(timer);
        signal.removeEventListener('abort', finish);
        player.onended = null;
        resolve();
      }
      signal.addEventListener('abort', finish);
      player.onended = finish;
    });
    signal.throwIfAborted();
    if (recorder.state !== 'inactive') {
      const stopped = waitFor(recorder, 'stop', signal, 2000);
      recorder.stop();
      await stopped;
    }
    return new Blob(chunks, {type:'audio/webm'});
  } finally {
    if (recorder?.state === 'recording') recorder.stop();
    stream?.getTracks().forEach(track => track.stop());
    player.pause();
    player.removeAttribute('src');
    player.load();
  }
}

async function speechTrack(item, signal) {
  if (item.file.size <= 32 * 1024 * 1024 && video.duration <= 90) {
    try {
      const decoder = new OfflineAudioContext(1, 1, 16000);
      const decoded = await decoder.decodeAudioData(await item.file.arrayBuffer());
      signal.throwIfAborted();
      return wav(decoded);
    } catch { signal.throwIfAborted(); }
  }
  return recordAudio(item, signal);
}

function showHit(hit, rank) {
  const seriesOnly = pictureMode && !query.value.trim() && !hit.via?.includes('text') && !hit.near_duplicate &&
    typeof hit.series_title === 'string' && hit.series_title.trim() &&
    typeof hit.series_imdb_id === 'string' && /^tt[0-9]{7,12}$/.test(hit.series_imdb_id);
  const article = document.createElement('article');
  const body = document.createElement('div');
  const label = document.createElement('span');
  label.className = 'index';
  label.textContent = String(rank + 1).padStart(2, '0');
  const title = document.createElement('h3');
  title.textContent = seriesOnly ? hit.series_title :
    [...new Set([hit.series_title, hit.title].filter(Boolean))].join(' · ') || hit.target_id;
  const meta = document.createElement('div');
  meta.className = 'metadata';
  const tags = seriesOnly ? ['Серия не определена'] :
    [hit.year, hit.season != null && 'Сезон ' + hit.season, hit.episode != null && 'Серия ' + hit.episode,
    hit.via?.includes('reference') && 'По кадрам трейлера',
    hit.via?.includes('clip') && (capabilities.movie_pictures ? 'Кадр и название' :
      hit.poster_copy ? 'Копия постера' : hit.near_duplicate ? 'Близкая иллюстрация' :
      hit.reference ? 'Похожая иллюстрация' : 'Сходство с описанием'), hit.via?.includes('text') && 'Текст'];
  meta.textContent = tags.filter(Boolean).join(' · ');
  const excerpt = document.createElement('p');
  excerpt.className = 'excerpt';
  excerpt.textContent = seriesOnly ? '' : hit.text || '';
  body.append(title, meta);
  if (capabilities.movie_pictures && /^wiki:\d+$/.test(hit.target_id)) {
    const link = document.createElement('a');
    link.href = 'https://en.wikipedia.org/?curid=' + hit.target_id.slice(5);
    link.textContent = 'О фильме';
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    body.append(link);
  }
  article.append(label);
  const thumb = hit.thumbnail === true && typeof hit.target_id === 'string' && thumbnailId.test(hit.target_id)
    ? '/thumb/' + hit.target_id + '.jpg' : '';
  const full = hit.preview === true ? previewUrl(hit.target_id) : '';
  if (thumb || full) {
    const still = document.createElement('img');
    still.alt = 'Иллюстрация из каталога · ' + title.textContent;
    still.className = 'reference';
    const details = document.createElement('details');
    const failed = () => { still.remove(); details.open = true; };
    still.onerror = thumb && full ? () => {
      still.onerror = failed;
      still.src = full;
    } : failed;
    still.src = thumb || full;
    article.append(still);
    if (excerpt.textContent) {
      const summary = document.createElement('summary');
      summary.textContent = 'Описание';
      details.append(summary, excerpt);
      body.append(details);
    }
  } else if (!seriesOnly) body.append(excerpt);
  article.append(body);
  return article;
}

async function analyze(example = null) {
  if (active || drag || (!example && $('send').disabled)) return;
  const run = active = new AbortController();
  const signal = run.signal;
  const started = performance.now();
  const warnings = [];
  const timeout = setTimeout(() => run.abort('timeout'), 90000);
  reset();
  update();
  try {
    if (example) {
      vision.checked = Boolean(capabilities.local_clip);
      speech.checked = Boolean(capabilities.audio);
      $('status').textContent = 'Загружаем локальный пример…';
      const file = await request(example, signal);
      signal.throwIfAborted();
      query.value = '';
      select(file, pictureMode ? 'Пример из каталога.jpg' :
        example.endsWith('.webm') ? 'Фрагмент трейлера · 12 секунд' : 'Пример ShortsTamer.mp4');
    }
    const item = media;
    let frames = [], speechText = '';
    if (item && !item.image && (vision.checked || speech.checked)) {
      $('status').textContent = 'Читаем видео…';
      video.pause();
      video.controls = false;
      if (video.error) throw Error('Браузер не открыл видео. Попробуйте другой файл или JPEG.');
      if (video.readyState < 2) await waitFor(video, 'loadeddata', signal);
      if (!(video.duration > 0)) throw Error('Не удалось определить длину видео.');
    }
    if (item && (item.image || vision.checked)) {
      $('status').textContent = 'Выбираем кадры…';
      try {
        frames = await extractFrames(item, signal);
        signal.throwIfAborted();
        $('frames').replaceChildren(...frames.map(frame => frame.canvas));
        $('evidence').hidden = false;
      } catch {
        signal.throwIfAborted();
        if (item.image) throw Error('Не удалось прочитать картинку. Выберите другой JPEG, PNG или WebP.');
        warnings.push('Кадры недоступны. Попробуйте JPEG.');
      }
    }
    if (item && !item.image && speech.checked) {
      $('status').textContent = 'Распознаём речь…';
      try {
        const audio = await speechTrack(item, signal);
        signal.throwIfAborted();
        if (!audio.size) throw Error();
        const data = await request('/transcribe', signal, audio, audio.type);
        signal.throwIfAborted();
        speechText = data.text?.trim() || '';
        if (!speechText) warnings.push('Речь не обнаружена.');
        else {
          $('transcript').textContent = '«' + speechText + '»';
          $('evidence').hidden = false;
        }
      } catch {
        signal.throwIfAborted();
        warnings.push('Не удалось распознать речь. Можно ввести реплику вручную.');
      }
    }
    const text = [query.value.trim(), speechText].filter(Boolean).join(' ');
    if (!frames.length && !text) throw Error('Введите подсказку или выберите другой файл.');
    $('status').textContent = 'Ищем совпадения…';
    const payload = {text, source:'manual'};
    if (frames.length) {
      payload.localFrames = frames.map(frame => frame.data);
      if (capabilities.reference_movies) payload.frameTimesMs = frames.map(frame => frame.timeMs ?? 0);
      payload.localConsent = true;
    }
    const data = await request('/search', signal, JSON.stringify(payload), 'application/json');
    signal.throwIfAborted();
    const hits = data.hits || [];
    $('status').textContent = hits.length ? 'Возможные варианты' : 'Совпадений нет';
    $('timer').textContent = 'Обработка · ' + number(Math.round(performance.now() - started)) + ' мс';
    const visual = data.local_visual;
    if (frames.length && !visual?.frames) warnings.push('Сервер не использовал кадры в поиске.');
    if (visual?.frames) $('details').textContent = 'Кадров в запросе · ' + number(visual.frames) +
      (visual.indexed != null ? '   /   Произведений · ' + number(visual.indexed) : '') +
      (visual.references ? '   /   Образцов CLIP · ' + number(visual.references) : '') +
      (capabilities.thumbnail_count ? '   /   С фото · ' + number(capabilities.thumbnail_count) : '');
    $('cards').replaceChildren(...hits.slice(0, 3).map(showHit));
    if (visual?.verified && hits.length) {
      $('status').textContent = 'Нашли фрагмент трейлера';
      $('message').textContent = 'Кадров, совпавших по изображению и времени, — ' + number(visual.support) +
        '. В галерее ' + number(visual.reference_movies) + ' трейлеров.';
      if (warnings.length) $('message').textContent += ' ' + warnings.join(' ');
    } else if (warnings.length) report(warnings.join(' '));
    else if (hits.length && capabilities.movie_pictures && visual?.frames) {
      if (visual.reference_movies) $('status').textContent = 'Точное совпадение не подтверждено';
      $('message').textContent = visual.same_leader ?
        'Кадры и текст указывают на один фильм. Сверьте его с описанием.' :
        visual.reference_movies ? (item?.image ?
          'Один кадр даёт подсказку. Для проверки совпадения по времени загрузите видео.' :
          'Показываем похожие варианты. Нужного фильма может не быть в базе.') :
        'Это варианты для проверки. CLIP сравнивает кадры с названиями фильмов. Добавьте детали сцены для уточнения.';
    } else if (hits.length && item?.image) {
      if (hits[0].near_duplicate) {
        $('status').textContent = 'Похожий кадр в каталоге';
        $('message').textContent = 'Сравните свой кадр с иллюстрацией в первом результате.';
      } else if (hits[0].reference) {
        $('message').textContent = 'Есть похожая иллюстрация. Чтобы уточнить поиск, добавьте реплику.';
      } else {
        $('status').textContent = 'Точного совпадения нет';
        report('Ниже — предположения по сюжету. Выделите саму сцену на скриншоте или добавьте реплику.');
      }
    } else if (hits.length) $('message').textContent = 'Проверьте название и описание. В базе могут отсутствовать нужные сцены.';
    if ($('results').getBoundingClientRect().top > innerHeight - 170) $('results').scrollIntoView();
  } catch (error) {
    $('status').textContent = signal.aborted ? 'Обработка остановлена' : 'Поиск не завершён';
    if (!signal.aborted) report([...warnings, error.message || 'Проверьте локальный сервер.'].join(' '));
    else if (signal.reason === 'timeout') report('Превышено время ожидания. Повторите поиск.');
  } finally {
    clearTimeout(timeout);
    video.controls = true;
    active = null;
    switchMode();
    update();
  }
}

$('pick').onclick = () => $('file').click();
$('file').onchange = () => { if (!active && $('file').files[0]) select($('file').files[0]); };
$('remove').onclick = () => select(null);
$('sample').onclick = () => analyze('/sample.mp4');
$('known').onclick = () => analyze('/example-a.webm');
$('outside').onclick = () => analyze('/example-b.webm');
$('cancel').onclick = () => active?.abort();
$('search').onsubmit = event => { event.preventDefault(); analyze(); };
for (const el of [query, vision, speech]) el.oninput = () => { reset(); update(); };
$('drop').ondragover = event => {
  event.preventDefault();
  if (!active) $('drop').classList.add('over');
};
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = event => {
  event.preventDefault();
  $('drop').classList.remove('over');
  const file = event.dataTransfer.files[0];
  if (!active && file) select(file);
};

async function initialize() {
  try {
    capabilities = await request('/health', AbortSignal.timeout(10000));
    $('resultsLink').hidden = capabilities.article_version !== 3;
    speech.checked = Boolean(capabilities.audio);
    vision.checked = Boolean(capabilities.local_clip);
    $('state').textContent = (capabilities.corpus_mode === 'pilot' ? 'Пилот' : 'База') +
      ' · ' + number(capabilities.documents) + ' фрагментов';
    $('state').parentElement.classList.add('online');
    $('version').textContent = capabilities.release_id;
  } catch {
    $('state').textContent = 'Нет связи с локальным сервером. Обновите страницу.';
  }
  drawMode();
  update();
}
drawMode();
update();
initialize();
