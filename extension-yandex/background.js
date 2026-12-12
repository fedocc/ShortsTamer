'use strict';

const service = 'http://127.0.0.1:7340';
const cinema = 'http://127.0.0.1:7344';
const wikiId = /^wiki:[1-9][0-9]{0,9}$/;
const sourceNames = new Set(['caption', 'description', 'manual', 'speech', 'video']);
const previewId = /^(?:tt[0-9]{7,12}|ruwiki-train:[0-9]{1,8}|episode-group:tt0386676:classy-christmas)$/;
const previewLimit = 256 * 1024;
const previews = new Map(), pendingPreviews = new Map();
let activeInstance = null;

async function loadPreview(targetId, number, host = service) {
  const suffix = number === 1 ? '' : '/' + number;
  const res = await fetch(host + '/thumb/' + targetId + suffix + '.jpg', {
    method:'GET', credentials:'omit', cache:'no-store', redirect:'error',
    referrerPolicy:'no-referrer', signal:AbortSignal.timeout(5000)
  });
  const type = res.headers.get('Content-Type')?.split(';', 1)[0].trim().toLowerCase();
  const length = res.headers.get('Content-Length');
  if (!res.ok || !res.body || type !== 'image/jpeg' ||
      (length !== null && (!/^[0-9]+$/.test(length) || Number(length) > previewLimit))) {
    await res.body?.cancel();
    throw Error('Preview unavailable');
  }
  // Bound the bytes we read even when the response has no trustworthy length.
  const reader = res.body.getReader();
  let bytes = '';
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    if (bytes.length + value.byteLength > previewLimit) {
      await reader.cancel();
      throw Error('Preview too large');
    }
    for (let i = 0; i < value.length; i += 8192) {
      bytes += String.fromCharCode(...value.subarray(i, i + 8192));
    }
  }
  if ((length !== null && bytes.length !== Number(length)) ||
      !bytes.startsWith('\xff\xd8\xff') || !bytes.endsWith('\xff\xd9')) throw Error('Invalid JPEG');
  const count = res.headers.get('X-ShortsTamer-Photos');
  const result = {dataUrl:'data:image/jpeg;base64,' + btoa(bytes)};
  if ((count === '2' || count === '3') && /^tt[0-9]{7,12}$/.test(targetId)) result.count = Number(count);
  if (number > (result.count || 1)) throw Error('Missing picture');
  return result;
}

async function preview(targetId, number = 1, host = service) {
  const pattern = host === cinema ? wikiId : previewId;
  if (typeof targetId !== 'string' || !pattern.test(targetId) ||
      !Number.isInteger(number) || number < 1 || number > 3 ||
      number > 1 && !/^tt[0-9]{7,12}$/.test(targetId)) throw Error('Invalid preview ID');
  const slot = targetId + '#' + number;
  const cached = previews.get(slot);
  if (cached) {
    previews.delete(slot);
    previews.set(slot, cached);
    return cached;
  }
  if (pendingPreviews.has(slot)) return pendingPreviews.get(slot);
  const instance = activeInstance;
  const task = loadPreview(targetId, number, host);
  pendingPreviews.set(slot, task);
  try {
    const image = await task;
    if (instance === activeInstance) {
      previews.set(slot, image);
      if (previews.size > 30) previews.delete(previews.keys().next().value);
    }
    return image;
  } finally {
    if (pendingPreviews.get(slot) === task) pendingPreviews.delete(slot);
  }
}

async function query(path, body, host = service) {
  const audio = path === '/transcribe';
  const res = await fetch(host + path, {
    method: body ? 'POST' : 'GET',
    headers: body ? {'Content-Type': audio ? 'audio/webm' : 'application/json', 'X-ShortsTamer': '1'} : undefined,
    body: audio ? body : body ? JSON.stringify(body) : undefined,
    credentials: 'omit', cache: 'no-store', redirect: 'error',
    signal: AbortSignal.timeout(audio || body?.localFrames ? 25000 : 8000)
  });
  if (!res.ok) throw Error('HTTP ' + res.status);
  const data = await res.json();
  if (audio ? typeof data.text !== 'string' : body ? !Array.isArray(data.hits) : data.status !== 'ok') {
    throw Error('Protocol mismatch');
  }
  return data;
}

function base64(value, maxBytes) {
  return typeof value === 'string' && value.length > 0 && value.length <= Math.ceil(maxBytes / 3) * 4 &&
    value.length % 4 === 0 && /^[a-z0-9+/]+={0,2}$/i.test(value);
}

async function health(host = service) {
  const status = await query('/health', undefined, host);
  if (host === cinema && (status.corpus_mode !== 'cmu' || !status.movie_pictures ||
      status.movie_count !== 42207 || status.reference_movies !== 26 ||
      !status.local_clip || !status.audio)) throw Error('Start the local defense server with its gallery');
  if (typeof status.instance === 'string' && status.instance && status.instance !== activeInstance) {
    // The restarted service may now have additional images for the same ID.
    previews.clear();
    pendingPreviews.clear();
    activeInstance = status.instance;
  }
  return status;
}

// A popup can test the model using a public reference from the local server.
// Never accept a URL, a frame or a target ID from the caller for this check.
async function frameDemo(index) {
  const status = await health();
  const id = status.image_samples?.[index]?.target_id;
  if (status.local_clip !== true || !Array.isArray(status.image_samples) ||
      typeof id !== 'string' || !/^tt[0-9]{7,12}$/.test(id)) throw Error('No public reference');
  const image = await loadPreview(id, 1);
  const frame = image.dataUrl.split(',')[1];
  if (!base64(frame, 180 * 1024)) throw Error('Oversized reference');
  const result = await query('/search', {text:'', source:'video', localFrames:[frame], localConsent:true});
  if (result.local_visual?.frames !== 1) throw Error('Image was not processed');
  const top = result.hits[0];
  const label = [top?.series_title, top?.title].filter(v => typeof v === 'string' && v.trim())
    .map(v => v.trim()).join(' · ').slice(0, 140);
  return {dataUrl:image.dataUrl, label, matched:Boolean(label && top?.target_id === id)};
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (!message || sender.id !== chrome.runtime.id) return false;
  const popup = sender.url === chrome.runtime.getURL('popup.html');
  if (!popup && (!sender.tab || sender.frameId !== 0 ||
      !/^https:\/\/(?:(?:www|m)\.)?youtube\.com\//i.test(sender.url || ''))) return false;
  const clip = !popup && typeof message.videoKey === 'string' && /^youtube:[\w-]{1,95}$/.test(message.videoKey);
  const allowed = clip && message.localConsent === true;
  if (message.catalog !== undefined && (!clip || message.catalog !== 'cmu')) return false;
  const host = message.catalog === 'cmu' ? cinema : service;
  const offsets = message.frameTimesMs;
  if (offsets !== undefined && (host !== cinema || !allowed || message.type !== 'search' ||
      message.source !== 'video' || !Array.isArray(message.localFrames) || !Array.isArray(offsets) ||
      offsets.length !== message.localFrames.length || offsets[0] !== 0 ||
      !offsets.every((t, i) => Number.isInteger(t) && t >= 0 && t <= 12000 && (!i || t > offsets[i-1])))) return false;
  let task;
  if (message.type === 'health') task = health(host);
  else if (message.type === 'frame-demo' && popup && Object.keys(message).length === 2 &&
      Number.isInteger(message.index) && message.index >= 0 && message.index < 3) task = frameDemo(message.index);
  else if (message.type === 'preview' && clip) task = preview(message.targetId, message.number, host);
  else if (message.type === 'transcribe' && allowed && base64(message.audio, 1024 * 1024)) {
    const bytes = Uint8Array.from(atob(message.audio), ch => ch.charCodeAt(0));
    if (bytes.length > 1024 * 1024 || bytes[0] !== 0x1a || bytes[1] !== 0x45 ||
        bytes[2] !== 0xdf || bytes[3] !== 0xa3) return false;
    task = query('/transcribe', bytes, host);
  } else if (message.type === 'search' && (popup || clip) && typeof message.text === 'string') {
    const payload = {text: message.text.trim().slice(0, 900),
      source: sourceNames.has(message.source) ? message.source : 'manual'};
    const frames = message.localFrames;
    if (frames !== undefined) {
      if (!allowed || !Array.isArray(frames) || !frames.length || frames.length > (offsets ? 12 : 3) ||
          !frames.every(value => base64(value, 180 * 1024) && value.startsWith('/9j/'))) return false;
      if (offsets) payload.frameTimesMs = offsets;
      payload.localFrames = frames;
      payload.localConsent = true;
    }
    if (!payload.text && !frames) return false;
    task = query('/search', payload, host);
  } else return false;
  task.then(reply, () => reply({error: true}));
  return true;
});
