importScripts("frame.js");

const SERVICE = "http://127.0.0.1:7340";
const tabs = new Map();
const activation = new Map();
const nonce = crypto.randomUUID().slice(0, 8);
let focusedRevision = 0;
const hosts = {
  "youtube.com": "youtube", "www.youtube.com": "youtube", "m.youtube.com": "youtube",
  "instagram.com": "instagram", "www.instagram.com": "instagram",
  "tiktok.com": "tiktok", "www.tiktok.com": "tiktok", "m.tiktok.com": "tiktok"
};

function platform(url) {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" ? hosts[parsed.hostname] : undefined;
  } catch {
    return undefined;
  }
}

function validKey(key, site) {
  return typeof key === "string" && key.startsWith(`${site}:`) && /^[a-z0-9:_-]{5,95}$/i.test(key);
}

function track(tab, key) {
  let state = tabs.get(tab.id);
  if (state?.key === key) return state;
  state = { tab, key, text: "", source: "caption", revision: 0, visualRevision: 0,
    pending: false, checked: false };
  tabs.set(tab.id, state);
  return state;
}

function forget(tabId) {
  tabs.delete(tabId);
}

function current(state) {
  return tabs.get(state.tab.id) === state;
}

function cacheKey(state) {
  return `${state.key}:${state.tab.id}:${nonce}`;
}

async function tell(state, body) {
  if (current(state)) await chrome.tabs.sendMessage(state.tab.id, { ...body, videoKey: state.key }).catch(() => undefined);
}

async function request(path, data) {
  const response = await fetch(SERVICE + path, {
    method: data ? "POST" : "GET",
    headers: data ? { "X-ShortsTamer": "1", "Content-Type": "application/json" } : undefined,
    body: data ? JSON.stringify(data) : undefined,
    signal: AbortSignal.timeout(data?.frames?.length ? 28000 : 8000),
    credentials: "omit",
    redirect: "error"
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Ошибка поиска");
  return result;
}

function search(state, frames) {
  return request("/search", { text: state.text, source: state.source, videoKey: cacheKey(state), ...(frames ? { frames, frameConsent: true } : {}) });
}

async function subtitles(state, text, source) {
  state.text = text;
  state.source = ["caption", "description", "manual"].includes(source) ? source : "caption";
  const version = ++state.revision;
  const visual = state.visualRevision;
  plan(state);
  let result = await search(state);
  if (current(state) && state.revision === version && state.visualRevision !== visual) result = await search(state);
  return current(state) && state.revision === version ? result : { stale: true };
}

async function active(state) {
  if (!current(state)) return false;
  const window = await chrome.windows.get(state.tab.windowId).catch(() => null);
  if (!window?.focused || window.state === "minimized") return false;
  const [tab] = await chrome.tabs.query({ active: true, windowId: state.tab.windowId });
  return tab?.id === state.tab.id && platform(tab.url) === platform(state.tab.url);
}

async function view(state) {
  return chrome.tabs.sendMessage(state.tab.id, { type: "get-video" }).catch(() => null);
}

function delay(milliseconds) {
  return new Promise(resolve => setTimeout(resolve, milliseconds));
}

async function capture(state) {
  if (!await active(state)) return null;
  const before = await view(state);
  if (!validVideo(before, state.key)) return null;
  const hide = { type: "hide-panel", hidden: true, videoKey: state.key };
  const reply = await chrome.tabs.sendMessage(state.tab.id, hide).catch(() => null);
  if (!reply?.hidden || reply.videoKey !== state.key) return null;
  try {
    await delay(55);
    if (!await active(state)) return null;
    const revision = activation.get(state.tab.windowId);
    const focus = focusedRevision;
    const screenshot = await chrome.tabs.captureVisibleTab(state.tab.windowId, { format: "png" });
    if (!await active(state) || revision !== activation.get(state.tab.windowId) || focus !== focusedRevision) return null;
    const after = await view(state);
    if (!validVideo(after, state.key) || !closeRects(before, after)) return null;
    return await cropFrame(screenshot, before);
  } finally {
    await chrome.tabs.sendMessage(state.tab.id, { ...hide, hidden: false }).catch(() => undefined);
  }
}

// Automatic polling only checks capability. A trusted click and confirmation in
// the panel are required for every analysis, even on an already visited clip.
async function plan(state) {
  if (state.checked || !current(state)) return;
  state.checked = true;
  try {
    const health = await request('/health');
    if (health.visual) await tell(state, {type:'visual-status', status:'ready'});
  } catch {
    state.checked = false;
  }
}

async function analyze(state) {
  if (state.pending) return;
  state.pending = true;
  let status = 'unavailable';
  try {
    if (!await active(state) || !(await request('/health')).visual) return;
    const frames = [];
    await tell(state, { type: 'visual-status', status: 'capturing' });
    for (let i = 0; i < 2; i++) {
      if (i) await delay(1000);
      if (!current(state)) return;
      const sample = await capture(state);
      if (sample && !frames.some(frame => similarFrames(frame.signature, sample.signature))) frames.push(sample);
    }
    if (!frames.length || !await active(state)) return;
    const revision = state.revision;
    const result = await search(state, frames.map(frame => frame.image));
    if (!current(state) || !['cached','complete'].includes(result.visual?.status)) return;
    state.visualRevision++;
    const newest = state.revision;
    const merged = newest === revision ? result : await search(state);
    if (newest === state.revision) await tell(state, { ...merged, type: 'result' });
    status = 'complete';
  } catch {
    status = 'error';
  } finally {
    state.pending = false;
    await tell(state, {type:'visual-status', status});
  }
}

chrome.runtime.onMessage.addListener((message, sender, respond) => {
  const tab = sender.tab;
  const site = platform(sender.url || tab?.url);
  if (!tab || sender.frameId !== 0 || !site) return false;
  if (message.type === "video" && message.videoKey === null) {
    forget(tab.id);
    respond({ ok: true });
    return false;
  }
  if (!validKey(message.videoKey, site)) return false;
  if (message.type === "video") {
    plan(track(tab, message.videoKey));
    respond({ ok: true });
    return false;
  }
  if (message.type === "inspect") {
    const state = tabs.get(tab.id);
    if (state?.key !== message.videoKey) return false;
    analyze(state).then(() => respond({ok:true}), () => respond({error:true}));
    return true;
  }
  if (message.type === "search" && typeof message.text === "string") {
    subtitles(track(tab, message.videoKey), message.text.slice(0, 1800), message.source)
      .then(respond, () => respond({ error: "Проверьте, что локальный ShortsTamer запущен." }));
    return true;
  }
  return false;
});

async function observeActive(tabId) {
  const tab = await chrome.tabs.get(tabId).catch(() => null);
  const site = platform(tab?.url);
  if (!site) return;
  const response = await chrome.tabs.sendMessage(tabId, { type: "get-video" }).catch(() => null);
  if (validKey(response?.videoKey, site)) plan(track(tab, response.videoKey));
}

chrome.tabs.onActivated.addListener(({ tabId, windowId }) => {
  activation.set(windowId, (activation.get(windowId) || 0) + 1);
  observeActive(tabId).catch(() => undefined);
});

chrome.windows.onFocusChanged.addListener(async windowId => {
  focusedRevision++;
  if (windowId < 0) return;
  const [tab] = await chrome.tabs.query({ active: true, windowId }).catch(() => []);
  if (tab) observeActive(tab.id).catch(() => undefined);
});

chrome.tabs.onRemoved.addListener(forget);
chrome.tabs.onUpdated.addListener((tabId, change) => {
  if (change.status === "loading" || (change.url && !platform(change.url))) forget(tabId);
});
