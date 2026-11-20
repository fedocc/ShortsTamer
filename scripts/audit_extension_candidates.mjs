// Offline review of pinned third-party source files. No browser, network or dependencies.
// Upstream files stay in ignored artifacts/; their code is not redistributed here.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';

const base = path.resolve(process.argv[2] || 'artifacts/extension-audit-2026-11-20');
const reportPath = process.argv[3];
const manifest = JSON.parse(fs.readFileSync(path.join(base, 'sources.json'), 'utf8'));
const code = {};
for (const entry of manifest.files) {
  const bytes = fs.readFileSync(path.join(base, 'upstream', entry.id, entry.path));
  const sha = crypto.createHash('sha1').update(`blob ${bytes.length}\0`).update(bytes).digest('hex');
  assert.equal(sha, entry.blob_sha, `Source mismatch: ${entry.id}/${entry.path}`);
  code[`${entry.id}/${entry.path}`] = bytes.toString('utf8');
}

const quiet = { log() {}, warn() {}, error() {} };
function context(extra = {}) {
  return vm.createContext({
    console: quiet, URL, URLSearchParams,
    fetch: () => { throw new Error('Network disabled in offline audit'); },
    ...extra,
  });
}
function execute(source, ctx) {
  return vm.runInContext(source, ctx, { timeout: 1000 });
}
function section(source, from, to) {
  const begin = source.indexOf(from);
  const end = source.indexOf(to, begin + from.length);
  assert(begin >= 0 && end > begin, `Missing pinned source boundary: ${from}`);
  return source.slice(begin, end);
}
function at(url) {
  const u = new URL(url);
  return { href: u.href, search: u.search, pathname: u.pathname };
}
function check(id, observation, expected, issue = false) {
  assert.deepEqual(observation, expected, id);
  checks.push({ id, outcome: issue ? 'issue_reproduced' : 'behavior_confirmed', observation });
}

const checks = [];
const studioPanel = code['studio/panel.js'];
const studioRead = section(studioPanel, 'function pageReadCaptions()', '\n// Since ~June 2025');
const studioFetch = section(studioPanel, 'function pageFetchTranscript(opts)', '\nfunction pageSeek');
const studioGet = section(studioPanel, 'async function getTranscript()', '\n// Apply clean');
const extractorClass = code['extractor/content.js'].split('// Initialize the extractor when the script loads')[0];
const extractorContext = context();
execute(extractorClass + '\nglobalThis.Extractor = YouTubeTranscriptExtractor;', extractorContext);
const extractor = Object.create(extractorContext.Extractor.prototype);
const popupContext = context();
execute(code['extractor/popup.js'].split('window.transcriptPopup = null;')[0]
  + '\nglobalThis.Popup = YouTubeTranscriptPopup;', popupContext);
const popup = Object.create(popupContext.Popup.prototype);
const studioContext = context({ module: { exports: {} } });
execute(code['studio/lib/captions.js'], studioContext);
const core = studioContext.module.exports;

// Source-only URL strings: no request is made to these addresses.
for (const [name, url, expected] of [
  ['watch', 'https://www.youtube.com/watch?v=WATCH000001', 'WATCH000001'],
  ['shorts', 'https://www.youtube.com/shorts/SHORT000001', 'SHORT000001'],
]) {
  const nav = context({ location: at(url), window: {}, document: {}, setInterval() {} });
  execute(section(code['studio/content.js'], '  function currentVideoId()', '\n  function notify()')
    + '\nglobalThis.currentVideoId = currentVideoId;', nav);
  check(`studio_url_${name}`, nav.currentVideoId(), expected);
  extractorContext.window = { location: at(url) };
  check(`extractor_url_${name}`, extractor.getVideoId(), name === 'watch' ? expected : null, name === 'shorts');
}
popupContext.chrome = { tabs: { query: async () => [{ url: 'https://www.youtube.com/shorts/SHORT000001' }] } };
check('extractor_popup_shorts', await popup.getCurrentVideoId(), null, true);

const ru = { events: [{ tStartMs: 1500, dDurationMs: 2000, segs: [{ utf8: 'Он едет ' }, { utf8: 'на машине.' }] }] };
check('studio_json3_russian', JSON.parse(JSON.stringify(core.parseJson3(ru))),
  [{ start: 1.5, dur: 2, text: 'Он едет на машине.' }]);
// This fixture contains no HTML entities; DOM entity decoding is intentionally outside this test.
extractor.decodeHTMLEntities = (s) => s;
check('extractor_json3_russian', JSON.parse(JSON.stringify(extractor.parseTranscriptJSON(ru))),
  [{ start: 1.5, duration: 2, end: 3.5, text: 'Он едет на машине.' }]);

const sent = [];
extractorContext.chrome = { runtime: { id: 'offline-fixture', sendMessage: (msg, cb) => { sent.push(msg); cb({}); } } };
extractorContext.window = { location: at('https://www.youtube.com/watch?v=NEW00000001') };
extractor.getVideoTitle = () => 'Synthetic new clip';
await extractor.handleCapturedTranscript({
  url: 'https://www.youtube.com/api/timedtext?v=OLD00000001&lang=ru',
  response: JSON.stringify(ru),
});
check('extractor_late_old_caption_labeled_new', sent.map((m) => m.videoId), ['NEW00000001'], true);

const track = (lang, url) => ({ languageCode: lang, baseUrl: url, name: { simpleText: lang } });
const oldPlayer = {
  videoDetails: { videoId: 'OLD00000001', title: 'Synthetic old clip' },
  captions: { playerCaptionsTracklistRenderer: { captionTracks: [track('ru', 'https://fixture.invalid/old')] } },
};
const read = context({
  location: at('https://www.youtube.com/shorts/NEW00000001'),
  window: { ytInitialPlayerResponse: oldPlayer },
  document: { title: 'Synthetic new clip' },
  fetch: async () => ({ text: async () => '<html>No player payload in this synthetic response</html>' }),
});
execute(studioRead, read);
const wrongMeta = await read.pageReadCaptions();
check('studio_old_player_labeled_new',
  { videoId: wrongMeta.videoId, title: wrongMeta.title, track: wrongMeta.tracks[0].baseUrl },
  { videoId: 'NEW00000001', title: 'Synthetic old clip', track: 'https://fixture.invalid/old' }, true);

const fakeJson = JSON.stringify({ events: [{ tStartMs: 0, dDurationMs: 1000, segs: [{ utf8: 'Synthetic English line' }] }] });
const calls = [];
function fetchContext(empty) {
  return context({
    location: at('https://www.youtube.com/shorts/NEW00000001'),
    window: { ytcfg: { get: () => 'synthetic-public-config' } },
    document: { documentElement: { innerHTML: '' } },
    fetch: async (url) => {
      calls.push(url);
      if (url.includes('/youtubei/')) return {
        ok: true,
        json: async () => ({ captions: { playerCaptionsTracklistRenderer: {
          captionTracks: [track('en', 'https://fixture.invalid/english')],
        } } }),
      };
      return { ok: true, text: async () => empty ? '' : fakeJson };
    },
  });
}
const langContext = fetchContext(false);
execute(studioFetch, langContext);
const english = await langContext.pageFetchTranscript({ lang: 'ru', asr: false });
check('studio_missing_ru_silently_falls_back',
  { calls: calls.length, hasEnglish: english.text.includes('Synthetic English'), returnedLanguage: english.lang ?? null },
  { calls: 2, hasEnglish: true, returnedLanguage: null }, true);
calls.length = 0;
const emptyContext = fetchContext(true);
execute(studioFetch, emptyContext);
const empty = await emptyContext.pageFetchTranscript({ lang: 'ru', asr: false, baseUrl: 'https://fixture.invalid/direct' });
check('studio_empty_tracks_sequential_request_count', { calls: calls.length, error: empty.error },
  { calls: 9, error: 'FETCH_FAIL' });

// Resolve two mocked operations in reverse order. This is a race fixture, not a timing benchmark.
const deferred = () => { let resolve; const promise = new Promise((r) => { resolve = r; }); return { promise, resolve }; };
const pending = { old: deferred(), new: deferred() };
const race = context({
  C: core,
  pageFetchTranscript() {},
  runInTab: (_fn, [opts]) => pending[opts.baseUrl].promise,
  setState() {}, toast() {}, showWorkspace() {}, escapeHtml: (s) => s,
});
execute(`
  let tracks = [], rawSegments = [], viewSegments = [], meta = {};
  const rendered = [];
  const el = { langSelect: { value: '0' }, translateSelect: { value: '' }, fetchBtn: {}, fetchLabel: {} };
  function rebuildView() { viewSegments = rawSegments; rendered.push({ media: meta.videoId, text: rawSegments[0].text }); }
  ${studioGet}
  globalThis.getTranscript = getTranscript;
`, race);
execute("tracks = [{lang:'ru',baseUrl:'old'}]; meta = {videoId:'OLD'};", race);
const oldPromise = race.getTranscript();
execute("tracks = [{lang:'ru',baseUrl:'new'}]; meta = {videoId:'NEW'};", race);
const newPromise = race.getTranscript();
const result = (text) => ({ kind: 'json3', text: JSON.stringify({ events: [{ segs: [{ utf8: text }] }] }) });
pending.new.resolve(result('Synthetic NEW line'));
await newPromise;
pending.old.resolve(result('Synthetic OLD line'));
await oldPromise;
check('studio_late_result_overwrites_new', JSON.parse(execute('JSON.stringify(rendered)', race)),
  [{ media: 'NEW', text: 'Synthetic NEW line' }, { media: 'NEW', text: 'Synthetic OLD line' }], true);

for (const id of ['studio', 'extractor']) {
  const js = Object.entries(code).filter(([name]) => name.startsWith(id + '/') && name.endsWith('.js')).map(([, text]) => text).join('\n');
  check(`${id}_external_api_listener_found`, /onMessageExternal|onConnectExternal/.test(js), false);
}

// The reviewed upstream test uses only node:assert and its local caption core.
// XML coverage there uses a fake DOM parser, not an actual browser.
const upstream = spawnSync(process.execPath, [path.join(base, 'upstream/studio/test/captions.test.js')], { encoding: 'utf8' });
assert.equal(upstream.status, 0, upstream.stdout + upstream.stderr);
const counts = upstream.stdout.match(/(\d+) passed, (\d+) failed/);
assert(counts, 'Missing upstream test summary');
const upstreamCoreTests = { passed: Number(counts[1]), failed: Number(counts[2]), xml_parser: 'upstream fake DOM shim' };

const report = {
  checked_on: '2026-11-20', method: 'Pinned source review and synthetic offline fixtures',
  live_youtube_requests: 0, live_browser_tests: false, latency_measured: false,
  source_files_verified: manifest.files.length,
  sources: manifest.files.map(({ chars, ends_in_newline, ...entry }) => entry),
  upstream_core_tests: upstreamCoreTests, checks,
};
if (reportPath) fs.writeFileSync(reportPath, JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify({ source_files_verified: report.source_files_verified, checks: checks.length,
  upstream_core_tests: upstreamCoreTests,
  reproduced_issue_fixtures: checks.filter((c) => c.outcome === 'issue_reproduced').map((c) => c.id),
  live_youtube_requests: 0, latency_measured: false, report: reportPath ?? null }, null, 2));
