'use strict';
// node tests/quick-browser.cjs --live, after starting V4 on 7344.
// The real extension and local service run over a blank, paused player in memory.
const assert = require('node:assert/strict');
const base = 'http://127.0.0.1:7344';
const address = 'https://www.youtube.com/shorts/fixture';
const plot = 'A boy named Kevin McCallister is left home alone at Christmas and sets traps for two burglars.';
const html = `<!doctype html><meta charset="utf-8">
  <style>body{background:#121212;color:white} video{display:block;width:360px;height:640px}</style>
  <ytd-reel-video-renderer video-id="fixture" is-active>
    <video playsinline muted></video>
    <button class="ytp-subtitles-button" aria-pressed="false">CC</button>
    <span class="ytp-caption-segment" hidden>At the road</span>
  </ytd-reel-video-renderer>
  <script>
    const button = document.querySelector('button'), cc = document.querySelector('span');
    button.onclick = () => {
      button.setAttribute('aria-pressed',String(cc.hidden));
      cc.hidden = !cc.hidden;
    };
    const c=document.createElement('canvas'), v=document.querySelector('video');
    c.width=36; c.height=64;
    const ctx = c.getContext('2d');
    v.srcObject=c.captureStream(10);
    setInterval(()=>ctx.fillRect(0,0,c.width,c.height),100);
    v.play().then(()=>{v.pause();window.ready=true;});
  </script>`;

async function check(context) {
  const health = await (await fetch(base + '/health',{redirect:'error'})).json();
  assert.equal(health.retrieval_version,4);
  const errors = [], calls = [];
  context.on('request', request => {
    if (request.url() === base+'/search') calls.push(request.postDataJSON());
  });
  await context.route('**/*',route => {
    const url = new URL(route.request().url());
    if (url.href===address) return route.fulfill({contentType:'text/html',body:html});
    if (url.origin===base || url.protocol==='chrome-extension:') return route.continue();
    return route.abort();
  });
  const page=context.pages()[0];
  page.setDefaultTimeout(25000);
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(address);
  await page.waitForFunction(()=>window.ready);
  const cc=page.locator('.ytp-subtitles-button');
  const ask=page.locator('.ask');
  await ask.click();
  assert.equal(await cc.getAttribute('aria-pressed'),'false');
  await page.locator('.primary').click();
  await page.mouse.move(1100,10);
  await page.locator('.ytp-subtitles-button[aria-pressed=true]').waitFor();
  await page.locator('.card').first().waitFor();
  // No click, seek or refresh. A late cue must change the active search.
  await page.locator('.ytp-caption-segment').evaluate((n,text)=>{n.textContent=text;},plot);
  await page.locator('.card .title').filter({hasText:/Home Alone/i}).first().waitFor();
  assert.ok(calls.some(r=>r.dialogue?.includes('Kevin') && r.refine === true),
    'new dialogue should re-run retrieval');
  assert.ok(calls.every(r=>!r.frameTimesMs || health.reference_movies>0));
  await ask.click();
  assert.equal(await cc.getAttribute('aria-pressed'),'false');
  const worker=context.serviceWorkers()[0];
  const popup=await context.newPage();
  await popup.goto(new URL('popup.html',worker.url()).href);
  const status = popup.locator('#database[data-state]');
  await status.waitFor();
  assert.equal(await status.getAttribute('data-state'),health.dialogue_windows ? 'ready' : 'limited');
  assert.match(await status.textContent(),health.dialogue_windows ? /реплики/ : /Базы реплик нет/);
  await popup.locator('#captions').uncheck();
  await popup.close();
  await page.bringToFront();
  await ask.click();
  await page.locator('.dock[data-busy=true]').waitFor();
  assert.equal(await cc.getAttribute('aria-pressed'),'false');
  await page.keyboard.press('Escape');
  await page.goto(base);
  await page.getByText('Поиск работает').waitFor();
  await page.locator('#query').fill(plot);
  await page.locator('#send').click();
  await page.locator('#cards article').first().waitFor();
  assert.match(await page.locator('#cards h3').first().innerText(),/Home Alone/i);
  for (const name of ['BM25','BGE','BM25 + BGE','LambdaMART']) {
    await page.locator('#compare').getByRole('button',{name,exact:true}).click();
    assert.ok(await page.locator('#cards article').count());
  }
  for(const [width,height] of [[1280,720],[600,720],[390,844],[320,480]]) {
    await page.setViewportSize({width,height});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1),'width '+width);
  }
  await page.locator('#clear').click();
  assert.equal(await page.locator('#cards article').count(),0);
  // Use the ordinary manual search path. The earlier leader must be
  // recoverable even after a second trip through the complete catalog.
  const refineCalls = calls.length;
  await page.locator('#samples button').nth(1).click();
  await page.locator('#addDetail').waitFor();
  const first = await page.locator('#cards h3').first().innerText();
  await page.locator('#addDetail').click();
  const before = page.locator('#compare').getByRole('button',{name:'До уточнения'});
  await before.waitFor();
  const latest = await page.locator('#cards h3').first().innerText();
  assert.match(latest,/Home Alone/i);
  const refined = calls.slice(refineCalls).find(row=>row.refine && row.dialogue);
  assert.ok(refined);
  assert.equal(refined.dialogue, await page.locator('#query').inputValue());
  assert.match(refined.dialogue, /Paris/);
  assert.doesNotMatch(refined.dialogue, /Kevin|McCallister|Home Alone/i);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1));
  await before.click();
  assert.equal(await page.locator('#cards h3').first().innerText(),first);
  await page.locator('#compare button').first().click();
  assert.equal(await page.locator('#cards h3').first().innerText(),latest);
  // Exercise the other two examples from the talk on both the public
  // catalog and the team's copy. Additional local sources can change the
  // first result, so check the title and year only after adding context.
  if (health.catalog_count === 223044) {
    for (const [index, title, year] of [[0,'Groundhog Day',1993],[2,'Jaws',1975]]) {
      await page.locator('#clear').click();
      await page.locator('#samples button').nth(index).click();
      await page.locator('#addDetail').click();
      await before.waitFor();
      const leader = page.locator('#cards article').first();
      assert.equal(await leader.locator('h3').innerText(),title);
      assert.ok((await leader.locator('.metadata').innerText()).includes(String(year)));
      assert.ok(!(await page.locator('#query').inputValue()).includes(title));
    }
  }
  if (health.dialogue_ranker==='LambdaMART') {
    await page.locator('#clear').click();
    await page.locator('#spoken').check();
    const line='Я всё время просыпаюсь в одном и том же дне';
    await page.locator('#query').fill(line);
    await page.locator('#send').click();
    await page.locator('#cards article').first().waitFor();
    assert.equal(calls.at(-1).dialogue,line);
    assert.ok(!calls.at(-1).refine);
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1));
  } else assert.equal(await page.locator('#spoken').count(),0);
  assert.deepEqual(errors,[]);
  console.log('PASS V4 MV3, local retrieval, new context while paused, CC restore/opt-out, comparison and widths');
}
module.exports = {check};
