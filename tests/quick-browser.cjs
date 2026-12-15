'use strict';
// Optional integration check. Requires a built extension, Playwright Chromium and
// the pilot server with its sample JPEG. The test page is served from memory.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs/promises');
const os = require('node:os');

// Only the public title and useful description tags. No real video, account,
// original Short identifier or promotional URLs are used by the browser test.
const beekeeper = {
  title:'Пчеловод (2024) Джейсон Стейтэм Экшен',
  description:'#Пчеловод #Джейсон_Стэйтем #Боевик #Топфильм #Новинка #Адреналин #Экшен #Драки #Топ #Shorts'
};
const saw = {
  title:'Пила всё предвидел | #edit #shorts #пила',
  description:'Пила всё предвидел | #sawx #пила #джонкрамер #johnkramer #тобинбелл #tobinbell #shorts #пиласпираль #фильм #Джон #момент'
};

async function setOverlay(page, fixture) {
  await page.evaluate(({title, description}) => {
    document.getElementById('video-title').textContent = title;
    document.getElementById('description-text').textContent = description;
  }, fixture);
}

async function playFor(page, seconds) {
  const until = await page.locator('video').evaluate(async (video, time) => {
    await video.play();
    return video.currentTime + time;
  }, seconds);
  await page.waitForFunction(t => document.querySelector('video').currentTime >= t, until);
}

async function liveChecks(page, url) {
  const dock = page.locator('.dock');
  const busy = page.locator('.dock[data-busy=true]');
  const idle = page.locator('.dock[data-busy=false]');
  const titles = page.locator('.card .title');
  const waitTitle = pattern => titles.filter({hasText:pattern}).first().waitFor({timeout:20000});
  async function start() {
    await page.locator('.ask').click();
    await page.mouse.move(5,5);
    await busy.waitFor();
    await dock.evaluate(el => {
      window.wentIdle = false;
      new MutationObserver(records => {
        if (el.dataset.busy !== 'true' || records.some(r => r.oldValue === 'false')) window.wentIdle = true;
      }).observe(el, {attributeFilter:['data-busy'],attributeOldValue:true});
    });
  }
  async function stillActive() {
    assert.equal(await dock.getAttribute('data-busy'), 'true');
    assert.equal(await page.evaluate(() => window.wentIdle), false, 'search ended between updates');
  }

  await page.goto(url);
  await page.waitForFunction(() => window.ready);
  await setOverlay(page, beekeeper);
  assert.ok(await page.locator('video').evaluate(v => v.paused));
  await start();
  await waitTitle(/Пчеловод|The Beekeeper/i);
  await stillActive();
  await titles.first().hover();
  const first = await titles.first().elementHandle();
  const before = await titles.allTextContents();
  assert.ok(!before.some(name => /Пила|^Saw\b/i.test(name)));
  await setOverlay(page, saw);
  await playFor(page, 4);
  await stillActive();
  assert.ok(await first.evaluate(el => el.isConnected), 'hovered title node was replaced');
  assert.deepEqual(await titles.allTextContents(), before, 'hovered cards moved');
  await page.mouse.move(5,5);
  // The conflicting tags only support identifying the franchise.
  await waitTitle(/Пила|^Saw\b/i);
  await stillActive();
  await page.keyboard.press('Escape');
  await idle.waitFor();
  assert.equal(await titles.count(),0);

  // A separate run starts with no title, text, speech or reference image.
  // Only a late description, tied to this route by og:url, supplies a name.
  await page.reload();
  await page.waitForFunction(() => window.ready);
  await start();
  await playFor(page, 3);
  await stillActive();
  await page.evaluate(() => {
    document.querySelector('meta[property="og:description"]').content = 'Название фильма: Интерстеллар (2014)';
  });
  await waitTitle(/Интерстеллар|Interstellar/i);
  await stillActive();
  await page.evaluate(() => {
    history.pushState(null,'','/shorts/new');
    document.querySelector('ytd-reel-video-renderer').setAttribute('video-id','new');
    document.dispatchEvent(new Event('yt-navigate-finish'));
  });
  await idle.waitFor();
  assert.equal(await titles.count(),0);
}

async function run() {
  const temp = await fs.mkdtemp(path.join(os.tmpdir(), 'quick-test-'));
  let context;
  try {
    const target = path.join(temp,'extension');
    await fs.cp(path.resolve('dist/ShortsTamer'), target, {recursive:true});
    // A test copy exposes the shadow root for locators. The release keeps it closed.
    const js = path.join(target,'panel.js');
    await fs.writeFile(js,(await fs.readFile(js,'utf8')).replace("mode:'closed'", "mode:'open'"));
    context = await chromium.launchPersistentContext(path.join(temp,'profile'),{
      channel:'chromium',headless:true,viewport:{width:1183,height:983},
      args:['--disable-extensions-except='+target,'--load-extension='+target,'--disable-background-networking',
        '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost']
    });
    if (process.argv.includes('--live')) {
      await require('./test_retrieval_browser.cjs').check(context);
      return;
    }
    const response = await fetch('http://127.0.0.1:7340/thumb/tt0133093.jpg',{redirect:'error'});
    assert.ok(response.ok,'Start the pilot with its example images');
    const jpeg = Buffer.from(await response.arrayBuffer()).toString('base64');
    const url = 'https://www.youtube.com/shorts/demo';
    const html = `<!doctype html><meta charset="utf-8"><style>
      body{margin:0;background:#0f0f0f}video{position:absolute;left:8%;top:8%;width:min(82vw,48vh);height:85vh}
      </style><ytd-reel-video-renderer is-active video-id="demo">
      <video playsinline muted></video></ytd-reel-video-renderer>
      <script>
      const canvas=document.createElement('canvas'),v=document.querySelector('video'),img=new Image();
      img.onload=async()=>{
        canvas.width=img.width;canvas.height=img.height;
        const draw=()=>canvas.getContext('2d').drawImage(img,0,0);
        v.srcObject=canvas.captureStream(10);setInterval(draw,100);draw();
        await v.play();v.pause();window.ready=true;
      };
      img.src='data:image/jpeg;base64,${jpeg}';
      </script>`;
    const liveUrl = 'https://www.youtube.com/shorts/fixture';
    const solid = `<!doctype html><meta charset="utf-8">
      <meta property="og:url" content="${liveUrl}"><meta property="og:description" content="">
      <style>body{margin:0;background:#111;color:white} video{display:block;width:360px;height:640px}</style>
      <ytd-reel-video-renderer is-active video-id="fixture">
        <video playsinline muted></video><div id="video-title"></div><div id="description-text"></div>
      </ytd-reel-video-renderer>
      <script>
        const c = document.createElement('canvas'), v = document.querySelector('video');
        c.width=36; c.height=64;
        const ctx=c.getContext('2d');
        ctx.fillStyle='#445566';
        v.srcObject=c.captureStream(10);
        setInterval(()=>ctx.fillRect(0,0,c.width,c.height),100);
        v.play().then(()=>{v.pause();window.ready=true;});
      </script>`;
    await context.route('**/*',route=>{
      const dest = new URL(route.request().url());
      if (dest.href === url) return route.fulfill({contentType:'text/html',body:html});
      if (dest.href === liveUrl) return route.fulfill({contentType:'text/html',body:solid});
      if (dest.hostname === '127.0.0.1' || dest.protocol === 'chrome-extension:') return route.continue();
      return route.abort();
    });
    const page = context.pages()[0];
    page.setDefaultTimeout(10000);
    await page.goto(url);
    await page.waitForFunction(()=>window.ready);
    const ask=page.locator('.ask'), modal=page.locator('.notice'),hits=page.locator('.card');
    await ask.waitFor();
    await ask.evaluate(n=>n.click());
    assert.equal(await modal.count(),0,'no scripted opt-in');
    await ask.click();await modal.waitFor();
    await page.locator('.subtle').click();
    await ask.click();await page.locator('.primary').click();
    await hits.first().waitFor();
    assert.match(await hits.first().innerText(),/Matrix|Матрица/i);
    assert.ok(await hits.count() >= 2 && await hits.count() <= 3);
    await page.locator('.poster').first().waitFor();
    assert.equal(await page.locator('.external').count(),await hits.count());
    for (const [width,height] of [[1280,720],[390,844],[320,480],[1440,900]]) {
      await page.setViewportSize({width,height});
      await page.waitForFunction(()=> {
        const panel = document.getElementById('shortstamer-quick').shadowRoot.querySelector('.panel');
        const b = panel.getBoundingClientRect();
        return b.left >= 0 && b.right <= innerWidth && (innerWidth > 900 ? b.left > 300 : b.left <= 16);
      });
      for(const row of await hits.all()) {
        const bounds=await row.boundingBox();
        assert.ok(bounds.x>=0 && bounds.x+bounds.width<=width);
      }
    }
    await page.locator('.close').click();
    assert.equal(await hits.count(),0);
    await page.reload();await page.waitForFunction(()=>window.ready);
    await ask.click();await hits.first().waitFor(); // consent survives reload
    await page.locator('.close').click();
    // Cancel a playing search before its first round of inference completes.
    await page.evaluate(()=>document.querySelector('video').play());
    await ask.click();
    await page.locator('.dock[data-busy=true]').waitFor();
    await page.evaluate(()=>{
      history.pushState(null,'','/shorts/next');
      document.dispatchEvent(new Event('yt-navigate-finish'));
    });
    await page.locator('.dock[data-busy=false]').waitFor();
    assert.equal(await hits.count(),0);
    await liveChecks(page,liveUrl);
    await page.locator('.options').click();
    await page.getByText('Отозвать разрешение').click();
    await modal.waitFor({state:'hidden'});
    await ask.click();await page.locator('.primary').waitFor();
    await page.keyboard.press('Escape');
    assert.equal(await modal.count(),0);
    const worker=context.serviceWorkers()[0];
    const popup=await context.newPage();
    await popup.goto(new URL('popup.html',worker.url()).href);
    await popup.getByRole('button',{name:'Разрешить поиск'}).click();
    await popup.getByRole('button',{name:'Отозвать разрешение'}).waitFor();
    await popup.close();await page.bringToFront();
    await page.goto(url);await page.waitForFunction(()=>window.ready);
    await ask.click();await hits.first().waitFor();
    console.log('PASS local MV3 installation, consent, paused frame, posters, multi-result display, narrow windows, continuous search, title updates, hover, Escape, route cancellation, popup opt-in');
  } finally {
    await context?.close();
    await fs.rm(temp,{recursive:true,force:true});
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
