'use strict';
// Send only model outputs and catalogue pixels into a simulated Shorts tab.
// The evaluator retains ground-truth labels on the Python side.
const {createInterface} = require('node:readline');
const assert = require('node:assert/strict');
const {tab,flush} = require('../tests/shorts-tab.cjs');

async function replay(inputs, open) {
  const t = tab();
  let choice = null;
  for (const [i,frame] of inputs.entries()) {
    const data = Buffer.from(frame.rgba,'base64');
    assert.equal(data.length,288*512*4);
    t.video.pixels = () => ({data});
    if (!i) await t.click();
    else await t.advance(1000);
    assert.equal(t.pending.length,1);
    t.pending.shift()({hits:frame.hits, ranking:'clip', local_visual:{frames:1}, corpus_mode:'pilot'});
    await flush();
    if (open && t.control('reveal')) await t.click('reveal');
    if (!t.control('hit')) {
      assert.equal(choice,null);
      continue;
    }
    const link=t.control('title').href || '';
    const id=link.match(/^https:\/\/www\.imdb\.com\/title\/(tt\d+)\/$/)?.[1] || 'unlinked';
    const label = t.control('title').text;
    if (choice) {
      assert.equal(choice.id,id);
      assert.equal(choice.label,label);
    } else {
      choice={id,label,at:i+1,guess:t.panel.text.includes('Догадка')};
    }
  }
  await t.click();
  return choice;
}

async function run() {
  const lines=createInterface({input:process.stdin,crlfDelay:Infinity});
  for await (const line of lines) {
    const frames=JSON.parse(line);
    assert.ok(Array.isArray(frames) && frames.length>0 && frames.length<=6);
    const automatic=await replay(frames,false), early=await replay(frames,true);
    process.stdout.write(JSON.stringify({automatic,early})+'\n');
  }
}
run().catch(error=>{console.error(error);process.exitCode=1;});
