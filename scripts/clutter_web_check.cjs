// NODE_PATH=/root/dev/ddc-web3d-SU-105/node_modules CHROMIUM_PATH=/path/to/chromium \
//   node scripts/clutter_web_check.cjs /path/to/output  (run inside unshare -n)
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { gunzipSync } = require('node:zlib');
const { createHash } = require('node:crypto');
const assert = require('node:assert/strict');
const { chromium } = require('playwright-core');

const sha = data => createHash('sha256').update(data).digest('hex');
const ready = page => page.waitForSelector('html[data-replay-ready="true"]');

async function renderedScene(page) {
  const image = await page.locator('#canvas').screenshot();
  // Read the composited screenshot, not a discarded WebGL back buffer. A
  // uniform clear color with no actual rendered meshes must not pass.
  return page.evaluate(async base64 => {
    const img = new Image();
    img.src = `data:image/png;base64,${base64}`;
    await img.decode();
    const ctx = new OffscreenCanvas(96, 64).getContext('2d');
    ctx.drawImage(img, 0, 0, 96, 64);
    const pixels = ctx.getImageData(0, 0, 96, 64).data;
    const colors = new Set();
    for (let i = 0; i < pixels.length; i += 4)
      colors.add((pixels[i] >> 4) * 256 + (pixels[i+1] >> 4) * 16 + (pixels[i+2] >> 4));
    const gl = document.querySelector('#canvas').getContext('webgl2');
    return { webgl: gl && !gl.isContextLost() ? gl.getParameter(gl.VERSION) : null, colors: colors.size };
  }, image.toString('base64'));
}

async function checkLevel(page, root, dir, level, results, entry) {
  const file = path.join(root, `${level}.html`), html = fs.readFileSync(file);
  Object.assign(entry, { bytes: html.length, sha256: sha(html), clips: [] });
  assert(html.length < 10_000_000, `${level}: page exceeds size cap`);
  const match = /<script id="archive"[^>]*>([A-Za-z0-9+/=]+)<\/script>/.exec(html.toString());
  assert(match, `${level}: missing embedded archive`);
  const { clips } = JSON.parse(gunzipSync(Buffer.from(match[1], 'base64')).toString());
  assert(new Set(clips.map(c => c.seed)).size >= 2, `${level}: expected two distinct trial seeds`);
  const population = results ? results.filter(r => r.level === level) : clips;
  assert(population.length > 0, `no ${level} trials`);
  const successes = population.filter(r => r.success).length;
  entry.population = { source: results ? 'results.json' : 'page clips only', total: population.length, successes,
    failures: population.length - successes, all_failed: successes === 0 };
  assert.equal(clips.some(c => c.success), successes > 0, 'success coverage mismatch');
  assert.equal(clips.some(c => !c.success), successes < population.length, 'failure coverage mismatch');
  const base = pathToFileURL(file);
  await page.goto(base.href);
  await ready(page);
  // Exercise the real selectors before reloading the deterministic evidence URL.
  const other = clips[1];
  await page.selectOption('#tool', String(other.tool));
  await page.selectOption('#trial', String(other.trial));
  await ready(page);
  assert.equal(await page.inputValue('#trial'), String(other.trial));
  assert((await page.textContent('#result')).includes(`seed ${other.trial}`));

  for (const [i, clip] of clips.entries()) {
    assert.equal(clip.scenario, level);
    if (results) {
      const result = population.find(r => r.seed === clip.seed && r.target === clip.target);
      assert(result, `missing trial ${clip.seed} from results.json`);
      assert.equal(clip.success, result.success);
    }
    const max = clip.frames.length - 1;
    const frame = clip.success ? clip.frames.findIndex(([, phase]) => phase === 'hold') : max;
    assert(frame >= 0, 'successful trial has no hold frame');
    const url = new URL(base); url.search = `clip=${i}&frame=${frame}`;
    await page.goto(url.href);
    await ready(page);
    const slider = page.locator('#frame');
    assert.equal(await slider.inputValue(), String(frame));
    assert.equal(await page.inputValue('#tool'), clip.tool);
    assert.equal(await page.inputValue('#trial'), String(clip.trial));
    assert.equal(await page.getAttribute('#result', 'data-success'), String(clip.success));
    const camera = await page.evaluate(() => {
      const img = document.querySelector('#sensor');
      return { width: img.naturalWidth, height: img.naturalHeight, visible: img.getBoundingClientRect().width > 0,
        embedded: img.currentSrc.startsWith('data:image/png;base64,'),
        boxes: [...document.querySelectorAll('#boxes rect')].map(r => {
          const n = attr => Number(r.getAttribute(attr));
          return { bbox: [n('x'),n('y'),n('x')+n('width'),n('y')+n('height')], selected: n('stroke-width') === 4 };
        }) };
    });
    assert(camera.visible && camera.embedded && camera.width === 640 && camera.height === 480, 'camera not displayed');
    assert.equal(camera.boxes.length, clip.detections.length);
    camera.boxes.forEach((b, k) => {
      assert.equal(b.selected, Boolean(clip.detections[k].selected));
      assert(b.bbox.every((x, j) => Math.abs(x - clip.detections[k].bbox[j]) < .0001));
      assert(b.bbox[2] > b.bbox[0] && b.bbox[3] > b.bbox[1], 'degenerate detection');
    });
    const scene = await renderedScene(page);
    assert(scene.webgl && scene.colors > 3, 'empty or unavailable WebGL scene');
    const name = `${level}-${i}-${clip.success ? 'success-hold' : 'failure'}.png`;
    const shot = await page.screenshot({ path: path.join(dir, name), fullPage: true });
    await page.click('#detail');
    await page.click('#overview');
    if (max > 0) {
      await page.click('#end'); assert.equal(await slider.inputValue(), String(max));
      await slider.press('Home'); assert.equal(await slider.inputValue(), '0');
      await slider.press('ArrowRight'); assert.equal(await slider.inputValue(), '1');
      assert((await page.textContent('#readout')).startsWith(`${clip.frames[1][0].toFixed(2)} /`));
    } else assert(await slider.isDisabled(), 'single-frame timeline must not fake motion');
    entry.clips.push({ seed: clip.seed, target: clip.target, success: clip.success, failure: clip.failure,
      reason: clip.reason, frames: max + 1, scrub: max ? 'end/home/next' : 'single frame; disabled', frame,
      phase: clip.frames[frame][1], screenshot: name, sha256: sha(shot), scene, camera });
  }
}

async function main() {
  if (process.argv.length !== 3 || !process.env.CHROMIUM_PATH)
    throw new Error('usage: CHROMIUM_PATH=/path/to/chromium node clutter_web_check.cjs OUTPUT_ROOT');
  const root = path.resolve(process.argv[2]), dir = fs.mkdtempSync(path.join(root, 'web-check-'));
  const report = { ok: false, remote_requests: [], page_errors: [], levels: {} };
  let browser;
  try {
    const resultsFile = path.join(root, 'results.json');
    const results = fs.existsSync(resultsFile) ? JSON.parse(fs.readFileSync(resultsFile, 'utf8')) : null;
    browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, headless: true,
      args: ['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'] });
    const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1,
      offline: true, serviceWorkers: 'block' });
    const noteRemote = raw => {
      const url = new URL(raw);
      if (['http:','https:','ws:','wss:'].includes(url.protocol)) report.remote_requests.push(url.origin);
    };
    context.on('request', r => noteRemote(r.url()));
    const page = await context.newPage();
    page.on('pageerror', e => report.page_errors.push(e.message));
    page.on('websocket', socket => noteRemote(socket.url()));
    for (const level of ['sparse','medium','cluttered'])
      await checkLevel(page, root, dir, level, results, report.levels[level] = {});
    assert.equal(report.remote_requests.length, 0, 'external request detected');
    assert.equal(report.page_errors.length, 0, 'page JavaScript error');
    report.ok = true;
  } catch (err) {
    report.error = String(err.stack || err);
    process.exitCode = 1;
  } finally {
    try { if (browser) await browser.close(); }
    finally {
      const file = path.join(dir, 'report.json');
      fs.writeFileSync(file, JSON.stringify(report, null, 2));
      console.log(file);
      if (report.error) console.error(report.error);
    }
  }
}
main().catch(err => { console.error(err); process.exitCode = 1; });
