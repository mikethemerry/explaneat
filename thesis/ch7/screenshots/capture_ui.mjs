// Generated screenshots ch7-ui-*.png: ExplorNet walkthrough on shape-C-s4 (genome a1cbdd4a), explaneat_v4.
// Run: DATABASE_URL=postgresql://localhost/explaneat_v4 uv run python -m explaneat api --port 8765; then node capture_ui.mjs (needs the playwright npm package). Non-GET API calls other than viz/formula are aborted, so nothing is written.
import { chromium } from 'playwright';
const EXE='/Users/mike/Library/Caches/ms-playwright/chromium-1234/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing';
const B='http://127.0.0.1:8765', G='a1cbdd4a-42e8-4c1a-b060-00aa3e22c76b', E='bfff1a9b-82bb-43e9-8974-70685dfd7fa2';
const only = process.argv[2];
const b = await chromium.launch({ executablePath: EXE });
const ctx = await b.newContext({ viewport: { width: 1800, height: 1300 }, deviceScaleFactor: 2 });
const p = await ctx.newPage();
// block every mutating request, so nothing is written to the database
await p.route('**/api/**', r => { const m=r.request().method(); const u=r.request().url();
  if (m==='GET' || /viz|formula|compute|evidence\/(viz|reference|case)|tools\//.test(u)) return r.continue();
  console.log('BLOCKED', m, u); return r.abort(); });
const gurl = (q='') => `${B}/genome/${G}?experiment=${E}&name=shape-C-s4${q}`;
const shot = (n, o={}) => p.screenshot({ path: `out/${n}.png`, ...o });
const settle = (ms=2500) => p.waitForTimeout(ms);
const run = async (name, fn) => { if (!only || name.startsWith(only)) { await fn(); console.log('ok', name); } };

await run('01', async () => {
  await p.goto(`${B}/experiments`); await settle();
  await p.getByText('+ New Experiment').click(); await settle(1500);
  const modal = p.locator('div').filter({ has: p.getByRole('heading', { name: 'New Experiment' }) }).last();
  await p.getByPlaceholder('My Experiment').fill('shape-C-demo');
  const ds = p.locator('select').nth(1);
  const opt = await ds.locator('option', { hasText: 'shape_syn_90c30' }).first().getAttribute('value');
  await ds.selectOption(opt);
  await p.getByText('Advanced Config').click(); await settle(1500);
  await p.setViewportSize({ width: 1800, height: 2600 }); await settle(800);
  const box = await p.getByRole('heading', { name: 'New Experiment' }).evaluate(h => { let e=h; while (e && e.getBoundingClientRect().height < 300) e=e.parentElement; const r=e.getBoundingClientRect(); return {x:r.x,y:r.y,width:r.width,height:r.height}; });
  await shot('01-new-experiment', { clip: { x: box.x-10, y: box.y-10, width: box.width+20, height: box.height+20 } });
  await p.setViewportSize({ width: 1800, height: 1300 });
});
await run('02', async () => {
  await p.goto(gurl('&parts=1')); await settle(5000);
  for (const t of ['risk_logit','bp_hr_saddle']) {
    const row = p.locator('.annotation-item, li, div').filter({ hasText: t }).locator('[title="Expand annotation"]').first();
    if (await row.count()) { await row.click(); await settle(1500); }
  }
  await p.getByText('▼ Tools').click().catch(()=>{}); await settle(1000);
  await p.locator('.react-flow__controls-fitview').click().catch(()=>{}); await settle(1500);
  await shot('02b-explorer-parts');
  await p.getByLabel('Colour by part').uncheck().catch(async()=>{ await p.getByText('Colour by part').click(); }); await settle(1500);
  await shot('02a-explorer-overview');
});
const openGenome = async (q='') => {
  await p.goto(gurl(q)); await settle(5000);
  await p.getByText('▼ Tools').click().catch(()=>{}); await settle(800);
};
const expand = async (names) => { for (const t of names) {
    const row = p.locator('.annotation-item').filter({ has: p.locator('.annotation-name', { hasText: t }) }).locator('[title="Expand annotation"]').first();
    if (await row.count()) { await row.click(); await settle(1200); } } };
await run('03', async () => {
  await openGenome();
  await expand(['risk_logit','sodium_V']);
  await p.locator('.react-flow__controls-fitview').click(); await settle(1000);
  await p.locator('.react-flow__node[data-id="174_a"]').click(); await settle(6000);
  const sel = p.locator('.right-panel .dim-select').first();
  const v = await sel.locator('option', { hasText: 'sodium' }).first().getAttribute('value');
  await sel.selectOption(v); await p.getByRole('button', { name: 'Compute' }).first().click(); await settle(5000);
  await shot('03-node-174');
  await p.locator('.right-panel').evaluate(e => { const sc=[e, ...e.querySelectorAll('*')].find(x=>x.scrollHeight>x.clientHeight+20 && getComputedStyle(x).overflowY!='visible'); if (sc) sc.scrollTop = 900; });
  await settle(3000);
  await shot('04-node-174-second-viz', { clip: { x: 1400, y: 60, width: 400, height: 1240 } });
});

const selectAnn = async (t) => { await p.locator('.annotation-item .annotation-name', { hasText: t }).first().click(); await settle(5000); };
const setDims = async (names) => { const sels = p.locator('.right-panel .dim-select'); for (let i=0;i<names.length;i++){ const s=sels.nth(i); const v=await s.locator('option',{hasText:names[i]}).first().getAttribute('value'); await s.selectOption(v);} };
const viz = async (label, dims) => { await p.locator('.right-panel .viz-type-btn', { hasText: label }).first().click(); await settle(800); if (dims) await setDims(dims); await p.getByRole('button', { name: 'Compute' }).first().click(); await settle(7000); };
const panelShot = async (n) => { await p.setViewportSize({ width: 1800, height: 3400 }); await settle(3000);
  const r = await p.locator('.right-panel').boundingBox();
  const bottom = await p.locator('.right-panel').evaluate(e => { let m=0; for (const x of e.querySelectorAll('*')) { const q=x.getBoundingClientRect(); if (q.height>0 && q.width>0) m=Math.max(m,q.bottom); } return m; });
  await shot(n, { clip: { x: r.x, y: r.y, width: r.width, height: Math.min(bottom + 16, 3400) - r.y } });
  await p.setViewportSize({ width: 1800, height: 1300 }); await settle(800); };
const collapseHyp = async () => { await p.locator('.right-panel').getByText('Hypothesis & evidence').first().click().catch(()=>{}); await settle(500); };
await run('05', async () => {
  await openGenome();
  await expand(['risk_logit','bp_hr_saddle']);
  await p.locator('.react-flow__controls-fitview').click(); await settle(800);
  await selectAnn('bp_hr_saddle');
  await shot('05-saddle-selected');
  await collapseHyp();
  await viz('Regime Map');
  await panelShot('07-saddle-regime-map');
  await viz('Pairs Plot');
  await panelShot('08-saddle-pairs');
  await collapseHyp();
  await panelShot('09-saddle-hypothesis-evidence');
  await expand(['tachycardia']);
  await selectAnn('tachycardia'); await collapseHyp();
  await p.locator('.right-panel').getByText('Source', { exact: true }).first().click(); await settle(3000);
  await viz('Heatmap', ['sbp_b','heart_rate_b']);
  await panelShot('06-gate-heatmap-source');
});
await run('04', async () => {
  await openGenome();
  await expand(['risk_logit','sodium_V']);
  await p.locator('.react-flow__node[data-id="174_a"]').click(); await settle(6000);
  await setDims(['sodium']); await p.getByRole('button', { name: 'Compute' }).first().click(); await settle(5000);
  await p.locator('.right-panel .viz-type-btn', { hasText: 'ICE Plot' }).nth(1).click(); await settle(800);
  { const s2 = p.locator('.right-panel .dim-select').nth(1); const v2 = await s2.locator('option',{hasText:'sodium'}).first().getAttribute('value'); await s2.selectOption(v2); }
  await p.getByRole('button', { name: 'Compute' }).nth(1).click(); await settle(7000);
  await panelShot('04-node-174-two-viz');
});
await run('10', async () => {
  await openGenome();
  await expand(['risk_logit','bp_hr_saddle']);
  await p.locator('.operation-list li', { hasText: 'split_node' }).first().evaluate(e => e.scrollIntoView({ block: 'start' }));
  await p.evaluate(() => window.scrollTo(0,0)); await settle(800);
  await shot('10-left-rail', { clip: { x: 0, y: 60, width: 330, height: 1240 } });
  for (const tab of ['Checks & coverage','Feature key','Lineage','Export']) {
    await p.getByText(tab, { exact: true }).first().click({ timeout: 5000 });
    await settle(5000);
    await shot('11-tools-' + tab.split(' ')[0].toLowerCase());
  }
});
await run('12', async () => {
  await p.goto(`${B}/review/shape-C`); await settle(5000);
  await shot('12-review');
});
await b.close();
