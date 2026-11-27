// Generated screenshots: ch7-ui-detail{0,1,2}.png (plain) and ch7-ui-detail{0,1,2}-panels.png
// (the same view with lettered panel frames), the ExplaNEAT figures of Ch 7.
//
//   detail0  the New Experiment form (churn_onehot, template 250-100-5, advanced config open)
//   detail1  churn genome 6f974b29: six nodes selected for an annotation, Checks & coverage
//   detail2  shape-C-s4 genome a1cbdd4a: hypertension_low_hr_gate picked out by part, a reference
//            case (training row 588, sodium 120), heatmap sbp x heart rate, Lineage at generation 98
//
// Run (the API must read explaneat_v4; every API write is aborted, so nothing is stored):
//   DATABASE_URL=postgresql://localhost/explaneat_v4 uv run python -m explaneat api --port 8765
//   PLAYWRIGHT_MODULE=/path/to/node_modules/playwright/index.mjs node thesis/ch7/screenshots/capture_ui_details.mjs [detail1]
// Optional: EXPLORER_URL (default http://127.0.0.1:8765), PW_CHROMIUM (a Chromium executable).
// The live database changes as explanations are edited, so a rerun shows the current state.

import { fileURLToPath } from 'node:url';
import path from 'node:path';

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const OUT = path.dirname(fileURLToPath(import.meta.url));
const B = process.env.EXPLORER_URL ?? 'http://127.0.0.1:8765';
const only = process.argv[2];

const SHAPE = { g: 'a1cbdd4a-42e8-4c1a-b060-00aa3e22c76b', e: 'bfff1a9b-82bb-43e9-8974-70685dfd7fa2', name: 'shape-C-s4' };
const CHURN = { g: '6f974b29-1a67-485e-9b0d-6651ba5443b0', e: '2e098740-2157-40f0-93b6-e9bc4e154314', name: 'churn-rescue2-ko-ft-es-r3-csc-threshold-d9-csc-hinges' };

const browser = await chromium.launch(process.env.PW_CHROMIUM ? { executablePath: process.env.PW_CHROMIUM } : {});

async function newPage(width, height) {
  const ctx = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 2 });
  const p = await ctx.newPage();
  // Read only: let GETs and the pure computations through, abort anything that would write.
  await p.route('**/api/**', (r) => {
    const m = r.request().method(), u = r.request().url();
    if (m === 'GET' || /\/evidence\/(viz-data|formula|reference-case|case-rows|input-distribution)$|\/tools\/(linearise|operations\/import-preview)$/.test(u.split('?')[0])) return r.continue();
    console.log('aborted', m, u);
    return r.abort();
  });
  return p;
}
const settle = (p, ms = 2500) => p.waitForTimeout(ms);
const genomeUrl = (G, q = '') => `${B}/genome/${G.g}?experiment=${G.e}&name=${encodeURIComponent(G.name)}${q}`;

// ── panel frames ─────────────────────────────────────────────────────────
// Each panel is {letter, rect} in page coordinates; frames and badges are drawn in the page so
// they are as crisp as the UI.
// Badges and lines scale with the window's width, so they print the same size in every figure (each is
// printed at the same width, landscape, full page): a badge is 3.6% of the window's width (about 8 mm).
async function drawPanels(p, panels) {
  await p.evaluate((panels) => {
    document.getElementById('fig-panels')?.remove();
    const W = window.innerWidth, d = Math.round(W * 0.036), line = Math.max(3, Math.round(W * 0.0022));
    const root = document.createElement('div');
    root.id = 'fig-panels';
    Object.assign(root.style, { position: 'fixed', inset: '0', pointerEvents: 'none', zIndex: 99999 });
    for (const { letter, rect: r, badge } of panels) {
      const f = document.createElement('div');
      Object.assign(f.style, {
        position: 'absolute', left: `${r.x}px`, top: `${r.y}px`, width: `${r.width}px`, height: `${r.height}px`,
        border: `${line}px solid #111827`, borderRadius: '10px', boxSizing: 'border-box',
        boxShadow: '0 0 0 2px rgba(255,255,255,0.9)',
      });
      const b = document.createElement('div');
      b.textContent = letter;
      Object.assign(b.style, {
        position: 'absolute', top: `${Math.round(d * 0.2)}px`,
        // inside the top-right corner, or (badge: 'outside') just left of the frame
        ...(badge === 'outside' ? { left: `${-Math.round(d * 1.5)}px` } : { right: `${Math.round(d * 0.2)}px` }),
        width: `${d}px`, height: `${d}px`, borderRadius: '50%',
        background: '#111827', color: '#fff', font: `700 ${Math.round(d * 0.62)}px/${d}px system-ui, -apple-system, sans-serif`,
        textAlign: 'center', boxShadow: `0 0 0 ${Math.max(3, Math.round(d * 0.07))}px #fff`,
      });
      f.appendChild(b);
      root.appendChild(f);
    }
    document.body.appendChild(root);
  }, panels);
}
const inset = (r, d = 4) => ({ x: r.x + d, y: r.y + d, width: r.width - 2 * d, height: r.height - 2 * d });
const box = async (loc) => loc.first().boundingBox();
const union = (...rs) => {
  const x0 = Math.min(...rs.map((r) => r.x)), y0 = Math.min(...rs.map((r) => r.y));
  const x1 = Math.max(...rs.map((r) => r.x + r.width)), y1 = Math.max(...rs.map((r) => r.y + r.height));
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
};
async function both(p, name, panels, clip) {
  await p.screenshot({ path: path.join(OUT, `${name}.png`), clip });
  await drawPanels(p, panels);
  await p.screenshot({ path: path.join(OUT, `${name}-panels.png`), clip });
  await p.evaluate(() => document.getElementById('fig-panels')?.remove());
  console.log('wrote', name);
}

// ── explorer helpers ─────────────────────────────────────────────────────
async function openGenome(p, G, q = '') {
  await p.goto(genomeUrl(G, q));
  await p.locator('.react-flow__node').first().waitFor();
  await settle(p, 3000);
}
async function expand(p, names) {
  for (const t of names) {
    const btn = p.locator('.annotation-item').filter({ has: p.locator('.annotation-name', { hasText: t }) })
      .locator('[title="Expand annotation"]').first();
    if (await btn.count()) { await btn.click(); await settle(p, 1200); }
  }
}
async function toolsTab(p, tab) {
  await p.locator('.tools-tabs').getByText(tab, { exact: true }).click();
  await settle(p, 4000);
}
// Frame the graph on the given nodes: set the React Flow viewport transform so they fill about
// `frac` of the pane, centred. Done last, just before the capture (a re-render may reset it).
async function zoomTo(p, ids, frac = 0.6, cx = 0.5) {
  await p.evaluate(([ids, frac, cx]) => {
    const pane = document.querySelector('.react-flow').getBoundingClientRect();
    const vp = document.querySelector('.react-flow__viewport');
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const id of ids) {
      const n = document.querySelector(`.react-flow__node[data-id="${CSS.escape(id)}"]`);
      if (!n) continue;
      const m = /translate\(([-\d.]+)px,\s*([-\d.]+)px\)/.exec(n.style.transform);
      const x = +m[1], y = +m[2];
      x0 = Math.min(x0, x); y0 = Math.min(y0, y);
      x1 = Math.max(x1, x + n.offsetWidth); y1 = Math.max(y1, y + n.offsetHeight);
    }
    const k = Math.min(2.2, frac * Math.min(pane.width / (x1 - x0), pane.height / (y1 - y0)));
    const tx = pane.width * cx - k * (x0 + x1) / 2, ty = pane.height / 2 - k * (y0 + y1) / 2;
    vp.style.transform = `translate(${tx}px, ${ty}px) scale(${k})`;
    return { found: [x0, y0, x1, y1], k, pos: ids.map((id) => id + ' ' + document.querySelector(`.react-flow__node[data-id="${CSS.escape(id)}"]`)?.style.transform) };
  }, [ids, frac, cx]).then((r) => { if (process.env.DEBUG_SHOTS) console.log('zoom', JSON.stringify(r)); });
  if (process.env.DEBUG_SHOTS) { await settle(p, 1000); console.log('after', await p.locator('.react-flow__viewport').getAttribute('style')); }
  await settle(p, 500);
}
// Move a node to flow position (fx, fy) with a real drag, as a user arranges the layout. The
// whole graph is fitted first so every node is on screen.
async function dragNodeTo(p, id, fx, fy) {
  const node = p.locator(`.react-flow__node[data-id="${id}"]`);
  const at = () => node.evaluate((e) => {
    const m = /translate\(([-\d.]+)px,\s*([-\d.]+)px\)/.exec(e.style.transform);
    const r = e.getBoundingClientRect();
    return { x: +m[1], y: +m[2], sx: r.x + r.width / 2, sy: r.y + r.height / 2, k: r.width / e.offsetWidth };
  });
  // select it first (a click opens its panel and narrows the graph), then drag from where it now is
  await node.dispatchEvent('click', { bubbles: true });
  await settle(p, 1800);
  const a = await at();
  await p.mouse.move(a.sx, a.sy);
  await p.mouse.down();
  const dx = (fx - a.x) * a.k, dy = (fy - a.y) * a.k;
  for (let i = 1; i <= 20; i++) { await p.mouse.move(a.sx + dx * i / 20, a.sy + dy * i / 20); await p.waitForTimeout(30); }
  await p.mouse.up();
  await settle(p, 800);
  if (process.env.DEBUG_SHOTS) console.log('moved', id, JSON.stringify(await at()));
}
// Select nodes, adding with React Flow's multi-select key (Meta on macOS, Control elsewhere),
// wherever they sit on screen.
const MULTI = process.platform === 'darwin' ? 'Meta' : 'Control';
async function selectNodes(p, ids) {
  for (const [i, id] of ids.entries()) {
    if (i) await p.keyboard.down(MULTI);
    await p.locator(`.react-flow__node[data-id="${id}"]`).dispatchEvent('click', { bubbles: true, metaKey: i > 0 && MULTI === 'Meta', ctrlKey: i > 0 && MULTI === 'Control' });
    if (i) await p.keyboard.up(MULTI);
    await settle(p, 400);
  }
}
// Show a genome as it stood after its first `upto` operations: GET responses are rewritten from
// the server's replay (GET /model?upto=k), nothing is written.
async function replayUpto(p, G, upto) {
  const base = `${B}/api/genomes/${G.g}`;
  const ops = (await (await fetch(`${base}/operations`)).json()).operations.slice(0, upto);
  const names = new Set(ops.filter((o) => o.type === 'annotate').map((o) => o.params?.name));
  await p.route(`${base}/model*`, async (r) => {
    const u = new URL(r.request().url());
    u.searchParams.set('upto', String(upto));
    const c = u.searchParams.get('collapsed');
    if (c != null) u.searchParams.set('collapsed', c.split(',').filter((n) => names.has(n)).join(','));
    r.fulfill({ response: await r.fetch({ url: u.href }) });
  });
  await p.route(`${base}/operations`, (r) => r.fulfill({ json: { operations: ops, total: ops.length } }));
  // checks and coverage of the replayed state, from the non-writing import preview
  await p.route(`${base}/tools/check*`, async (r) => {
    const q = new URL(r.request().url()).searchParams;
    const res = await (await fetch(`${base}/tools/operations/import-preview`, {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ operations: ops, dataset_split_id: q.get('dataset_split_id') }),
    })).json();
    const cov = res.coverage;
    res.split = 'train';
    res.full_coverage = cov.structural_coverage === 1 && cov.compositional_coverage === 1
      && res.hierarchy.complete && res.function_preservation_max_abs_err < 1e-9;
    r.fulfill({ json: res });
  });
  await p.route(`${base}/annotations`, async (r) => {
    const d = await (await r.fetch()).json();
    const anns = d.annotations.filter((a) => names.has(a.name));
    r.fulfill({ json: { ...d, annotations: anns, total: anns.length } });
  });
}
async function widenEvidence(p, width) {
  const h = p.locator('.evidence-panel-resize-handle').first();
  const hb = await h.boundingBox();
  const rp = await box(p.locator('.right-panel'));
  await p.mouse.move(hb.x + hb.width / 2, hb.y + 200);
  await p.mouse.down();
  await p.mouse.move(hb.x + hb.width / 2 - (width - rp.width), hb.y + 200, { steps: 8 });
  await p.mouse.up();
  await settle(p, 1000);
}
const scrollPanelTo = (p, sel) => p.locator(sel).first().evaluate((e) => e.scrollIntoView({ block: 'start' }), null, { timeout: 5000 });

// ── detail0: New Experiment ──────────────────────────────────────────────
async function detail0() {
  // the whole window, the dialog over the experiment list; the dialog runs past the window's foot
  const p = await newPage(1440, 900);
  await p.goto(`${B}/experiments`);
  await settle(p);
  await p.getByText('+ New Experiment').click();
  await settle(p, 1200);
  await p.getByPlaceholder('My Experiment').fill('An Example Experiment');
  const modal = p.locator('div').filter({ has: p.getByRole('heading', { name: 'New Experiment' }) })
    .filter({ has: p.getByText('Create & Run') }).last();
  await modal.locator('textarea').first().fill('With a description');
  const selects = modal.locator('select');
  const tpl = selects.nth(0);
  const tplVal = await tpl.locator('option', { hasText: '250-100-5' }).first().getAttribute('value');
  if (tplVal != null) await tpl.selectOption(tplVal);
  await settle(p, 800);
  const ds = selects.nth(1);
  await ds.selectOption(await ds.locator('option', { hasText: 'churn_onehot' }).first().getAttribute('value'));
  await settle(p, 1200);
  await p.getByText('Advanced Config').click();
  await settle(p, 1200);
  // the dialog box itself: the smallest ancestor of the heading that holds the buttons
  const dlg = await p.getByRole('heading', { name: 'New Experiment' }).evaluate((h) => {
    let e = h;
    while (e && !e.textContent.includes('Create & Run')) e = e.parentElement;
    const r = e.getBoundingClientRect();
    return { x: r.x, y: r.y, width: r.width, height: r.height };
  });
  // each section runs from its label to its last control; neighbouring sections split at the
  // midpoint of the gap between them, so frames neither touch nor cut a control
  const secs = await p.evaluate(([labels, dlg]) => {
    const all = [...document.querySelectorAll('label, h2, h3, h4, div, span, button, summary')];
    const find = (t) => all.find((e) => e.childElementCount === 0 && e.textContent.trim() === t && e.getBoundingClientRect().height > 0);
    const controls = [...document.querySelectorAll('input, select, textarea, button')].map((e) => e.getBoundingClientRect())
      .filter((r) => r.height && r.left >= dlg.x && r.right <= dlg.x + dlg.width);
    return labels.map(([from, to]) => {
      const y0 = find(from).getBoundingClientRect().top, y1 = to ? find(to).getBoundingClientRect().top : Infinity;
      const bottom = Math.max(y0, ...controls.filter((r) => r.top >= y0 && r.top < y1).map((r) => r.bottom));
      return { y0, y1, bottom };
    });
  }, [[['Name *', 'Template'], ['Template', '▼ Advanced Config'], ['Training', 'NEAT Mutation & Topology'],
       ['NEAT Mutation & Topology', 'Backprop']], dlg]);
  const panels = secs.map((sec, i) => {
    const prev = secs[i - 1], next = secs[i + 1];
    const top = prev && prev.y1 === sec.y0 ? (prev.bottom + sec.y0) / 2 + 3 : sec.y0 - 14;
    const end = next && sec.y1 === next.y0 ? (sec.bottom + next.y0) / 2 - 3 : sec.bottom + 10;
    return { letter: 'ABCDE'[i], rect: { x: dlg.x + 14, y: top, width: dlg.width - 28, height: end - top } };
  }).slice(0, 3)   // A-C: the basics and the training settings (the NEAT section only bounds C)
    .map((x) => ({ ...x, badge: 'outside' }));   // the dimmed list beside the dialog has room
  await both(p, 'ch7-ui-detail0', panels);
  await p.context().close();
}

// ── detail1: building an annotation (churn) ──────────────────────────────
async function detail1() {
  const p = await newPage(1600, 1000);
  // the state before calls_to_customers was annotated: the split, identity and linear_and_zero steps
  await replayUpto(p, CHURN, 8);
  await openGenome(p, CHURN);
  const ids = ['-71_e', '-71_c', '-50', '3453', '2636', '4722'];
  // the drawer's tab first: switching it re-lays the graph out, which would undo the moves below
  await toolsTab(p, 'Checks & coverage');
  await p.locator('.tools-body').getByLabel('highlight in graph').uncheck().catch(async () => {
    await p.locator('.tools-body').getByText('highlight in graph').click();
  });
  await settle(p, 1000);
  // bring the three entry inputs next to the hidden units they feed (flow units), as a user would;
  // a tall window for the moves so the fitted graph is all on screen
  await p.setViewportSize({ width: 1600, height: 2600 });
  await p.locator('.react-flow__node[data-id="0"]').dispatchEvent('click', { bubbles: true });
  await settle(p, 1800);   // the output's panel open, so the graph keeps its width during the moves
  await p.locator('.react-flow__controls-fitview').click();
  await settle(p, 800);
  // zoom out to leave room round the layout: React Flow pans when a drag nears the pane's edge
  for (let i = 0; i < 3; i++) { await p.locator('.react-flow__controls-zoomout').click(); await settle(p, 300); }
  // the subgraph and the output move into the empty space right of the layout
  const place = [['0', 2700, 330], ['4722', 2400, 330], ['2636', 2120, 250], ['3453', 1830, 40],
    ['-71_e', 1450, 40], ['-71_c', 1450, 250], ['-50', 1450, 460]];
  for (const pass of [1, 2]) for (const [id, x, y] of place) await dragNodeTo(p, id, x, y);   // 2nd pass corrects
  await p.setViewportSize({ width: 1600, height: 1000 });
  await settle(p, 800);
  if (process.env.DEBUG_SHOTS) await p.screenshot({ path: process.env.DEBUG_SHOTS + '/d1-drag.png' });
  await selectNodes(p, ids);
  await settle(p, 1500);
  await p.locator('.left-panels').getByPlaceholder(/annotation name|name/i).first().fill('calls_to_customers').catch(async () => {
    await p.locator('.left-panels input[type="text"]').last().fill('calls_to_customers');
  });
  await scrollPanelTo(p, '.left-panels :text("Subgraph Analysis")').catch(() => {});
  await zoomTo(p, [...ids, '0'], 0.7, 0.44);   // left of centre: the minimap holds the corner
  const left = await box(p.locator('.left-panels'));
  const graph = await box(p.locator('.react-flow'));
  const tools = await box(p.locator('.tools-body'));
  const panels = [
    { letter: 'A', rect: inset(left) },
    { letter: 'B', rect: inset(graph) },
    { letter: 'C', rect: inset(tools) },
  ];
  await both(p, 'ch7-ui-detail1', panels);
  await p.context().close();
}

// ── detail2: one part under the microscope (shape C) ─────────────────────
const H2 = 1480;   // window height: the case's prediction lines and the whole heatmap both fit
async function detail2() {
  const p = await newPage(2400, H2);
  const kase = encodeURIComponent(JSON.stringify({ base: 'row', row: 588, overrides: { sodium: 120 } }));
  await openGenome(p, SHAPE, `&parts=1&case=${kase}`);
  await expand(p, ['risk_logit', 'bp_hr_saddle']);
  // pick the part out through the legend, then select its collapsed node
  await p.locator('.parts-legend-row', { hasText: 'hypertension_low_hr_gate' }).click();
  await settle(p, 1000);
  const node = p.locator('.react-flow__node', { hasText: 'hypertension_low_hr' }).first();
  const nodeId = await node.getAttribute('data-id');
  const nbrs = ['sbp_c', 'heart_rate_d', 'sodium_e', 'noise_e'];
  const nbrIds = [];
  for (const t of nbrs) {
    const n = p.locator('.react-flow__node', { hasText: new RegExp(`^${t}`) }).first();
    if (await n.count()) nbrIds.push(await n.getAttribute('data-id'));
  }
  // the gate's four inputs beside it, out of the input column (flow units), as a user would
  await p.setViewportSize({ width: 2400, height: 2600 });
  await p.locator('.react-flow__controls-fitview').click();
  await settle(p, 800);
  for (let i = 0; i < 2; i++) { await p.locator('.react-flow__controls-zoomout').click(); await settle(p, 300); }
  const place = [[nodeId, 760, 200], ...nbrIds.map((id, i) => [id, 400, 20 + 120 * i])];
  for (const pass of [1, 2]) for (const [id, x, y] of place) await dragNodeTo(p, id, x, y);
  await p.setViewportSize({ width: 2400, height: H2 });
  await settle(p, 800);
  await selectNodes(p, [nodeId]);
  await settle(p, 5000);
  if (process.env.DEBUG_SHOTS) { console.log('node', nodeId, nbrIds); await p.screenshot({ path: process.env.DEBUG_SHOTS + '/d2-sel.png' }); }
  await widenEvidence(p, 580);
  // case on (from the URL), editor open, heatmap of the gate's sbp and heart-rate entries
  if (await p.locator('.case-open', { hasText: 'Show case' }).count()) {
    await p.locator('.case-open').click();
    await settle(p, 2500);
  }
  await p.locator('.right-panel .viz-type-btn', { hasText: 'Heatmap' }).first().click();
  await settle(p, 600);
  // the axis pickers list the part's entries (the case table has selects of its own)
  const dims = p.locator('.right-panel select.dim-select').filter({ has: p.locator('option', { hasText: 'heart_rate_d' }) });
  for (const [i, t] of ['sbp', 'heart_rate'].entries()) {
    const v = await dims.nth(i).locator('option', { hasText: t }).first().getAttribute('value');
    await dims.nth(i).selectOption(v);
  }
  await p.locator('.right-panel').getByRole('button', { name: 'Compute' }).first().click();
  await settle(p, 7000);
  await toolsTab(p, 'Lineage');
  const gen = p.locator('.tools-body label', { hasText: 'Generation' }).locator('input[type="number"]');
  await gen.fill('98');
  await gen.press('Enter');
  await settle(p, 4000);
  // scroll the evidence panel so the heatmap ends at the bottom of the window
  await p.locator('.right-panel svg').last().evaluate((e) => {
    e.scrollIntoView({ block: 'end' });
    let x = e.parentElement;   // and a little further, for the x-axis label
    while (x && !(x.scrollHeight > x.clientHeight + 20 && getComputedStyle(x).overflowY !== 'visible')) x = x.parentElement;
    if (x) x.scrollTop += 24;
  });
  await settle(p, 800);
  await zoomTo(p, [nodeId, ...nbrIds], 0.6);

  const left = await box(p.locator('.left-panels'));
  const graph = await box(p.locator('.react-flow'));
  const tools = await box(p.locator('.tools-body'));
  const rp = await box(p.locator('.right-panel'));
  // D: the reference case, above the visualisation; E: the visualisation, to the window's foot
  const vizHead = await box(p.locator('.right-panel').getByText('Visualization', { exact: true }));
  const foot = Math.min(rp.y + rp.height, H2);
  const panels = [
    { letter: 'A', rect: inset(left) },
    { letter: 'B', rect: inset(graph) },
    { letter: 'C', rect: inset(tools) },
    { letter: 'D', rect: inset({ x: rp.x, y: rp.y, width: rp.width, height: vizHead.y - 10 - rp.y }) },
    { letter: 'E', rect: inset({ x: rp.x, y: vizHead.y - 10, width: rp.width, height: foot - vizHead.y + 10 }) },
  ];
  await both(p, 'ch7-ui-detail2', panels);
  await p.context().close();
}

for (const [name, fn] of [['detail0', detail0], ['detail1', detail1], ['detail2', detail2]]) {
  if (!only || only === name) await fn();
}
await browser.close();
