#!/usr/bin/env node
'use strict';

/**
 * Deterministic SVG asset generator for Random-Forests.
 * Computes all decision boundaries, convergence curves, tree structures,
 * heatmaps, and ROC curves directly from ../lib/randomforest.js.
 */

const fs = require('node:fs');
const path = require('node:path');
const forestjs = require('../lib/randomforest.js');

const { RandomForest, datasets, metrics } = forestjs;
const OUT_DIR = path.resolve(__dirname, '..', 'assets');
fs.mkdirSync(OUT_DIR, { recursive: true });

// ---------------------------------------------------------------------------
// Palette & shared SVG typography
// ---------------------------------------------------------------------------
const FONT_SANS = 'Segoe UI, -apple-system, BlinkMacSystemFont, Helvetica Neue, Arial, sans-serif';
const FONT_MONO = 'Cascadia Mono, Consolas, Menlo, monospace';

const COLORS = {
  bg: '#faf8f5',
  card: '#ffffff',
  inset: '#f5f2eb',
  border: '#e5e0d5',
  borderStrong: '#cfc8ba',
  ink: '#1c1917',
  sub: '#57534e',
  muted: '#78716c',
  pos: '#0f766e',
  posSoft: '#ccfbf1',
  neg: '#c2410c',
  negSoft: '#ffedd5',
  amber: '#b45309',
  amberSoft: '#fef3c7',
  steel: '#2563a6',
  slate: '#475569'
};

function escapeXml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function rgbHex(r, g, b) {
  const toH = (v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0');
  return `#${toH(r)}${toH(g)}${toH(b)}`;
}

// 19-step perceptually balanced vermilion -> warm alabaster -> deep teal diverging palette
const DIVERGING_BINS = 19;
const DIVERGING_PALETTE = Array.from({ length: DIVERGING_BINS }, (_, i) => {
  const p = i / (DIVERGING_BINS - 1);
  if (p >= 0.5) {
    const t = (p - 0.5) * 2;
    return rgbHex(lerp(248, 34, t * 0.82), lerp(246, 148, t * 0.82), lerp(242, 138, t * 0.82));
  } else {
    const t = (0.5 - p) * 2;
    return rgbHex(lerp(248, 222, t * 0.82), lerp(246, 126, t * 0.82), lerp(242, 86, t * 0.82));
  }
});

// Render a 2D decision field using run-length merged SVG paths per quantized color bin
function renderDecisionPlot({
  rf,
  data,
  labels,
  x0,
  y0,
  size,
  domain = 4.3,
  res = 68,
  clipId
}) {
  const cellW = size / res;
  const cellH = size / res;

  // Evaluate probability grid (res+1 x res+1 for clean isoline interpolation)
  const grid = new Float32Array((res + 1) * (res + 1));
  for (let gy = 0; gy <= res; gy++) {
    const wy = domain - (gy / res) * (2 * domain);
    const off = gy * (res + 1);
    for (let gx = 0; gx <= res; gx++) {
      const wx = (gx / res) * (2 * domain) - domain;
      grid[off + gx] = rf.predictOne([wx, wy]);
    }
  }

  // Group cells into quantized color runs (horizontal RLE)
  const pathsByBin = Array.from({ length: DIVERGING_BINS }, () => []);
  for (let gy = 0; gy < res; gy++) {
    const py = y0 + gy * cellH;
    const off = gy * (res + 1);
    let gx = 0;
    while (gx < res) {
      const p = grid[off + gx];
      const bin = Math.min(DIVERGING_BINS - 1, Math.max(0, Math.round(p * (DIVERGING_BINS - 1))));
      let runEnd = gx + 1;
      while (runEnd < res) {
        const pNext = grid[off + runEnd];
        const binNext = Math.min(DIVERGING_BINS - 1, Math.max(0, Math.round(pNext * (DIVERGING_BINS - 1))));
        if (binNext !== bin) break;
        runEnd++;
      }
      const rx = x0 + gx * cellW;
      const rw = (runEnd - gx) * cellW + 0.35;
      const rh = cellH + 0.35;
      pathsByBin[bin].push(`M${rx.toFixed(1)} ${py.toFixed(1)}h${rw.toFixed(1)}v${rh.toFixed(1)}h-${rw.toFixed(1)}z`);
      gx = runEnd;
    }
  }

  let fieldSvg = '';
  for (let b = 0; b < DIVERGING_BINS; b++) {
    if (pathsByBin[b].length > 0) {
      fieldSvg += `<path d="${pathsByBin[b].join('')}" fill="${DIVERGING_PALETTE[b]}"/>\n`;
    }
  }

  // Marching squares p = 0.5 isoline
  const isoSegs = [];
  const level = 0.5;
  const interp = (v1, v2) => (Math.abs(v2 - v1) < 1e-9 ? 0.5 : (level - v1) / (v2 - v1));
  for (let gy = 0; gy < res; gy++) {
    const py0 = y0 + gy * cellH;
    const py1 = py0 + cellH;
    const r0 = gy * (res + 1);
    const r1 = (gy + 1) * (res + 1);
    for (let gx = 0; gx < res; gx++) {
      const px0 = x0 + gx * cellW;
      const px1 = px0 + cellW;
      const tl = grid[r0 + gx];
      const tr = grid[r0 + gx + 1];
      const br = grid[r1 + gx + 1];
      const bl = grid[r1 + gx];
      const c = [];
      if ((tl >= level) !== (tr >= level)) c.push([px0 + interp(tl, tr) * cellW, py0]);
      if ((tr >= level) !== (br >= level)) c.push([px1, py0 + interp(tr, br) * cellH]);
      if ((bl >= level) !== (br >= level)) c.push([px0 + interp(bl, br) * cellW, py1]);
      if ((tl >= level) !== (bl >= level)) c.push([px0, py0 + interp(tl, bl) * cellH]);
      if (c.length >= 2) {
        isoSegs.push(`M${c[0][0].toFixed(1)} ${c[0][1].toFixed(1)}L${c[1][0].toFixed(1)} ${c[1][1].toFixed(1)}`);
      }
    }
  }

  const isoSvg = isoSegs.length
    ? `<path d="${isoSegs.join('')}" fill="none" stroke="#1c1917" stroke-opacity="0.72" stroke-width="1.35" stroke-linecap="round"/>`
    : '';

  // Subtle axes
  const cx = x0 + size / 2;
  const cy = y0 + size / 2;
  const axesSvg = `
    <line x1="${x0}" y1="${cy.toFixed(1)}" x2="${x0 + size}" y2="${cy.toFixed(1)}" stroke="#1c1917" stroke-opacity="0.18" stroke-width="0.9"/>
    <line x1="${cx.toFixed(1)}" y1="${y0}" x2="${cx.toFixed(1)}" y2="${y0 + size}" stroke="#1c1917" stroke-opacity="0.18" stroke-width="0.9"/>
  `;

  // Data points
  let ptsSvg = '';
  for (let i = 0; i < data.length; i++) {
    const px = x0 + ((data[i][0] + domain) / (2 * domain)) * size;
    const py = y0 + ((domain - data[i][1]) / (2 * domain)) * size;
    if (px < x0 - 4 || px > x0 + size + 4 || py < y0 - 4 || py > y0 + size + 4) continue;
    const fill = labels[i] === 1 ? COLORS.pos : COLORS.neg;
    ptsSvg += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3.4" fill="${fill}" stroke="#ffffff" stroke-width="1.2"/>\n`;
  }

  return {
    clipDef: `<clipPath id="${clipId}"><rect x="${x0}" y="${y0}" width="${size}" height="${size}" rx="8"/></clipPath>`,
    body: `
      <g clip-path="url(#${clipId})">
        ${fieldSvg}
        ${axesSvg}
        ${isoSvg}
        ${ptsSvg}
      </g>
      <rect x="${x0}" y="${y0}" width="${size}" height="${size}" rx="8" fill="none" stroke="${COLORS.borderStrong}" stroke-width="1.2"/>
    `
  };
}

function wrapSvg(width, height, defs, body) {
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">
  <defs>
    ${defs}
  </defs>
  <rect x="0.5" y="0.5" width="${width - 1}" height="${height - 1}" rx="14" fill="${COLORS.bg}" stroke="${COLORS.border}" stroke-width="1"/>
  ${body}
</svg>
`;
}

// ---------------------------------------------------------------------------
// 1. Hero 4-dataset Decision Boundaries Showcase
// ---------------------------------------------------------------------------
function generateHeroBoundaries() {
  const W = 1120;
  const H = 398;
  const configs = [
    { name: 'Two Moons', ds: datasets.moons(140, 0.32, 42), test: datasets.moons(320, 0.32, 142), domain: 4.0 },
    { name: 'Concentric Circles', ds: datasets.circles(140, 0.32, 42), test: datasets.circles(320, 0.32, 142), domain: 4.3 },
    { name: 'XOR Quadrants', ds: datasets.xor(140, 0.62, 42), test: datasets.xor(320, 0.62, 142), domain: 4.2 },
    { name: 'Twin Spirals', ds: datasets.spirals(160, 0.22, 42), test: datasets.spirals(320, 0.22, 142), domain: 4.2 }
  ];

  const cardW = 248;
  const gap = 22;
  const startX = (W - (cardW * 4 + gap * 3)) / 2;
  const plotSize = 224;
  const plotY = 98;

  let defs = `
    <linearGradient id="div-legend" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="${DIVERGING_PALETTE[0]}"/>
      <stop offset="50%" stop-color="${DIVERGING_PALETTE[Math.floor(DIVERGING_BINS / 2)]}"/>
      <stop offset="100%" stop-color="${DIVERGING_PALETTE[DIVERGING_BINS - 1]}"/>
    </linearGradient>
  `;
  let body = `
    <text x="32" y="38" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="20" font-weight="700" letter-spacing="-0.4">Decision Surfaces Across Non-Linear Benchmarks</text>
    <text x="32" y="59" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="12.5">Computed live by forestjs · 100 bagged trees · maxDepth = 6 · 2D oblique splits · Entropy impurity</text>
  `;

  const resultsSummary = [];

  configs.forEach((cfg, idx) => {
    const rf = new RandomForest();
    rf.train(cfg.ds.data, cfg.ds.labels, {
      numTrees: 100,
      maxDepth: 6,
      numTries: 15,
      type: 1,
      criterion: 'entropy',
      bootstrap: true,
      seed: 42 + idx
    });
    const testEval = rf.evaluate(cfg.test.data, cfg.test.labels);
    resultsSummary.push({
      name: cfg.name,
      oobAcc: rf.oobAccuracy,
      testAcc: testEval.accuracy,
      auc: testEval.auc,
      logLoss: testEval.logLoss
    });

    const cx = startX + idx * (cardW + gap);
    const px = cx + (cardW - plotSize) / 2;
    const plot = renderDecisionPlot({
      rf,
      data: cfg.ds.data,
      labels: cfg.ds.labels,
      x0: px,
      y0: plotY,
      size: plotSize,
      domain: cfg.domain,
      res: 56,
      clipId: `hero-clip-${idx}`
    });

    defs += plot.clipDef;
    body += `
      <rect x="${cx}" y="76" width="${cardW}" height="282" rx="11" fill="${COLORS.card}" stroke="${COLORS.border}" stroke-width="1"/>
      <text x="${cx + 14}" y="93" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="13" font-weight="650">${cfg.name}</text>
      <text x="${cx + cardW - 14}" y="93" text-anchor="end" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="10.5">n=${cfg.ds.data.length}</text>
      ${plot.body}
      <text x="${cx + 14}" y="344" fill="${COLORS.sub}" font-family="${FONT_MONO}" font-size="10.8">Test <tspan fill="${COLORS.ink}" font-weight="650">${(testEval.accuracy * 100).toFixed(1)}%</tspan> · OOB <tspan fill="${COLORS.ink}" font-weight="650">${(rf.oobAccuracy * 100).toFixed(1)}%</tspan></text>
      <text x="${cx + cardW - 14}" y="344" text-anchor="end" fill="${COLORS.pos}" font-family="${FONT_MONO}" font-size="10.8" font-weight="650">AUC ${testEval.auc.toFixed(3)}</text>
    `;
  });

  // Footer legend bar
  body += `
    <circle cx="38" cy="378" r="4.5" fill="${COLORS.pos}" stroke="#fff" stroke-width="1.2"/>
    <text x="48" y="382" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11.5">Class +1</text>
    <circle cx="118" cy="378" r="4.5" fill="${COLORS.neg}" stroke="#fff" stroke-width="1.2"/>
    <text x="128" y="382" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11.5">Class -1</text>
    <line x1="198" y1="378" x2="220" y2="378" stroke="#1c1917" stroke-width="1.8"/>
    <text x="226" y="382" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11.5">P(+1) = 0.50 contour</text>

    <text x="802" y="382" text-anchor="end" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="10.5">P(+1) = 0.0</text>
    <rect x="812" y="373" width="200" height="9" rx="4.5" fill="url(#div-legend)" stroke="${COLORS.borderStrong}" stroke-width="0.8"/>
    <text x="1022" y="382" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="10.5">P(+1) = 1.0</text>
  `;

  fs.writeFileSync(path.join(OUT_DIR, 'hero-boundaries.svg'), wrapSvg(W, H, defs, body), 'utf8');
  return resultsSummary;
}

// ---------------------------------------------------------------------------
// 2. 1D Axis-Aligned vs 2D Oblique Splits Comparison
// ---------------------------------------------------------------------------
function generateStumpComparison() {
  const W = 1080;
  const H = 415;

  const pairs = [
    {
      title: 'Diagonal Margin (maxDepth = 2)',
      train: datasets.diagonal(140, 0.28, 17),
      test: datasets.diagonal(360, 0.28, 117),
      maxDepth: 2,
      domain: 3.9
    },
    {
      title: 'Twin Spirals (maxDepth = 4)',
      train: datasets.spirals(160, 0.22, 23),
      test: datasets.spirals(360, 0.22, 123),
      maxDepth: 4,
      domain: 4.2
    }
  ];

  let defs = '';
  let body = `
    <text x="32" y="38" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="20" font-weight="700" letter-spacing="-0.4">Split Geometry: 1D Axis-Aligned vs. 2D Oblique Linear Stumps</text>
    <text x="32" y="59" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="12.5">Same forest budget (80 trees, 15 hypotheses/node) comparing staircase axis splits against angled linear projections</text>
  `;

  const comparisonStats = [];
  const groupW = 496;
  const groupGap = 24;
  const startX = (W - (groupW * 2 + groupGap)) / 2;
  const plotSize = 216;

  pairs.forEach((pair, gIdx) => {
    const gx = startX + gIdx * (groupW + groupGap);
    body += `
      <rect x="${gx}" y="76" width="${groupW}" height="316" rx="12" fill="${COLORS.card}" stroke="${COLORS.border}" stroke-width="1"/>
      <text x="${gx + 18}" y="102" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="14" font-weight="650">${pair.title}</text>
    `;

    const modes = [
      { label: '1D Axis-Aligned (type: 0)', type: 0, badgeBg: COLORS.inset, badgeInk: COLORS.sub },
      { label: '2D Oblique (type: 1)', type: 1, badgeBg: COLORS.posSoft, badgeInk: COLORS.pos }
    ];

    const pairRes = { title: pair.title };

    modes.forEach((m, mIdx) => {
      const rf = new RandomForest();
      rf.train(pair.train.data, pair.train.labels, {
        numTrees: 80,
        maxDepth: pair.maxDepth,
        numTries: 15,
        type: m.type,
        criterion: 'entropy',
        bootstrap: true,
        seed: 77
      });
      const ev = rf.evaluate(pair.test.data, pair.test.labels);
      pairRes[m.type === 0 ? 'axis1d' : 'oblique2d'] = {
        testAcc: ev.accuracy,
        auc: ev.auc,
        logLoss: ev.logLoss
      };

      const px = gx + 18 + mIdx * (plotSize + 28);
      const py = 132;
      const plot = renderDecisionPlot({
        rf,
        data: pair.train.data,
        labels: pair.train.labels,
        x0: px,
        y0: py,
        size: plotSize,
        domain: pair.domain,
        res: 56,
        clipId: `stump-${gIdx}-${mIdx}`
      });
      defs += plot.clipDef;
      body += `
        <rect x="${px}" y="110" width="${plotSize}" height="18" rx="4" fill="${m.badgeBg}"/>
        <text x="${px + plotSize / 2}" y="122.5" text-anchor="middle" fill="${m.badgeInk}" font-family="${FONT_MONO}" font-size="10.5" font-weight="650">${m.label}</text>
        ${plot.body}
        <text x="${px}" y="366" fill="${COLORS.sub}" font-family="${FONT_MONO}" font-size="11">Test Acc: <tspan fill="${COLORS.ink}" font-weight="700">${(ev.accuracy * 100).toFixed(1)}%</tspan></text>
        <text x="${px}" y="382" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="10.5">AUC ${ev.auc.toFixed(3)} · LogLoss ${ev.logLoss.toFixed(3)}</text>
      `;
    });

    const delta = (pairRes.oblique2d.testAcc - pairRes.axis1d.testAcc) * 100;
    const sign = delta >= 0 ? '+' : '';
    body += `
      <rect x="${gx + groupW - 148}" y="84" width="130" height="22" rx="6" fill="${COLORS.amberSoft}" stroke="#e7c67e" stroke-width="0.8"/>
      <text x="${gx + groupW - 83}" y="99" text-anchor="middle" fill="${COLORS.amber}" font-family="${FONT_MONO}" font-size="11" font-weight="700">2D gain: ${sign}${delta.toFixed(1)} pts</text>
    `;
    comparisonStats.push(pairRes);
  });

  fs.writeFileSync(path.join(OUT_DIR, 'stump-comparison.svg'), wrapSvg(W, H, defs, body), 'utf8');
  return comparisonStats;
}

// ---------------------------------------------------------------------------
// 3. OOB & Test Error Convergence Curve across Tree Counts and Depths
// ---------------------------------------------------------------------------
function generateOobConvergence() {
  const W = 1040;
  const H = 415;

  const trainDs = datasets.spirals(160, 0.34, 31);
  const testDs = datasets.spirals(500, 0.34, 131);

  const seriesDefs = [
    { depth: 2, color: '#94a3b8', label: 'Depth 2 (Test)', dash: '' },
    { depth: 4, color: COLORS.steel, label: 'Depth 4 (Test)', dash: '' },
    { depth: 7, color: COLORS.pos, label: 'Depth 7 (Test)', dash: '' }
  ];

  const curves = seriesDefs.map((s) => {
    const rf = new RandomForest();
    rf.train(trainDs.data, trainDs.labels, {
      numTrees: 150,
      maxDepth: s.depth,
      numTries: 12,
      type: 1,
      criterion: 'entropy',
      bootstrap: true,
      seed: 101
    });
    return {
      ...s,
      rf,
      curve: rf.getConvergenceCurve(trainDs.data, trainDs.labels, testDs.data, testDs.labels)
    };
  });

  // Left line chart geometry
  const cX = 32, cY = 78, cW = 626, cH = 312;
  const pad = { top: 28, right: 24, bottom: 44, left: 54 };
  const pw = cW - pad.left - pad.right;
  const ph = cH - pad.top - pad.bottom;

  const maxErr = 0.48;
  const sx = (t) => cX + pad.left + ((t - 1) / 149) * pw;
  const sy = (err) => cY + pad.top + ph - (Math.min(maxErr, err) / maxErr) * ph;

  let leftSvg = `
    <rect x="${cX}" y="${cY}" width="${cW}" height="${cH}" rx="12" fill="${COLORS.card}" stroke="${COLORS.border}" stroke-width="1"/>
    <text x="${cX + 18}" y="${cY + 20}" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="13.5" font-weight="650">Held-Out Test &amp; OOB Classification Error (Noisy Twin Spirals, σ = 0.34)</text>
  `;

  // Gridlines
  for (let i = 0; i <= 4; i++) {
    const err = i * 0.12;
    const y = sy(err);
    leftSvg += `<line x1="${cX + pad.left}" y1="${y.toFixed(1)}" x2="${cX + cW - pad.right}" y2="${y.toFixed(1)}" stroke="${COLORS.border}" stroke-dasharray="${i === 0 ? '' : '3,3'}"/>`;
    leftSvg += `<text x="${cX + pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="10.5">${Math.round(err * 100)}%</text>`;
  }

  for (const t of [1, 25, 50, 75, 100, 125, 150]) {
    const x = sx(t);
    leftSvg += `<line x1="${x.toFixed(1)}" y1="${cY + pad.top}" x2="${x.toFixed(1)}" y2="${cY + pad.top + ph}" stroke="${COLORS.border}" stroke-opacity="0.55"/>`;
    leftSvg += `<text x="${x.toFixed(1)}" y="${cY + pad.top + ph + 16}" text-anchor="middle" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="10.5">${t}</text>`;
  }

  leftSvg += `
    <text x="${cX + pad.left + pw / 2}" y="${cY + cH - 8}" text-anchor="middle" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11.5">Number of Trees in Forest (T)</text>
    <text x="${cX + 16}" y="${cY + pad.top + ph / 2}" text-anchor="middle" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11.5" transform="rotate(-90 ${cX + 16} ${cY + pad.top + ph / 2})">Error Rate</text>
  `;

  // Plot test curves for depths 2, 4, 6
  for (const s of curves) {
    const pts = s.curve.map((pt) => `${sx(pt.trees).toFixed(1)},${sy(pt.testError).toFixed(1)}`).join(' ');
    leftSvg += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="2.2" stroke-linejoin="round"/>`;
    const last = s.curve[s.curve.length - 1];
    leftSvg += `<circle cx="${sx(last.trees).toFixed(1)}" cy="${sy(last.testError).toFixed(1)}" r="3.8" fill="${s.color}" stroke="#fff" stroke-width="1.2"/>`;
  }

  // Plot OOB curve for depth 6 (starting at tree 6 where OOB coverage stabilizes)
  const d6 = curves[2].curve;
  const oobPts = d6
    .filter((pt) => pt.trees >= 6 && pt.oobError !== null)
    .map((pt) => `${sx(pt.trees).toFixed(1)},${sy(pt.oobError).toFixed(1)}`)
    .join(' ');
  leftSvg += `<polyline points="${oobPts}" fill="none" stroke="${COLORS.neg}" stroke-width="2" stroke-dasharray="6,3.5" stroke-linejoin="round"/>`;

  // Legend box inside upper right of plot
  const lgX = cX + cW - 196;
  const lgY = cY + 34;
  leftSvg += `
    <rect x="${lgX}" y="${lgY}" width="166" height="84" rx="7" fill="rgba(255,255,255,0.94)" stroke="${COLORS.border}"/>
    <line x1="${lgX + 10}" y1="${lgY + 17}" x2="${lgX + 28}" y2="${lgY + 17}" stroke="#94a3b8" stroke-width="2.4"/>
    <text x="${lgX + 34}" y="${lgY + 21}" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="11">Depth 2 Test (${(curves[0].curve[149].testError * 100).toFixed(1)}%)</text>
    <line x1="${lgX + 10}" y1="${lgY + 35}" x2="${lgX + 28}" y2="${lgY + 35}" stroke="${COLORS.steel}" stroke-width="2.4"/>
    <text x="${lgX + 34}" y="${lgY + 39}" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="11">Depth 4 Test (${(curves[1].curve[149].testError * 100).toFixed(1)}%)</text>
    <line x1="${lgX + 10}" y1="${lgY + 53}" x2="${lgX + 28}" y2="${lgY + 53}" stroke="${COLORS.pos}" stroke-width="2.4"/>
    <text x="${lgX + 34}" y="${lgY + 57}" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="11">Depth 7 Test (${(d6[149].testError * 100).toFixed(1)}%)</text>
    <line x1="${lgX + 10}" y1="${lgY + 71}" x2="${lgX + 28}" y2="${lgY + 71}" stroke="${COLORS.neg}" stroke-width="2.2" stroke-dasharray="5,3"/>
    <text x="${lgX + 34}" y="${lgY + 75}" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="11">Depth 7 OOB (${(d6[149].oobError * 100).toFixed(1)}%)</text>
  `;

  // Right panel: Variance Reduction Summary across 12 random seeds for T = 1, 5, 25, 100
  const rX = cX + cW + 18;
  const rY = cY;
  const rW = W - rX - 32;
  const rH = cH;

  const tCounts = [1, 5, 25, 100];
  const seedRuns = 12;
  const summaryRows = tCounts.map((numTrees) => {
    const errs = [];
    const losses = [];
    for (let s = 0; s < seedRuns; s++) {
      const rf = new RandomForest();
      rf.train(trainDs.data, trainDs.labels, {
        numTrees,
        maxDepth: 7,
        numTries: 12,
        type: 1,
        bootstrap: true,
        seed: 500 + s * 17
      });
      const ev = rf.evaluate(testDs.data, testDs.labels);
      errs.push(ev.error);
      losses.push(ev.logLoss);
    }
    const meanErr = errs.reduce((a, b) => a + b, 0) / errs.length;
    const minErr = Math.min(...errs);
    const maxErr = Math.max(...errs);
    const stdErr = Math.sqrt(errs.reduce((a, b) => a + (b - meanErr) ** 2, 0) / errs.length);
    const meanLoss = losses.reduce((a, b) => a + b, 0) / losses.length;
    return { numTrees, meanErr, minErr, maxErr, stdErr, meanLoss };
  });

  let rightSvg = `
    <rect x="${rX}" y="${rY}" width="${rW}" height="${rH}" rx="12" fill="${COLORS.card}" stroke="${COLORS.border}" stroke-width="1"/>
    <text x="${rX + 18}" y="${rY + 22}" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="13.5" font-weight="650">Variance Drop (12 Seeds)</text>
    <text x="${rX + 18}" y="${rY + 39}" fill="${COLORS.muted}" font-family="${FONT_SANS}" font-size="11">Mean held-out error ± spread across ensemble sizes</text>
  `;

  const barLeft = rX + 64;
  const barMaxW = rW - 140;
  const maxBarErr = 0.36;

  summaryRows.forEach((row, idx) => {
    const y = rY + 68 + idx * 54;
    const wMean = (row.meanErr / maxBarErr) * barMaxW;
    const xMin = barLeft + (row.minErr / maxBarErr) * barMaxW;
    const xMax = barLeft + Math.min(maxBarErr, row.maxErr) / maxBarErr * barMaxW;
    const fill = idx === 0 ? COLORS.neg : (idx === 3 ? COLORS.pos : COLORS.steel);

    rightSvg += `
      <text x="${rX + 18}" y="${y + 13}" fill="${COLORS.ink}" font-family="${FONT_MONO}" font-size="11.5" font-weight="650">T=${row.numTrees}</text>
      <rect x="${barLeft}" y="${y}" width="${barMaxW}" height="18" rx="5" fill="${COLORS.inset}"/>
      <rect x="${barLeft}" y="${y}" width="${wMean.toFixed(1)}" height="18" rx="5" fill="${fill}" fill-opacity="0.82"/>
      <line x1="${xMin.toFixed(1)}" y1="${y + 9}" x2="${xMax.toFixed(1)}" y2="${y + 9}" stroke="${COLORS.ink}" stroke-width="1.6"/>
      <line x1="${xMin.toFixed(1)}" y1="${y + 4}" x2="${xMin.toFixed(1)}" y2="${y + 14}" stroke="${COLORS.ink}" stroke-width="1.6"/>
      <line x1="${xMax.toFixed(1)}" y1="${y + 4}" x2="${xMax.toFixed(1)}" y2="${y + 14}" stroke="${COLORS.ink}" stroke-width="1.6"/>
      <text x="${barLeft + barMaxW + 8}" y="${y + 13}" fill="${COLORS.ink}" font-family="${FONT_MONO}" font-size="11" font-weight="650">${(row.meanErr * 100).toFixed(1)}%</text>
      <text x="${barLeft}" y="${y + 32}" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="10">σ ${(row.stdErr * 100).toFixed(2)} pts · log-loss ${row.meanLoss.toFixed(3)}</text>
    `;
  });

  const body = `
    <text x="32" y="38" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="20" font-weight="700" letter-spacing="-0.4">Ensemble Convergence &amp; Out-of-Bag Error Tracking</text>
    <text x="32" y="59" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="12.5">Averaging bootstrapped trees slashes prediction variance while OOB estimates track held-out error without a split</text>
    ${leftSvg}
    ${rightSvg}
  `;

  fs.writeFileSync(path.join(OUT_DIR, 'oob-convergence.svg'), wrapSvg(W, H, '', body), 'utf8');
  return summaryRows;
}

// ---------------------------------------------------------------------------
// 4. Decision Tree Anatomy Diagram (with highlighted live trace path)
// ---------------------------------------------------------------------------
function generateTreeAnatomy() {
  const ds = datasets.moons(120, 0.16, 42);
  const rf = new RandomForest();
  rf.train(ds.data, ds.labels, {
    numTrees: 10,
    maxDepth: 3,
    numTries: 14,
    type: 1,
    criterion: 'entropy',
    bootstrap: true,
    seed: 19
  });

  // Pick the tree with the most balanced visual shape (closest to 6-8 leaves)
  let bestTree = rf.trees[0];
  let bestScore = Infinity;
  for (const t of rf.trees) {
    const score = Math.abs(t.numLeaves - 7) + (t.depthReached < 3 ? 10 : 0);
    if (score < bestScore) {
      bestScore = score;
      bestTree = t;
    }
  }

  const queryPoint = [0.65, -0.45];
  const trace = bestTree.trace(queryPoint);
  const activeSet = new Set(trace.path);
  const root = bestTree.toTreeObject();

  let leafCursor = 0;
  const nodes = [];
  const edges = [];

  function layout(node, depth) {
    let x;
    if (node.isLeaf) {
      x = leafCursor++;
    } else {
      const lx = layout(node.left, depth + 1);
      const rx = layout(node.right, depth + 1);
      x = (lx + rx) / 2;
      edges.push({ from: node, to: node.left, label: 'yes' });
      edges.push({ from: node, to: node.right, label: 'no' });
    }
    node._lx = x;
    node._ly = depth;
    nodes.push(node);
    return x;
  }
  layout(root, 0);

  const nodeW = 152;
  const nodeH = 62;
  const hGap = 162;
  const vGap = 94;
  const W = Math.max(1120, leafCursor * hGap + 56);
  const H = 482;
  const contentW = (leafCursor - 1) * hGap + nodeW;
  const startX = (W - contentW) / 2;
  const startY = 92;

  const cxOf = (lx) => startX + lx * hGap + nodeW / 2;
  const yOf = (ly) => startY + ly * vGap;

  let edgeSvg = '';
  for (const e of edges) {
    const x1 = cxOf(e.from._lx);
    const y1 = yOf(e.from._ly) + nodeH;
    const x2 = cxOf(e.to._lx);
    const y2 = yOf(e.to._ly);
    const midY = (y1 + y2) / 2;
    const onPath = activeSet.has(e.from.id) && activeSet.has(e.to.id);
    edgeSvg += `
      <path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${x1.toFixed(1)} ${midY.toFixed(1)}, ${x2.toFixed(1)} ${midY.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}" fill="none" stroke="${onPath ? COLORS.amber : COLORS.borderStrong}" stroke-width="${onPath ? 3.2 : 1.7}"/>
      <rect x="${((x1 + x2) / 2 - 14).toFixed(1)}" y="${(midY - 9).toFixed(1)}" width="28" height="16" rx="4" fill="${onPath ? COLORS.amberSoft : COLORS.bg}" stroke="${onPath ? '#e6c278' : COLORS.border}" stroke-width="0.8"/>
      <text x="${((x1 + x2) / 2).toFixed(1)}" y="${(midY + 2.5).toFixed(1)}" text-anchor="middle" fill="${onPath ? COLORS.amber : COLORS.muted}" font-family="${FONT_MONO}" font-size="9.5" font-weight="${onPath ? '700' : '600'}">${e.label}</text>
    `;
  }

  let nodeSvg = '';
  for (const n of nodes) {
    const cx = cxOf(n._lx);
    const x = cx - nodeW / 2;
    const y = yOf(n._ly);
    const onPath = activeSet.has(n.id);
    const isPos = n.prob >= 0.5;

    const fill = n.isLeaf ? (isPos ? '#e6f7f5' : '#fdf0e9') : COLORS.card;
    const stroke = onPath
      ? COLORS.amber
      : (n.isLeaf ? (isPos ? COLORS.pos : COLORS.neg) : COLORS.borderStrong);
    const strokeW = onPath ? 2.6 : 1.3;

    const compactRule = (m) => {
      if (!m) return 'split';
      if (m.kind === 'axis1d') return `x${m.ri} < ${m.thr.toFixed(2)}`;
      const sign = m.w2 >= 0 ? '+' : '-';
      return `${m.w1.toFixed(2)}x0${sign}${Math.abs(m.w2).toFixed(2)}x1 < ${m.dotthr.toFixed(2)}`;
    };
    const title = n.isLeaf
      ? `Leaf · P(+1) = ${n.prob.toFixed(2)}`
      : escapeXml(compactRule(n.model));
    const sub = n.isLeaf
      ? `+${n.pos} / -${n.neg} (n=${n.n})`
      : `n=${n.n} · ΔH=${n.gain.toFixed(2)} · H=${n.impurity.toFixed(2)}`;

    const barW = nodeW - 20;
    const posW = n.n > 0 ? (n.pos / n.n) * barW : barW / 2;

    nodeSvg += `
      <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${nodeW}" height="${nodeH}" rx="${n.isLeaf ? 10 : 8}" fill="${fill}" stroke="${stroke}" stroke-width="${strokeW}"/>
      <text x="${cx.toFixed(1)}" y="${(y + 19).toFixed(1)}" text-anchor="middle" fill="${COLORS.ink}" font-family="${FONT_MONO}" font-size="9.5" font-weight="700">${title}</text>
      <text x="${cx.toFixed(1)}" y="${(y + 35).toFixed(1)}" text-anchor="middle" fill="${COLORS.sub}" font-family="${FONT_MONO}" font-size="9.0">${sub}</text>
      <rect x="${(x + 10).toFixed(1)}" y="${(y + 45).toFixed(1)}" width="${barW}" height="7" rx="3.5" fill="${COLORS.neg}" fill-opacity="0.72"/>
      <rect x="${(x + 10).toFixed(1)}" y="${(y + 45).toFixed(1)}" width="${posW.toFixed(1)}" height="7" rx="3.5" fill="${COLORS.pos}"/>
    `;
  }

  const body = `
    <text x="32" y="38" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="20" font-weight="700" letter-spacing="-0.4">Anatomy of a Trained Decision Tree &amp; Live Query Trace</text>
    <text x="32" y="59" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="12.5">Actual oblique tree trained on Two Moons (maxDepth = 3). Amber path traces query x = (${queryPoint[0]}, ${queryPoint[1]}) → P(+1) = ${trace.prob.toFixed(3)}</text>

    <rect x="${W - 252}" y="22" width="220" height="44" rx="9" fill="${COLORS.amberSoft}" stroke="#e6c278" stroke-width="1"/>
    <text x="${W - 142}" y="40" text-anchor="middle" fill="${COLORS.amber}" font-family="${FONT_MONO}" font-size="11" font-weight="700">Traced Query: (${queryPoint[0]}, ${queryPoint[1]})</text>
    <text x="${W - 142}" y="56" text-anchor="middle" fill="${COLORS.ink}" font-family="${FONT_MONO}" font-size="10.5">Leaf P(+1) = ${trace.prob.toFixed(3)} · Pred ${trace.prediction === 1 ? '+1' : '-1'}</text>

    ${edgeSvg}
    ${nodeSvg}

    <rect x="32" y="${H - 42}" width="${W - 64}" height="28" rx="7" fill="${COLORS.card}" stroke="${COLORS.border}"/>
    <rect x="46" y="${H - 32}" width="16" height="8" rx="4" fill="${COLORS.pos}"/>
    <text x="68" y="${H - 24}" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11">Class +1 share</text>
    <rect x="166" y="${H - 32}" width="16" height="8" rx="4" fill="${COLORS.neg}" fill-opacity="0.78"/>
    <text x="188" y="${H - 24}" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11">Class -1 share</text>
    <line x1="290" y1="${H - 28}" x2="314" y2="${H - 28}" stroke="${COLORS.amber}" stroke-width="3"/>
    <text x="322" y="${H - 24}" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11">Active trace path via tree.trace(x)</text>
    <text x="${W - 46}" y="${H - 24}" text-anchor="end" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="10.5">Bayesian smoothing: P = (pos + 0.5) / (pos + neg + 1.0)</text>
  `;

  fs.writeFileSync(path.join(OUT_DIR, 'tree-anatomy.svg'), wrapSvg(W, H, '', body), 'utf8');
}

// ---------------------------------------------------------------------------
// 5. Hyperparameter Heatmap (Depth × numTries) + ROC Curve Comparison
// ---------------------------------------------------------------------------
function generateHyperparameterBenchmark() {
  const W = 1080;
  const H = 430;

  const trainDs = datasets.spirals(160, 0.34, 61);
  const testDs = datasets.spirals(500, 0.34, 161);

  const depths = [1, 2, 3, 4, 5, 6, 8];
  const triesList = [1, 3, 6, 12, 25, 40];

  const matrix = [];
  let bestVal = -1;
  let bestCell = [0, 0];
  let minVal = 1;

  for (let r = 0; r < depths.length; r++) {
    const row = [];
    for (let c = 0; c < triesList.length; c++) {
      const rf = new RandomForest();
      rf.train(trainDs.data, trainDs.labels, {
        numTrees: 80,
        maxDepth: depths[r],
        numTries: triesList[c],
        type: 1,
        criterion: 'entropy',
        bootstrap: true,
        seed: 88
      });
      const acc = rf.evaluate(testDs.data, testDs.labels).accuracy;
      row.push(acc);
      if (acc > bestVal) {
        bestVal = acc;
        bestCell = [r, c];
      }
      if (acc < minVal) minVal = acc;
    }
    matrix.push(row);
  }

  // Left card: Heatmap
  const lX = 32, lY = 78, lW = 560, lH = 326;
  const cellW = 70;
  const cellH = 32;
  const gridX = lX + 102;
  const gridY = lY + 62;

  let leftSvg = `
    <rect x="${lX}" y="${lY}" width="${lW}" height="${lH}" rx="12" fill="${COLORS.card}" stroke="${COLORS.border}" stroke-width="1"/>
    <text x="${lX + 18}" y="${lY + 24}" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="13.5" font-weight="650">Held-Out Test Accuracy: Max Depth × Hypotheses / Node</text>
    <text x="${lX + 18}" y="${lY + 41}" fill="${COLORS.muted}" font-family="${FONT_SANS}" font-size="11">Noisy Twin Spirals (n_train=160, n_test=500, 80 bagged 2D trees)</text>
    <text x="${gridX + (triesList.length * cellW) / 2}" y="${lY + lH - 12}" text-anchor="middle" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11.5">Hypotheses per Node (numTries)</text>
    <text x="${lX + 20}" y="${gridY + (depths.length * cellH) / 2}" text-anchor="middle" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11.5" transform="rotate(-90 ${lX + 20} ${gridY + (depths.length * cellH) / 2})">Max Tree Depth</text>
  `;

  triesList.forEach((tr, c) => {
    leftSvg += `<text x="${gridX + c * cellW + cellW / 2}" y="${gridY + depths.length * cellH + 17}" text-anchor="middle" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="10.5">${tr}</text>`;
  });

  for (let r = 0; r < depths.length; r++) {
    const ry = gridY + r * cellH;
    leftSvg += `<text x="${gridX - 12}" y="${ry + cellH / 2 + 4}" text-anchor="end" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="10.5">d=${depths[r]}</text>`;
    for (let c = 0; c < triesList.length; c++) {
      const rx = gridX + c * cellW;
      const val = matrix[r][c];
      const norm = Math.max(0, Math.min(1, (val - minVal) / Math.max(0.01, bestVal - minVal)));
      const bg = rgbHex(lerp(245, 15, norm * 0.92), lerp(242, 118, norm * 0.92), lerp(235, 110, norm * 0.92));
      const textCol = norm > 0.56 ? '#ffffff' : COLORS.ink;
      const isBest = r === bestCell[0] && c === bestCell[1];

      leftSvg += `
        <rect x="${rx + 2}" y="${ry + 2}" width="${cellW - 4}" height="${cellH - 4}" rx="5" fill="${bg}" stroke="${isBest ? COLORS.amber : '#ffffff'}" stroke-width="${isBest ? 2.2 : 1}"/>
        <text x="${rx + cellW / 2}" y="${ry + cellH / 2 + 4}" text-anchor="middle" fill="${textCol}" font-family="${FONT_MONO}" font-size="11" font-weight="${isBest ? '700' : '600'}">${(val * 100).toFixed(1)}%</text>
      `;
    }
  }

  // Right card: ROC Curve Comparison across 4 configurations
  const rX = lX + lW + 20;
  const rY = lY;
  const rW = W - rX - 32;
  const rH = lH;

  const rocModels = [
    { name: '2D Oblique · Entropy', color: COLORS.pos, dash: '', opts: { numTrees: 80, maxDepth: 6, numTries: 15, type: 1, criterion: 'entropy', seed: 42 } },
    { name: '2D Oblique · Gini', color: COLORS.steel, dash: '', opts: { numTrees: 80, maxDepth: 6, numTries: 15, type: 1, criterion: 'gini', seed: 42 } },
    { name: '1D Axis · Entropy', color: COLORS.amber, dash: '6,3', opts: { numTrees: 80, maxDepth: 6, numTries: 15, type: 0, criterion: 'entropy', seed: 42 } },
    { name: 'Single Tree (T = 1)', color: COLORS.neg, dash: '3,3', opts: { numTrees: 1, maxDepth: 6, numTries: 15, type: 1, criterion: 'entropy', seed: 42 } }
  ];

  const rocEvalList = rocModels.map((m) => {
    const rf = new RandomForest();
    rf.train(trainDs.data, trainDs.labels, m.opts);
    const ev = rf.evaluate(testDs.data, testDs.labels);
    return { ...m, ev };
  });

  const rpX = rX + 52;
  const rpY = rY + 58;
  const rpSize = 208;
  const rsx = (v) => rpX + v * rpSize;
  const rsy = (v) => rpY + rpSize - v * rpSize;

  let rightSvg = `
    <rect x="${rX}" y="${rY}" width="${rW}" height="${rH}" rx="12" fill="${COLORS.card}" stroke="${COLORS.border}" stroke-width="1"/>
    <text x="${rX + 18}" y="${rY + 24}" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="13.5" font-weight="650">Held-Out ROC Curves &amp; AUC</text>
    <text x="${rX + 18}" y="${rY + 41}" fill="${COLORS.muted}" font-family="${FONT_SANS}" font-size="11">Ranking quality across split types, criteria &amp; bagging</text>

    <rect x="${rpX}" y="${rpY}" width="${rpSize}" height="${rpSize}" rx="6" fill="${COLORS.bg}" stroke="${COLORS.borderStrong}"/>
    <line x1="${rsx(0)}" y1="${rsy(0)}" x2="${rsx(1)}" y2="${rsy(1)}" stroke="${COLORS.borderStrong}" stroke-dasharray="4,4"/>
  `;

  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    rightSvg += `
      <text x="${rpX - 7}" y="${(rsy(t) + 3.5).toFixed(1)}" text-anchor="end" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="9.5">${t.toFixed(2)}</text>
      <text x="${rsx(t).toFixed(1)}" y="${rpY + rpSize + 15}" text-anchor="middle" fill="${COLORS.muted}" font-family="${FONT_MONO}" font-size="9.5">${t.toFixed(2)}</text>
    `;
  }

  rightSvg += `
    <text x="${rpX + rpSize / 2}" y="${rY + rH - 12}" text-anchor="middle" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11">False Positive Rate</text>
    <text x="${rX + 17}" y="${rpY + rpSize / 2}" text-anchor="middle" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="11" transform="rotate(-90 ${rX + 17} ${rpY + rpSize / 2})">True Positive Rate</text>
  `;

  // Shaded area under top curve
  const topPts = rocEvalList[0].ev.rocCurve.map((p) => `${rsx(p.fpr).toFixed(1)},${rsy(p.tpr).toFixed(1)}`).join(' ');
  rightSvg += `<polygon points="${rsx(0)},${rsy(0)} ${topPts} ${rsx(1)},${rsy(0)}" fill="rgba(15,118,110,0.10)"/>`;

  for (const item of rocEvalList) {
    const poly = item.ev.rocCurve.map((p) => `${rsx(p.fpr).toFixed(1)},${rsy(p.tpr).toFixed(1)}`).join(' ');
    rightSvg += `<polyline points="${poly}" fill="none" stroke="${item.color}" stroke-width="2.2" ${item.dash ? `stroke-dasharray="${item.dash}"` : ''} stroke-linejoin="round"/>`;
  }

  // Right-side legend next to ROC square
  const legX = rpX + rpSize + 14;
  rocEvalList.forEach((item, idx) => {
    const ly = rpY + 8 + idx * 52;
    rightSvg += `
      <rect x="${legX}" y="${ly}" width="${rX + rW - legX - 14}" height="44" rx="7" fill="${COLORS.inset}" stroke="${COLORS.border}"/>
      <line x1="${legX + 10}" y1="${ly + 15}" x2="${legX + 24}" y2="${ly + 15}" stroke="${item.color}" stroke-width="2.5" ${item.dash ? `stroke-dasharray="${item.dash}"` : ''}/>
      <text x="${legX + 30}" y="${ly + 18.5}" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="10.4" font-weight="600">${item.name}</text>
      <text x="${legX + 10}" y="${ly + 34}" fill="${COLORS.sub}" font-family="${FONT_MONO}" font-size="10.2">AUC <tspan fill="${COLORS.ink}" font-weight="700">${item.ev.auc.toFixed(3)}</tspan> · Acc ${(item.ev.accuracy * 100).toFixed(1)}%</text>
    `;
  });

  const body = `
    <text x="32" y="38" fill="${COLORS.ink}" font-family="${FONT_SANS}" font-size="20" font-weight="700" letter-spacing="-0.4">Hyperparameter Sensitivity &amp; ROC Diagnostics</text>
    <text x="32" y="59" fill="${COLORS.sub}" font-family="${FONT_SANS}" font-size="12.5">Grid search over tree depth and random split count alongside full-threshold ROC separation</text>
    ${leftSvg}
    ${rightSvg}
  `;

  fs.writeFileSync(path.join(OUT_DIR, 'hyperparameter-benchmark.svg'), wrapSvg(W, H, '', body), 'utf8');
  return { bestDepth: depths[bestCell[0]], bestTries: triesList[bestCell[1]], bestVal, rocEvalList };
}

// ---------------------------------------------------------------------------
// Run all generators & print exact measured summary
// ---------------------------------------------------------------------------
const heroStats = generateHeroBoundaries();
const stumpStats = generateStumpComparison();
const convStats = generateOobConvergence();
generateTreeAnatomy();
const benchStats = generateHyperparameterBenchmark();

console.log('Generated 5 SVG figures in assets/:');
for (const file of fs.readdirSync(OUT_DIR).sort()) {
  const bytes = fs.statSync(path.join(OUT_DIR, file)).size;
  console.log(`  - assets/${file} (${(bytes / 1024).toFixed(1)} KB)`);
}

console.log('\nMeasured benchmark summary (exact values embedded in figures):');
console.log('Hero boundaries:', JSON.stringify(heroStats, null, 2));
console.log('Stump comparison:', JSON.stringify(stumpStats, null, 2));
console.log('Variance drop (12 seeds):', JSON.stringify(convStats, null, 2));
console.log(
  'Best heatmap cell:',
  `depth=${benchStats.bestDepth}, numTries=${benchStats.bestTries}, acc=${(benchStats.bestVal * 100).toFixed(1)}%`
);
console.log(
  'ROC comparison:',
  benchStats.rocEvalList.map((r) => `${r.name}: AUC=${r.ev.auc.toFixed(3)}, Acc=${(r.ev.accuracy * 100).toFixed(1)}%`)
);
