(function () {
  'use strict';

  const { RandomForest, datasets } = window.forestjs;

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------
  const DOMAIN = 4.6; // coordinate extent [-DOMAIN, +DOMAIN]
  const GRID_STEP = 4; // pixel step for crisp fast probability field

  const state = {
    datasetName: 'moons',
    noise: 0.30,
    data: [],
    labels: [],
    brushLabel: 1,
    surfaceMode: 'soft', // 'soft' | 'hard' | 'uncertainty' | 'tree'
    showSplits: false,
    showIsoline: true,
    useFixedSeed: true,
    seed: 42,
    selectedTreeIdx: 0,
    hoverCoord: null,
    draggingIdx: -1,
    options: {
      numTrees: 80,
      maxDepth: 5,
      numTries: 12,
      minSamplesLeaf: 1,
      type: 1, // 0 = 1D axis-aligned, 1 = 2D oblique
      criterion: 'entropy',
      bootstrap: true
    },
    rf: new RandomForest(),
    evalResult: null,
    convergence: [],
    importances: [0.5, 0.5],
    cachedField: null
  };

  // ---------------------------------------------------------------------------
  // DOM references
  // ---------------------------------------------------------------------------
  const canvas = document.getElementById('rf-canvas');
  const ctx = canvas.getContext('2d');
  const WIDTH = canvas.width;
  const HEIGHT = canvas.height;

  const els = {
    datasetPills: document.getElementById('dataset-pills'),
    brushPos: document.getElementById('brush-pos'),
    brushNeg: document.getElementById('brush-neg'),
    btnClear: document.getElementById('btn-clear'),
    btnRetrain: document.getElementById('btn-retrain'),
    btnExportPng: document.getElementById('btn-export-png'),
    btnExportJson: document.getElementById('btn-export-json'),
    surfaceMode: document.getElementById('surface-mode'),
    legendBar: document.getElementById('legend-bar'),
    legendMin: document.querySelector('.legend-min'),
    legendMax: document.querySelector('.legend-max'),

    probeCoord: document.getElementById('probe-coord'),
    probeProb: document.getElementById('probe-prob'),
    probeVotes: document.getElementById('probe-votes'),
    probePath: document.getElementById('probe-path'),

    kpiTrainAcc: document.getElementById('kpi-train-acc'),
    kpiPoints: document.getElementById('kpi-points'),
    kpiOobAcc: document.getElementById('kpi-oob-acc'),
    kpiOobCov: document.getElementById('kpi-oob-cov'),
    kpiAuc: document.getElementById('kpi-auc'),
    kpiF1: document.getElementById('kpi-f1'),
    kpiLogLoss: document.getElementById('kpi-logloss'),
    kpiTime: document.getElementById('kpi-time'),
    summaryNodes: document.getElementById('summary-nodes'),

    sliderTrees: document.getElementById('slider-trees'),
    valTrees: document.getElementById('val-trees'),
    sliderDepth: document.getElementById('slider-depth'),
    valDepth: document.getElementById('val-depth'),
    sliderTries: document.getElementById('slider-tries'),
    valTries: document.getElementById('val-tries'),
    sliderLeaf: document.getElementById('slider-leaf'),
    valLeaf: document.getElementById('val-leaf'),
    sliderNoise: document.getElementById('slider-noise'),
    valNoise: document.getElementById('val-noise'),
    noiseControlRow: document.getElementById('noise-control-row'),

    splitType: document.getElementById('split-type'),
    criterionMode: document.getElementById('criterion-mode'),
    chkBootstrap: document.getElementById('chk-bootstrap'),
    chkSplits: document.getElementById('chk-splits'),
    chkIsoline: document.getElementById('chk-isoline'),
    chkSeed: document.getElementById('chk-seed'),
    inputSeed: document.getElementById('input-seed'),
    btnRollSeed: document.getElementById('btn-roll-seed'),

    chartConvergence: document.getElementById('chart-convergence'),
    chartRoc: document.getElementById('chart-roc'),
    badgeAuc: document.getElementById('badge-auc'),
    cmTp: document.getElementById('cm-tp'),
    cmFn: document.getElementById('cm-fn'),
    cmFp: document.getElementById('cm-fp'),
    cmTn: document.getElementById('cm-tn'),
    cmPrec: document.getElementById('cm-prec'),
    cmRec: document.getElementById('cm-rec'),
    cmBrier: document.getElementById('cm-brier'),

    chartImportance: document.getElementById('chart-importance'),
    chartVotes: document.getElementById('chart-votes'),
    voteHistTitle: document.getElementById('vote-hist-title'),
    voteHistStd: document.getElementById('vote-hist-std'),

    treePrev: document.getElementById('tree-prev'),
    treeNext: document.getElementById('tree-next'),
    treeCounter: document.getElementById('tree-counter'),
    treeStats: document.getElementById('tree-stats'),
    chartTree: document.getElementById('chart-tree')
  };

  // ---------------------------------------------------------------------------
  // Coordinate conversions (math space <-> canvas pixels, Y-up)
  // ---------------------------------------------------------------------------
  function worldToPixel(wx, wy) {
    return [
      ((wx + DOMAIN) / (2 * DOMAIN)) * WIDTH,
      ((DOMAIN - wy) / (2 * DOMAIN)) * HEIGHT
    ];
  }

  function pixelToWorld(px, py) {
    return [
      (px / WIDTH) * (2 * DOMAIN) - DOMAIN,
      DOMAIN - (py / HEIGHT) * (2 * DOMAIN)
    ];
  }

  function eventToCanvasPixel(evt) {
    const rect = canvas.getBoundingClientRect();
    return [
      ((evt.clientX - rect.left) / rect.width) * WIDTH,
      ((evt.clientY - rect.top) / rect.height) * HEIGHT
    ];
  }

  // ---------------------------------------------------------------------------
  // Color helpers (Warm scientific paper diverging palette)
  // ---------------------------------------------------------------------------
  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function probToRGB(p) {
    const clamped = Math.max(0, Math.min(1, p));
    if (clamped >= 0.5) {
      const t = (clamped - 0.5) * 2; // 0 -> 1
      return [
        Math.round(lerp(248, 30, t * 0.85)),
        Math.round(lerp(246, 143, t * 0.85)),
        Math.round(lerp(242, 133, t * 0.85))
      ];
    } else {
      const t = (0.5 - clamped) * 2; // 0 -> 1
      return [
        Math.round(lerp(248, 220, t * 0.85)),
        Math.round(lerp(246, 122, t * 0.85)),
        Math.round(lerp(242, 82, t * 0.85))
      ];
    }
  }

  function uncertaintyToRGB(p) {
    const clamped = Math.max(1e-6, Math.min(1 - 1e-6, p));
    const h = -(clamped * Math.log2(clamped) + (1 - clamped) * Math.log2(1 - clamped)); // 0..1
    if (h < 0.5) {
      const t = h * 2;
      return [
        Math.round(lerp(248, 253, t)),
        Math.round(lerp(246, 230, t)),
        Math.round(lerp(242, 138, t))
      ];
    } else {
      const t = (h - 0.5) * 2;
      return [
        Math.round(lerp(253, 180, t)),
        Math.round(lerp(230, 83, t)),
        Math.round(lerp(138, 9, t))
      ];
    }
  }

  // ---------------------------------------------------------------------------
  // Dataset loading & training
  // ---------------------------------------------------------------------------
  function loadDataset(name) {
    state.datasetName = name;
    const isOriginal = name === 'original';
    els.noiseControlRow.style.opacity = isOriginal ? '0.45' : '1';
    els.sliderNoise.disabled = isOriginal;

    const dsSeed = state.useFixedSeed ? state.seed : Math.floor(Math.random() * 100000);
    let ds;
    switch (name) {
      case 'original':
        ds = datasets.original();
        break;
      case 'circles':
        ds = datasets.circles(120, state.noise, dsSeed);
        break;
      case 'xor':
        ds = datasets.xor(120, Math.max(0.05, state.noise * 1.9), dsSeed);
        break;
      case 'spirals':
        ds = datasets.spirals(140, state.noise * 0.85, dsSeed);
        break;
      case 'diagonal':
        ds = datasets.diagonal(120, state.noise * 1.4, dsSeed);
        break;
      case 'clusters':
        ds = datasets.clusters(120, Math.max(0.1, state.noise * 2.4), dsSeed);
        break;
      case 'moons':
      default:
        ds = datasets.moons(120, state.noise, dsSeed);
        break;
    }

    state.data = ds.data.map((pt) => [pt[0], pt[1]]);
    state.labels = ds.labels.slice();
    retrain();
  }

  function retrain() {
    if (state.data.length === 0) {
      state.rf = new RandomForest();
      state.evalResult = null;
      state.convergence = [];
      state.importances = [0.5, 0.5];
      state.cachedField = null;
      renderAll();
      return;
    }

    const opts = Object.assign({}, state.options, {
      seed: state.useFixedSeed ? state.seed : null
    });

    state.rf = new RandomForest();
    state.rf.train(state.data, state.labels, opts);

    if (state.selectedTreeIdx >= state.rf.numTrees) {
      state.selectedTreeIdx = Math.max(0, state.rf.numTrees - 1);
    }

    state.evalResult = state.rf.evaluate(state.data, state.labels);
    state.convergence = state.rf.getConvergenceCurve(state.data, state.labels);
    state.importances = state.rf.featureImportances();
    computeFieldCache();
    renderAll();
  }

  // Compute grid of probabilities once per retrain / surface mode change
  function computeFieldCache() {
    if (state.rf.numTrees === 0) {
      state.cachedField = null;
      return;
    }
    const cols = Math.ceil(WIDTH / GRID_STEP) + 1;
    const rows = Math.ceil(HEIGHT / GRID_STEP) + 1;
    const grid = new Float32Array(cols * rows);
    const useSingleTree = state.surfaceMode === 'tree';
    const tree = state.rf.trees[state.selectedTreeIdx];

    for (let gy = 0; gy < rows; gy++) {
      const py = Math.min(HEIGHT, gy * GRID_STEP);
      const wy = DOMAIN - (py / HEIGHT) * (2 * DOMAIN);
      const rowOffset = gy * cols;
      for (let gx = 0; gx < cols; gx++) {
        const px = Math.min(WIDTH, gx * GRID_STEP);
        const wx = (px / WIDTH) * (2 * DOMAIN) - DOMAIN;
        grid[rowOffset + gx] = useSingleTree
          ? tree.predictOne([wx, wy])
          : state.rf.predictOne([wx, wy]);
      }
    }

    state.cachedField = { cols, rows, grid };
  }

  // ---------------------------------------------------------------------------
  // Canvas rendering
  // ---------------------------------------------------------------------------
  function drawCanvas() {
    ctx.clearRect(0, 0, WIDTH, HEIGHT);
    ctx.fillStyle = '#fbfaf7';
    ctx.fillRect(0, 0, WIDTH, HEIGHT);

    const field = state.cachedField;
    if (field) {
      const imgData = ctx.createImageData(WIDTH, HEIGHT);
      const buf = imgData.data;
      const { cols, rows, grid } = field;

      for (let gy = 0; gy < rows - 1; gy++) {
        const y0 = gy * GRID_STEP;
        const y1 = Math.min(HEIGHT, y0 + GRID_STEP);
        const rowOff = gy * cols;
        for (let gx = 0; gx < cols - 1; gx++) {
          const x0 = gx * GRID_STEP;
          const x1 = Math.min(WIDTH, x0 + GRID_STEP);
          const p = grid[rowOff + gx];

          let rgb;
          if (state.surfaceMode === 'hard') {
            rgb = p >= 0.5 ? [196, 237, 232] : [251, 221, 207];
          } else if (state.surfaceMode === 'uncertainty') {
            rgb = uncertaintyToRGB(p);
          } else {
            rgb = probToRGB(p);
          }

          for (let py = y0; py < y1; py++) {
            let idx = (py * WIDTH + x0) * 4;
            for (let px = x0; px < x1; px++) {
              buf[idx] = rgb[0];
              buf[idx + 1] = rgb[1];
              buf[idx + 2] = rgb[2];
              buf[idx + 3] = 255;
              idx += 4;
            }
          }
        }
      }
      ctx.putImageData(imgData, 0, 0);

      // Marching-squares p = 0.5 decision contour isoline
      if (state.showIsoline && state.surfaceMode !== 'uncertainty') {
        drawIsoline(field, 0.5);
      }
    }

    // Subtle coordinate grid & axes
    drawCoordinateGrid();

    // Optional single-tree split hyperplanes
    if (state.showSplits && state.rf.numTrees > 0) {
      drawTreeSplitLines(state.rf.trees[state.selectedTreeIdx]);
    }

    // Data points
    for (let i = 0; i < state.data.length; i++) {
      const [px, py] = worldToPixel(state.data[i][0], state.data[i][1]);
      const isPos = state.labels[i] === 1;
      const isDragged = i === state.draggingIdx;

      // White halo for contrast
      ctx.beginPath();
      ctx.arc(px, py, isDragged ? 8.5 : 6.5, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();

      ctx.beginPath();
      ctx.arc(px, py, isDragged ? 6.5 : 4.8, 0, Math.PI * 2);
      ctx.fillStyle = isPos ? '#0f766e' : '#c2410c';
      ctx.fill();
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = '#1c1917';
      ctx.stroke();
    }

    // Hover crosshair ring
    if (state.hoverCoord) {
      const [hx, hy] = worldToPixel(state.hoverCoord[0], state.hoverCoord[1]);
      ctx.save();
      ctx.strokeStyle = 'rgba(28, 25, 23, 0.55)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, 0);
      ctx.lineTo(hx, HEIGHT);
      ctx.moveTo(0, hy);
      ctx.lineTo(WIDTH, hy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(hx, hy, 7, 0, Math.PI * 2);
      ctx.strokeStyle = '#b45309';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }
  }

  function drawIsoline(field, level) {
    const { cols, rows, grid } = field;
    ctx.save();
    ctx.strokeStyle = 'rgba(28, 25, 23, 0.72)';
    ctx.lineWidth = 1.75;
    ctx.beginPath();

    function interp(v1, v2) {
      const denom = v2 - v1;
      if (Math.abs(denom) < 1e-9) return 0.5;
      return (level - v1) / denom;
    }

    for (let gy = 0; gy < rows - 1; gy++) {
      const y0 = gy * GRID_STEP;
      const y1 = y0 + GRID_STEP;
      const r0 = gy * cols;
      const r1 = (gy + 1) * cols;
      for (let gx = 0; gx < cols - 1; gx++) {
        const x0 = gx * GRID_STEP;
        const x1 = x0 + GRID_STEP;
        const tl = grid[r0 + gx];
        const tr = grid[r0 + gx + 1];
        const br = grid[r1 + gx + 1];
        const bl = grid[r1 + gx];

        const crossings = [];
        if ((tl >= level) !== (tr >= level)) {
          crossings.push([x0 + interp(tl, tr) * GRID_STEP, y0]);
        }
        if ((tr >= level) !== (br >= level)) {
          crossings.push([x1, y0 + interp(tr, br) * GRID_STEP]);
        }
        if ((bl >= level) !== (br >= level)) {
          crossings.push([x0 + interp(bl, br) * GRID_STEP, y1]);
        }
        if ((tl >= level) !== (bl >= level)) {
          crossings.push([x0, y0 + interp(tl, bl) * GRID_STEP]);
        }
        if (crossings.length >= 2) {
          ctx.moveTo(crossings[0][0], crossings[0][1]);
          ctx.lineTo(crossings[1][0], crossings[1][1]);
        }
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawCoordinateGrid() {
    ctx.save();
    ctx.strokeStyle = 'rgba(28, 25, 23, 0.08)';
    ctx.lineWidth = 1;
    for (let v = -4; v <= 4; v++) {
      if (v === 0) continue;
      const [px] = worldToPixel(v, 0);
      const [, py] = worldToPixel(0, v);
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, HEIGHT);
      ctx.moveTo(0, py);
      ctx.lineTo(WIDTH, py);
      ctx.stroke();
    }

    // Center axes
    const [cx, cy] = worldToPixel(0, 0);
    ctx.strokeStyle = 'rgba(28, 25, 23, 0.24)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, 0);
    ctx.lineTo(cx, HEIGHT);
    ctx.moveTo(0, cy);
    ctx.lineTo(WIDTH, cy);
    ctx.stroke();

    // Axis ticks
    ctx.fillStyle = 'rgba(28, 25, 23, 0.55)';
    ctx.font = '11px Consolas, monospace';
    ctx.fillText('x0', WIDTH - 20, cy - 6);
    ctx.fillText('x1', cx + 6, 14);
    for (let v = -4; v <= 4; v += 2) {
      if (v === 0) continue;
      const [px] = worldToPixel(v, 0);
      const [, py] = worldToPixel(0, v);
      ctx.fillText(String(v), px - 6, cy + 13);
      ctx.fillText(String(v), cx + 5, py + 4);
    }
    ctx.restore();
  }

  function drawTreeSplitLines(tree) {
    if (!tree || !tree.root) return;
    ctx.save();
    function walk(node) {
      if (!node || node.isLeaf || !node.model) return;
      const m = node.model;
      const alpha = Math.max(0.18, 0.78 - node.depth * 0.14);
      ctx.strokeStyle = `rgba(180, 83, 9, ${alpha.toFixed(2)})`;
      ctx.lineWidth = Math.max(1, 2.2 - node.depth * 0.3);
      ctx.setLineDash(node.depth === 0 ? [] : [5, 4]);

      ctx.beginPath();
      if (m.kind === 'axis1d') {
        if (m.ri === 0) {
          const [px] = worldToPixel(m.thr, 0);
          ctx.moveTo(px, 0);
          ctx.lineTo(px, HEIGHT);
        } else {
          const [, py] = worldToPixel(0, m.thr);
          ctx.moveTo(0, py);
          ctx.lineTo(WIDTH, py);
        }
      } else if (m.kind === 'oblique2d') {
        // w1*x + w2*y = dotthr -> clip to [-DOMAIN, DOMAIN]^2
        const pts = [];
        if (Math.abs(m.w2) > 1e-6) {
          const yL = (m.dotthr - m.w1 * (-DOMAIN)) / m.w2;
          const yR = (m.dotthr - m.w1 * DOMAIN) / m.w2;
          if (yL >= -DOMAIN && yL <= DOMAIN) pts.push([-DOMAIN, yL]);
          if (yR >= -DOMAIN && yR <= DOMAIN) pts.push([DOMAIN, yR]);
        }
        if (Math.abs(m.w1) > 1e-6) {
          const xB = (m.dotthr - m.w2 * (-DOMAIN)) / m.w1;
          const xT = (m.dotthr - m.w2 * DOMAIN) / m.w1;
          if (xB >= -DOMAIN && xB <= DOMAIN) pts.push([xB, -DOMAIN]);
          if (xT >= -DOMAIN && xT <= DOMAIN) pts.push([xT, DOMAIN]);
        }
        if (pts.length >= 2) {
          const p0 = worldToPixel(pts[0][0], pts[0][1]);
          const p1 = worldToPixel(pts[1][0], pts[1][1]);
          ctx.moveTo(p0[0], p0[1]);
          ctx.lineTo(p1[0], p1[1]);
        }
      }
      ctx.stroke();

      if (node.depth < 3) {
        walk(node.left);
        walk(node.right);
      }
    }
    walk(tree.root);
    ctx.restore();
  }

  // ---------------------------------------------------------------------------
  // KPIs & Legend updates
  // ---------------------------------------------------------------------------
  function renderKpis() {
    const isUnc = state.surfaceMode === 'uncertainty';
    els.legendBar.classList.toggle('uncertainty', isUnc);
    els.legendMin.textContent = isUnc ? 'H = 0.00 bits (certain)' : 'P(+1) = 0.0';
    els.legendMax.textContent = isUnc ? 'H = 1.00 bit (uncertain)' : 'P(+1) = 1.0';

    if (!state.evalResult || state.rf.numTrees === 0) {
      els.kpiTrainAcc.textContent = '—';
      els.kpiPoints.textContent = '0 points';
      els.kpiOobAcc.textContent = '—';
      els.kpiOobCov.textContent = 'Add points to train';
      els.kpiAuc.textContent = '—';
      els.kpiF1.textContent = 'F1 —';
      els.kpiLogLoss.textContent = '—';
      els.kpiTime.textContent = '0.0 ms';
      els.summaryNodes.textContent = '0 avg nodes';
      return;
    }

    const ev = state.evalResult;
    const summary = state.rf.getSummary();
    els.kpiTrainAcc.textContent = (ev.accuracy * 100).toFixed(1) + '%';
    els.kpiPoints.textContent = `${state.data.length} points`;

    if (summary.oobAccuracy !== null) {
      els.kpiOobAcc.textContent = (summary.oobAccuracy * 100).toFixed(1) + '%';
      els.kpiOobCov.textContent = `${(summary.oobCoverage * 100).toFixed(0)}% OOB coverage`;
    } else {
      els.kpiOobAcc.textContent = 'Off';
      els.kpiOobCov.textContent = 'Enable bootstrap';
    }

    els.kpiAuc.textContent = ev.auc.toFixed(3);
    els.kpiF1.textContent = `F1 ${(ev.f1 * 100).toFixed(1)}%`;
    els.kpiLogLoss.textContent = ev.logLoss.toFixed(3);
    els.kpiTime.textContent = `${summary.trainTimeMs.toFixed(1)} ms`;
    els.summaryNodes.textContent = `${summary.avgNodesPerTree.toFixed(1)} avg nodes`;

    // Confusion matrix
    const cm = ev.confusionMatrix;
    els.badgeAuc.textContent = `AUC ${ev.auc.toFixed(3)}`;
    els.cmTp.textContent = cm.tp;
    els.cmFn.textContent = cm.fn;
    els.cmFp.textContent = cm.fp;
    els.cmTn.textContent = cm.tn;
    els.cmPrec.textContent = (ev.precision * 100).toFixed(0) + '%';
    els.cmRec.textContent = (ev.recall * 100).toFixed(0) + '%';
    els.cmBrier.textContent = ev.brierScore.toFixed(3);
  }

  // ---------------------------------------------------------------------------
  // Live SVG Charts: Convergence, ROC, Feature Importance, Vote Histogram
  // ---------------------------------------------------------------------------
  function renderConvergenceChart() {
    const curve = state.convergence;
    const W = 380, H = 195;
    const pad = { top: 14, right: 16, bottom: 30, left: 42 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    if (!curve.length) {
      els.chartConvergence.innerHTML = `<svg viewBox="0 0 ${W} ${H}"><text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#78716c" font-size="12">No data trained yet</text></svg>`;
      return;
    }

    let maxErr = 0.35;
    for (const pt of curve) {
      if (pt.trainError > maxErr) maxErr = pt.trainError;
      if (pt.oobError !== null && pt.oobError > maxErr) maxErr = pt.oobError;
    }
    maxErr = Math.min(1.0, Math.ceil(maxErr * 10) / 10 + 0.05);

    const sx = (t) => pad.left + (curve.length === 1 ? pw : ((t - 1) / (curve.length - 1)) * pw);
    const sy = (err) => pad.top + ph - (err / maxErr) * ph;

    let gridSvg = '';
    const yTicks = 4;
    for (let i = 0; i <= yTicks; i++) {
      const v = (maxErr * i) / yTicks;
      const y = sy(v);
      gridSvg += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="#e5e0d5" stroke-dasharray="2,3"/>`;
      gridSvg += `<text x="${pad.left - 7}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="#78716c" font-size="10" font-family="monospace">${Math.round(v * 100)}%</text>`;
    }

    const xMarks = [1, Math.max(1, Math.round(curve.length / 2)), curve.length];
    for (const m of new Set(xMarks)) {
      const x = sx(m);
      gridSvg += `<text x="${x.toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="#78716c" font-size="10" font-family="monospace">${m}</text>`;
    }

    const trainPts = curve.map((c) => `${sx(c.trees).toFixed(1)},${sy(c.trainError).toFixed(1)}`).join(' ');
    const oobValid = curve.filter((c) => c.oobError !== null);
    const oobPts = oobValid.map((c) => `${sx(c.trees).toFixed(1)},${sy(c.oobError).toFixed(1)}`).join(' ');

    const trainArea = `${pad.left},${pad.top + ph} ${trainPts} ${sx(curve.length).toFixed(1)},${pad.top + ph}`;
    const last = curve[curve.length - 1];

    els.chartConvergence.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Ensemble training and OOB error convergence curve">
        ${gridSvg}
        <line x1="${pad.left}" y1="${pad.top + ph}" x2="${W - pad.right}" y2="${pad.top + ph}" stroke="#c9c2b6"/>
        <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + ph}" stroke="#c9c2b6"/>
        <polygon points="${trainArea}" fill="rgba(15,118,110,0.10)"/>
        <polyline points="${trainPts}" fill="none" stroke="#0f766e" stroke-width="2" stroke-linejoin="round"/>
        ${oobPts ? `<polyline points="${oobPts}" fill="none" stroke="#c2410c" stroke-width="2" stroke-dasharray="5,3" stroke-linejoin="round"/>` : ''}
        <circle cx="${sx(last.trees).toFixed(1)}" cy="${sy(last.trainError).toFixed(1)}" r="3.5" fill="#0f766e"/>
        ${last.oobError !== null ? `<circle cx="${sx(last.trees).toFixed(1)}" cy="${sy(last.oobError).toFixed(1)}" r="3.5" fill="#c2410c"/>` : ''}
        <text x="${pad.left + pw / 2}" y="${H - 1}" text-anchor="middle" fill="#57534e" font-size="10">Trees (T)</text>
      </svg>
    `;
  }

  function renderRocChart() {
    const W = 210, H = 185;
    const pad = { top: 12, right: 12, bottom: 28, left: 32 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    if (!state.evalResult) {
      els.chartRoc.innerHTML = `<svg viewBox="0 0 ${W} ${H}"></svg>`;
      return;
    }

    const pts = state.evalResult.rocCurve;
    const sx = (v) => pad.left + v * pw;
    const sy = (v) => pad.top + ph - v * ph;

    const poly = pts.map((p) => `${sx(p.fpr).toFixed(1)},${sy(p.tpr).toFixed(1)}`).join(' ');
    const area = `${sx(0)},${sy(0)} ${poly} ${sx(1)},${sy(0)}`;

    // Operating point at threshold 0.5
    const cm = state.evalResult.confusionMatrix;
    const opFpr = cm.fp + cm.tn > 0 ? cm.fp / (cm.fp + cm.tn) : 0;
    const opTpr = cm.tp + cm.fn > 0 ? cm.tp / (cm.tp + cm.fn) : 0;

    els.chartRoc.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="ROC curve">
        <rect x="${pad.left}" y="${pad.top}" width="${pw}" height="${ph}" fill="#faf8f5" stroke="#e5e0d5"/>
        <line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#c9c2b6" stroke-dasharray="3,3"/>
        <polygon points="${area}" fill="rgba(15,118,110,0.14)"/>
        <polyline points="${poly}" fill="none" stroke="#0f766e" stroke-width="2.2" stroke-linejoin="round"/>
        <circle cx="${sx(opFpr).toFixed(1)}" cy="${sy(opTpr).toFixed(1)}" r="4" fill="#b45309" stroke="#fff" stroke-width="1.5"/>
        <text x="${pad.left - 5}" y="${sy(1) + 4}" text-anchor="end" fill="#78716c" font-size="9.5" font-family="monospace">1.0</text>
        <text x="${pad.left - 5}" y="${sy(0) + 3}" text-anchor="end" fill="#78716c" font-size="9.5" font-family="monospace">0.0</text>
        <text x="${sx(1)}" y="${H - 12}" text-anchor="end" fill="#78716c" font-size="9.5" font-family="monospace">1.0</text>
        <text x="${pad.left + pw / 2}" y="${H - 2}" text-anchor="middle" fill="#57534e" font-size="10">False Positive Rate</text>
        <text x="10" y="${pad.top + ph / 2}" text-anchor="middle" fill="#57534e" font-size="10" transform="rotate(-90 10 ${pad.top + ph / 2})">TPR</text>
      </svg>
    `;
  }

  function renderFeatureImportance() {
    const W = 340, H = 68;
    const imp = state.importances || [0.5, 0.5];
    const labels = ['Feature x0 (horizontal)', 'Feature x1 (vertical)'];
    const barMax = 210;

    let rows = '';
    for (let i = 0; i < 2; i++) {
      const val = imp[i] || 0;
      const y = 8 + i * 30;
      const bw = Math.max(2, val * barMax);
      rows += `
        <text x="0" y="${y + 11}" fill="#57534e" font-size="11" font-family="monospace">x${i}</text>
        <rect x="28" y="${y}" width="${barMax}" height="15" rx="4" fill="#f3efe8"/>
        <rect x="28" y="${y}" width="${bw.toFixed(1)}" height="15" rx="4" fill="${i === 0 ? '#0f766e' : '#3b6e8c'}"/>
        <text x="${28 + barMax + 10}" y="${y + 11.5}" fill="#1c1917" font-size="11.5" font-weight="600" font-family="monospace">${(val * 100).toFixed(1)}%</text>
      `;
    }
    els.chartImportance.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Feature importances for ${labels.join(' and ')}">${rows}</svg>`;
  }

  function renderVoteHistogram(voteSummary, labelText) {
    const W = 340, H = 88;
    const pad = { top: 6, right: 8, bottom: 20, left: 8 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;
    const bins = new Array(10).fill(0);

    let values = [];
    if (voteSummary && voteSummary.votes.length) {
      values = voteSummary.votes;
      els.voteHistTitle.textContent = labelText || 'Tree vote distribution at cursor';
      els.voteHistStd.textContent = `mean ${voteSummary.mean.toFixed(2)} · σ ${voteSummary.std.toFixed(2)}`;
    } else if (state.rf.numTrees > 0 && state.data.length > 0) {
      values = state.rf.predict(state.data);
      els.voteHistTitle.textContent = 'Predicted probability spread (training points)';
      els.voteHistStd.textContent = `${values.length} samples`;
    } else {
      els.chartVotes.innerHTML = `<svg viewBox="0 0 ${W} ${H}"></svg>`;
      return;
    }

    for (const v of values) {
      const idx = Math.min(9, Math.max(0, Math.floor(v * 10)));
      bins[idx]++;
    }
    const maxBin = Math.max(1, ...bins);
    const barW = pw / 10;

    let bars = '';
    for (let i = 0; i < 10; i++) {
      const bh = (bins[i] / maxBin) * ph;
      const x = pad.left + i * barW + 2;
      const y = pad.top + ph - bh;
      const color = i >= 5 ? '#0f766e' : '#c2410c';
      bars += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(barW - 4).toFixed(1)}" height="${bh.toFixed(1)}" rx="2.5" fill="${color}" fill-opacity="0.82"/>`;
    }

    const midX = pad.left + pw / 2;
    els.chartVotes.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Probability histogram">
        <line x1="${midX}" y1="${pad.top}" x2="${midX}" y2="${pad.top + ph}" stroke="#1c1917" stroke-opacity="0.3" stroke-dasharray="2,2"/>
        ${bars}
        <line x1="${pad.left}" y1="${pad.top + ph}" x2="${W - pad.right}" y2="${pad.top + ph}" stroke="#d4cdc0"/>
        <text x="${pad.left}" y="${H - 4}" fill="#78716c" font-size="9.5" font-family="monospace">0.0</text>
        <text x="${midX}" y="${H - 4}" text-anchor="middle" fill="#78716c" font-size="9.5" font-family="monospace">0.5</text>
        <text x="${W - pad.right}" y="${H - 4}" text-anchor="end" fill="#78716c" font-size="9.5" font-family="monospace">1.0</text>
      </svg>
    `;
  }

  // ---------------------------------------------------------------------------
  // Interactive Decision Tree Anatomy SVG Diagram
  // ---------------------------------------------------------------------------
  function renderTreeInspector(activePathIds) {
    if (state.rf.numTrees === 0) {
      els.treeCounter.textContent = 'Tree #0 / 0';
      els.treeStats.textContent = 'empty';
      els.chartTree.innerHTML = '<p style="text-align:center;color:#78716c;margin:20px 0;">Add data points to inspect decision trees.</p>';
      return;
    }

    const tree = state.rf.trees[state.selectedTreeIdx];
    const root = tree.toTreeObject();
    els.treeCounter.textContent = `Tree #${state.selectedTreeIdx + 1} / ${state.rf.numTrees}`;
    els.treeStats.textContent = `depth ${tree.depthReached} · ${tree.numNodes} nodes · ${tree.numLeaves} leaves`;

    const activeSet = new Set(activePathIds || []);
    const MAX_DISPLAY_DEPTH = 5;

    // Assign x-coordinates using leaf-order traversal (zero overlap)
    let leafCursor = 0;
    const nodes = [];
    const edges = [];

    function layout(node, depth) {
      const truncated = !node.isLeaf && depth >= MAX_DISPLAY_DEPTH;
      const treatAsLeaf = node.isLeaf || truncated;
      let x;
      if (treatAsLeaf) {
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
      node._truncated = truncated;
      nodes.push(node);
      return x;
    }

    layout(root, 0);

    const nodeW = 148;
    const nodeH = 56;
    const hGap = 160;
    const vGap = 86;
    const padX = 24;
    const padY = 20;

    const maxDepthVis = Math.max(...nodes.map((n) => n._ly));
    const svgW = Math.max(720, leafCursor * hGap + padX * 2);
    const svgH = (maxDepthVis + 1) * vGap + padY * 2 - 14;

    const px = (lx) => padX + lx * hGap + nodeW / 2;
    const py = (ly) => padY + ly * vGap;

    let edgeSvg = '';
    for (const e of edges) {
      const x1 = px(e.from._lx);
      const y1 = py(e.from._ly) + nodeH;
      const x2 = px(e.to._lx);
      const y2 = py(e.to._ly);
      const midY = (y1 + y2) / 2;
      const onPath = activeSet.has(e.from.id) && activeSet.has(e.to.id);
      const stroke = onPath ? '#b45309' : '#c9c2b6';
      const width = onPath ? 3 : 1.5;

      edgeSvg += `<path d="M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}" fill="none" stroke="${stroke}" stroke-width="${width}"/>`;
      const lx = (x1 + x2) / 2 + (e.label === 'yes' ? -12 : 12);
      const ly = midY - 2;
      edgeSvg += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" fill="${onPath ? '#b45309' : '#78716c'}" font-size="9.5" font-weight="${onPath ? '700' : '500'}" font-family="monospace">${e.label}</text>`;
    }

    let nodeSvg = '';
    for (const n of nodes) {
      const cx = px(n._lx);
      const x = cx - nodeW / 2;
      const y = py(n._ly);
      const onPath = activeSet.has(n.id);
      const isPos = n.prob >= 0.5;

      const fill = n.isLeaf
        ? (isPos ? '#e7f7f5' : '#fdf0e9')
        : (n._truncated ? '#f3efe8' : '#ffffff');
      const border = onPath
        ? '#b45309'
        : (n.isLeaf ? (isPos ? '#0f766e' : '#c2410c') : '#d4cdc0');
      const strokeW = onPath ? 2.6 : 1.3;

      const posFrac = n.n > 0 ? n.pos / n.n : 0.5;
      const barW = nodeW - 18;
      const posW = barW * posFrac;

      let titleText;
      if (n.isLeaf) {
        titleText = `Leaf · P(+1) = ${n.prob.toFixed(2)}`;
      } else if (n._truncated) {
        titleText = `Subtree (d=${n.depth}+)`;
      } else if (n.model && n.model.kind === 'oblique2d') {
        const sgn = n.model.w2 >= 0 ? '+' : '-';
        titleText = escapeXml(`${n.model.w1.toFixed(2)}x0${sgn}${Math.abs(n.model.w2).toFixed(2)}x1 < ${n.model.dotthr.toFixed(2)}`);
      } else {
        titleText = escapeXml(n.rule || 'split');
      }

      const metaText = n.isLeaf
        ? `+${n.pos} / -${n.neg}  (n=${n.n})`
        : `n=${n.n} · Δ=${n.gain.toFixed(2)}`;

      nodeSvg += `
        <g>
          <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${nodeW}" height="${nodeH}" rx="${n.isLeaf ? 10 : 7}" fill="${fill}" stroke="${border}" stroke-width="${strokeW}"/>
          <text x="${cx.toFixed(1)}" y="${(y + 17).toFixed(1)}" text-anchor="middle" fill="#1c1917" font-size="9.5" font-weight="650" font-family="monospace">${titleText}</text>
          <text x="${cx.toFixed(1)}" y="${(y + 32).toFixed(1)}" text-anchor="middle" fill="#57534e" font-size="9.5" font-family="monospace">${metaText}</text>
          <rect x="${(x + 9).toFixed(1)}" y="${(y + 40).toFixed(1)}" width="${barW}" height="6" rx="3" fill="#c2410c" fill-opacity="0.72"/>
          <rect x="${(x + 9).toFixed(1)}" y="${(y + 40).toFixed(1)}" width="${posW.toFixed(1)}" height="6" rx="3" fill="#0f766e"/>
        </g>
      `;
    }

    els.chartTree.innerHTML = `
      <svg viewBox="0 0 ${svgW} ${svgH}" width="${svgW}" height="${svgH}" role="img" aria-label="Decision tree ${state.selectedTreeIdx + 1} structure">
        ${edgeSvg}
        ${nodeSvg}
      </svg>
    `;
  }

  function escapeXml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  // ---------------------------------------------------------------------------
  // Probe / Hover inspector
  // ---------------------------------------------------------------------------
  function updateProbe(coord) {
    state.hoverCoord = coord;
    if (!coord || state.rf.numTrees === 0) {
      els.probeCoord.textContent = 'Hover canvas to inspect';
      els.probeProb.textContent = '—';
      els.probeVotes.textContent = '—';
      els.probePath.textContent = '—';
      renderVoteHistogram(null);
      renderTreeInspector([]);
      drawCanvas();
      return;
    }

    const votes = state.rf.predictTreeVotes(coord);
    const pred = votes.mean >= 0.5 ? '+1' : '-1';
    const tree = state.rf.trees[state.selectedTreeIdx];
    const tr = tree.trace(coord);

    els.probeCoord.textContent = `(${coord[0].toFixed(2)}, ${coord[1].toFixed(2)})`;
    els.probeProb.textContent = `${votes.mean.toFixed(3)} → ${pred}`;
    els.probeVotes.textContent = `+1: ${votes.positiveVotes} / -1: ${votes.negativeVotes}`;
    els.probePath.textContent = `depth ${tr.steps.length} → ${tr.prob.toFixed(2)}`;

    renderVoteHistogram(votes, `Tree votes at (${coord[0].toFixed(1)}, ${coord[1].toFixed(1)})`);
    renderTreeInspector(tr.path);
    drawCanvas();
  }

  function renderAll() {
    renderKpis();
    drawCanvas();
    renderConvergenceChart();
    renderRocChart();
    renderFeatureImportance();
    renderVoteHistogram(null);
    renderTreeInspector([]);
  }

  // ---------------------------------------------------------------------------
  // Canvas pointer interactions (click add, drag move, right-click remove, hover)
  // ---------------------------------------------------------------------------
  function findNearestPoint(px, py, maxDistPx) {
    let bestIdx = -1;
    let bestDist = maxDistPx * maxDistPx;
    for (let i = 0; i < state.data.length; i++) {
      const [x, y] = worldToPixel(state.data[i][0], state.data[i][1]);
      const d2 = (x - px) * (x - px) + (y - py) * (y - py);
      if (d2 <= bestDist) {
        bestDist = d2;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  let dragMoved = false;

  canvas.addEventListener('pointerdown', (e) => {
    if (e.button === 2) return; // handled by contextmenu
    const [px, py] = eventToCanvasPixel(e);
    const hit = findNearestPoint(px, py, 11);
    if (hit !== -1) {
      state.draggingIdx = hit;
      dragMoved = false;
      canvas.setPointerCapture(e.pointerId);
      canvas.style.cursor = 'grabbing';
    } else {
      const [wx, wy] = pixelToWorld(px, py);
      const lbl = e.shiftKey ? -state.brushLabel : state.brushLabel;
      state.data.push([wx, wy]);
      state.labels.push(lbl);
      retrain();
    }
  });

  canvas.addEventListener('pointermove', (e) => {
    const [px, py] = eventToCanvasPixel(e);
    const [wx, wy] = pixelToWorld(px, py);

    if (state.draggingIdx !== -1) {
      dragMoved = true;
      state.data[state.draggingIdx] = [
        Math.max(-DOMAIN, Math.min(DOMAIN, wx)),
        Math.max(-DOMAIN, Math.min(DOMAIN, wy))
      ];
      retrain();
      return;
    }

    const near = findNearestPoint(px, py, 11);
    canvas.style.cursor = near !== -1 ? 'grab' : 'crosshair';
    updateProbe([wx, wy]);
  });

  canvas.addEventListener('pointerup', () => {
    if (state.draggingIdx !== -1) {
      state.draggingIdx = -1;
      canvas.style.cursor = 'crosshair';
      if (dragMoved) retrain();
    }
  });

  canvas.addEventListener('pointerleave', () => {
    if (state.draggingIdx === -1) {
      updateProbe(null);
    }
  });

  canvas.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    const [px, py] = eventToCanvasPixel(e);
    const hit = findNearestPoint(px, py, 14);
    if (hit !== -1) {
      state.data.splice(hit, 1);
      state.labels.splice(hit, 1);
      retrain();
    }
  });

  // ---------------------------------------------------------------------------
  // UI Event Bindings
  // ---------------------------------------------------------------------------
  els.datasetPills.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-dataset]');
    if (!btn) return;
    els.datasetPills.querySelectorAll('.pill').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    loadDataset(btn.dataset.dataset);
  });

  function setBrush(label) {
    state.brushLabel = label;
    els.brushPos.classList.toggle('active', label === 1);
    els.brushNeg.classList.toggle('active', label === -1);
  }
  els.brushPos.addEventListener('click', () => setBrush(1));
  els.brushNeg.addEventListener('click', () => setBrush(-1));

  els.btnClear.addEventListener('click', () => {
    state.data = [];
    state.labels = [];
    retrain();
  });

  els.btnRetrain.addEventListener('click', () => {
    if (state.useFixedSeed) {
      state.seed = (state.seed % 99999) + 1;
      els.inputSeed.value = state.seed;
    }
    retrain();
  });

  els.surfaceMode.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-mode]');
    if (!btn) return;
    els.surfaceMode.querySelectorAll('.seg-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    state.surfaceMode = btn.dataset.mode;
    computeFieldCache();
    renderKpis();
    drawCanvas();
  });

  els.sliderTrees.addEventListener('input', () => {
    state.options.numTrees = Number(els.sliderTrees.value);
    els.valTrees.textContent = state.options.numTrees;
    retrain();
  });

  els.sliderDepth.addEventListener('input', () => {
    state.options.maxDepth = Number(els.sliderDepth.value);
    els.valDepth.textContent = state.options.maxDepth;
    retrain();
  });

  els.sliderTries.addEventListener('input', () => {
    state.options.numTries = Number(els.sliderTries.value);
    els.valTries.textContent = state.options.numTries;
    retrain();
  });

  els.sliderLeaf.addEventListener('input', () => {
    state.options.minSamplesLeaf = Number(els.sliderLeaf.value);
    els.valLeaf.textContent = state.options.minSamplesLeaf;
    retrain();
  });

  els.sliderNoise.addEventListener('input', () => {
    state.noise = Number(els.sliderNoise.value);
    els.valNoise.textContent = state.noise.toFixed(2);
    if (state.datasetName !== 'original') {
      loadDataset(state.datasetName);
    }
  });

  els.splitType.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-type]');
    if (!btn) return;
    els.splitType.querySelectorAll('.seg-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    state.options.type = Number(btn.dataset.type);
    retrain();
  });

  els.criterionMode.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-criterion]');
    if (!btn) return;
    els.criterionMode.querySelectorAll('.seg-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    state.options.criterion = btn.dataset.criterion;
    retrain();
  });

  els.chkBootstrap.addEventListener('change', () => {
    state.options.bootstrap = els.chkBootstrap.checked;
    retrain();
  });

  els.chkSplits.addEventListener('change', () => {
    state.showSplits = els.chkSplits.checked;
    drawCanvas();
  });

  els.chkIsoline.addEventListener('change', () => {
    state.showIsoline = els.chkIsoline.checked;
    drawCanvas();
  });

  els.chkSeed.addEventListener('change', () => {
    state.useFixedSeed = els.chkSeed.checked;
    els.inputSeed.disabled = !state.useFixedSeed;
    retrain();
  });

  els.inputSeed.addEventListener('change', () => {
    const parsed = Math.max(1, Math.floor(Number(els.inputSeed.value) || 42));
    state.seed = parsed;
    els.inputSeed.value = parsed;
    retrain();
  });

  els.btnRollSeed.addEventListener('click', () => {
    state.seed = Math.floor(Math.random() * 90000) + 1000;
    state.useFixedSeed = true;
    els.chkSeed.checked = true;
    els.inputSeed.disabled = false;
    els.inputSeed.value = state.seed;
    retrain();
  });

  function stepTree(delta) {
    if (state.rf.numTrees === 0) return;
    state.selectedTreeIdx = (state.selectedTreeIdx + delta + state.rf.numTrees) % state.rf.numTrees;
    if (state.surfaceMode === 'tree') computeFieldCache();
    renderTreeInspector(state.hoverCoord ? state.rf.trees[state.selectedTreeIdx].trace(state.hoverCoord).path : []);
    drawCanvas();
  }
  els.treePrev.addEventListener('click', () => stepTree(-1));
  els.treeNext.addEventListener('click', () => stepTree(1));

  els.btnExportPng.addEventListener('click', () => {
    const link = document.createElement('a');
    link.download = `random-forest-${state.datasetName}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  });

  els.btnExportJson.addEventListener('click', () => {
    if (state.rf.numTrees === 0) return;
    const blob = new Blob([JSON.stringify(state.rf.toJSON(), null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.download = `random-forest-${state.datasetName}.json`;
    link.href = url;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.key === 'r' || e.key === 'R') {
      els.btnRetrain.click();
    } else if (e.key === 'ArrowLeft') {
      stepTree(-1);
    } else if (e.key === 'ArrowRight') {
      stepTree(1);
    }
  });

  // Boot with Two Moons showcase
  loadDataset('moons');
})();
