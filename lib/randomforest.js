/**
 * forestjs — Lightweight zero-dependency Random Forest library for binary classification.
 *
 * Supports 1D axis-aligned splits, 2D oblique linear splits, custom weak learners,
 * bootstrap bagging with out-of-bag (OOB) error tracking, Gini/Entropy impurity,
 * feature importances, seeded reproducibility, tree tracing, and JSON serialization.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else if (typeof define === 'function' && define.amd) {
    define([], factory);
  } else {
    root.forestjs = factory();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  // ---------------------------------------------------------------------------
  // Random number helpers (Mulberry32 seeded PRNG or Math.random fallback)
  // ---------------------------------------------------------------------------
  function createRng(seed) {
    if (typeof seed !== 'number' || !isFinite(seed)) {
      return Math.random;
    }
    var state = (seed >>> 0) || 1;
    return function nextRandom() {
      state |= 0;
      state = (state + 0x6D2B79F5) | 0;
      var t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randf(a, b, rng) {
    var r = rng ? rng() : Math.random();
    return r * (b - a) + a;
  }

  function randi(a, b, rng) {
    return Math.floor(randf(a, b, rng));
  }

  function randn(rng) {
    var u1 = 0;
    var u2 = 0;
    while (u1 === 0) u1 = rng();
    while (u2 === 0) u2 = rng();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  function nowMs() {
    if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
      return performance.now();
    }
    return Date.now();
  }

  // ---------------------------------------------------------------------------
  // Impurity & split scoring utilities
  // ---------------------------------------------------------------------------
  function binaryEntropy(pos, neg) {
    var n = pos + neg;
    if (n === 0 || pos === 0 || neg === 0) return 0;
    var p = pos / n;
    var q = neg / n;
    return -(p * Math.log2(p) + q * Math.log2(q));
  }

  function binaryGini(pos, neg) {
    var n = pos + neg;
    if (n === 0 || pos === 0 || neg === 0) return 0;
    var p = pos / n;
    var q = neg / n;
    return 1.0 - (p * p + q * q);
  }

  function impurityOf(pos, neg, criterion) {
    return criterion === 'gini' ? binaryGini(pos, neg) : binaryEntropy(pos, neg);
  }

  function countPositives(labels, ix) {
    var pos = 0;
    for (var i = 0; i < ix.length; i++) {
      if (labels[ix[i]] === 1) pos++;
    }
    return pos;
  }

  // Publicly useful Bayesian-smoothed entropy for compatibility
  function entropy(labels, ix) {
    var n = ix.length;
    if (n === 0) return 0;
    var pos = countPositives(labels, ix);
    var p = (1 + pos) / (n + 2);
    var q = 1 - p;
    return -(p * Math.log2(p) + q * Math.log2(q));
  }

  function sampleDistinctIndices(maxVal, count, rng) {
    var k = Math.min(maxVal, Math.max(1, count));
    var pool = new Array(maxVal);
    for (var i = 0; i < maxVal; i++) pool[i] = i;
    for (var j = 0; j < k; j++) {
      var swapIdx = j + randi(0, maxVal - j, rng);
      var tmp = pool[j];
      pool[j] = pool[swapIdx];
      pool[swapIdx] = tmp;
    }
    return pool.slice(0, k);
  }

  // ---------------------------------------------------------------------------
  // Built-in weak learners: 1D axis-aligned stump & 2D oblique linear stump
  // ---------------------------------------------------------------------------
  function decisionStumpTrain(data, labels, ix, options) {
    options = options || {};
    var numTries = Math.max(1, options.numTries || 10);
    var criterion = options.criterion === 'gini' ? 'gini' : 'entropy';
    var minSamplesLeaf = Math.max(1, options.minSamplesLeaf || 1);
    var rng = options._rng || Math.random;

    var N = ix.length;
    if (N < 2 * minSamplesLeaf) return null;

    var D = data[0].length;
    var maxFeatures = options.maxFeatures
      ? Math.min(D, Math.max(1, options.maxFeatures))
      : Math.max(1, Math.round(Math.sqrt(D)));

    var candidateDims = sampleDistinctIndices(D, maxFeatures, rng);
    var totalPos = countPositives(labels, ix);
    var totalNeg = N - totalPos;
    var parentImpurity = impurityOf(totalPos, totalNeg, criterion);

    var bestGain = -Infinity;
    var bestThr = 0;
    var bestDim = candidateDims[0];
    var found = false;

    function evaluateDim(ri, triesForDim) {
      var minVal = Infinity;
      var maxVal = -Infinity;
      for (var k = 0; k < N; k++) {
        var v = data[ix[k]][ri];
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
      if (minVal === maxVal) return;

      for (var t = 0; t < triesForDim; t++) {
        var p1 = randi(0, N, rng);
        var p2 = randi(0, N, rng);
        if (p2 === p1) p2 = (p1 + 1) % N;

        var v1 = data[ix[p1]][ri];
        var v2 = data[ix[p2]][ri];
        var thr;
        if (v1 === v2) {
          thr = randf(minVal, maxVal, rng);
        } else {
          var a = rng();
          thr = v1 * a + v2 * (1 - a);
        }

        var lPos = 0, lNeg = 0, rPos = 0, rNeg = 0;
        for (var j = 0; j < N; j++) {
          var idx = ix[j];
          if (data[idx][ri] < thr) {
            if (labels[idx] === 1) lPos++;
            else lNeg++;
          } else {
            if (labels[idx] === 1) rPos++;
            else rNeg++;
          }
        }

        var nL = lPos + lNeg;
        var nR = rPos + rNeg;
        if (nL < minSamplesLeaf || nR < minSamplesLeaf) continue;

        var weightedImpurity =
          (nL / N) * impurityOf(lPos, lNeg, criterion) +
          (nR / N) * impurityOf(rPos, rNeg, criterion);
        var gain = parentImpurity - weightedImpurity;

        if (!found || gain > bestGain) {
          found = true;
          bestGain = gain;
          bestThr = thr;
          bestDim = ri;
        }
      }
    }

    var triesPerDim = Math.max(1, Math.ceil(numTries / candidateDims.length));
    for (var c = 0; c < candidateDims.length; c++) {
      evaluateDim(candidateDims[c], triesPerDim);
    }

    // Fallback to remaining dimensions if selected features were constant
    if (!found && candidateDims.length < D) {
      for (var d = 0; d < D; d++) {
        if (candidateDims.indexOf(d) === -1) {
          evaluateDim(d, triesPerDim);
          if (found) break;
        }
      }
    }

    if (!found) return null;

    return {
      kind: 'axis1d',
      ri: bestDim,
      thr: bestThr,
      gain: Math.max(0, bestGain)
    };
  }

  function decisionStumpTest(inst, model) {
    if (!model) return 1;
    return inst[model.ri] < model.thr ? 1 : -1;
  }

  function decision2DStumpTrain(data, labels, ix, options) {
    options = options || {};
    var D = data[0].length;
    if (D < 2) {
      return decisionStumpTrain(data, labels, ix, options);
    }

    var numTries = Math.max(1, options.numTries || 10);
    var criterion = options.criterion === 'gini' ? 'gini' : 'entropy';
    var minSamplesLeaf = Math.max(1, options.minSamplesLeaf || 1);
    var rng = options._rng || Math.random;

    var N = ix.length;
    if (N < 2 * minSamplesLeaf) return null;

    var ri1 = 0;
    var ri2 = 1;
    if (D > 2) {
      var dims = sampleDistinctIndices(D, 2, rng);
      ri1 = dims[0];
      ri2 = dims[1];
    }

    var totalPos = countPositives(labels, ix);
    var totalNeg = N - totalPos;
    var parentImpurity = impurityOf(totalPos, totalNeg, criterion);

    var bestGain = -Infinity;
    var bestW1 = 1;
    var bestW2 = 0;
    var bestThr = 0;
    var found = false;

    var dots = new Array(N);

    for (var t = 0; t < numTries; t++) {
      var alpha = randf(0, Math.PI, rng);
      var w1 = Math.cos(alpha);
      var w2 = Math.sin(alpha);

      var minDot = Infinity;
      var maxDot = -Infinity;
      for (var j = 0; j < N; j++) {
        var sample = data[ix[j]];
        var dot = w1 * sample[ri1] + w2 * sample[ri2];
        dots[j] = dot;
        if (dot < minDot) minDot = dot;
        if (dot > maxDot) maxDot = dot;
      }

      if (minDot === maxDot) continue;

      // Sample threshold between two local indices inside dots[0..N-1]
      var p1 = randi(0, N, rng);
      var p2 = randi(0, N, rng);
      if (p2 === p1) p2 = (p1 + 1) % N;

      var dotThr;
      if (dots[p1] === dots[p2]) {
        dotThr = randf(minDot, maxDot, rng);
      } else {
        var a = rng();
        dotThr = dots[p1] * a + dots[p2] * (1 - a);
      }

      var lPos = 0, lNeg = 0, rPos = 0, rNeg = 0;
      for (var k = 0; k < N; k++) {
        if (dots[k] < dotThr) {
          if (labels[ix[k]] === 1) lPos++;
          else lNeg++;
        } else {
          if (labels[ix[k]] === 1) rPos++;
          else rNeg++;
        }
      }

      var nL = lPos + lNeg;
      var nR = rPos + rNeg;
      if (nL < minSamplesLeaf || nR < minSamplesLeaf) continue;

      var weightedImpurity =
        (nL / N) * impurityOf(lPos, lNeg, criterion) +
        (nR / N) * impurityOf(rPos, rNeg, criterion);
      var gain = parentImpurity - weightedImpurity;

      if (!found || gain > bestGain) {
        found = true;
        bestGain = gain;
        bestW1 = w1;
        bestW2 = w2;
        bestThr = dotThr;
      }
    }

    if (!found) return null;

    return {
      kind: 'oblique2d',
      ri1: ri1,
      ri2: ri2,
      w1: bestW1,
      w2: bestW2,
      dotthr: bestThr,
      gain: Math.max(0, bestGain)
    };
  }

  function decision2DStumpTest(inst, model) {
    if (!model) return 1;
    if (model.kind === 'axis1d') {
      return decisionStumpTest(inst, model);
    }
    var ri1 = model.ri1 != null ? model.ri1 : 0;
    var ri2 = model.ri2 != null ? model.ri2 : 1;
    return inst[ri1] * model.w1 + inst[ri2] * model.w2 < model.dotthr ? 1 : -1;
  }

  function formatRule(model) {
    if (!model) return 'leaf';
    if (model.kind === 'axis1d' || (typeof model.ri === 'number' && typeof model.thr === 'number')) {
      return 'x' + model.ri + ' < ' + model.thr.toFixed(2);
    }
    if (model.kind === 'oblique2d' || (typeof model.w1 === 'number' && typeof model.w2 === 'number')) {
      var ri1 = model.ri1 != null ? model.ri1 : 0;
      var ri2 = model.ri2 != null ? model.ri2 : 1;
      var sign = model.w2 >= 0 ? ' + ' : ' - ';
      return model.w1.toFixed(2) + '·x' + ri1 + sign + Math.abs(model.w2).toFixed(2) + '·x' + ri2 + ' < ' + model.dotthr.toFixed(2);
    }
    return 'custom split';
  }

  // ---------------------------------------------------------------------------
  // DecisionTree
  // ---------------------------------------------------------------------------
  function DecisionTree(options) {
    this.options = options || {};
    this.root = null;
    this.maxDepth = 4;
    this.depthReached = 0;
    this.numNodes = 0;
    this.numLeaves = 0;
    this.numFeatures = 0;
    this.weakType = 0;
    this.criterion = 'entropy';
    this.alpha = 0.5;
    this.negativeLabel = -1;
    this.trainFun = decisionStumpTrain;
    this.testFun = decisionStumpTest;
    this.featureImportance = [];
  }

  DecisionTree.prototype = {
    train: function (data, labels, options, sampleIndices) {
      if (!Array.isArray(data) || data.length === 0) {
        throw new Error('DecisionTree.train requires a non-empty 2D data array.');
      }
      if (!Array.isArray(labels) || labels.length !== data.length) {
        throw new Error('DecisionTree.train requires labels with the same length as data.');
      }

      options = options || {};
      var maxDepth = typeof options.maxDepth === 'number' ? Math.max(0, Math.floor(options.maxDepth)) : 4;
      var minSamplesSplit = typeof options.minSamplesSplit === 'number' ? Math.max(2, Math.floor(options.minSamplesSplit)) : 2;
      var minSamplesLeaf = typeof options.minSamplesLeaf === 'number' ? Math.max(1, Math.floor(options.minSamplesLeaf)) : 1;
      var criterion = options.criterion === 'gini' ? 'gini' : 'entropy';
      var alpha = typeof options.alpha === 'number' && options.alpha >= 0 ? options.alpha : 0.5;
      var rng = options._rng || createRng(options.seed);

      var trainFun;
      var testFun;
      var weakType;
      if (typeof options.trainFun === 'function' && typeof options.testFun === 'function') {
        trainFun = options.trainFun;
        testFun = options.testFun;
        weakType = 'custom';
      } else if (options.type === 1 || options.type === '2d' || options.type === 'oblique') {
        trainFun = decision2DStumpTrain;
        testFun = decision2DStumpTest;
        weakType = 1;
      } else {
        trainFun = decisionStumpTrain;
        testFun = decisionStumpTest;
        weakType = 0;
      }

      var hasZero = false;
      var hasNegOne = false;
      for (var li = 0; li < labels.length; li++) {
        if (labels[li] === 0) hasZero = true;
        else if (labels[li] === -1) hasNegOne = true;
      }
      this.negativeLabel = hasZero && !hasNegOne ? 0 : -1;

      var D = data[0].length;
      var rootIx;
      if (Array.isArray(sampleIndices)) {
        rootIx = sampleIndices.slice();
      } else {
        rootIx = new Array(labels.length);
        for (var i = 0; i < labels.length; i++) rootIx[i] = i;
      }

      var totalSamples = Math.max(1, rootIx.length);
      var featImp = new Array(D);
      for (var f = 0; f < D; f++) featImp[f] = 0;

      var trainOpts = {
        numTries: options.numTries || 10,
        criterion: criterion,
        minSamplesLeaf: minSamplesLeaf,
        maxFeatures: options.maxFeatures || null,
        _rng: rng
      };

      var nextId = 0;
      var numNodes = 0;
      var numLeaves = 0;
      var depthReached = 0;

      function buildNode(ix, depth) {
        var id = nextId++;
        numNodes++;
        if (depth > depthReached) depthReached = depth;

        var n = ix.length;
        var pos = countPositives(labels, ix);
        var neg = n - pos;
        var imp = impurityOf(pos, neg, criterion);
        var prob = (pos + alpha) / (pos + neg + 2 * alpha);

        var shouldStop =
          depth >= maxDepth ||
          n < minSamplesSplit ||
          n < 2 * minSamplesLeaf ||
          pos === 0 ||
          neg === 0;

        if (shouldStop) {
          numLeaves++;
          return {
            id: id,
            depth: depth,
            n: n,
            pos: pos,
            neg: neg,
            prob: prob,
            impurity: imp,
            isLeaf: true,
            model: null,
            gain: 0,
            left: null,
            right: null
          };
        }

        var model = trainFun(data, labels, ix, trainOpts);
        if (!model) {
          numLeaves++;
          return {
            id: id,
            depth: depth,
            n: n,
            pos: pos,
            neg: neg,
            prob: prob,
            impurity: imp,
            isLeaf: true,
            model: null,
            gain: 0,
            left: null,
            right: null
          };
        }

        var ixLeft = [];
        var ixRight = [];
        for (var k = 0; k < n; k++) {
          if (testFun(data[ix[k]], model) === 1) ixLeft.push(ix[k]);
          else ixRight.push(ix[k]);
        }

        if (ixLeft.length < minSamplesLeaf || ixRight.length < minSamplesLeaf) {
          numLeaves++;
          return {
            id: id,
            depth: depth,
            n: n,
            pos: pos,
            neg: neg,
            prob: prob,
            impurity: imp,
            isLeaf: true,
            model: null,
            gain: 0,
            left: null,
            right: null
          };
        }

        // Compute exact gain for feature importance and inspection (works for custom learners too)
        var lPos = countPositives(labels, ixLeft);
        var lNeg = ixLeft.length - lPos;
        var rPos = countPositives(labels, ixRight);
        var rNeg = ixRight.length - rPos;
        var gain = Math.max(
          0,
          imp -
            (ixLeft.length / n) * impurityOf(lPos, lNeg, criterion) -
            (ixRight.length / n) * impurityOf(rPos, rNeg, criterion)
        );

        var weightedGain = (n / totalSamples) * gain;
        if (model.kind === 'axis1d' && typeof model.ri === 'number' && model.ri < D) {
          featImp[model.ri] += weightedGain;
        } else if (model.kind === 'oblique2d') {
          var ri1 = model.ri1 != null ? model.ri1 : 0;
          var ri2 = model.ri2 != null ? model.ri2 : 1;
          var w1sq = model.w1 * model.w1;
          var w2sq = model.w2 * model.w2;
          var wSum = w1sq + w2sq || 1;
          if (ri1 < D) featImp[ri1] += weightedGain * (w1sq / wSum);
          if (ri2 < D) featImp[ri2] += weightedGain * (w2sq / wSum);
        }

        var leftChild = buildNode(ixLeft, depth + 1);
        var rightChild = buildNode(ixRight, depth + 1);

        return {
          id: id,
          depth: depth,
          n: n,
          pos: pos,
          neg: neg,
          prob: prob,
          impurity: imp,
          isLeaf: false,
          model: model,
          gain: gain,
          left: leftChild,
          right: rightChild
        };
      }

      this.root = buildNode(rootIx, 0);
      this.maxDepth = maxDepth;
      this.depthReached = depthReached;
      this.numNodes = numNodes;
      this.numLeaves = numLeaves;
      this.numFeatures = D;
      this.weakType = weakType;
      this.criterion = criterion;
      this.alpha = alpha;
      this.trainFun = trainFun;
      this.testFun = testFun;
      this.featureImportance = featImp;
    },

    predictOne: function (inst) {
      var node = this.root;
      if (!node) return 0.5;
      while (!node.isLeaf) {
        var dir = this.testFun(inst, node.model);
        node = dir === 1 ? node.left : node.right;
      }
      return node.prob;
    },

    predict: function (data) {
      var out = new Array(data.length);
      for (var i = 0; i < data.length; i++) {
        out[i] = this.predictOne(data[i]);
      }
      return out;
    },

    trace: function (inst) {
      var node = this.root;
      var path = [];
      var steps = [];
      if (!node) {
        return { prob: 0.5, prediction: 1, path: path, steps: steps };
      }
      while (node) {
        path.push(node.id);
        if (node.isLeaf) break;
        var dir = this.testFun(inst, node.model);
        var branch = dir === 1 ? 'left' : 'right';
        steps.push({
          nodeId: node.id,
          depth: node.depth,
          rule: formatRule(node.model),
          branch: branch
        });
        node = dir === 1 ? node.left : node.right;
      }
      var prob = node ? node.prob : 0.5;
      return {
        prob: prob,
        prediction: prob >= 0.5 ? 1 : this.negativeLabel,
        path: path,
        steps: steps
      };
    },

    toTreeObject: function () {
      function serializeNode(node) {
        if (!node) return null;
        return {
          id: node.id,
          depth: node.depth,
          n: node.n,
          pos: node.pos,
          neg: node.neg,
          prob: node.prob,
          impurity: node.impurity,
          gain: node.gain,
          isLeaf: node.isLeaf,
          rule: node.isLeaf ? null : formatRule(node.model),
          model: node.model ? Object.assign({}, node.model) : null,
          left: serializeNode(node.left),
          right: serializeNode(node.right)
        };
      }
      return serializeNode(this.root);
    },

    toJSON: function () {
      if (this.weakType === 'custom') {
        throw new Error('Cannot serialize a DecisionTree with custom trainFun/testFun.');
      }
      return {
        maxDepth: this.maxDepth,
        depthReached: this.depthReached,
        numNodes: this.numNodes,
        numLeaves: this.numLeaves,
        numFeatures: this.numFeatures,
        weakType: this.weakType,
        criterion: this.criterion,
        alpha: this.alpha,
        negativeLabel: this.negativeLabel,
        featureImportance: this.featureImportance.slice(),
        root: this.toTreeObject()
      };
    }
  };

  DecisionTree.fromJSON = function (json) {
    var tree = new DecisionTree();
    tree.maxDepth = json.maxDepth;
    tree.depthReached = json.depthReached;
    tree.numNodes = json.numNodes;
    tree.numLeaves = json.numLeaves;
    tree.numFeatures = json.numFeatures;
    tree.weakType = json.weakType;
    tree.criterion = json.criterion || 'entropy';
    tree.alpha = typeof json.alpha === 'number' ? json.alpha : 0.5;
    tree.negativeLabel = json.negativeLabel === 0 ? 0 : -1;
    tree.featureImportance = Array.isArray(json.featureImportance) ? json.featureImportance.slice() : [];
    if (tree.weakType === 1) {
      tree.trainFun = decision2DStumpTrain;
      tree.testFun = decision2DStumpTest;
    } else {
      tree.trainFun = decisionStumpTrain;
      tree.testFun = decisionStumpTest;
    }
    tree.root = json.root;
    return tree;
  };

  // ---------------------------------------------------------------------------
  // RandomForest
  // ---------------------------------------------------------------------------
  function RandomForest(options) {
    this.defaultOptions = options || {};
    this.trees = [];
    this.numTrees = 0;
    this.numFeatures = 0;
    this.options = {};
    this.oobIndices = [];
    this.oobPredictions = [];
    this.oobCoverage = 0;
    this.oobAccuracy = null;
    this.oobError = null;
    this.negativeLabel = -1;
    this.trainTimeMs = 0;
  }

  RandomForest.prototype = {
    train: function (data, labels, options) {
      if (!Array.isArray(data) || data.length === 0) {
        throw new Error('RandomForest.train requires a non-empty 2D data array.');
      }
      if (!Array.isArray(labels) || labels.length !== data.length) {
        throw new Error('RandomForest.train requires labels with the same length as data.');
      }

      var merged = Object.assign({}, this.defaultOptions, options || {});
      var numTrees = typeof merged.numTrees === 'number' ? Math.max(1, Math.floor(merged.numTrees)) : 100;
      var bootstrap = merged.bootstrap !== undefined ? Boolean(merged.bootstrap) : true;
      var sampleRatio = typeof merged.sampleRatio === 'number' && merged.sampleRatio > 0 ? merged.sampleRatio : 1.0;
      var rng = createRng(merged.seed);

      var t0 = nowMs();
      var N = data.length;
      var hasZero = false;
      var hasNegOne = false;
      for (var li = 0; li < labels.length; li++) {
        if (labels[li] === 0) hasZero = true;
        else if (labels[li] === -1) hasNegOne = true;
      }
      this.negativeLabel = hasZero && !hasNegOne ? 0 : -1;

      var D = data[0].length;
      var hasZero = false;
      var hasNegOne = false;
      for (var li = 0; li < N; li++) {
        if (labels[li] === 0) hasZero = true;
        else if (labels[li] === -1) hasNegOne = true;
      }
      this.negativeLabel = hasZero && !hasNegOne ? 0 : -1;

      var trees = new Array(numTrees);
      var oobIndices = new Array(numTrees);

      var oobSum = new Float64Array(N);
      var oobCount = new Int32Array(N);

      var treeOptions = Object.assign({}, merged, { _rng: rng });

      for (var t = 0; t < numTrees; t++) {
        var bagIx;
        var treeOob = [];

        if (bootstrap && N >= 2) {
          var bagSize = Math.max(2, Math.round(N * sampleRatio));
          bagIx = new Array(bagSize);
          var inBag = new Uint8Array(N);
          for (var i = 0; i < bagSize; i++) {
            var pick = randi(0, N, rng);
            bagIx[i] = pick;
            inBag[pick] = 1;
          }
          for (var j = 0; j < N; j++) {
            if (!inBag[j]) treeOob.push(j);
          }
        } else {
          bagIx = new Array(N);
          for (var k = 0; k < N; k++) bagIx[k] = k;
        }

        var tree = new DecisionTree();
        tree.train(data, labels, treeOptions, bagIx);
        trees[t] = tree;
        oobIndices[t] = treeOob;

        for (var o = 0; o < treeOob.length; o++) {
          var idx = treeOob[o];
          oobSum[idx] += tree.predictOne(data[idx]);
          oobCount[idx]++;
        }
      }

      var oobPredictions = new Array(N);
      var covered = 0;
      var correct = 0;
      for (var m = 0; m < N; m++) {
        if (oobCount[m] > 0) {
          var prob = oobSum[m] / oobCount[m];
          oobPredictions[m] = prob;
          covered++;
          if ((prob >= 0.5) === (labels[m] === 1)) correct++;
        } else {
          oobPredictions[m] = null;
        }
      }

      this.trees = trees;
      this.numTrees = numTrees;
      this.numFeatures = D;
      this.options = {
        numTrees: numTrees,
        maxDepth: typeof merged.maxDepth === 'number' ? Math.max(0, Math.floor(merged.maxDepth)) : 4,
        numTries: merged.numTries || 10,
        type: typeof merged.trainFun === 'function' ? 'custom' : (merged.type === 1 || merged.type === '2d' || merged.type === 'oblique' ? 1 : 0),
        criterion: merged.criterion === 'gini' ? 'gini' : 'entropy',
        bootstrap: bootstrap,
        sampleRatio: sampleRatio,
        minSamplesSplit: merged.minSamplesSplit || 2,
        minSamplesLeaf: merged.minSamplesLeaf || 1,
        alpha: typeof merged.alpha === 'number' ? merged.alpha : 0.5,
        seed: typeof merged.seed === 'number' ? merged.seed : null
      };
      this.oobIndices = oobIndices;
      this.oobPredictions = oobPredictions;
      this.oobCoverage = N > 0 ? covered / N : 0;
      this.oobAccuracy = covered > 0 ? correct / covered : null;
      this.oobError = covered > 0 ? 1 - (correct / covered) : null;
      this.trainTimeMs = nowMs() - t0;
    },

    predictOne: function (inst) {
      if (this.numTrees === 0) return 0.5;
      var sum = 0;
      for (var i = 0; i < this.numTrees; i++) {
        sum += this.trees[i].predictOne(inst);
      }
      return sum / this.numTrees;
    },

    predict: function (data) {
      var probabilities = new Array(data.length);
      for (var i = 0; i < data.length; i++) {
        probabilities[i] = this.predictOne(data[i]);
      }
      return probabilities;
    },

    predictClass: function (data, threshold) {
      var thr = typeof threshold === 'number' ? threshold : 0.5;
      var probs = this.predict(data);
      var out = new Array(probs.length);
      var neg = this.negativeLabel;
      for (var i = 0; i < probs.length; i++) {
        out[i] = probs[i] >= thr ? 1 : neg;
      }
      return out;
    },

    predictTreeVotes: function (inst) {
      var votes = new Array(this.numTrees);
      var sum = 0;
      var posVotes = 0;
      for (var i = 0; i < this.numTrees; i++) {
        var p = this.trees[i].predictOne(inst);
        votes[i] = p;
        sum += p;
        if (p >= 0.5) posVotes++;
      }
      var mean = this.numTrees > 0 ? sum / this.numTrees : 0.5;
      var variance = 0;
      for (var j = 0; j < this.numTrees; j++) {
        var diff = votes[j] - mean;
        variance += diff * diff;
      }
      variance = this.numTrees > 0 ? variance / this.numTrees : 0;
      return {
        votes: votes,
        mean: mean,
        std: Math.sqrt(variance),
        positiveVotes: posVotes,
        negativeVotes: this.numTrees - posVotes
      };
    },

    featureImportances: function () {
      var D = this.numFeatures;
      var totals = new Array(D);
      for (var d = 0; d < D; d++) totals[d] = 0;
      var grandTotal = 0;
      for (var t = 0; t < this.numTrees; t++) {
        var imp = this.trees[t].featureImportance || [];
        for (var j = 0; j < D; j++) {
          var val = imp[j] || 0;
          totals[j] += val;
          grandTotal += val;
        }
      }
      if (grandTotal > 0) {
        for (var k = 0; k < D; k++) totals[k] /= grandTotal;
      }
      return totals;
    },

    evaluate: function (data, labels, threshold) {
      var probs = this.predict(data);
      return metrics.evaluate(labels, probs, threshold);
    },

    getConvergenceCurve: function (data, labels, testData, testLabels) {
      var N = data.length;
      var M = testData ? testData.length : 0;
      var trainSum = new Float64Array(N);
      var oobSum = new Float64Array(N);
      var oobCount = new Int32Array(N);
      var testSum = M > 0 ? new Float64Array(M) : null;

      var curve = new Array(this.numTrees);
      for (var t = 0; t < this.numTrees; t++) {
        var tree = this.trees[t];
        var trainCorrect = 0;
        var eps = 1e-12;
        var logLoss = 0;

        for (var i = 0; i < N; i++) {
          var p = tree.predictOne(data[i]);
          trainSum[i] += p;
          var avgP = trainSum[i] / (t + 1);
          if ((avgP >= 0.5) === (labels[i] === 1)) trainCorrect++;
          var clipped = Math.min(1 - eps, Math.max(eps, avgP));
          var y = labels[i] === 1 ? 1 : 0;
          logLoss -= y * Math.log(clipped) + (1 - y) * Math.log(1 - clipped);
        }

        var oobList = this.oobIndices[t] || [];
        for (var o = 0; o < oobList.length; o++) {
          var idx = oobList[o];
          oobSum[idx] += tree.predictOne(data[idx]);
          oobCount[idx]++;
        }

        var oobCovered = 0;
        var oobCorrect = 0;
        for (var j = 0; j < N; j++) {
          if (oobCount[j] > 0) {
            oobCovered++;
            if ((oobSum[j] / oobCount[j] >= 0.5) === (labels[j] === 1)) oobCorrect++;
          }
        }

        var testError = null;
        var testAccuracy = null;
        if (M > 0) {
          var testCorrect = 0;
          for (var q = 0; q < M; q++) {
            testSum[q] += tree.predictOne(testData[q]);
            if ((testSum[q] / (t + 1) >= 0.5) === (testLabels[q] === 1)) testCorrect++;
          }
          testAccuracy = testCorrect / M;
          testError = 1 - testAccuracy;
        }

        var trainAccuracy = N > 0 ? trainCorrect / N : 0;
        var oobAccuracy = oobCovered > 0 ? oobCorrect / oobCovered : null;

        curve[t] = {
          trees: t + 1,
          trainAccuracy: trainAccuracy,
          trainError: 1 - trainAccuracy,
          oobAccuracy: oobAccuracy,
          oobError: oobAccuracy !== null ? 1 - oobAccuracy : null,
          testAccuracy: testAccuracy,
          testError: testError,
          logLoss: N > 0 ? logLoss / N : 0
        };
      }
      return curve;
    },

    getSummary: function () {
      var totalNodes = 0;
      var totalLeaves = 0;
      var maxDepthReached = 0;
      for (var t = 0; t < this.numTrees; t++) {
        totalNodes += this.trees[t].numNodes;
        totalLeaves += this.trees[t].numLeaves;
        if (this.trees[t].depthReached > maxDepthReached) {
          maxDepthReached = this.trees[t].depthReached;
        }
      }
      return {
        numTrees: this.numTrees,
        numFeatures: this.numFeatures,
        avgNodesPerTree: this.numTrees > 0 ? totalNodes / this.numTrees : 0,
        avgLeavesPerTree: this.numTrees > 0 ? totalLeaves / this.numTrees : 0,
        maxDepthReached: maxDepthReached,
        oobAccuracy: this.oobAccuracy,
        oobError: this.oobError,
        oobCoverage: this.oobCoverage,
        trainTimeMs: this.trainTimeMs,
        options: Object.assign({}, this.options)
      };
    },

    toJSON: function () {
      return {
        format: 'forestjs-v2',
        numTrees: this.numTrees,
        numFeatures: this.numFeatures,
        negativeLabel: this.negativeLabel,
        options: Object.assign({}, this.options),
        oobAccuracy: this.oobAccuracy,
        oobError: this.oobError,
        trees: this.trees.map(function (tree) { return tree.toJSON(); })
      };
    }
  };

  RandomForest.fromJSON = function (json) {
    if (!json || !Array.isArray(json.trees)) {
      throw new Error('Invalid serialized RandomForest JSON.');
    }
    var rf = new RandomForest();
    rf.trees = json.trees.map(function (t) { return DecisionTree.fromJSON(t); });
    rf.numTrees = rf.trees.length;
    rf.numFeatures = json.numFeatures || (rf.trees[0] ? rf.trees[0].numFeatures : 0);
    rf.negativeLabel = json.negativeLabel === 0 ? 0 : -1;
    rf.options = Object.assign({}, json.options || {});
    rf.oobAccuracy = json.oobAccuracy !== undefined ? json.oobAccuracy : null;
    rf.oobError = json.oobError !== undefined ? json.oobError : null;
    rf.oobIndices = [];
    rf.oobPredictions = [];
    return rf;
  };

  // ---------------------------------------------------------------------------
  // Evaluation metrics (Accuracy, Precision/Recall/F1, Log-Loss, Brier, ROC/AUC)
  // ---------------------------------------------------------------------------
  var metrics = {
    evaluate: function (labels, probs, threshold) {
      var thr = typeof threshold === 'number' ? threshold : 0.5;
      var n = labels.length;
      if (n === 0) {
        return {
          accuracy: 0,
          error: 0,
          precision: 0,
          recall: 0,
          f1: 0,
          logLoss: 0,
          brierScore: 0,
          auc: 0.5,
          confusionMatrix: { tp: 0, fp: 0, tn: 0, fn: 0 },
          rocCurve: [{ fpr: 0, tpr: 0, threshold: 1 }, { fpr: 1, tpr: 1, threshold: 0 }]
        };
      }

      var tp = 0, fp = 0, tn = 0, fn = 0;
      var logLoss = 0;
      var brier = 0;
      var eps = 1e-12;

      for (var i = 0; i < n; i++) {
        var y = labels[i] === 1 ? 1 : 0;
        var p = probs[i];
        var pred = p >= thr ? 1 : 0;
        if (y === 1 && pred === 1) tp++;
        else if (y === 0 && pred === 1) fp++;
        else if (y === 0 && pred === 0) tn++;
        else fn++;

        var clipped = Math.min(1 - eps, Math.max(eps, p));
        logLoss -= y * Math.log(clipped) + (1 - y) * Math.log(1 - clipped);
        var diff = p - y;
        brier += diff * diff;
      }

      var accuracy = (tp + tn) / n;
      var precision = tp + fp > 0 ? tp / (tp + fp) : 0;
      var recall = tp + fn > 0 ? tp / (tp + fn) : 0;
      var f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

      var roc = metrics.rocCurve(labels, probs);

      return {
        accuracy: accuracy,
        error: 1 - accuracy,
        precision: precision,
        recall: recall,
        f1: f1,
        logLoss: logLoss / n,
        brierScore: brier / n,
        auc: roc.auc,
        confusionMatrix: { tp: tp, fp: fp, tn: tn, fn: fn },
        rocCurve: roc.points
      };
    },

    rocCurve: function (labels, probs) {
      var n = labels.length;
      var totalPos = 0;
      var totalNeg = 0;
      var pairs = new Array(n);
      for (var i = 0; i < n; i++) {
        var isPos = labels[i] === 1;
        if (isPos) totalPos++;
        else totalNeg++;
        pairs[i] = { score: probs[i], pos: isPos };
      }

      if (totalPos === 0 || totalNeg === 0) {
        return {
          auc: 0.5,
          points: [
            { fpr: 0, tpr: 0, threshold: 1 },
            { fpr: 1, tpr: 1, threshold: 0 }
          ]
        };
      }

      pairs.sort(function (a, b) { return b.score - a.score; });

      var points = [{ fpr: 0, tpr: 0, threshold: Infinity }];
      var tp = 0;
      var fp = 0;
      var idx = 0;
      while (idx < n) {
        var currentScore = pairs[idx].score;
        while (idx < n && pairs[idx].score === currentScore) {
          if (pairs[idx].pos) tp++;
          else fp++;
          idx++;
        }
        points.push({
          fpr: fp / totalNeg,
          tpr: tp / totalPos,
          threshold: currentScore
        });
      }

      var auc = 0;
      for (var k = 1; k < points.length; k++) {
        var dx = points[k].fpr - points[k - 1].fpr;
        var avgY = 0.5 * (points[k].tpr + points[k - 1].tpr);
        auc += dx * avgY;
      }

      return { auc: auc, points: points };
    }
  };

  // ---------------------------------------------------------------------------
  // Built-in 2D synthetic dataset generators (for demos, tests, benchmarks)
  // ---------------------------------------------------------------------------
  var datasets = {
    original: function () {
      var data = [
        [-0.4326, 1.1909],
        [1.5, 3.0],
        [0.1253, -0.0376],
        [0.2877, 0.3273],
        [-1.1465, 0.1746],
        [1.8133, 2.1139],
        [2.7258, 3.0668],
        [1.4117, 2.0593],
        [4.1832, 1.9044],
        [1.8636, 1.1677],
        [-0.5, -0.5],
        [1.0, 2.0],
        [1.0, -1.0]
      ];
      var labels = [1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, 1, 1];
      return { data: data, labels: labels };
    },

    moons: function (n, noise, seed) {
      var count = n || 120;
      var sigma = noise !== undefined ? noise : 0.18;
      var rng = createRng(seed !== undefined ? seed : 42);
      var half = Math.floor(count / 2);
      var data = [];
      var labels = [];

      for (var i = 0; i < half; i++) {
        var theta = (Math.PI * i) / Math.max(1, half - 1);
        var x = Math.cos(theta) * 2.2 - 0.55 + randn(rng) * sigma;
        var y = Math.sin(theta) * 2.2 - 0.35 + randn(rng) * sigma;
        data.push([x, y]);
        labels.push(1);
      }
      for (var j = 0; j < count - half; j++) {
        var theta2 = (Math.PI * j) / Math.max(1, count - half - 1);
        var x2 = (1 - Math.cos(theta2)) * 2.2 - 0.55 + randn(rng) * sigma;
        var y2 = (0.35 - Math.sin(theta2)) * 2.2 - 0.35 + randn(rng) * sigma;
        data.push([x2, y2]);
        labels.push(-1);
      }
      return { data: data, labels: labels };
    },

    circles: function (n, noise, seed) {
      var count = n || 120;
      var sigma = noise !== undefined ? noise : 0.18;
      var rng = createRng(seed !== undefined ? seed : 42);
      var half = Math.floor(count / 2);
      var data = [];
      var labels = [];

      for (var i = 0; i < half; i++) {
        var a1 = randf(0, 2 * Math.PI, rng);
        var r1 = 1.25 + randn(rng) * sigma;
        data.push([Math.cos(a1) * r1, Math.sin(a1) * r1]);
        labels.push(1);
      }
      for (var j = 0; j < count - half; j++) {
        var a2 = randf(0, 2 * Math.PI, rng);
        var r2 = 3.05 + randn(rng) * sigma;
        data.push([Math.cos(a2) * r2, Math.sin(a2) * r2]);
        labels.push(-1);
      }
      return { data: data, labels: labels };
    },

    xor: function (n, noise, seed) {
      var count = n || 120;
      var sigma = noise !== undefined ? noise : 0.42;
      var rng = createRng(seed !== undefined ? seed : 42);
      var centers = [
        { x: -1.8, y: -1.8, label: 1 },
        { x: 1.8, y: 1.8, label: 1 },
        { x: -1.8, y: 1.8, label: -1 },
        { x: 1.8, y: -1.8, label: -1 }
      ];
      var data = [];
      var labels = [];
      for (var i = 0; i < count; i++) {
        var c = centers[i % 4];
        data.push([c.x + randn(rng) * sigma, c.y + randn(rng) * sigma]);
        labels.push(c.label);
      }
      return { data: data, labels: labels };
    },

    spirals: function (n, noise, seed) {
      var count = n || 140;
      var sigma = noise !== undefined ? noise : 0.14;
      var rng = createRng(seed !== undefined ? seed : 42);
      var half = Math.floor(count / 2);
      var data = [];
      var labels = [];

      for (var i = 0; i < half; i++) {
        var frac = (i + 0.5) / half;
        var r = 0.35 + frac * 3.2;
        var t = frac * 2.55 * Math.PI;
        data.push([r * Math.cos(t) + randn(rng) * sigma, r * Math.sin(t) + randn(rng) * sigma]);
        labels.push(1);
      }
      for (var j = 0; j < count - half; j++) {
        var frac2 = (j + 0.5) / (count - half);
        var r2 = 0.35 + frac2 * 3.2;
        var t2 = frac2 * 2.55 * Math.PI + Math.PI;
        data.push([r2 * Math.cos(t2) + randn(rng) * sigma, r2 * Math.sin(t2) + randn(rng) * sigma]);
        labels.push(-1);
      }
      return { data: data, labels: labels };
    },

    clusters: function (n, noise, seed) {
      var count = n || 120;
      var sigma = noise !== undefined ? noise : 0.55;
      var rng = createRng(seed !== undefined ? seed : 42);
      var centers = [
        { x: -2.0, y: -0.9, label: 1 },
        { x: 1.2, y: 2.0, label: 1 },
        { x: 2.0, y: -1.3, label: -1 },
        { x: -1.1, y: 2.1, label: -1 }
      ];
      var data = [];
      var labels = [];
      for (var i = 0; i < count; i++) {
        var c = centers[i % centers.length];
        data.push([c.x + randn(rng) * sigma, c.y + randn(rng) * sigma]);
        labels.push(c.label);
      }
      return { data: data, labels: labels };
    },

    diagonal: function (n, noise, seed) {
      var count = n || 120;
      var sigma = noise !== undefined ? noise : 0.25;
      var rng = createRng(seed !== undefined ? seed : 42);
      var data = [];
      var labels = [];
      for (var i = 0; i < count; i++) {
        var x = randf(-3.4, 3.4, rng);
        var y = randf(-3.4, 3.4, rng);
        var margin = (x - y) / Math.SQRT2 + randn(rng) * sigma;
        // Two diagonal bands separated by x = y
        if (Math.abs(x - y) < 0.22) {
          y += (margin >= 0 ? -0.45 : 0.45);
        }
        data.push([x, y]);
        labels.push(x - y + randn(rng) * sigma >= 0 ? 1 : -1);
      }
      return { data: data, labels: labels };
    }
  };

  // ---------------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------------
  return {
    DecisionTree: DecisionTree,
    RandomForest: RandomForest,
    metrics: metrics,
    datasets: datasets,
    entropy: entropy,
    binaryEntropy: binaryEntropy,
    binaryGini: binaryGini,
    decisionStumpTrain: decisionStumpTrain,
    decisionStumpTest: decisionStumpTest,
    decision2DStumpTrain: decision2DStumpTrain,
    decision2DStumpTest: decision2DStumpTest,
    createRng: createRng
  };
});
