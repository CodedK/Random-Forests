'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const forestjs = require('../lib/randomforest.js');

const { RandomForest, DecisionTree, metrics, datasets, entropy, binaryEntropy, binaryGini } = forestjs;

test('probabilities always stay strictly inside [0, 1] (regression test for missing leafPositives denominator bug)', () => {
  const data = [];
  const labels = [];
  for (let i = 0; i < 30; i++) {
    data.push([i * 0.1, 1.0]);
    labels.push(1);
  }
  data.push([-10, -10]);
  labels.push(-1);

  const rf = new RandomForest();
  rf.train(data, labels, { numTrees: 25, maxDepth: 4, seed: 7 });

  const probs = rf.predict(data);
  for (const p of probs) {
    assert.ok(Number.isFinite(p), `Expected finite probability, got ${p}`);
    assert.ok(p >= 0 && p <= 1, `Probability out of [0, 1]: ${p}`);
  }
  assert.ok(probs[15] > 0.85, `Expected high confidence for pure positive leaf, got ${probs[15]}`);
});

test('entropy and Gini impurity satisfy exact symmetry and bounds', () => {
  assert.equal(binaryEntropy(0, 10), 0);
  assert.equal(binaryEntropy(10, 0), 0);
  assert.ok(Math.abs(binaryEntropy(5, 5) - 1.0) < 1e-12);
  assert.ok(Math.abs(binaryEntropy(3, 7) - binaryEntropy(7, 3)) < 1e-12);

  assert.equal(binaryGini(0, 10), 0);
  assert.equal(binaryGini(10, 0), 0);
  assert.ok(Math.abs(binaryGini(5, 5) - 0.5) < 1e-12);
  assert.ok(Math.abs(binaryGini(3, 7) - binaryGini(7, 3)) < 1e-12);

  // Bayesian smoothed entropy symmetry (previously broken by overwriting p before computing q)
  const labels = [1, 1, 1, -1, -1, -1, -1];
  const flipped = labels.map((y) => -y);
  const ix = labels.map((_, i) => i);
  const h1 = entropy(labels, ix);
  const h2 = entropy(flipped, ix);
  assert.ok(Math.abs(h1 - h2) < 1e-12, `Smoothed entropy asymmetry: ${h1} vs ${h2}`);
  assert.ok(h1 > 0 && h1 <= 1.0);
});

test('seeded training is 100% deterministic', () => {
  const ds = datasets.moons(100, 0.2, 11);
  const opts = { numTrees: 30, maxDepth: 5, numTries: 12, type: 1, seed: 12345 };

  const rf1 = new RandomForest();
  rf1.train(ds.data, ds.labels, opts);

  const rf2 = new RandomForest();
  rf2.train(ds.data, ds.labels, opts);

  assert.deepEqual(rf1.predict(ds.data), rf2.predict(ds.data));
  assert.equal(rf1.oobAccuracy, rf2.oobAccuracy);
  assert.deepEqual(rf1.featureImportances(), rf2.featureImportances());
});

test('options.numTries is forwarded to weak learner and affects hypothesis search', () => {
  let receivedNumTries = null;
  const ds = datasets.xor(40, 0.2, 5);
  const rf = new RandomForest();
  rf.train(ds.data, ds.labels, {
    numTrees: 3,
    maxDepth: 2,
    numTries: 37,
    seed: 9,
    trainFun: (data, labels, ix, options) => {
      receivedNumTries = options.numTries;
      return forestjs.decisionStumpTrain(data, labels, ix, options);
    },
    testFun: forestjs.decisionStumpTest
  });
  assert.equal(receivedNumTries, 37);
});

test('custom trainFun/testFun take precedence even when type is omitted (regression test)', () => {
  let customTrainCalls = 0;
  let customTestCalls = 0;
  const ds = datasets.original();

  const rf = new RandomForest();
  rf.train(ds.data, ds.labels, {
    numTrees: 5,
    maxDepth: 2,
    bootstrap: false,
    trainFun: () => {
      customTrainCalls++;
      return { thr: 0.5 };
    },
    testFun: (inst, model) => {
      customTestCalls++;
      return inst[0] < model.thr ? 1 : -1;
    }
  });

  assert.ok(customTrainCalls > 0, 'Expected custom trainFun to be invoked');
  assert.ok(customTestCalls > 0, 'Expected custom testFun to be invoked');
  const probs = rf.predict(ds.data);
  assert.equal(probs.length, ds.data.length);
});

test('2D oblique stumps handle both 2D and >2D datasets without NaN thresholds or hardcoded dims', () => {
  const rng = forestjs.createRng(99);
  const data = [];
  const labels = [];
  for (let i = 0; i < 120; i++) {
    const x = [];
    for (let d = 0; d < 5; d++) x.push((rng() - 0.5) * 4);
    // Decision depends on dimensions 2 and 4 (NOT 0 and 1!)
    const y = x[2] + x[4] >= 0 ? 1 : -1;
    data.push(x);
    labels.push(y);
  }

  const rf = new RandomForest();
  rf.train(data, labels, { numTrees: 60, maxDepth: 5, numTries: 15, type: 1, seed: 42 });

  const evalRes = rf.evaluate(data, labels);
  assert.ok(evalRes.accuracy > 0.85, `Expected >85% accuracy on 5D oblique task, got ${evalRes.accuracy}`);
  for (const p of rf.predict(data)) {
    assert.ok(Number.isFinite(p) && p >= 0 && p <= 1);
  }
});

test('handles 1D input, identical points, and single-class edge cases without hanging', () => {
  // 1D input with type: 1 (2D oblique falls back gracefully to 1D stump)
  const rf1d = new RandomForest();
  rf1d.train([[0], [1], [2], [10], [11], [12]], [-1, -1, -1, 1, 1, 1], {
    numTrees: 10,
    maxDepth: 3,
    type: 1,
    seed: 3
  });
  assert.ok(rf1d.predictOne([11]) > 0.5);
  assert.ok(rf1d.predictOne([0]) < 0.5);

  // Identical coordinates with conflicting labels (must not infinite-loop)
  const rfIdent = new RandomForest();
  rfIdent.train([[1, 1], [1, 1], [1, 1], [1, 1]], [1, -1, 1, -1], {
    numTrees: 5,
    maxDepth: 4,
    type: 0,
    seed: 1
  });
  assert.ok(Math.abs(rfIdent.predictOne([1, 1]) - 0.5) < 0.25);

  // Single class
  const rfSingle = new RandomForest();
  rfSingle.train([[0, 0], [1, 1], [2, 2]], [1, 1, 1], { numTrees: 5, maxDepth: 3, seed: 2 });
  assert.ok(rfSingle.predictOne([1, 1]) > 0.5);
});

test('learns non-linear benchmark datasets (Moons, Circles, XOR) with high accuracy and AUC', () => {
  const cases = [
    { name: 'moons', ds: datasets.moons(140, 0.16, 42), minAcc: 0.90 },
    { name: 'circles', ds: datasets.circles(140, 0.16, 42), minAcc: 0.90 },
    { name: 'xor', ds: datasets.xor(140, 0.35, 42), minAcc: 0.90 }
  ];

  for (const c of cases) {
    for (const criterion of ['entropy', 'gini']) {
      const rf = new RandomForest();
      rf.train(c.ds.data, c.ds.labels, {
        numTrees: 60,
        maxDepth: 6,
        numTries: 15,
        type: 1,
        criterion,
        seed: 77
      });
      const res = rf.evaluate(c.ds.data, c.ds.labels);
      assert.ok(
        res.accuracy >= c.minAcc,
        `${c.name} (${criterion}) accuracy too low: ${res.accuracy}`
      );
      assert.ok(res.auc >= 0.94, `${c.name} (${criterion}) AUC too low: ${res.auc}`);
      assert.ok(rf.oobAccuracy !== null && rf.oobAccuracy >= 0.80, `${c.name} OOB too low: ${rf.oobAccuracy}`);
    }
  }
});

test('feature importance assigns dominant weight to informative feature over pure noise', () => {
  const rng = forestjs.createRng(2026);
  const data = [];
  const labels = [];
  for (let i = 0; i < 160; i++) {
    const signal = (rng() - 0.5) * 6;
    const noise1 = (rng() - 0.5) * 6;
    const noise2 = (rng() - 0.5) * 6;
    data.push([noise1, signal, noise2]);
    labels.push(signal >= 0 ? 1 : -1);
  }

  const rf = new RandomForest();
  rf.train(data, labels, {
    numTrees: 80,
    maxDepth: 4,
    numTries: 15,
    type: 0,
    maxFeatures: 3,
    seed: 12
  });

  const imp = rf.featureImportances();
  const sum = imp.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1.0) < 1e-9, `Importances should sum to 1, got ${sum}`);
  assert.ok(imp[1] > 0.7, `Expected signal feature x1 importance > 0.7, got ${imp}`);
  assert.ok(imp[1] > imp[0] * 4 && imp[1] > imp[2] * 4);
});

test('trace() matches predictOne() and toJSON()/fromJSON() round-trips identically', () => {
  const ds = datasets.clusters(90, 0.4, 15);
  const rf = new RandomForest();
  rf.train(ds.data, ds.labels, { numTrees: 25, maxDepth: 5, type: 1, seed: 55 });

  // Trace consistency
  for (let i = 0; i < 10; i++) {
    const tree = rf.trees[i % rf.numTrees];
    const p = tree.predictOne(ds.data[i]);
    const tr = tree.trace(ds.data[i]);
    assert.equal(tr.prob, p);
    assert.ok(tr.path.length >= 1);
  }

  // Serialization round-trip
  const json = JSON.parse(JSON.stringify(rf.toJSON()));
  const restored = RandomForest.fromJSON(json);
  assert.equal(restored.numTrees, rf.numTrees);
  assert.deepEqual(restored.predict(ds.data), rf.predict(ds.data));
  assert.deepEqual(restored.featureImportances(), rf.featureImportances());
});

test('convergence curve and ROC/metrics produce valid diagnostics', () => {
  const trainDs = datasets.moons(120, 0.2, 10);
  const testDs = datasets.moons(80, 0.2, 20);
  const rf = new RandomForest();
  rf.train(trainDs.data, trainDs.labels, { numTrees: 40, maxDepth: 5, type: 1, seed: 8 });

  const curve = rf.getConvergenceCurve(trainDs.data, trainDs.labels, testDs.data, testDs.labels);
  assert.equal(curve.length, 40);
  assert.equal(curve[0].trees, 1);
  assert.equal(curve[39].trees, 40);
  assert.ok(curve[39].testAccuracy > 0.85);
  assert.ok(curve[39].oobError !== null && curve[39].oobError < 0.25);

  const votes = rf.predictTreeVotes(testDs.data[0]);
  assert.equal(votes.votes.length, 40);
  assert.equal(votes.positiveVotes + votes.negativeVotes, 40);
  assert.ok(Math.abs(votes.mean - rf.predictOne(testDs.data[0])) < 1e-12);

  const evalRes = metrics.evaluate(testDs.labels, rf.predict(testDs.data));
  assert.equal(
    evalRes.confusionMatrix.tp +
      evalRes.confusionMatrix.fp +
      evalRes.confusionMatrix.tn +
      evalRes.confusionMatrix.fn,
    testDs.labels.length
  );
  assert.ok(evalRes.rocCurve[0].fpr === 0 && evalRes.rocCurve[0].tpr === 0);
  const last = evalRes.rocCurve[evalRes.rocCurve.length - 1];
  assert.ok(last.fpr === 1 && last.tpr === 1);
});

test('supports binary {0, 1} labels alongside {-1, 1} labels across training, OOB, predictClass, and JSON round-trip', () => {
  const ds = datasets.moons(120, 0.2, 42);
  const zeroOneLabels = ds.labels.map((y) => (y === 1 ? 1 : 0));

  const rf = new RandomForest();
  rf.train(ds.data, zeroOneLabels, { numTrees: 40, maxDepth: 5, type: 1, seed: 13 });

  assert.ok(rf.oobAccuracy !== null && rf.oobAccuracy > 0.9, `Expected >90% OOB accuracy with 0/1 labels, got ${rf.oobAccuracy}`);
  const classes = rf.predictClass(ds.data);
  assert.ok(classes.every((c) => c === 0 || c === 1), 'Expected predictClass to preserve 0/1 label convention');
  const curve = rf.getConvergenceCurve(ds.data, zeroOneLabels);
  assert.ok(curve[39].trainAccuracy > 0.95);
  assert.ok(curve[39].oobAccuracy > 0.9);

  const tr = rf.trees[0].trace(ds.data[0]);
  assert.ok(tr.prediction === 0 || tr.prediction === 1);

  const restored = RandomForest.fromJSON(JSON.parse(JSON.stringify(rf.toJSON())));
  assert.deepEqual(restored.predictClass(ds.data), classes);
});

test('no implicit global variables leaked during training', () => {
  const before = new Set(Object.keys(globalThis));
  const ds = datasets.moons(60, 0.2, 1);
  const rf = new RandomForest();
  rf.train(ds.data, ds.labels, { numTrees: 10, maxDepth: 4, type: 0, seed: 1 });
  rf.train(ds.data, ds.labels, { numTrees: 10, maxDepth: 4, type: 1, seed: 2 });
  const after = Object.keys(globalThis).filter((k) => !before.has(k));
  assert.deepEqual(after, [], `Unexpected globals leaked: ${after.join(', ')}`);
});
