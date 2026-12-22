# Random-Forests

A zero-dependency JavaScript Random Forest engine (`lib/randomforest.js`) for binary classification, paired with an interactive 2D browser lab (`demo/index.html`) and reproducible diagnostic plots. Works directly in Node.js (CommonJS) and the browser (`window.forestjs`) with TypeScript declarations included.

![Decision boundaries across Two Moons, Concentric Circles, XOR Quadrants, and Twin Spirals](assets/hero-boundaries.svg)

## What is inside

The library implements bagged ensembles of randomized decision trees with Bayesian-smoothed leaf probabilities, plus everything needed to inspect and benchmark models without pulling in external packages:

- Axis-aligned 1D stumps (`type: 0`), oblique 2D linear projections (`type: 1`), and custom weak learner hooks (`trainFun` / `testFun`)
- Bootstrap bagging with automatic out-of-bag (OOB) predictions, OOB accuracy, and cumulative convergence curves
- Weighted information gain (base-2 entropy) and Gini impurity criteria, plus `minSamplesSplit` and `minSamplesLeaf` stopping controls
- Seeded Mulberry32 PRNG (`options.seed`) for deterministic runs
- Mean Decrease in Impurity (MDI) feature importances, per-tree vote consensus, and `tree.trace(x)` root-to-leaf path inspection
- Built-in binary metrics (`accuracy`, `precision`, `recall`, `f1`, `logLoss`, `brierScore`, `confusionMatrix`, `rocCurve`, `auc`) and JSON serialization (`toJSON` / `fromJSON`)
- Interactive browser studio (`demo/index.html`) with live probability contours, uncertainty heatmaps, draggable points, live convergence and ROC charts, and a node-link tree inspector

## Training and prediction pipeline

```mermaid
flowchart LR
  D["Training data (N x D, labels in {0, 1} or {-1, 1})"] --> B["Bootstrap draw (with replacement)"]
  B -->|"In-bag sample (~63.2%)"| T["Train DecisionTree t"]
  B -->|"Out-of-bag (~36.8%)"| OOB["Accumulate OOB votes"]
  T --> S["At each node: test numTries random splits"]
  S --> G["Pick split maximizing weighted Entropy/Gini gain"]
  G --> L["Leaf probability P = (pos + alpha) / (pos + neg + 2*alpha)"]
  L --> E["Average across T trees -> predictOne(x) in [0, 1]"]
  OOB --> M["OOB accuracy & convergence curve"]
```

## Split geometry: 1D axis-aligned vs. 2D oblique

Standard axis-aligned trees partition space with vertical and horizontal cuts (`x_i < threshold`), which forces diagonal or curved boundaries into staircase approximations. Oblique 2D stumps project two features onto random unit vectors (`w1 * x_i + w2 * x_j < threshold`), cutting cleanly across angled margins at shallow depth.

![1D axis-aligned vs 2D oblique linear stump decision boundaries](assets/stump-comparison.svg)

On a diagonal margin at `maxDepth = 2` (80 trees, 15 hypotheses/node), 2D oblique splits raise held-out test accuracy from 89.4% to 96.4% and cut log-loss from 0.342 to 0.128. On Twin Spirals at `maxDepth = 4`, test accuracy rises from 93.9% to 96.7%.

## Bagging convergence and variance reduction

Averaging independent bootstrapped trees keeps bias roughly constant while reducing prediction variance. Because each tree leaves out roughly 36.8% of the training points, out-of-bag predictions track held-out generalization error without setting aside a separate validation fold.

![Ensemble convergence curves and 12-seed variance reduction](assets/oob-convergence.svg)

Across 12 seeds on noisy Twin Spirals (`sigma = 0.34`, `maxDepth = 7`), scaling from a single tree to 100 bagged trees drops mean held-out error from 21.0% to 12.3%, cuts standard deviation across seeds by more than 7x (2.81 pts to 0.37 pts), and reduces log-loss from 0.589 to 0.353.

## Decision tree anatomy and query tracing

Every trained tree exposes its full node hierarchy via `tree.toTreeObject()` and can trace any query vector from root to leaf via `tree.trace(x)`. Each leaf outputs a Jeffreys-smoothed probability `(pos + alpha) / (pos + neg + 2 * alpha)` so probabilities stay calibrated in `(0, 1)`.

![Decision tree anatomy and root-to-leaf trace path](assets/tree-anatomy.svg)

## Hyperparameter sensitivity and ROC diagnostics

Shallow trees underfit curved manifolds regardless of `numTries`. Deeper trees paired with moderate random hypothesis counts (`numTries` around 6 to 15) balance split quality and tree diversity. Pushing `numTries` very high makes trees more correlated with diminishing gains.

![Hyperparameter accuracy heatmap and ROC curve comparison](assets/hyperparameter-benchmark.svg)

| Configuration (Noisy Twin Spirals, n_test = 500) | Held-out Accuracy | ROC AUC |
| :--- | ---: | ---: |
| 2D Oblique, Gini (80 trees, depth 6) | 93.2% | 0.974 |
| 2D Oblique, Entropy (80 trees, depth 6) | 92.2% | 0.970 |
| 1D Axis-Aligned, Entropy (80 trees, depth 6) | 88.0% | 0.952 |
| Single 2D Tree (T = 1, depth 6) | 74.0% | 0.769 |

## Quick start

### Node.js

```js
const forestjs = require('./lib/randomforest.js');

const train = forestjs.datasets.moons(140, 0.25, 42);
const test = forestjs.datasets.moons(200, 0.25, 99);

const rf = new forestjs.RandomForest();
rf.train(train.data, train.labels, {
  numTrees: 100,
  maxDepth: 6,
  numTries: 15,
  type: 1,              // 0 = 1D axis-aligned, 1 = 2D oblique linear
  criterion: 'entropy', // 'entropy' or 'gini'
  bootstrap: true,
  minSamplesLeaf: 1,
  seed: 42
});

const probs = rf.predict(test.data);
const report = rf.evaluate(test.data, test.labels);
console.log({
  oobAccuracy: rf.oobAccuracy,
  testAccuracy: report.accuracy,
  auc: report.auc,
  importances: rf.featureImportances()
});

// Trace a single query through tree #0
const trace = rf.trees[0].trace(test.data[0]);
console.log(trace.steps, trace.prob);

// Serialize and reload
const restored = forestjs.RandomForest.fromJSON(rf.toJSON());
```

### Browser

Load `lib/randomforest.js` with a standard `<script>` tag to access the global `forestjs` namespace:

```html
<script src="lib/randomforest.js"></script>
<script>
  const rf = new forestjs.RandomForest();
  rf.train(data, labels, { numTrees: 80, maxDepth: 5, type: 1 });
  const p = rf.predictOne([0.4, -0.2]);
</script>
```

### Custom weak learners

Pass your own `trainFun` and `testFun` to override the built-in 1D and 2D stumps:

```js
rf.train(data, labels, {
  numTrees: 50,
  maxDepth: 4,
  trainFun(data, labels, ix, options) {
    // Return any model object learned from the subset ix
    return { dim: 0, threshold: 0.0 };
  },
  testFun(inst, model) {
    // Return 1 to route left, -1 to route right
    return inst[model.dim] < model.threshold ? 1 : -1;
  }
});
```

## Module architecture

```mermaid
flowchart TD
  F["forestjs (UMD export)"]
  F --> RF["RandomForest"]
  F --> DT["DecisionTree"]
  F --> MET["metrics (evaluate, rocCurve)"]
  F --> DS["datasets (7 synthetic 2D benchmarks)"]
  RF -->|"trains T bagged instances"| DT
  RF -->|"OOB & convergence"| CONV["getConvergenceCurve / predictTreeVotes"]
  RF -->|"MDI aggregation"| IMP["featureImportances"]
  RF -->|"persistence"| SER["toJSON / fromJSON"]
  DT --> W1["decisionStumpTrain / Test (1D axis)"]
  DT --> W2["decision2DStumpTrain / Test (2D oblique)"]
  DT --> WC["Custom trainFun / testFun"]
  DT --> TR["trace / toTreeObject"]
```

## Interactive browser lab

Open [demo/index.html](demo/index.html) directly in a browser, or run a local server:

```bash
npm run demo
```

Inside the lab you can click to add points, hold `Shift` + click for the opposite class, drag existing points to watch the boundary update in real time, right-click to delete points, switch between Soft Probability, Hard Boundary, Uncertainty (Shannon entropy), and Single Tree views, overlay split hyperplanes, inspect live OOB convergence and ROC charts, and hover anywhere on the canvas to trace the active decision path through any tree in the forest.

## Scripts and tests

```bash
npm test                 # Run unit & regression tests (node --test)
npm run generate:assets  # Regenerate all 5 SVG figures in assets/
npm run demo             # Serve demo/index.html on http://127.0.0.1:4173
```

## Repository layout

```text
Random-Forests/
  assets/               Deterministic SVG diagrams and benchmark plots
  demo/                 Zero-dependency interactive 2D Random Forest lab
  lib/                  Core UMD engine (randomforest.js) and TypeScript types
  scripts/              SVG asset generator and static demo server
  test/                 Unit and regression test suite (node:test)
```

## Notable fixes from the original 2017 codebase

- Fixed leaf probability normalization (`(pos + alpha) / (pos + neg + 2 * alpha)`), which previously omitted `leafPositives` from the denominator and returned values above `1.0`.
- Fixed Bayesian `entropy()` overwriting `p` before computing `q` and leaking `q` as an implicit global.
- Replaced unweighted `H - LH - RH` split scoring with proper sample-weighted information gain and added Gini impurity support.
- Fixed 2D oblique threshold sampling indexing `dots` with global data indices instead of local subset indices, and stored selected feature pairs (`ri1`, `ri2`) on split models so 2D stumps work on higher-dimensional inputs.
- Forwarded `options` into weak learners so `numTries` actually takes effect, and gave custom `trainFun` / `testFun` precedence over the default `type: 0`.
- Replaced vendored 2012 jQuery UI / `notpygamejs` demo files with a standalone modern Canvas + SVG interactive lab.

## Attribution and license

Originally inspired by Andrej Karpathy's `forestjs` concept, expanded and maintained under the MIT License. See [LICENSE](LICENSE).
