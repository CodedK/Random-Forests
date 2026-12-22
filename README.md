# Random-Forests

JavaScript implementation of Random Forests (`lib/randomforest.js`) for binary classification, paired with an interactive 2D browser demo (`demo/index.html`).

## Overview

`forestjs` exposes `RandomForest` and `DecisionTree` for binary labels (`-1` and `1`).

```js
var rf = new forestjs.RandomForest();
rf.train(data, labels, {
  numTrees: 100,
  maxDepth: 4,
  numTries: 10,
  type: 0 // 0 = 1D axis-aligned stump, 1 = 2D linear stump
});

var prob = rf.predictOne(sample); // probability of label 1 in [0, 1]
var probs = rf.predict(samples);
```

Custom weak learners can also be passed via `options.trainFun` and `options.testFun`.

## Demo

Open `demo/index.html` in a browser to place 2D points and inspect the decision boundary interactively (uses jQuery UI and Andrej Karpathy's `notpygamejs` canvas helper).

## License

MIT. See [LICENSE](LICENSE).
