# Random-Forests

A small JavaScript Random Forest implementation (`lib/randomforest.js`) for binary classification, along with a 2D canvas demo (`demo/index.html`).

## Usage

`forestjs` exposes `RandomForest` and `DecisionTree` for binary labels (`-1` and `1`):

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

You can also plug in your own weak learners through `options.trainFun` and `options.testFun`.

## Browser demo

Open `demo/index.html` in a browser to drop 2D points onto a canvas and watch the decision boundary update live. It uses jQuery UI and Andrej Karpathy's `notpygamejs` canvas helper.

## License

MIT. See [LICENSE](LICENSE).
