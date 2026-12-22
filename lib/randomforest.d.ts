export type Label = 1 | -1 | 0;
export type SplitType = 0 | 1 | '1d' | '2d' | 'oblique';
export type ImpurityCriterion = 'entropy' | 'gini';

export interface WeakModel {
  kind?: 'axis1d' | 'oblique2d' | string;
  ri?: number;
  thr?: number;
  ri1?: number;
  ri2?: number;
  w1?: number;
  w2?: number;
  dotthr?: number;
  gain?: number;
  [key: string]: unknown;
}

export type WeakTrainFn = (
  data: number[][],
  labels: Label[],
  ix: number[],
  options?: Record<string, unknown>
) => WeakModel | null;

export type WeakTestFn = (inst: number[], model: WeakModel | null) => 1 | -1;

export interface TrainOptions {
  numTrees?: number;
  maxDepth?: number;
  numTries?: number;
  type?: SplitType;
  criterion?: ImpurityCriterion;
  bootstrap?: boolean;
  sampleRatio?: number;
  minSamplesSplit?: number;
  minSamplesLeaf?: number;
  maxFeatures?: number | null;
  alpha?: number;
  seed?: number | null;
  trainFun?: WeakTrainFn;
  testFun?: WeakTestFn;
}

export interface TreeNodeSnapshot {
  id: number;
  depth: number;
  n: number;
  pos: number;
  neg: number;
  prob: number;
  impurity: number;
  gain: number;
  isLeaf: boolean;
  rule: string | null;
  model: WeakModel | null;
  left: TreeNodeSnapshot | null;
  right: TreeNodeSnapshot | null;
}

export interface TraceResult {
  prob: number;
  prediction: Label;
  path: number[];
  steps: Array<{
    nodeId: number;
    depth: number;
    rule: string;
    branch: 'left' | 'right';
  }>;
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface EvaluationMetrics {
  accuracy: number;
  error: number;
  precision: number;
  recall: number;
  f1: number;
  logLoss: number;
  brierScore: number;
  auc: number;
  confusionMatrix: ConfusionMatrix;
  rocCurve: RocPoint[];
}

export interface ConvergencePoint {
  trees: number;
  trainAccuracy: number;
  trainError: number;
  oobAccuracy: number | null;
  oobError: number | null;
  testAccuracy: number | null;
  testError: number | null;
  logLoss: number;
}

export interface TreeVoteSummary {
  votes: number[];
  mean: number;
  std: number;
  positiveVotes: number;
  negativeVotes: number;
}

export interface Dataset {
  data: number[][];
  labels: Label[];
}

export class DecisionTree {
  root: TreeNodeSnapshot | null;
  maxDepth: number;
  depthReached: number;
  numNodes: number;
  numLeaves: number;
  numFeatures: number;
  featureImportance: number[];

  constructor(options?: TrainOptions);
  train(data: number[][], labels: Label[], options?: TrainOptions, sampleIndices?: number[]): void;
  predictOne(inst: number[]): number;
  predict(data: number[][]): number[];
  trace(inst: number[]): TraceResult;
  toTreeObject(): TreeNodeSnapshot | null;
  toJSON(): Record<string, unknown>;
  static fromJSON(json: Record<string, unknown>): DecisionTree;
}

export class RandomForest {
  trees: DecisionTree[];
  numTrees: number;
  numFeatures: number;
  oobPredictions: Array<number | null>;
  oobCoverage: number;
  oobAccuracy: number | null;
  oobError: number | null;
  trainTimeMs: number;

  constructor(options?: TrainOptions);
  train(data: number[][], labels: Label[], options?: TrainOptions): void;
  predictOne(inst: number[]): number;
  predict(data: number[][]): number[];
  predictClass(data: number[][], threshold?: number): Label[];
  predictTreeVotes(inst: number[]): TreeVoteSummary;
  featureImportances(): number[];
  evaluate(data: number[][], labels: Label[], threshold?: number): EvaluationMetrics;
  getConvergenceCurve(
    data: number[][],
    labels: Label[],
    testData?: number[][],
    testLabels?: Label[]
  ): ConvergencePoint[];
  getSummary(): Record<string, unknown>;
  toJSON(): Record<string, unknown>;
  static fromJSON(json: Record<string, unknown>): RandomForest;
}

export const metrics: {
  evaluate(labels: Label[], probs: number[], threshold?: number): EvaluationMetrics;
  rocCurve(labels: Label[], probs: number[]): { auc: number; points: RocPoint[] };
};

export const datasets: {
  original(): Dataset;
  moons(n?: number, noise?: number, seed?: number): Dataset;
  circles(n?: number, noise?: number, seed?: number): Dataset;
  xor(n?: number, noise?: number, seed?: number): Dataset;
  spirals(n?: number, noise?: number, seed?: number): Dataset;
  clusters(n?: number, noise?: number, seed?: number): Dataset;
  diagonal(n?: number, noise?: number, seed?: number): Dataset;
};

export function entropy(labels: Label[], ix: number[]): number;
export function binaryEntropy(pos: number, neg: number): number;
export function binaryGini(pos: number, neg: number): number;
export function createRng(seed?: number | null): () => number;
