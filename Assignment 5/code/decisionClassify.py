"""AIL 7024 Assignment 5, Q4: decision tree from scratch for credit-card fraud detection.

Usage:
    python decisionClassify.py --split gini --dataset /path/to/data.csv
    python decisionClassify.py --split infoGain --dataset /path/to/data.csv

Pipeline
  1. Load CSV (pandas is used ONLY for reading the file), target column 'is_fraud' -> {0, 1}.
  2. Clean: drop ID-like columns (string columns that are almost all unique), fill missing numeric values with the
     train median and missing categorical values with the train mode / 'MISSING'.
  3. Stratified 80:20 train/test split (fixed seed).  The split is made BEFORE balancing so that the test set keeps the
     real (imbalanced) class distribution and no duplicated row leaks into it.
  4. Class imbalance: random oversampling of the minority class in the TRAIN set only, up to a 1:1 ratio.
  5. Decision tree (numpy only):
       numeric feature     -> binary split  x <= thr, thr = mid-point between consecutive distinct sorted values
                              (at most MAX_THR evenly spaced candidates per node/feature), best impurity decrease wins
       categorical feature -> multiway split, one child per category value
       impurity            -> Gini impurity or entropy (Information Gain), chosen by --split
  6. Report accuracy, precision, recall, F1 (fraud = positive class) on the untouched test set.
"""
import argparse
import sys

import numpy as np
import pandas as pd

SEED = 7024
MAX_DEPTH = 12
MIN_SAMPLES_SPLIT = 20
MIN_GAIN = 1e-7
MAX_THR = 64          # max candidate thresholds per numeric feature per node (speed)
TARGET = "is_fraud"


# --------------------------------------------------------------------------- impurity
def impurity(n1, n, criterion):
    """Impurity of a node with n samples of which n1 are positive (vectorised)."""
    n = np.maximum(n, 1)
    p = n1 / n
    if criterion == "gini":
        return 2.0 * p * (1.0 - p)                       # 1 - p^2 - (1-p)^2
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(np.where(p > 0, p * np.log2(p), 0.0) + np.where(p < 1, (1 - p) * np.log2(1 - p), 0.0))
    return h


# --------------------------------------------------------------------------- tree
class Node:
    __slots__ = ("pred", "feat", "kind", "thr", "children", "left", "right", "default")

    def __init__(self, pred):
        self.pred, self.feat, self.kind = pred, None, None
        self.thr = self.children = self.left = self.right = None
        self.default = pred


class DecisionTree:
    def __init__(self, criterion="gini", max_depth=MAX_DEPTH, min_samples_split=MIN_SAMPLES_SPLIT):
        self.criterion, self.max_depth, self.min_split = criterion, max_depth, min_samples_split

    def fit(self, Xn, Xc, y):
        """Xn: float matrix of numeric features, Xc: int matrix of category codes, y: 0/1 array."""
        self.Xn, self.Xc, self.y = Xn, Xc, y
        self.n_cat = [int(Xc[:, j].max()) + 1 if Xc.shape[1] else 0 for j in range(Xc.shape[1])]
        self.root = self._build(np.arange(len(y)), 0)
        del self.Xn, self.Xc, self.y
        return self

    def _best_numeric(self, idx, j, parent_imp):
        v = self.Xn[idx, j]
        order = np.argsort(v, kind="mergesort")
        vs, ys = v[order], self.y[idx][order]
        n = len(vs)
        valid = np.where(vs[1:] > vs[:-1])[0]                  # split between position i and i+1
        if len(valid) == 0:
            return None
        if len(valid) > MAX_THR:
            valid = valid[np.linspace(0, len(valid) - 1, MAX_THR).round().astype(int)]
        c1 = np.cumsum(ys)
        nl = valid + 1
        l1 = c1[valid]
        r1, nr = c1[-1] - l1, n - nl
        w = (nl * impurity(l1, nl, self.criterion) + nr * impurity(r1, nr, self.criterion)) / n
        k = int(np.argmin(w))
        gain = parent_imp - w[k]
        thr = 0.5 * (vs[valid[k]] + vs[valid[k] + 1])
        return gain, thr

    def _best_categorical(self, idx, j, parent_imp):
        codes, ys = self.Xc[idx, j], self.y[idx]
        K = self.n_cat[j]
        cnt = np.bincount(codes, minlength=K).astype(float)
        pos = np.bincount(codes, weights=ys, minlength=K)
        if (cnt > 0).sum() < 2:
            return None
        w = (cnt * impurity(pos, cnt, self.criterion)).sum() / len(idx)
        return parent_imp - w

    def _build(self, idx, depth):
        ys = self.y[idx]
        n1 = ys.sum()
        node = Node(int(2 * n1 >= len(idx)))
        if depth >= self.max_depth or len(idx) < self.min_split or n1 == 0 or n1 == len(idx):
            return node
        parent_imp = float(impurity(np.array(n1, float), np.array(len(idx), float), self.criterion))
        best = (MIN_GAIN, None, None, None)                    # gain, kind, feature, thr
        for j in range(self.Xn.shape[1]):
            r = self._best_numeric(idx, j, parent_imp)
            if r and r[0] > best[0]:
                best = (r[0], "num", j, r[1])
        for j in range(self.Xc.shape[1]):
            g = self._best_categorical(idx, j, parent_imp)
            if g is not None and g > best[0]:
                best = (g, "cat", j, None)
        if best[1] is None:
            return node
        _, node.kind, node.feat, node.thr = best
        if node.kind == "num":
            m = self.Xn[idx, node.feat] <= node.thr
            node.left = self._build(idx[m], depth + 1)
            node.right = self._build(idx[~m], depth + 1)
        else:
            codes = self.Xc[idx, node.feat]
            node.children = {int(c): self._build(idx[codes == c], depth + 1) for c in np.unique(codes)}
        return node

    def predict(self, Xn, Xc):
        out = np.zeros(len(Xn), dtype=int)
        self._predict(self.root, np.arange(len(Xn)), Xn, Xc, out)
        return out

    def _predict(self, node, idx, Xn, Xc, out):
        if len(idx) == 0:
            return
        if node.kind is None:
            out[idx] = node.pred
        elif node.kind == "num":
            m = Xn[idx, node.feat] <= node.thr
            self._predict(node.left, idx[m], Xn, Xc, out)
            self._predict(node.right, idx[~m], Xn, Xc, out)
        else:
            codes = Xc[idx, node.feat]
            handled = np.zeros(len(idx), bool)
            for c, ch in node.children.items():
                m = codes == c
                handled |= m
                self._predict(ch, idx[m], Xn, Xc, out)
            out[idx[~handled]] = node.default                  # unseen category -> majority class of this node

    def depth_and_leaves(self):
        def rec(nd):
            if nd.kind is None:
                return 0, 1
            kids = [nd.left, nd.right] if nd.kind == "num" else list(nd.children.values())
            r = [rec(k) for k in kids]
            return 1 + max(d for d, _ in r), sum(l for _, l in r)
        return rec(self.root)


# --------------------------------------------------------------------------- data
def to_binary(col):
    if col.dtype == bool:
        return col.astype(int).values
    if col.dtype == object:
        m = {"true": 1, "yes": 1, "1": 1, "fraud": 1, "y": 1, "false": 0, "no": 0, "0": 0, "n": 0}
        return col.astype(str).str.strip().str.lower().map(m).astype(int).values
    return (col.values > 0).astype(int)


def stratified_split(y, frac, rng):
    tr, te = [], []
    for c in (0, 1):
        ids = rng.permutation(np.where(y == c)[0])
        k = int(round(frac * len(ids)))
        tr.append(ids[:k]); te.append(ids[k:])
    return rng.permutation(np.concatenate(tr)), rng.permutation(np.concatenate(te))


def prepare(df):
    y = to_binary(df[TARGET])
    X = df.drop(columns=[TARGET])
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and X[c].dtype != bool]
    cat_cols = [c for c in X.columns if c not in num_cols]
    dropped = [c for c in cat_cols if X[c].nunique() > 0.5 * len(X)]      # id-like strings (transaction id, card no...)
    cat_cols = [c for c in cat_cols if c not in dropped]
    return X, y, num_cols, cat_cols, dropped


def metrics(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return acc, prec, rec, f1, (tn, fp, fn, tp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["gini", "infoGain"])
    ap.add_argument("--dataset", "--datset", dest="dataset", required=True)
    ap.add_argument("--max_depth", type=int, default=MAX_DEPTH)
    a = ap.parse_args()
    crit = "gini" if a.split == "gini" else "entropy"

    df = pd.read_csv(a.dataset)
    X, y, num_cols, cat_cols, dropped = prepare(df)
    rng = np.random.default_rng(SEED)
    tr, te = stratified_split(y, 0.8, rng)

    # --- preprocessing fitted on TRAIN only
    Xn = np.zeros((len(X), len(num_cols)))
    for j, c in enumerate(num_cols):
        col = X[c].astype(float).values
        med = np.nanmedian(col[tr])
        Xn[:, j] = np.where(np.isnan(col), med, col)
    Xc = np.zeros((len(X), len(cat_cols)), dtype=int)
    for j, c in enumerate(cat_cols):
        col = X[c].astype(str).fillna("MISSING")
        cats = {v: i for i, v in enumerate(sorted(set(col.values[tr])))}
        Xc[:, j] = [cats.get(v, -1) for v in col.values]       # -1 = category never seen in train
    # unseen test categories get a dedicated code (never matches a child -> falls back to node majority)
    Xc_tr, Xc_te = Xc[tr], Xc[te]
    Xc_tr = np.where(Xc_tr < 0, 0, Xc_tr)

    # --- class imbalance: oversample minority in TRAIN only
    ytr = y[tr]
    n0, n1 = int((ytr == 0).sum()), int((ytr == 1).sum())
    print(f"rows {len(df)}  numeric {len(num_cols)}  categorical {len(cat_cols)}  dropped id-like {dropped}")
    print(f"train class counts before balancing: legit={n0} fraud={n1}  (fraud rate {n1 / (n0 + n1):.4%})")
    minority = 1 if n1 < n0 else 0
    mi = np.where(ytr == minority)[0]
    extra = rng.choice(mi, size=abs(n0 - n1), replace=True)
    sel = np.concatenate([np.arange(len(ytr)), extra])
    Xn_b, Xc_b, y_b = Xn[tr][sel], Xc_tr[sel], ytr[sel]
    print(f"train size after oversampling: {len(y_b)} (balanced 1:1)")

    tree = DecisionTree(crit, max_depth=a.max_depth).fit(Xn_b, Xc_b, y_b)
    d, l = tree.depth_and_leaves()
    pred = tree.predict(Xn[te], Xc_te)
    acc, prec, rec, f1, (tn, fp, fn, tp) = metrics(y[te], pred)
    print(f"\nsplit criterion: {a.split}   tree depth {d}, leaves {l}")
    print(f"test set: {len(te)} rows ({int(y[te].sum())} fraud)   confusion [tn fp fn tp] = [{tn} {fp} {fn} {tp}]")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")


if __name__ == "__main__":
    main()
