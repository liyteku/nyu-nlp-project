"""Our maxent (logistic regression) detector, written from scratch (owner: Levi).

One of the two components we build ourselves with course methods
(docs/research_plan.md, section 8). It is trained on the feature vectors
and provenance labels of the Block A training split only, and it is the
only component that ever reads provenance labels to learn from.

The model is binary maximum entropy, i.e. logistic regression:

    P(ai | x) = 1 / (1 + exp(-(w . x + b)))

trained by minimizing the mean log-loss plus (l2 / 2) * ||w||^2 (the bias
is not penalized) with L-BFGS, implemented here with numpy (two-loop
recursion and a backtracking line search). We do not use scikit-learn,
because the professor did not say whether it counts (HANDOVER.md,
section 3, item 6).

``score`` follows the convention of every detector in this project: a
higher score means "more likely AI-written". Thresholds are not fixed
here; the evaluation sets them on the dev split.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import sparse


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _log1pexp(z: np.ndarray) -> np.ndarray:
    """log(1 + exp(z)), stable for large |z|."""
    return np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))


class LogisticRegression:
    """L2-regularized logistic regression fitted with L-BFGS (from scratch)."""

    def __init__(self, l2: float = 1e-3, max_iter: int = 500, tol: float = 1e-6, memory: int = 10):
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.memory = memory

    def _objective(self, theta, X, y):
        w, b = theta[:-1], theta[-1]
        z = X @ w + b
        # mean log-loss: log(1 + exp(-z)) for y = 1, log(1 + exp(z)) for y = 0
        loss = np.mean(_log1pexp(np.where(y == 1, -z, z))) + 0.5 * self.l2 * float(w @ w)
        p = _sigmoid(z)
        r = (p - y) / len(y)
        grad_w = X.T @ r + self.l2 * w
        grad = np.append(np.asarray(grad_w).ravel(), r.sum())
        return loss, grad

    def fit(self, X, y: Sequence[int]) -> LogisticRegression:
        X = sparse.csr_matrix(X) if sparse.issparse(X) else np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        theta = np.zeros(X.shape[1] + 1)
        loss, grad = self._objective(theta, X, y)
        s_hist, y_hist = [], []
        self.n_iter_ = 0
        for it in range(self.max_iter):
            # two-loop recursion: direction = -H * grad
            q = grad.copy()
            alphas = []
            for s, yv in reversed(list(zip(s_hist, y_hist))):
                rho = 1.0 / float(yv @ s)
                a = rho * float(s @ q)
                alphas.append((a, rho, s, yv))
                q -= a * yv
            if y_hist:
                gamma = float(s_hist[-1] @ y_hist[-1]) / float(y_hist[-1] @ y_hist[-1])
                q *= gamma
            for a, rho, s, yv in reversed(alphas):
                bcoef = rho * float(yv @ q)
                q += s * (a - bcoef)
            direction = -q
            if float(direction @ grad) >= 0:  # not a descent direction: restart
                direction = -grad
                s_hist, y_hist = [], []
            step = 1.0
            while True:
                new_theta = theta + step * direction
                new_loss, new_grad = self._objective(new_theta, X, y)
                if new_loss <= loss + 1e-4 * step * float(grad @ direction) or step < 1e-10:
                    break
                step *= 0.5
            s, yv = new_theta - theta, new_grad - grad
            if float(s @ yv) > 1e-12:
                s_hist.append(s)
                y_hist.append(yv)
                if len(s_hist) > self.memory:
                    s_hist.pop(0)
                    y_hist.pop(0)
            converged = abs(loss - new_loss) < self.tol * max(1.0, abs(loss))
            theta, loss, grad = new_theta, new_loss, new_grad
            self.n_iter_ = it + 1
            if converged or np.max(np.abs(grad)) < self.tol:
                break
        self.coef_, self.intercept_ = theta[:-1], theta[-1]
        self.loss_ = loss
        return self

    def decision_function(self, X) -> np.ndarray:
        return np.asarray(X @ self.coef_ + self.intercept_).ravel()

    def predict_proba(self, X) -> np.ndarray:
        return _sigmoid(self.decision_function(X))


class FeatureMap:
    """Feature dicts to a sparse matrix, with the columns fixed at fit time."""

    def fit(self, feature_dicts: Sequence[dict]) -> FeatureMap:
        names = sorted({name for d in feature_dicts for name in d})
        self.index_ = {name: i for i, name in enumerate(names)}
        return self

    def transform(self, feature_dicts: Sequence[dict]) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for r, d in enumerate(feature_dicts):
            for name, value in d.items():
                c = self.index_.get(name)
                if c is not None and value:
                    rows.append(r)
                    cols.append(c)
                    vals.append(float(value))
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(feature_dicts), len(self.index_)))


class Standardizer:
    """Scale dense columns to mean 0 and standard deviation 1 (training statistics)."""

    def fit(self, X: np.ndarray) -> Standardizer:
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_


class MaxEntDetector:
    """Feature dicts in, P(ai) out. Dense features are standardized; the
    detector pipeline (scripts/our_detector.py) combines them with the
    TF-IDF n-gram matrix."""

    def __init__(self, l2: float = 1e-3, max_iter: int = 500):
        self.l2 = l2
        self.max_iter = max_iter

    def fit(self, feature_dicts: Sequence[dict], provenance: Sequence[str]) -> MaxEntDetector:
        """Train on feature dicts and their provenance labels ("human" or "ai")."""
        self.map_ = FeatureMap().fit(feature_dicts)
        X = self.map_.transform(feature_dicts).toarray()
        self.scaler_ = Standardizer().fit(X)
        y = [1 if p == "ai" else 0 for p in provenance]
        self.model_ = LogisticRegression(l2=self.l2, max_iter=self.max_iter).fit(self.scaler_.transform(X), y)
        return self

    def score(self, feature_dicts: Sequence[dict]) -> list[float]:
        """Probability that each text is AI-written."""
        X = self.scaler_.transform(self.map_.transform(feature_dicts).toarray())
        return self.model_.predict_proba(X).tolist()

    def predict(self, feature_dicts: Sequence[dict], threshold: float) -> list[str]:
        """Label each text "ai" if its score reaches ``threshold``, else "human"."""
        return ["ai" if s >= threshold else "human" for s in self.score(feature_dicts)]
