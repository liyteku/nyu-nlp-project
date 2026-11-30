"""Binary maxent: explicit regularized loss/gradient, generic L-BFGS optimizer.

No sklearn classifier is used. Preprocessing learns only from fit inputs:
G1 smoothed IDF + L2 normalization; other features use train standard deviation
(without centering, preserving sparsity). AI is the positive class.
"""
from __future__ import annotations
import math
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import StandardScaler


def logistic_loss_gradient(theta, X, y, l2):
    """Mean negative log likelihood + l2/2 * squared weights (not intercept)."""
    w, b = theta[:-1], theta[-1]
    z = X @ w + b
    error = expit(z)-y
    loss = np.mean(np.logaddexp(0, z)-y*z) + 0.5*l2*np.dot(w, w)
    gradient = np.r_[np.asarray(X.T @ error).ravel()/len(y)+l2*w, error.mean()]
    return float(loss), gradient


class MaxEntDetector:
    def __init__(self, l2=0.01, max_iter=1000, tolerance=1e-8):
        if not math.isfinite(l2) or l2 < 0 or max_iter < 1 or tolerance <= 0:
            raise ValueError('Invalid optimization parameters')
        self.l2, self.max_iter, self.tolerance = l2, max_iter, tolerance

    @staticmethod
    def _check(rows):
        for row in rows:
            if any(not isinstance(k, str) or not math.isfinite(float(v)) for k, v in row.items()):
                raise ValueError('Features need string names and finite numeric values')
            if any(float(v) < 0 for k, v in row.items() if k.startswith('G1:')):
                raise ValueError('G1 counts must be nonnegative')

    def _transform(self, rows, fit=False):
        self._check(rows)
        if fit:
            self.vectorizer_ = DictVectorizer(sparse=True)
            X = self.vectorizer_.fit_transform(rows)
            self.ngram_columns_ = np.array([k.startswith('G1:') for k in self.vectorizer_.get_feature_names_out()])
            self.tfidf_ = TfidfTransformer()
            self.scaler_ = StandardScaler(with_mean=False)
        else:
            X = self.vectorizer_.transform(rows)
        parts = []
        for mask, transformer in [(self.ngram_columns_, self.tfidf_), (~self.ngram_columns_, self.scaler_)]:
            if mask.any():
                part = X[:, mask]
                parts.append(transformer.fit_transform(part) if fit else transformer.transform(part))
        return sparse.hstack(parts, format='csr') if parts else sparse.csr_matrix((len(rows), 0))

    def fit(self, feature_dicts, provenance):
        rows, labels = list(feature_dicts), list(provenance)
        if not rows or len(rows) != len(labels) or set(labels) != {'human', 'ai'}:
            raise ValueError('Fit requires aligned nonempty examples of both human and ai')
        self.__dict__.pop('theta_', None)
        X = self._transform(rows, fit=True)
        y = np.array([label == 'ai' for label in labels], dtype=float)
        result = minimize(logistic_loss_gradient, np.zeros(X.shape[1]+1), args=(X,y,self.l2),
                          jac=True, method='L-BFGS-B',
                          options={'maxiter': self.max_iter, 'ftol': self.tolerance, 'gtol': self.tolerance})
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f'Maxent did not converge: {result.message}')
        self.theta_ = result.x
        self.n_iter_, self.loss_ = int(result.nit), float(result.fun)
        return self

    def score(self, feature_dicts):
        if not hasattr(self, 'theta_'):
            raise RuntimeError('Fit the detector before scoring')
        rows = list(feature_dicts)
        if not rows:
            return []
        X = self._transform(rows)
        return expit(X @ self.theta_[:-1] + self.theta_[-1]).tolist()

    def predict(self, feature_dicts, threshold):
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('Threshold must be a probability in [0, 1]')
        return ['ai' if s >= threshold else 'human' for s in self.score(feature_dicts)]
