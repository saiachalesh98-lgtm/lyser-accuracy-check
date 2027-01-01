"""Pure NumPy/SciPy ML models (no compiled sklearn DLLs, works under Windows App Control).

Includes standardized Ridge, L2 Logistic Regression, and Random Fourier Feature (RBF kernel
approximation) variants for nonlinear return and direction modeling.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


class Standardizer:
    def fit(self, X: np.ndarray) -> 'Standardizer':
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-9] = 1.0
        return self

    def transform(self, X: np.ndarray, clip_z: float = 6.0) -> np.ndarray:
        return np.clip((X - self.mean_) / self.scale_, -clip_z, clip_z)


class RidgeModel:
    def __init__(self, alpha: float = 100.0, clip_z: float = 6.0):
        self.alpha = alpha
        self.clip_z = clip_z

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RidgeModel':
        self.scaler_ = Standardizer().fit(X)
        Z = self.scaler_.transform(X, self.clip_z)
        Zb = np.column_stack([np.ones(len(Z)), Z])
        reg = np.eye(Zb.shape[1]) * self.alpha
        reg[0, 0] = 0.0
        beta = np.linalg.solve(Zb.T @ Zb + reg, Zb.T @ y)
        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(X, self.clip_z)
        return self.intercept_ + Z @ self.coef_


class LogisticModel:
    def __init__(self, alpha: float = 1.0, clip_z: float = 6.0):
        self.alpha = alpha
        self.clip_z = clip_z

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticModel':
        self.scaler_ = Standardizer().fit(X)
        Z = np.column_stack([np.ones(len(X)), self.scaler_.transform(X, self.clip_z)])
        y = y.astype(float)
        reg = np.eye(Z.shape[1]) * self.alpha
        reg[0, 0] = 0.0

        def loss_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
            z = Z @ beta
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            loss = float(-np.mean(y * np.log(np.clip(p, 1e-12, 1)) +
                                  (1 - y) * np.log(np.clip(1 - p, 1e-12, 1))) +
                         0.5 * self.alpha / len(Z) * np.dot(beta, beta))
            grad = (Z.T @ (p - y)) / len(Z) + (self.alpha / len(Z)) * reg @ beta
            return loss, grad

        res = minimize(loss_grad, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B',
                       options={'maxiter': 300})
        self.beta_ = res.x
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Z = np.column_stack([np.ones(len(X)), self.scaler_.transform(X, self.clip_z)])
        return Z @ self.beta_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-np.clip(self.decision_function(X), -30, 30)))
        return np.column_stack([1.0 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class RFFRidgeModel:
    """Nonlinear RBF-kernel Ridge via Random Fourier Features."""

    def __init__(self, alpha: float = 300.0, n_features: int = 128, gamma: float = 0.03,
                 seed: int = 42):
        self.alpha = alpha
        self.n_features = n_features
        self.gamma = gamma
        self.seed = seed

    def _phi(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(X)
        return np.sqrt(2.0 / self.n_features) * np.cos(Z @ self.W_ + self.b_)

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RFFRidgeModel':
        rng = np.random.default_rng(self.seed)
        self.scaler_ = Standardizer().fit(X)
        p = X.shape[1]
        self.W_ = rng.normal(0.0, np.sqrt(2.0 * self.gamma), size=(p, self.n_features))
        self.b_ = rng.uniform(0.0, 2.0 * np.pi, size=self.n_features)
        P = self._phi(X)
        A = np.column_stack([np.ones(len(P)), P])
        reg = np.eye(A.shape[1]) * self.alpha
        reg[0, 0] = 0.0
        beta = np.linalg.solve(A.T @ A + reg, A.T @ y)
        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept_ + self._phi(X) @ self.coef_


class RFFLogisticModel:
    """Nonlinear RBF-kernel Logistic Regression via Random Fourier Features."""

    def __init__(self, alpha: float = 3.0, n_features: int = 128, gamma: float = 0.03,
                 seed: int = 42):
        self.alpha = alpha
        self.n_features = n_features
        self.gamma = gamma
        self.seed = seed

    def _phi(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(X)
        return np.sqrt(2.0 / self.n_features) * np.cos(Z @ self.W_ + self.b_)

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RFFLogisticModel':
        rng = np.random.default_rng(self.seed)
        self.scaler_ = Standardizer().fit(X)
        p = X.shape[1]
        self.W_ = rng.normal(0.0, np.sqrt(2.0 * self.gamma), size=(p, self.n_features))
        self.b_ = rng.uniform(0.0, 2.0 * np.pi, size=self.n_features)
        P = np.column_stack([np.ones(len(X)), self._phi(X)])
        y = y.astype(float)
        reg = np.eye(P.shape[1]) * self.alpha
        reg[0, 0] = 0.0

        def loss_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
            pr = 1.0 / (1.0 + np.exp(-np.clip(P @ beta, -30, 30)))
            loss = float(-np.mean(y * np.log(np.clip(pr, 1e-12, 1)) +
                                  (1 - y) * np.log(np.clip(1 - pr, 1e-12, 1))) +
                         0.5 * self.alpha / len(P) * np.dot(beta, beta))
            grad = (P.T @ (pr - y)) / len(P) + (self.alpha / len(P)) * reg @ beta
            return loss, grad

        res = minimize(loss_grad, np.zeros(P.shape[1]), jac=True, method='L-BFGS-B',
                       options={'maxiter': 300})
        self.beta_ = res.x
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        P = np.column_stack([np.ones(len(X)), self._phi(X)])
        pr = 1.0 / (1.0 + np.exp(-np.clip(P @ self.beta_, -30, 30)))
        return np.column_stack([1.0 - pr, pr])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pos = y_true == 1
    neg = ~pos
    tpr = float(np.mean(y_pred[pos] == 1)) if pos.any() else 0.0
    tnr = float(np.mean(y_pred[neg] == 0)) if neg.any() else 0.0
    return 0.5 * (tpr + tnr)


def permutation_importance_mae(model, X: np.ndarray, y: np.ndarray,
                               n_repeats: int = 3, seed: int = 42) -> np.ndarray:
    base = float(np.mean(np.abs(y - model.predict(X))))
    rng = np.random.default_rng(seed)
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            deltas.append(float(np.mean(np.abs(y - model.predict(Xp))) - base))
        out[j] = float(np.mean(deltas))
    return out
