"""Bridge regression with objective MSE + alpha * sum(abs(w)**q)."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def prox(v, lam, q):
    """Minimize .5*(x-v)^2 + lam*abs(x)^q elementwise."""
    if q == 1:
        return np.sign(v) * np.maximum(abs(v) - lam, 0)
    if q == 2:
        return v / (1 + 2 * lam)
    if q != 0.5:
        raise ValueError("Choose q=0.5, 1 or 2")
    # For positive solutions t=sqrt(abs(x)) solves t^3 - |v|t + lam/2 = 0.
    # The larger root beats zero only above the threshold.
    mask = abs(v) > 1.5 * lam ** (2 / 3)
    a = abs(v[mask])
    angle = np.arccos(np.clip(-lam / 4 * (3 / a) ** 1.5, -1, 1)) / 3
    result = np.zeros_like(v, dtype=float)
    result[mask] = np.sign(v[mask]) * 4 * a / 3 * np.cos(angle) ** 2
    return result


class Bridge(RegressorMixin, BaseEstimator):
    """Fit standardized slopes with an unpenalized intercept and fixed step size."""

    def __init__(self, alpha=0.1, q=0.5, max_iter=20000, tol=1e-9):
        self.alpha = alpha
        self.q = q
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float, y_numeric=True)
        if self.alpha < 0 or self.max_iter < 1 or self.tol <= 0:
            raise ValueError("Expected alpha >= 0, max_iter >= 1 and tol > 0")
        x, target = X - X.mean(0), y - y.mean()
        scale = x.std(0)
        scale[scale == 0] = 1
        x /= scale
        gram = x.T @ x / len(x)
        rhs = x.T @ target / len(x)
        step = 0.49 / max(np.linalg.eigvalsh(gram)[-1], 1)
        w = np.zeros(x.shape[1])
        self.loss_ = [np.mean(target**2)]
        self.converged_ = False
        for iteration in range(1, self.max_iter + 1):
            self.n_iter_ = iteration
            w = prox(w - 2 * step * (gram @ w - rhs), step * self.alpha, self.q)
            loss = np.mean((x @ w - target) ** 2) + self.alpha * np.sum(
                abs(w) ** self.q
            )
            if not np.isfinite(loss) or loss > self.loss_[-1] + 1e-8:
                raise ArithmeticError(
                    f"Bridge objective increased or became nonfinite at step {self.n_iter_}"
                )
            self.loss_.append(loss)
            if abs(loss - self.loss_[-2]) <= self.tol:
                self.converged_ = True
                break
        self.coef_ = w / scale
        self.intercept_ = y.mean() - X.mean(0) @ self.coef_
        return self

    def predict(self, X):
        check_is_fitted(self, "coef_")
        return validate_data(self, X, reset=False) @ self.coef_ + self.intercept_
