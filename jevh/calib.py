"""Per-concept temperature and Platt scaling fit on expert-labeled cells only."""
import numpy as np
from scipy.optimize import minimize


def logit(p, eps=1e-6):
    """Stable logit of probabilities in (0, 1)."""
    p = np.clip(p, eps, 1 - eps)
    return np.log(p) - np.log(1 - p)


def sigmoid(z):
    """Numerically stable sigmoid."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out


def _nll(z, y, ab):
    """Mean binary NLL of sigmoid(a * z + b)."""
    a, b = ab
    p = np.clip(sigmoid(a * z + b), 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_platt(z, y):
    """Return (a, b) for sigmoid(a * z + b) fit by NLL on 1d logits z and labels y."""
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if y.min() == y.max():  # one class only: leave probs unchanged
        return 1.0, 0.0
    res = minimize(lambda ab: _nll(z, y, ab), x0=np.array([1.0, 0.0]), method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def fit_temperature(z, y):
    """Return temperature T > 0 for sigmoid(z / T) fit by NLL."""
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if y.min() == y.max():
        return 1.0

    def nll(t):
        T = float(np.exp(t[0]))  # unconstrained -> positive
        p = np.clip(sigmoid(z / T), 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    res = minimize(nll, x0=np.array([0.0]), method="L-BFGS-B")
    return float(np.exp(res.x[0]))


def fit_apply_platt(p, expert_mask, y, min_n=20):
    """Fit Platt per concept on expert cells; apply to soft cells only.

    p, expert_mask, y: arrays shaped (n, k). Returns calibrated soft copy of p
    (expert cells are left as the original soft values here; the caller overwrites
    them with hard labels). Concepts with fewer than min_n expert cells are skipped.
    """
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out = p.copy()
    params = {}
    for j in range(p.shape[1]):
        m = expert_mask[:, j]
        if m.sum() < min_n:
            params[j] = None
            continue
        a, b = fit_platt(logit(p[m, j]), y[m, j])
        params[j] = (a, b)
        soft = ~m
        out[soft, j] = sigmoid(a * logit(p[soft, j]) + b)
    return out, params


def fit_apply_temperature(p, expert_mask, y, min_n=20):
    """Like fit_apply_platt but with one temperature per concept."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out = p.copy()
    params = {}
    for j in range(p.shape[1]):
        m = expert_mask[:, j]
        if m.sum() < min_n:
            params[j] = None
            continue
        T = fit_temperature(logit(p[m, j]), y[m, j])
        params[j] = T
        soft = ~m
        out[soft, j] = sigmoid(logit(p[soft, j]) / T)
    return out, params
