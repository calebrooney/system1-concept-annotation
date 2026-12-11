"""Quick synthetic check for calib, matrix, and group loss (no model training).

Usage: python -m jevh.smoke_check
"""
import numpy as np
import torch

from jevh.calib import fit_apply_platt, fit_platt, logit, sigmoid
from jevh.loss import group_concept_loss, logits_to_probs
from jevh.matrix import build_targets, n_budget_cells, select_mask, uncertainty


def main():
    """Run a few assertions on tiny synthetic arrays."""
    rng = np.random.default_rng(0)
    n, k = 200, 5
    z_true = rng.normal(size=(n, k))
    gt = (z_true > 0).astype(bool)
    p = sigmoid(0.5 * z_true + 0.8)  # shifted soft scores

    m = np.zeros((n, k), dtype=bool)
    m[:40] = True
    a, b = fit_platt(logit(p[m[:, 0], 0]), gt[m[:, 0], 0].astype(float))
    assert np.isfinite(a) and np.isfinite(b), (a, b)

    soft, params = fit_apply_platt(p, m, gt.astype(float), min_n=10)
    assert soft.shape == p.shape and params[0] is not None

    u = uncertainty(np.array([0.5, 0.01, 0.99]))
    assert u[0] > u[1] and u[0] > u[2]

    t, w, info = build_targets(p, gt, "jevh_unc", budget_images=2, expert_mass=0.5, min_expert=5, seed=0)
    assert t.shape == (n, k) and w.shape == (n, k)
    assert info["n_cells"] == 2 * k

    mask = select_mask(p, gt, "jevh_unc", n_budget_cells(k, 2), seed=0)
    soft_mass, exp_mass = w[~mask].sum(), w[mask].sum()
    assert abs(exp_mass / (exp_mass + soft_mass) - 0.5) < 1e-6, (exp_mass, soft_mass)

    _, w0, _ = build_targets(p, gt, "jevh_no_upweight", budget_images=2, min_expert=5, seed=0)
    assert np.allclose(w0, 1.0)

    _, _, info1 = build_targets(p, gt, "jevh_no_calib", budget_images=2, min_expert=5, seed=0)
    assert info1["n_concepts_platt"] == 0

    # Group softmax: two exclusive groups covering all 5 dims (2 + 3).
    logits = torch.randn(32, 5)
    targets = torch.rand(32, 5)
    loss = group_concept_loss(logits, targets, groups=[(0, 2), (2, 5)])
    assert torch.isfinite(loss) and loss.ndim == 0

    # Exclusive group probs sum to 1 on Derma-style single group.
    der = logits_to_probs(torch.randn(8, 7).numpy(), "DermaMNIST")
    assert np.allclose(der.sum(1), 1.0, atol=1e-5)
    shapes = logits_to_probs(torch.randn(4, 42).numpy(), "Shapes3d")
    assert np.allclose(shapes[:, 0:10].sum(1), 1.0, atol=1e-5)

    print("smoke_check ok", info)


if __name__ == "__main__":
    main()
