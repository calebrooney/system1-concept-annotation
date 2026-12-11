"""Build JevH concept training matrices: uncertainty edit, Platt, upweight."""
import numpy as np

from jevh.calib import fit_apply_platt

# Methods that spend an expert budget on train concept cells.
JEVH_METHODS = (
    "jevh_unc",          # raw uncertainty select + Platt + expert mass 50%
    "jevh_no_calib",     # same select, skip Platt
    "jevh_no_upweight",  # same select + Platt, cell weights all 1
    "jevh_random",       # random cells + Platt + expert mass 50%
    "jevh_oracle_error", # edit true Jev mistakes (+ fill) + Platt + mass 50%
)


def uncertainty(p):
    """Per-cell uncertainty 1 - |2p - 1| (highest near 0.5)."""
    return 1.0 - np.abs(2.0 * np.asarray(p, dtype=np.float64) - 1.0)


def n_budget_cells(n_concepts, budget_images):
    """Convert image-equivalent budget to number of concept cells."""
    return int(budget_images) * int(n_concepts)


def select_mask(p, gt, method, n_cells, seed=0):
    """Boolean (n, k) mask of cells to overwrite with oracle labels."""
    p = np.asarray(p, dtype=np.float64)
    gt = np.asarray(gt, dtype=bool)
    n, k = p.shape
    total = n * k
    n_cells = min(int(n_cells), total)
    rng = np.random.default_rng(seed)
    flat = np.arange(total)

    if method == "jevh_random":
        pick = rng.choice(flat, size=n_cells, replace=False)
    elif method == "jevh_oracle_error":
        wrong = ((p >= 0.5) != gt).ravel()
        # Prefer wrong cells with highest confidence in the wrong call; fill with uncertainty.
        conf = np.maximum(p, 1 - p).ravel()
        score = np.where(wrong, conf + 1.0, uncertainty(p).ravel())  # wrong first
        pick = np.argpartition(-score, n_cells - 1)[:n_cells]
    else:  # jevh_unc, jevh_no_calib, jevh_no_upweight
        u = uncertainty(p).ravel()
        # Stable tie-break with a tiny random jitter so seeds differ slightly when needed.
        u = u + rng.random(total) * 1e-12
        pick = np.argpartition(-u, n_cells - 1)[:n_cells]

    mask = np.zeros(total, dtype=bool)
    mask[pick] = True
    return mask.reshape(n, k)


def expert_weights(mask, expert_mass=0.5):
    """Per-cell loss weights: soft=1, expert=λ with expert share = expert_mass of total mass."""
    mask = np.asarray(mask, dtype=bool)
    w = np.ones(mask.shape, dtype=np.float64)
    n_exp = int(mask.sum())
    n_soft = int((~mask).sum())
    if n_exp == 0 or expert_mass <= 0:
        return w
    if expert_mass >= 1:
        w[mask] = 1e6
        return w
    # expert_mass = λ n_exp / (λ n_exp + n_soft)  =>  λ = expert_mass * n_soft / ((1 - expert_mass) * n_exp)
    lam = expert_mass * n_soft / ((1.0 - expert_mass) * n_exp)
    w[mask] = lam
    return w


def build_targets(p, gt, method, budget_images=340, expert_mass=0.5, min_expert=20, seed=0):
    """Return (targets, weights, info) for stage-1 concept training.

    targets: float (n, k) soft/hard mix
    weights: float (n, k) BCE weights
    info: dict with deferral stats and counts
    """
    if method not in JEVH_METHODS:
        raise ValueError(f"unknown jevh method {method!r}; choose from {JEVH_METHODS}")
    p = np.asarray(p, dtype=np.float64)
    gt = np.asarray(gt, dtype=bool)
    n_cells = n_budget_cells(p.shape[1], budget_images)
    mask = select_mask(p, gt, method, n_cells, seed=seed)

    soft = p.copy()
    if method != "jevh_no_calib":
        soft, platt_params = fit_apply_platt(p, mask, gt.astype(np.float64), min_n=min_expert)
        n_platt = sum(v is not None for v in platt_params.values())
    else:
        platt_params, n_platt = {}, 0

    targets = soft.copy()
    targets[mask] = gt[mask].astype(np.float64)

    mass = 0.0 if method == "jevh_no_upweight" else expert_mass
    if method == "jevh_no_upweight":
        weights = np.ones_like(targets)
        lam = 1.0
    else:
        weights = expert_weights(mask, expert_mass=mass)
        lam = float(weights[mask].mean()) if mask.any() else 1.0

    info = dict(
        method=method,
        budget_images=budget_images,
        n_cells=int(mask.sum()),
        n_images=int(p.shape[0]),
        n_concepts=int(p.shape[1]),
        deferral_rate=float(mask.sum()) / float(p.size),
        expert_mass=mass,
        lambda_expert=lam,
        n_concepts_platt=n_platt,
        seed=seed,
    )
    return targets.astype(np.float32), weights.astype(np.float32), info
