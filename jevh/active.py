"""Active image selection for VH-CBM repro and Jev-twisted arms.

Budgets are in fully labeled images (all concepts for a selected image).
"""
import numpy as np


def jev_uncertainty(p):
    """Per-cell uncertainty 1 - |2p - 1| (high near 0.5)."""
    return 1.0 - np.abs(2.0 * p - 1.0)


def random_seed_images(n, n_seed, rng):
    """Random initial set of image indices (vhcbm_repro cold start)."""
    return rng.choice(n, size=min(n_seed, n), replace=False)


def cold_start_jev(z, p, n_seed, rng, pool_mult=5):
    """Jev-uncertainty pool + farthest-point sampling in embedding space.

    Score each image by mean cell uncertainty, take a large uncertain pool,
    then FPS until n_seed images are chosen.
    """
    n = len(z)
    score = jev_uncertainty(p).mean(axis=1)
    pool_size = min(n, max(n_seed * pool_mult, n_seed))
    pool = np.argsort(-score)[:pool_size]
    # Farthest-point sample among the uncertain pool.
    chosen = [int(pool[int(rng.randint(len(pool)))])]
    # Squared distances in CLIP space (z already L2-normalized: dist^2 = 2-2 cos).
    while len(chosen) < n_seed and len(chosen) < len(pool):
        c = z[chosen]
        rest = pool[[i for i in range(len(pool)) if int(pool[i]) not in set(chosen)]]
        # Max over candidates of min distance to the chosen set.
        dots = z[rest] @ c.T
        min_sim = dots.max(axis=1)  # higher sim = closer; pick farthest = lowest max sim
        chosen.append(int(rest[int(np.argmin(min_sim))]))
    return np.array(chosen, dtype=int)


def acquire_images(score_cells, labeled, n_add, pool_size, rng):
    """Pick n_add unlabeled images from a random pool using per-image cell scores.

    score_cells: (n, k) higher = more useful to label.
    labeled: set/array of already labeled image indices.
    For activeours-style pool, pool_size ≈ int(60/0.633) ≈ 94.
    """
    n = score_cells.shape[0]
    labeled = set(int(i) for i in labeled)
    unlabeled = np.array([i for i in range(n) if i not in labeled], dtype=int)
    if len(unlabeled) == 0:
        return np.array([], dtype=int)
    # Random candidate pool (VH-CBM spreads the round budget over ~94 images).
    pool_n = min(pool_size, len(unlabeled))
    pool = rng.choice(unlabeled, size=pool_n, replace=False)
    img_score = score_cells[pool].mean(axis=1)
    order = np.argsort(-img_score)
    return pool[order[: min(n_add, len(pool))]]


def score_repro(gp_var):
    """vhcbm_repro acquisition: GP latent variance only."""
    return gp_var


def score_jev(gp_var, p):
    """vhcbm_jev acquisition: GP variance × Jev uncertainty."""
    return gp_var * jev_uncertainty(p)
