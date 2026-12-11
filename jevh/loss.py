"""Group-structured concept losses (softmax inside exclusive groups, BCE elsewhere)."""
import torch
import torch.nn.functional as F

# Mutually exclusive concept groups (start, end), same order as train_cbm.GROUPS.
GROUPS = {
    "Shapes3d": [(0, 10), (10, 20), (20, 30), (30, 38), (38, 42)],
    "DermaMNIST": [(0, 7)],
}


def valid_groups(groups, k):
    """Keep group slices that fit inside concept width k."""
    return [(a, b) for a, b in groups if 0 <= a < b <= k]


def covered(groups, k):
    """Boolean mask of concept indices that sit inside a group."""
    m = torch.zeros(k, dtype=torch.bool)
    for a, b in valid_groups(groups, k):
        m[a:b] = True
    return m


def group_concept_loss(logits, targets, weights=None, groups=()):
    """Mean concept loss: CE on softmax groups, BCE on remaining binary concepts.

    logits, targets: (batch, k). targets are soft probs in [0, 1].
    For a group [a:b], targets are renormalized to a distribution; CE is
    -sum_j t_j log softmax(logits)_j. Optional weights (batch, k) scale each term.
    """
    losses = []
    k = logits.shape[1]
    groups = valid_groups(groups, k)
    in_group = covered(groups, k).to(logits.device)

    for a, b in groups:
        log_p = F.log_softmax(logits[:, a:b], dim=1)
        t = targets[:, a:b].clamp_min(0)
        t = t / t.sum(dim=1, keepdim=True).clamp_min(1e-8)
        ce = -(t * log_p).sum(dim=1)  # (batch,)
        if weights is not None:
            w = weights[:, a:b].mean(dim=1)
            ce = ce * w
        losses.append(ce.mean())

    if (~in_group).any():
        idx = ~in_group
        bce = F.binary_cross_entropy_with_logits(
            logits[:, idx], targets[:, idx],
            weight=None if weights is None else weights[:, idx],
            reduction="mean",
        )
        losses.append(bce)

    if not losses:  # no groups and k==0 edge case
        return logits.sum() * 0
    return torch.stack(losses).mean() if len(losses) > 1 else losses[0]


def logits_to_probs(logits, name):
    """Convert concept logits to probabilities (softmax in groups, sigmoid elsewhere)."""
    if torch.is_tensor(logits):
        k = logits.shape[1]
        p = torch.sigmoid(logits)
        for a, b in valid_groups(GROUPS.get(name, []), k):
            p[:, a:b] = torch.softmax(logits[:, a:b], dim=1)
        return p
    import numpy as np
    z = np.asarray(logits, dtype=np.float64)
    k = z.shape[1]
    p = 1 / (1 + np.exp(-np.clip(z, -50, 50)))
    for a, b in valid_groups(GROUPS.get(name, []), k):
        x = z[:, a:b]
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x)
        p[:, a:b] = e / e.sum(axis=1, keepdims=True)
    return p
