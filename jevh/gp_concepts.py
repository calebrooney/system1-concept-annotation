"""Sparse per-concept SVGPs on frozen CLIP embeddings (Debole-style Bernoulli SVGP).

Expert cells use hard oracle labels. High-conf FullJev cells can be added as hard
pseudo labels (train-only). Inducing points come from MiniBatchKMeans.
"""
import numpy as np
import torch
import gpytorch
from sklearn.cluster import MiniBatchKMeans

# Defaults matching debryu/vhcbm OMCours / SVGP.
N_INDUCING = 40
LENGTHSCALE = 1.41
OUTPUTSCALE = 1.0
LR = 1e-2
EPS = 1e-4


class _SVGP(gpytorch.models.ApproximateGP):
    """One RBF ApproximateGP with constant mean."""

    def __init__(self, inducing_points):
        dist = gpytorch.variational.CholeskyVariationalDistribution(inducing_points.size(0))
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, dist, learn_inducing_locations=True,
        )
        super().__init__(strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
        self.covar_module.base_kernel.initialize(lengthscale=LENGTHSCALE)
        self.covar_module.initialize(outputscale=OUTPUTSCALE)

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def standardize_l2(z, mean=None, std=None):
    """Column-standardize then L2-normalize rows (VH-CBM embedding prep)."""
    if mean is None:
        mean = z.mean(0, keepdim=True)
        std = z.std(0, keepdim=True).clamp_min(1e-8)
    z = (z - mean) / std
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return z, mean, std


def inducing_from_train(z_train, n=N_INDUCING, seed=0):
    """MiniBatchKMeans centers on train embeddings as inducing points."""
    km = MiniBatchKMeans(n_clusters=min(n, len(z_train)), batch_size=1024, n_init=1, random_state=seed)
    km.fit(z_train.cpu().numpy())
    return torch.tensor(km.cluster_centers_, dtype=z_train.dtype)


def _pseudo_mask(p, tau=0.95):
    """High-confidence FullJev cells: max(p, 1-p) >= tau."""
    return np.maximum(p, 1.0 - p) >= tau


def fit_concept_gps(z, expert_mask, gt, p_jev=None, use_pseudo=False, tau=0.95,
                    max_pseudo=1000, n_iters=8000, device="cpu", seed=0, verbose=True):
    """Fit one Bernoulli SVGP per concept.

    z: (n, d) train embeddings (already standardized).
    expert_mask: (n, k) bool, True where oracle GT is observed.
    gt: (n, k) bool ground truth.
    p_jev: (n, k) FullJev probs; used for pseudo when use_pseudo.
    max_pseudo: cap on high-conf Jev cells per concept (keeps ELBO tractable).
    Returns list of (model, likelihood) and inducing tensor.
    """
    n, k = gt.shape
    z = z.to(device)
    inducing = inducing_from_train(z, seed=seed).to(device)
    models = []
    for j in range(k):
        # Observation rows: expert cells, plus capped high-conf Jev pseudo if enabled.
        keep = expert_mask[:, j].copy()
        y = gt[:, j].astype(np.float64)
        if use_pseudo and p_jev is not None:
            pseudo = _pseudo_mask(p_jev[:, j], tau=tau) & ~expert_mask[:, j]
            cand = np.where(pseudo)[0]
            if len(cand) > max_pseudo:
                pick = np.random.RandomState(seed + j).choice(cand, size=max_pseudo, replace=False)
                pseudo = np.zeros(n, dtype=bool)
                pseudo[pick] = True
            keep = keep | pseudo
            y = np.where(pseudo, (p_jev[:, j] >= 0.5).astype(np.float64), y)
        idx = np.where(keep)[0]
        if len(idx) == 0:
            # Fallback: one random train point so the GP can still instantiate.
            idx = np.array([int(np.random.RandomState(seed + j).randint(n))])
            y_obs = torch.tensor([float(gt[idx[0], j])], device=device)
        else:
            y_obs = torch.tensor(y[idx], dtype=torch.float32, device=device)
        x_obs = z[idx]

        torch.manual_seed(seed + j)
        model = _SVGP(inducing.clone()).to(device)
        likelihood = gpytorch.likelihoods.BernoulliLikelihood().to(device)
        model.train()
        likelihood.train()
        mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=len(idx))
        opt = torch.optim.Adam(list(model.parameters()) + list(likelihood.parameters()), lr=LR)
        for i in range(n_iters):
            opt.zero_grad()
            loss = -mll(model(x_obs), y_obs)
            loss.backward()
            opt.step()
            if verbose and (i + 1) % 1000 == 0:
                print(f"  concept {j + 1}/{k} iter {i + 1}/{n_iters} loss={loss.item():.3f}", flush=True)
        model.eval()
        likelihood.eval()
        models.append((model, likelihood))
        if verbose:
            print(f"  concept {j + 1}/{k} done n_obs={len(idx)}", flush=True)
    return models, inducing


@torch.no_grad()
def predict_concepts(models, z, device="cpu", batch_size=2048):
    """Return concept logits (logit of predictive probs) and latent variances, shape (n, k)."""
    z = z.to(device)
    n = len(z)
    k = len(models)
    logits = torch.zeros(n, k)
    var = torch.zeros(n, k)
    for j, (model, likelihood) in enumerate(models):
        model.eval()
        likelihood.eval()
        means, vars_ = [], []
        for idx in torch.arange(n, device=device).split(batch_size):
            with gpytorch.settings.fast_pred_var():
                latent = model(z[idx])
                probs = likelihood(latent).mean.clamp(EPS, 1 - EPS)
            means.append(torch.logit(probs).cpu())
            vars_.append(latent.variance.cpu())
        logits[:, j] = torch.cat(means)
        var[:, j] = torch.cat(vars_)
    return logits, var
