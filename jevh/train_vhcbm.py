"""VH-CBM-style active GP concepts on cached CLIP embeddings.

Arms:
  vhcbm_repro — random seed of 40 images, acquire by GP variance
  vhcbm_jev   — Jev cold-start + high-conf pseudo obs + GP_var × Jev_unc acquire

Budget: 40 seed images + 5 rounds × 60 images = 340 fully labeled images.
No Jev at test time. Writes results/cbm/{dataset}_{arm}_gp_seed{seed}/.

Usage:
  python -m jevh.train_vhcbm --dataset Shapes3d --arm vhcbm_repro vhcbm_jev --seed 132
  python -m jevh.train_vhcbm --dataset all --arm vhcbm_jev --seed 132 213 312
  python -m jevh.train_vhcbm --dataset Shapes3d --arm vhcbm_jev --seed 132 --gp-iters 200 --limit 500
"""
import argparse
import json
import time

import numpy as np
import torch

import annotate as A
from jevh.active import (
    acquire_images, cold_start_jev, random_seed_images, score_jev, score_repro,
)
from jevh.embed_clip import load_embeddings
from jevh.gp_concepts import fit_concept_gps, predict_concepts, standardize_l2
from jevh.train_cbl import align_embeddings
from train_cbm import OUT, get_data, train_stage2

ARMS = ["vhcbm_repro", "vhcbm_jev"]
N_SEED = 40
N_ROUND = 60
N_ROUNDS = 5
# Activeours pool size ≈ int(60 / 0.633) from Debole OMCours.py.
POOL_SIZE = int(60 / 0.633)


def run_dir(name, arm, seed):
    """Output directory for one GP run."""
    return OUT / f"{name}_{arm}_gp_seed{seed}"


def gp_device():
    """Prefer CUDA; fall back to CPU (gpytorch on MPS is unreliable)."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_aligned(name, split, data):
    """Cached CLIP embeddings aligned to get_data ids."""
    emb, ids = load_embeddings(name, split)
    return align_embeddings(emb, ids, data["ids"])


def run_one(name, arm, seed, a):
    """Active GP loop + linear task head for one dataset/arm/seed."""
    d = run_dir(name, arm, seed)
    if (d / "test_preds.npz").exists() and not a.force:
        print(f"skip {d.name}, done", flush=True)
        return
    d.mkdir(parents=True, exist_ok=True)
    device = gp_device()
    print(f"=== GP {d.name} | device={device} | gp_iters={a.gp_iters} ===", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    train, val, val_task, test = (get_data(name, s) for s in ("train", "val", "val_task", "test"))
    if a.limit:
        train = {k: (v[: a.limit] if isinstance(v, (list, np.ndarray)) else v) for k, v in train.items()}

    z_raw = {sp: load_aligned(name, sp, data)
             for sp, data in (("train", train), ("val", val), ("val_task", val_task), ("test", test))}
    z_train, mean, std = standardize_l2(z_raw["train"])
    z_val, _, _ = standardize_l2(z_raw["val"], mean, std)
    z_val_task, _, _ = standardize_l2(z_raw["val_task"], mean, std)
    z_test, _, _ = standardize_l2(z_raw["test"], mean, std)

    n, k = train["gt"].shape
    p_jev = train["jev"]
    use_pseudo = arm == "vhcbm_jev"

    # Round 0: seed images.
    if arm == "vhcbm_jev":
        labeled = cold_start_jev(z_train.numpy(), p_jev, min(N_SEED, n), rng)
    else:
        labeled = random_seed_images(n, min(N_SEED, n), rng)
    labeled = set(int(i) for i in labeled)
    round_log = [dict(round=0, n_labeled=len(labeled), added=sorted(labeled))]

    start = time.time()
    models = None
    for r in range(N_ROUNDS + 1):
        expert_mask = np.zeros((n, k), dtype=bool)
        for i in labeled:
            expert_mask[i, :] = True
        print(f"round {r}: fitting GPs on {len(labeled)} images ({expert_mask.sum()} cells)", flush=True)
        models, _ = fit_concept_gps(
            z_train, expert_mask, train["gt"], p_jev=p_jev, use_pseudo=use_pseudo,
            tau=a.pseudo_tau, max_pseudo=a.max_pseudo, n_iters=a.gp_iters,
            device=device, seed=seed + r, verbose=a.verbose,
        )
        if r == N_ROUNDS:
            break
        # Acquire next batch of images from GP (+ Jev) scores on train.
        _, gp_var = predict_concepts(models, z_train, device=device)
        gp_var = gp_var.numpy()
        scores = score_jev(gp_var, p_jev) if arm == "vhcbm_jev" else score_repro(gp_var)
        added = acquire_images(scores, labeled, N_ROUND, POOL_SIZE, rng)
        for i in added:
            labeled.add(int(i))
        round_log.append(dict(round=r + 1, n_labeled=len(labeled), added=added.tolist()))
        print(f"round {r}: added {len(added)} images -> {len(labeled)} total", flush=True)

    # Final concept predictions for task head and test.
    lg_train, _ = predict_concepts(models, z_train, device=device)
    lg_val_task, _ = predict_concepts(models, z_val_task, device=device)
    lg_test, _ = predict_concepts(models, z_test, device=device)

    t_s2 = time.time()
    n_classes = int(max(train["y"].max(), test["y"].max())) + 1
    task_head = train_stage2(
        lg_train, torch.tensor(train["y"]),
        lg_val_task, torch.tensor(val_task["y"]),
        n_classes, device,
    )
    torch.save(task_head.state_dict(), d / "head.pt")
    with torch.no_grad():
        task_logits = task_head(lg_test.to(device)).cpu().numpy()

    np.savez(
        d / "test_preds.npz",
        concept_logits=lg_test.numpy(),
        concept_gt=test["gt"],
        task_logits=task_logits,
        task_gt=test["y"],
        backbone=np.array("clip_vitl14_gp"),
    )
    secs = time.time() - start
    json.dump(
        dict(
            args={**{k: v for k, v in vars(a).items() if not k.startswith("_")},
                  "dataset": name, "arm": arm, "seed": seed, "backbone": "clip_vitl14_gp"},
            n_seed=N_SEED, n_round=N_ROUND, n_rounds=N_ROUNDS, pool_size=POOL_SIZE,
            n_labeled_final=len(labeled),
            deferral_rate=len(labeled) / max(n, 1),
            rounds=round_log,
            seconds=secs,
            stage2_seconds=time.time() - t_s2,
        ),
        (d / "train_log.json").open("w"),
        indent=2,
    )
    print(f"saved {d} in {secs:.1f}s | labeled={len(labeled)}/{n}", flush=True)


def run(a):
    """Run all requested dataset/arm/seed jobs."""
    datasets = list(A.SPLITS) if "all" in a.dataset else a.dataset
    for name in datasets:
        for arm in a.arm:
            for seed in a.seed:
                run_one(name, arm, seed, a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", nargs="+", default=["Shapes3d"], choices=list(A.SPLITS) + ["all"])
    ap.add_argument("--arm", nargs="+", default=ARMS, choices=ARMS)
    ap.add_argument("--seed", nargs="+", type=int, default=[132, 213, 312])
    ap.add_argument("--gp-iters", type=int, default=8000, help="variational steps per concept per round")
    ap.add_argument("--pseudo-tau", type=float, default=0.95, help="FullJev confidence for pseudo labels")
    ap.add_argument("--max-pseudo", type=int, default=1000,
                    help="max high-conf Jev pseudo cells per concept")
    ap.add_argument("--limit", type=int, help="truncate train set for smoke tests")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="print per-concept GP progress")
    run(ap.parse_args())
