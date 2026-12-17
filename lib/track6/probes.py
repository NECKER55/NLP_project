"""Linear probes (ridge) with folds by episode, and linear CKA. Everything runs on the GPU in float64."""

import numpy as np
import torch

LAMBDAS = torch.logspace(-4, 2, 13, dtype=torch.float64)  # relative to the mean eigenvalue of the kernel


def episode_folds(groups: np.ndarray, strata: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Fold of every row. All the rows of a group (episode) are in the same fold; the groups of each stratum (task) are spread over the folds."""
    rng, fold = np.random.default_rng(seed), np.empty(len(groups), int)
    for s in np.unique(strata):
        for i, g in enumerate(rng.permutation(np.unique(groups[strata == s]))):
            fold[groups == g] = i % k
    return fold


def _fit_predict(x, y, x_new, lambdas):
    """Kernel ridge with intercept on standardized features: predictions for every lambda, (L, N_new, T)."""
    mean, scale, y_mean = x.mean(0), x.std(0).clamp_min(1e-8), y.mean(0)
    x, x_new = (x - mean) / scale, (x_new - mean) / scale
    values, vectors = torch.linalg.eigh(x @ x.T)
    inner = vectors.T @ (y - y_mean)
    cross = x_new @ x.T @ vectors
    return torch.stack([cross @ (inner / (values.clamp_min(0) + l * values.mean())[:, None]) for l in lambdas.to(x.device)]) + y_mean


def ridge_cv(x: torch.Tensor, y: torch.Tensor, groups: np.ndarray, folds: np.ndarray) -> torch.Tensor:
    """Out-of-fold predictions (N, T). Lambda is chosen inside the train folds, on held-out episodes: the test episodes are never seen."""
    x, y = x.double(), y.to(x.device).double()
    out = torch.empty_like(y)
    for k in np.unique(folds):
        train, test = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        held = np.isin(groups[train], np.random.default_rng(k).permutation(np.unique(groups[train]))[::4])
        fit, val = train[~held], train[held]
        errors = ((_fit_predict(x[fit], y[fit], x[val], LAMBDAS) - y[val]) ** 2).mean((1, 2))
        out[test] = _fit_predict(x[train], y[train], x[test], LAMBDAS[errors.argmin().cpu()][None])[0]
    return out


def probe_task(x: torch.Tensor, labels: np.ndarray, groups: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Ridge classifier on one-hot labels: 1 for every row classified correctly out of fold, else 0."""
    onehot = torch.nn.functional.one_hot(torch.as_tensor(labels), int(labels.max()) + 1).double()
    return (ridge_cv(x, onehot, groups, folds).argmax(1).cpu().numpy() == labels).astype(float)


def center_by_task(x: torch.Tensor, tasks: np.ndarray, train: np.ndarray) -> torch.Tensor:
    """Subtract from every row the mean of the train rows of its task."""
    out = x.double().clone()
    for t in np.unique(tasks):
        rows = np.flatnonzero(tasks == t)
        out[rows] -= out[rows[train[rows]]].mean(0)
    return out


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear CKA of two representations of the same rows: 1 equal up to rotation and scale, 0 unrelated."""
    x, y = (v.double() - v.double().mean(0) for v in (x, y))
    kx, ky = x @ x.T, y @ y.T
    return float((kx * ky).sum() / (kx.norm() * ky.norm()))
