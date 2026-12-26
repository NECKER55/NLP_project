"""Linear probes (ridge) with folds by episode, and linear CKA. Everything runs on the GPU in float64."""

import numpy as np
import torch

LAMBDAS = torch.logspace(-4, 2, 13, dtype=torch.float64)  # wheight decay parameter


# Esempio di ripartizione (2 task: A, B; 3 episodi ciascuno; k = 3 fold; chunk mai spezzati):
#   Fold 0: A1, B0
#   Fold 1: A2, B2
#   Fold 2: A0, B1
#
# Giri in ridge_cv (nessun episodio mai contemporaneamente in train e test dello stesso giro):
#   Giro 1: test = [A1, B0] | train = [A2, B2, A0, B1] -> predizioni out-of-fold per A1, B0
#   Giro 2: test = [A2, B2] | train = [A1, B0, A0, B1] -> predizioni out-of-fold per A2, B2
#   Giro 3: test = [A0, B1] | train = [A1, B0, A2, B2] -> predizioni out-of-fold per A0, B1
def episode_folds(groups: np.ndarray, strata: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Fold of every row. All the rows of a group (episode) are in the same fold; the groups of each stratum (task) are spread over the folds."""
    rng, fold = np.random.default_rng(seed), np.empty(len(groups), int)
    for s in np.unique(strata):
        for i, g in enumerate(rng.permutation(np.unique(groups[strata == s]))):
            fold[groups == g] = i % k
    return fold



def _fit_predict(x, y, x_new, lambdas): # the first time it trains for the fold selected (75% train e 25% validation (test is not used)), n regressors to choose the best lambda for the folder. the second time it's used to predict the task and the action.
    """Kernel ridge with intercept on standardized features: predictions for every lambda, (L, N_new, T)."""
    mean, scale, y_mean = x.mean(0), x.std(0).clamp_min(1e-8), y.mean(0)
    x, x_new = (x - mean) / scale, (x_new - mean) / scale
    values, vectors = torch.linalg.eigh(x @ x.T)
    inner = vectors.T @ (y - y_mean)
    cross = x_new @ x.T @ vectors
    return torch.stack([cross @ (inner / (values.clamp_min(0) + l * values.mean())[:, None]) for l in lambdas.to(x.device)]) + y_mean
# x e x_new sono sempre le attivazioni del layer (fit/train e val/test) sia per il task sia per l'azione;
# cambia solo y: one-hot del task in probe_task, riassunto d'azione centrato in action_r2.


# it trains for the fold selected using _fit_predict to find the best lambda and using another time _fit_predict to predict on test
def ridge_fold(x: torch.Tensor, y: torch.Tensor, groups: np.ndarray, train: np.ndarray, seed: int = 0) -> torch.Tensor:
    """Predictions for the rows outside train (bool mask). Lambda is chosen inside train, on held-out episodes: the test episodes are never seen."""
    rows, test = np.flatnonzero(train), np.flatnonzero(~train)
    held = np.isin(groups[rows], np.random.default_rng(seed).permutation(np.unique(groups[rows]))[::4])
    fit, val = rows[~held], rows[held]
    errors = ((_fit_predict(x[fit], y[fit], x[val], LAMBDAS) - y[val]) ** 2).mean((1, 2))
    return _fit_predict(x[rows], y[rows], x[test], LAMBDAS[errors.argmin().cpu()][None])[0]


def ridge_cv(x: torch.Tensor, y: torch.Tensor, groups: np.ndarray, folds: np.ndarray) -> torch.Tensor: # it cycles over the folds, the output is the prediction of the rows outside the fold, so that every row is predicted once and only once
    """Out-of-fold predictions (N, T)."""
    x, y = x.double(), y.to(x.device).double()
    out = torch.empty_like(y)
    for k in np.unique(folds):
        out[np.flatnonzero(folds == k)] = ridge_fold(x, y, groups, folds != k, seed=int(k))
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


# Task classification call chain (last file):
#
#   probe_task()         # one-hot labels -> 0/1 out-of-fold accuracy (ready for bootstrap)
#       │
#       ▼
#   ridge_cv()           # loops over k folds, collects out-of-fold predictions (N, T)
#       │
#       ▼
#   ridge_fold()         # picks best lambda on 25% val episodes, refits on full train, predicts test
#       │
#       ├──► _fit_predict()  # (1) dual kernel ridge on fit (75%) for all LAMBDAS -> eval on val
#       └──► _fit_predict()  # (2) dual kernel ridge on full train with best lambda -> test pred
#
#   (setup helpers: episode_folds -> grouped k-fold splits; center_by_task -> removes train task mean)
#   (standalone:    linear_cka -> similarity [0, 1] between two representations, no folds)