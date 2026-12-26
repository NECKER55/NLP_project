"""Distances between action chunks, recovery R and confidence intervals over the episodes."""

import numpy as np

PARTS = {"all": slice(0, 36), "arms_hands": slice(0, 28), "locomotion": slice(28, 36)}  # hands 14, arms 14 | torso rpy 3, height, vx, vy, vyaw, target yaw


def distance(x: np.ndarray, ref: np.ndarray, dims: np.ndarray, kind: str = "l2") -> np.ndarray:
    """Distance of the chunks x (..., Tp, Da) from ref, over the action dimensions dims (bool mask): RMS difference ("l2"), or 1 - cosine ("cos")."""
    a, b = np.asarray(x, np.float64)[..., dims], np.asarray(ref, np.float64)[..., dims]
    if kind == "l2":
        return np.sqrt(((a - b) ** 2).mean(axis=(-2, -1)))
    return 1 - (a * b).sum((-2, -1)) / np.sqrt((a ** 2).sum((-2, -1)) * (b ** 2).sum((-2, -1)))


def seed_distance(chunks: np.ndarray, dims: np.ndarray, kind: str = "l2") -> float:
    """D_seed: mean distance between the chunks (K, Tp, Da) that the same input gives with different noises."""
    return float(np.mean([distance(chunks[i + 1:], chunks[i], dims, kind).mean() for i in range(len(chunks) - 1)]))


def recovery(d_patch: np.ndarray, d_corrupt: np.ndarray) -> np.ndarray:
    """R = (D(a_B) - D(a_patch)) / D(a_B): D(a_B) is the distance between the two single actions, D(a_patch)) is the distance between the single original action and the action after patching the residual stream."""
    return (d_corrupt - d_patch) / d_corrupt


def part_dims(valid: np.ndarray, part: str) -> np.ndarray:
    mask = np.zeros_like(valid)
    mask[PARTS[part]] = True
    return mask & valid


def bootstrap(values: np.ndarray, clusters: np.ndarray, strata: np.ndarray | None = None, n: int = 5000, seed: int = 0, stat=None) -> tuple:
    """Mean over the clusters (episodes) of the mean value in each, with a 95% interval from resampling the clusters.

    values is (N, ...). strata (tasks) are resampled separately and weigh the same. stat, if given, maps the (..., ) mean to the reported quantity
    (e.g. a ratio or a difference of columns). Returns (estimate, low, high).
    """
    values, clusters = np.asarray(values, np.float64), np.asarray(clusters)
    strata = np.zeros(len(values), int) if strata is None else np.asarray(strata)
    stat = stat or (lambda x: x)
    rng, blocks = np.random.default_rng(seed), []
    for s in np.unique(strata):
        inside = strata == s
        blocks.append(np.stack([values[inside & (clusters == c)].mean(axis=0) for c in np.unique(clusters[inside])]))
    estimate = stat(np.mean([b.mean(axis=0) for b in blocks], axis=0))
    draws = np.mean([b[rng.integers(0, len(b), (n, len(b)))].mean(axis=1) for b in blocks], axis=0)
    draws = np.stack([stat(d) for d in draws])
    return estimate, np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)
# facendo la distribuzione normale riesco a capire se la variabilità tra le task è significativa o meno, inftti due task possono avere stessa media 
# ma varianza diversa ([0.49, 0.50, 0.51] e [0.05, 0.95, 0.50]), col campionamento vedo se la curva è stretta o larga.