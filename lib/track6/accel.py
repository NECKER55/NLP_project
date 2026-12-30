"""accel (Rao et al. 2026), CUSUM and conformal threshold: the failure monitor of Step 2, numpy only.

Recipe taken from lib/psi0/alarms.py of VLA-harness (talos-robotics-ai) and written again; checked by scripts/step2/e5_checks.py.
"""

import numpy as np

C_SLACK, PREFIX, ALPHA = 0.25, 9, 0.1  # fixed before the data (docs/hypotheses.md)


def accel_signal(velocities: np.ndarray, rows: slice = slice(None), prefix: int = PREFIX, dims: slice = slice(None)) -> np.ndarray:
    """accel of every call: p * sum |v_i - v_{i-1}| / sum |v_i| over the first p denoising steps.

    velocities is (T, S, Tp, Da), the output of the action expert at the S denoising steps of each call; rows are the rows of the
    chunk that are read and dims the action dimensions. Returns (T,). Scale-free.
    """
    T, S = velocities.shape[:2]
    if not 2 <= prefix <= S:
        raise ValueError(f"prefix must be in [2, {S}], got {prefix}")
    v = velocities[:, :prefix][:, :, rows][..., dims].reshape(T, prefix, -1).astype(np.float64)
    bend = np.linalg.norm(np.diff(v, axis=1), axis=2).sum(axis=1)
    speed = np.linalg.norm(v, axis=2).sum(axis=1)
    return prefix * bend / np.maximum(speed, 1e-12)


def executed_rows(call: int, horizon: int, frozen: int) -> slice:
    """Rows of the chunk that are executed AND generated at this call: with the RTC of training the first `frozen` rows repeat
    the previous chunk (the velocity there is discarded by the sampler), except at the first call, which has no previous chunk."""
    return slice(0 if call == 0 else frozen, horizon)


def episode_accel(velocities: np.ndarray, horizon: int, frozen: int, prefix: int = PREFIX, dims: slice = slice(None)) -> np.ndarray:
    return np.array([accel_signal(v[None], executed_rows(t, horizon, frozen), prefix, dims)[0] for t, v in enumerate(velocities)])


def cusum(scores: np.ndarray, mu0: float, sigma: float, c: float = C_SLACK) -> np.ndarray:
    """S_t = max(0, S_{t-1} + z_t - mu0 - c * sigma), S_{-1} = 0."""
    out, s = np.zeros(len(scores)), 0.0
    for t, z in enumerate(scores):
        s = max(0.0, s + float(z) - mu0 - c * sigma)
        out[t] = s
    return out


def resets(statistic: np.ndarray) -> int:
    """Times the CUSUM falls back to 0 after having been positive."""
    return int(((statistic[1:] == 0) & (statistic[:-1] > 0)).sum())


def first_above(values: np.ndarray, threshold: float) -> int | None:
    above = np.flatnonzero(values > threshold)
    return int(above[0]) if len(above) else None


def balanced_weights(groups: list | None, n: int) -> np.ndarray:
    """One weight per episode, summing to 1, so that every group counts the same whatever its number of episodes.
    Without groups (or with one only) every episode weighs 1 / n."""
    if groups is None:
        return np.full(n, 1 / n)
    _, index, counts = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    return 1 / (len(counts) * counts[index])


def conformal_peak_threshold(peaks: np.ndarray, alpha: float = ALPHA, groups: list | None = None) -> float:
    """Smallest peak whose weight, summed with that of the peaks below it, reaches (1 - alpha)(M + 1) / M; inf if none does.
    With equal weights it is the r-th smallest peak, r = ceil((M + 1)(1 - alpha)). groups balances the weights (balanced_weights)."""
    peaks = np.asarray(peaks, np.float64)
    M = len(peaks)
    if M == 0:
        return float("inf")
    order = np.argsort(peaks, kind="stable")
    cumulative = np.cumsum(balanced_weights(groups, M)[order])
    r = int(np.searchsorted(cumulative, (1 - alpha) * (M + 1) / M - 1e-9))
    return float(peaks[order][r]) if r < M else float("inf")


def calibrate(scores: list[np.ndarray], c: float = C_SLACK, alpha: float = ALPHA, groups: list | None = None) -> dict:
    """mu0, sigma over the calls of the normal episodes and eta on their CUSUM peaks. scores is one array per episode.

    groups (one label per episode, the task) gives every group the same weight in mu0, sigma and eta: mu0 and sigma are those of
    the equal mixture of the groups (mean of the variances plus spread of the means).
    """
    labels = np.zeros(len(scores)) if groups is None else np.asarray(groups)
    pooled = [np.concatenate([s for s, g in zip(scores, labels) if g == name]) for name in np.unique(labels)]
    means = np.array([x.mean() for x in pooled])
    mu0 = float(means.mean())
    sigma = float(np.sqrt(np.mean([x.var(ddof=1) for x in pooled]) + np.mean((means - mu0) ** 2)))
    peaks = [cusum(s, mu0, sigma, c).max() for s in scores]
    return {"mu0": mu0, "sigma": sigma, "eta": conformal_peak_threshold(peaks, alpha, groups), "c": c, "alpha": alpha, "M": len(scores)}


class AccelMonitor:
    """The same monitor, one call at a time, using only the past. mu0, sigma, eta are fixed before the episode."""

    def __init__(self, calibration: dict, horizon: int, frozen: int, prefix: int = PREFIX):
        self.calibration, self.horizon, self.frozen, self.prefix = calibration, horizon, frozen, prefix
        self.reset()

    def reset(self):
        self.call, self.statistic, self.alarm_call = 0, 0.0, None

    def update(self, velocities: np.ndarray) -> tuple[float, float, bool]:
        """velocities (S, Tp, Da) of one call. Returns (accel, CUSUM, alarm raised so far)."""
        a = float(accel_signal(velocities[None], executed_rows(self.call, self.horizon, self.frozen), self.prefix)[0])
        k = self.calibration
        self.statistic = max(0.0, self.statistic + a - k["mu0"] - k["c"] * k["sigma"])
        if self.alarm_call is None and self.statistic > k["eta"]:
            self.alarm_call = self.call
        self.call += 1
        return a, self.statistic, self.alarm_call is not None
