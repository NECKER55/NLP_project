"""Scores of the alarm over whole episodes: AUROC, detection, false alarms, delay, bootstrap over the episodes."""

import numpy as np

from track6.accel import ALPHA, C_SLACK, calibrate, conformal_peak_threshold, cusum, first_above

TIMELY_CALLS = 4  # H5: median delay at most 4 calls after the onset


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    p, n = np.asarray(positive, float)[:, None], np.asarray(negative, float)[None, :]
    return float(((p > n) + 0.5 * (p == n)).mean()) if p.size and n.size else float("nan")


def interval(stat, *groups, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """stat(*groups) with a 95% interval from resampling the episodes of every group."""
    groups = [np.asarray(g) for g in groups]
    if any(len(g) == 0 for g in groups):
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    draws = [stat(*[g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(n)]
    return float(stat(*groups)), float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))


def deadline(episodes: list, alpha: float = ALPHA) -> int:
    """Calls after which the clock alone raises the alarm: the conformal quantile of the length of the successes in Cal_OK.
    Beyond it a monitor that only counts the calls already knows."""
    cal = [e for e in episodes if e.split == "cal_ok"]
    d = conformal_peak_threshold([len(e.steps) for e in cal], alpha, groups=[e.task for e in cal])
    if not np.isfinite(d):
        raise ValueError("fewer than 9 calibration episodes")
    return int(d)


def window(episodes: list, alpha: float = ALPHA) -> int:
    """Common length of the primary verdict of H4: D plus the calls an alarm is allowed to take after an onset at D."""
    return deadline(episodes, alpha) + TIMELY_CALLS


def auroc_equal_length(fail: list, ok: list, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """fail and ok are the running peaks of the statistic, one array per episode. Every (failure, success) pair is compared
    over the calls both have, so that a longer episode gets no extra chance to reach a high peak. 95% interval over episodes."""
    if not fail or not ok:
        return (float("nan"),) * 3
    wins = np.array([[1.0 if f[t] > s[t] else 0.5 if f[t] == s[t] else 0.0 for s in ok for t in [min(len(f), len(s)) - 1]] for f in fail])
    return interval(lambda i, j: wins[np.ix_(i, j)].mean(), np.arange(len(fail)), np.arange(len(ok)), n=n, seed=seed)


def category(alarm: int | None, onset: int | None) -> str:
    """Of a failed episode: timely, late, early (before the onset), missed, or detected (onset unknown)."""
    if alarm is None:
        return "missed"
    if onset is None:
        return "detected"
    delay = alarm - onset
    return "early" if delay < 0 else "timely" if delay <= TIMELY_CALLS else "late"


def evaluate(episodes: list, signal: str = "accel", c: float = C_SLACK, alpha: float = ALPHA, use_cusum: bool = True,
             max_calls: int | None = None, **signal_args) -> dict:
    """Calibrate on cal_ok, score holdout_ok, test_fail and test_recovered of the given episodes, with one threshold
    for all of them, whatever their task. max_calls cuts every episode to the same length."""
    scores = {id(e): e.signal(signal, **signal_args)[:max_calls] for e in episodes}
    cal = [scores[id(e)] for e in episodes if e.split == "cal_ok"]
    if len(cal) < 2:
        raise ValueError(f"{len(cal)} calibration episodes")
    tasks = [e.task for e in episodes if e.split == "cal_ok"]  # every task weighs the same in the calibration
    k = calibrate(cal, c, alpha, groups=tasks)
    if not use_cusum:  # one call above the conformal quantile of the per-episode maxima
        k["eta"] = conformal_peak_threshold([s.max() for s in cal], alpha, groups=tasks)
    rows, running = [], {"test_fail": [], "holdout_ok": []}
    for e in episodes:
        if e.split == "cal_ok":
            continue
        statistic = cusum(scores[id(e)], k["mu0"], k["sigma"], c) if use_cusum else scores[id(e)]
        alarm = first_above(statistic, k["eta"])
        if e.split in running:
            running[e.split].append(np.maximum.accumulate(statistic))
        rows.append({"task": e.task, "level": e.level, "episode": e.episode, "attempt": e.attempt, "split": e.split, "calls": len(statistic),
                     "peak": float(statistic.max()), "alarm_call": alarm, "onset_call": e.onset_call,
                     "outcome": category(alarm, e.onset_call) if e.split == "test_fail" else "quiet" if alarm is None else "false_alarm" if e.split == "holdout_ok" else "alarm"})
    fail, ok = [r for r in rows if r["split"] == "test_fail"], [r for r in rows if r["split"] == "holdout_ok"]
    recovered = [r["alarm_call"] is not None for r in rows if r["split"] == "test_recovered"]
    delays = [r["alarm_call"] - r["onset_call"] for r in fail if r["outcome"] in ("timely", "late")]
    return {"calibration": k, "rows": rows,
            "auroc": interval(auroc, [r["peak"] for r in fail], [r["peak"] for r in ok]),
            "auroc_equal_length": auroc_equal_length(running["test_fail"], running["holdout_ok"]),
            "detection": interval(lambda x: x.mean(), [r["alarm_call"] is not None for r in fail]),
            "false_alarms": interval(lambda x: x.mean(), [r["alarm_call"] is not None for r in ok]),
            "recovered_alarms": interval(lambda x: x.mean(), recovered) if recovered else None,
            "delay_calls": {"n": len(delays), "median": float(np.median(delays)) if delays else float("nan"),
                            "iqr": float(np.subtract(*np.percentile(delays, [75, 25]))) if delays else float("nan")},
            "outcomes": {o: sum(r["outcome"] == o for r in fail) for o in ("timely", "late", "early", "missed", "detected")}}
