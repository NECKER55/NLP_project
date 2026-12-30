"""E6, first part: how much the calibration (mu0, sigma, eta) depends on M, p, c and alpha. CPU only.

    source env.sh
    python scripts/step2/e6_sensitivity.py

Reads Cal_OK only (no failure, no held-out success), cut to the common window of D + 4 calls (D at alpha = 0.1, never varied here).
False alarms are measured inside Cal_OK: calibrate on some of its episodes, test the others. One monitor for all tasks: Cal_OK of
all of them is pooled, with one D, mu0, sigma and eta in which every task weighs the same (the unweighted pool is kept beside it); what that threshold does on each task is reported next to it.

1. M = 5, 9, 20: DRAWS random subsets with the task and level mix of Cal_OK; M = all: bootstrap for the intervals, leave-one-out for the alarms.
2. p, c, alpha: one at a time around the fixed values, calibration on the whole Cal_OK.

The fixed values (p = 9, c = 0.25, alpha = 0.1) do not change whatever comes out. Writes results/step2/e6_sensitivity.json and e6_M.{png,pdf}.
"""

import json
from pathlib import Path

import numpy as np

from track6.accel import ALPHA, C_SLACK, PREFIX, calibrate, conformal_peak_threshold, cusum, resets
from track6.episodes import MONITOR_TASKS, load_episodes
from track6.evaluation import deadline, window
from track6.plots import AQUA, BLUE, MUTED, ORANGE, plt, save

RESULTS = Path("results/step2")
SIZES = (5, 9, 20)
GRID = {"prefix": (7, 8, 9, 10), "c": (0.0, 0.1, 0.25, 0.5, 1.0), "alpha": (0.05, 0.1, 0.2)}
FIXED = {"prefix": PREFIX, "c": C_SLACK, "alpha": ALPHA}
DRAWS = 2000


def alarm(score: np.ndarray, k: dict) -> bool:
    return bool(cusum(score, k["mu0"], k["sigma"], k["c"]).max() > k["eta"])


def leave_one_out(scores: list, tasks: np.ndarray, c: float = C_SLACK, alpha: float = ALPHA, balanced: bool = True) -> np.ndarray:
    """For every episode, whether it raises an alarm when the calibration is made on all the others."""
    return np.array([alarm(s, calibrate(scores[:i] + scores[i + 1:], c, alpha, np.delete(tasks, i) if balanced else None))
                     for i, s in enumerate(scores)])


def per_task(alarms: np.ndarray, tasks: np.ndarray) -> dict:
    return {str(name): float(alarms[tasks == name].mean()) for name in np.unique(tasks)}


def draw(strata: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """m episodes without replacement, each stratum (task and level) in the proportion it has in Cal_OK (largest remainders)."""
    names, counts = np.unique(strata, return_counts=True)
    share = m * counts / counts.sum()
    take = np.floor(share).astype(int)
    order = np.argsort(share - take + rng.random(len(names)) * 1e-9)[::-1]
    take[order[:m - take.sum()]] += 1
    return np.concatenate([rng.choice(np.flatnonzero(strata == name), n, replace=False) for name, n in zip(names, take)])


def spread(values: list) -> dict:
    """Median and 5th-95th percentile; a threshold can be infinite, so no mean."""
    low, median, high = np.quantile(np.asarray(values, float), [0.05, 0.5, 0.95], method="nearest")
    return {"median": float(median), "low": float(low), "high": float(high)}


def by_size(scores: list, strata: np.ndarray, tasks: np.ndarray, seed: int = 0) -> dict:
    out, rng = {}, np.random.default_rng(seed)
    for m in [m for m in SIZES if m < len(scores)] + [len(scores)]:
        whole = m == len(scores)
        fits, false_alarms = [], []
        for _ in range(DRAWS):
            index = rng.integers(0, m, m) if whole else draw(strata, m, rng)
            k = calibrate([scores[i] for i in index], groups=tasks[index])
            fits.append(k)
            if not whole:
                rest = np.setdiff1d(np.arange(len(scores)), index)
                false_alarms.append(np.mean([alarm(scores[i], k) for i in rest]))
        r = int(np.ceil((m + 1) * (1 - ALPHA) - 1e-9))
        out["all" if whole else str(m)] = {
            "M": m,
            **{name: spread([k[name] for k in fits]) for name in ("mu0", "sigma", "eta")},
            "eta_infinite": float(np.mean([not np.isfinite(k["eta"]) for k in fits])),
            "false_alarms": float(leave_one_out(scores, tasks).mean()) if whole else float(np.mean(false_alarms)),
            # what the unweighted quantile gives on exchangeable episodes and a score that does not depend on them: a reference here
            "false_alarms_if_exact": 0.0 if r > m else (m + 1 - r) / (m + 1),
        }
    return out


def one_at_a_time(cal: list, length: int) -> dict:
    out, tasks = {}, np.array([e.task for e in cal])
    for name, values in GRID.items():
        out[name] = {}
        for value in values:
            setting = {**FIXED, name: value}
            scores = [e.signal("accel", prefix=setting["prefix"])[:length] for e in cal]
            k = calibrate(scores, setting["c"], setting["alpha"], tasks)
            alarms = leave_one_out(scores, tasks, setting["c"], setting["alpha"])
            statistics = [cusum(s, k["mu0"], k["sigma"], k["c"]) for s in scores]
            out[name][str(value)] = {
                "mu0": k["mu0"], "sigma": k["sigma"], "eta": k["eta"], "eta_over_sigma": k["eta"] / k["sigma"],
                "leave_one_out_false_alarms": float(alarms.mean()), "leave_one_out_by_task": per_task(alarms, tasks),
                "resets_per_episode": float(np.mean([resets(s) for s in statistics])),
            }
    return out


def weighting(scores: list, tasks: np.ndarray) -> dict:
    """Balanced calibration against the unweighted pool: threshold and leave-one-out false alarms, in all and per task."""
    out = {}
    for name, balanced in (("balanced", True), ("unweighted", False)):
        alarms = leave_one_out(scores, tasks, balanced=balanced)
        shares = per_task(alarms, tasks)
        out[name] = {**calibrate(scores, groups=tasks if balanced else None), "false_alarms": float(alarms.mean()),
                     "false_alarms_by_task": shares, "false_alarms_mean_of_tasks": float(np.mean(list(shares.values())))}
    return out


def by_group(scores: list, groups: np.ndarray, tasks: np.ndarray) -> dict:
    """What the common calibration does on each group: its own mean and spread of accel, and its leave-one-out alarms."""
    alarms = leave_one_out(scores, tasks)
    out = {}
    for name in np.unique(groups):
        mine = np.concatenate([s for s, g in zip(scores, groups) if g == name])
        out[str(name)] = {"episodes": int((groups == name).sum()), "mu0": float(mine.mean()), "sigma": float(mine.std(ddof=1)),
                          "leave_one_out_false_alarms": float(alarms[groups == name].mean())}
    return out


def figure(result: dict) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(4.5, 6), sharex=True)
    rows = (("mu0", r"$\mu_0$", BLUE), ("eta", r"$\eta$", ORANGE), ("false_alarms", "false alarms (held-in Cal_OK)", AQUA))
    sizes = result["by_M"]
    x = range(len(sizes))
    for ax, (name, label, color) in zip(axes, rows):
        if name == "false_alarms":
            ax.plot(x, [s[name] for s in sizes.values()], "o-", color=color, linewidth=2, label="measured")
            ax.plot(x, [s["false_alarms_if_exact"] for s in sizes.values()], ":", color=MUTED, label="unweighted, exchangeable")
            ax.axhline(ALPHA, color=MUTED, linewidth=0.8, linestyle="--", label=r"$\alpha$")
        else:
            finite = [(i, s[name]) for i, s in zip(x, sizes.values()) if np.isfinite(s[name]["median"])]
            i, v = zip(*finite)
            ax.errorbar(i, [s["median"] for s in v], yerr=[[s["median"] - s["low"] for s in v], [s["high"] - s["median"] for s in v]],
                        fmt="o", color=color, capsize=3)
        ax.set_ylabel(label)
    axes[0].set_title("All tasks together (Cal_OK)")
    axes[2].set_xticks(list(x), [f"{k} ({s['M']})" if k == "all" else k for k, s in sizes.items()])
    axes[2].set_xlabel("M")
    axes[2].legend()
    save(fig, RESULTS / "e6_M")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(tasks=list(MONITOR_TASKS))
    length = window(episodes)
    cal = [e for e in episodes if e.split == "cal_ok"]
    scores = [e.signal("accel")[:length] for e in cal]
    tasks = np.array([e.task for e in cal])
    strata = np.array([f"{e.task}/level{e.level}" for e in cal])
    result = {
        "tasks": list(MONITOR_TASKS), "D": deadline(episodes), "D_unweighted": int(conformal_peak_threshold([len(e.steps) for e in cal])), "window": length, "M": len(cal), "calls": int(sum(map(len, scores))),
        "reference": calibrate(scores, groups=tasks),
        "weighting": weighting(scores, tasks),
        "by_task": by_group(scores, tasks, tasks),
        "by_task_and_level": by_group(scores, strata, tasks),
        "by_M": by_size(scores, strata, tasks),
        "parameters": one_at_a_time(cal, length),
    }
    print(json.dumps(result, indent=1), flush=True)
    figure(result)
    (RESULTS / "e6_sensitivity.json").write_text(json.dumps(result, indent=1))


# - p (PREFIX = 9): quanti passi di denoising usare per calcolare accel (l'ultimo e' spesso rumoroso).
# - mu0 e sigma: media e deviazione standard di accel sui rollout normali (calcolati dai dati, non scelti).
# - c (C_SLACK = 0.25): parametro che regola la soglia di accumulo, quanto accumulare in cusum es: soglia = 1,1 accel = 1,2, si accumula 0,1 (mu0 + c * sigma).
# - Durante l'accumulo (CUSUM): se accel torna a livelli normali sotto mu0 + c * sigma, il contatore
#   si abbassa e puo' azzerarsi (ad ogni chiamata sottrai la soglia di accumulo ($\mu_0 + c\sigma$) NON SOTTO 0).
# - alpha (ALPHA = 0.1): paramero che indica quando scatta cusum, il rischio tollerato di falsi allarmi su episodi normali (~10%).
# - eta: Se hai troppo pochi episodi ($M < 9$), la regola non ha abbastanza dati per fissare un tetto e ti restituisce $\eta = \infty$ — così l'allarme non scatta mai


# passaggi di calibrazione: per M in [5, 9, 20, tutti] estrae 2000 campioni (in modo da avere una distribuzione e non dettare le soglie dal caso) per avere i percentili delle curve dei parametri: cosi' vedi quali scelte sono stabili/sicure,
# se il numero di episodi di calibrazione basta, e perche' 9 e' il minimo (con alpha=0.1, M<9 da' eta=inf).

if __name__ == "__main__":
    main()
