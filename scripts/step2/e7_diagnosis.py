"""E7: does accel tell failed from successful episodes (H4), and how soon after the onset does the alarm fire (H5). CPU only.

    source env.sh
    python scripts/step2/e7_diagnosis.py

One calibration (that of E6: all Cal_OK, tasks weighing the same, cut to D + 4 calls) for every number, on the window and on the
whole episodes. Rules fixed in docs/hypotheses.md (ninth amendment included). Writes results/step2/e7_diagnosis.json,
e7_episodes.csv and e7_{auroc,peaks,delays}.{png,pdf}.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from track6.accel import calibrate, cusum, first_above, resets
from track6.episodes import ANNOTATIONS, KEY, MONITOR_TASKS, load_episodes, make_splits
from track6.evaluation import TIMELY_CALLS, auroc, category, deadline, window
from track6.plots import AQUA, BLUE, MUTED, ORANGE, plt, save

RESULTS = Path("results/step2")
EVENTS = Path("data/step2/events.csv")
SIGNALS = ("accel", "chunk_norm", "dispersion")
BOOTSTRAP = 2000
OUTCOMES = ("timely", "late", "early", "missed", "detected")


def key(e) -> tuple:
    return (e.task, int(e.level), int(e.episode), int(e.attempt))


def mean(x) -> float:
    return float(np.mean(x)) if len(x) else float("nan")


def resample(stat, fail: list, ok: list, by_scene: bool, seed: int = 0) -> list:
    """[value, low, high] of stat(fail indices, ok indices). Episodes are resampled, or whole scenes (task, level, initial
    condition) within every task and level."""
    rng = np.random.default_rng(seed)
    if by_scene:
        scenes = {}
        for side, episodes in enumerate((fail, ok)):
            for i, e in enumerate(episodes):
                scenes.setdefault((e.task, e.level), {}).setdefault(e.episode, ([], []))[side].append(i)
        strata = [list(s.values()) for s in scenes.values()]
    draws = []
    for _ in range(BOOTSTRAP):
        if by_scene:
            picked = [s[n] for s in strata for n in rng.integers(0, len(s), len(s))]
            i, j = (np.array([x for p in picked for x in p[side]], int) for side in (0, 1))
        else:
            i, j = (rng.integers(0, len(g), len(g)) for g in (fail, ok))
        if len(i) and len(j):
            draws.append(stat(i, j))
    value = stat(np.arange(len(fail)), np.arange(len(ok)))
    return [float(value), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def both(stat, fail: list, ok: list) -> dict:
    return {"episodes": resample(stat, fail, ok, False), "scenes": resample(stat, fail, ok, True)}


def wins(f: np.ndarray, s: np.ndarray) -> np.ndarray:
    return (f > s) + 0.5 * (f == s)


class Monitor:
    """CUSUM of one signal over every whole episode, with the calibration made on the first `length` calls of Cal_OK."""

    def __init__(self, episodes: list, signal: str, length: int, cal: list | None = None):
        cal = cal or [e for e in episodes if e.split == "cal_ok"]
        scores = {key(e): e.signal(signal) for e in episodes}
        self.k = calibrate([scores[key(e)][:length] for e in cal], groups=[e.task for e in cal])
        self.scores = scores
        self.statistic = {n: cusum(s, self.k["mu0"], self.k["sigma"], self.k["c"]) for n, s in scores.items()}

    def alarm(self, e) -> int | None:
        return first_above(self.statistic[key(e)], self.k["eta"])

    def peak(self, e, calls: int | None = None) -> float:
        return float(self.statistic[key(e)][:calls].max())

    def windowed(self, fail: list, ok: list, length: int | None) -> np.ndarray:
        """(failures, successes) wins on the peak of the first `length` calls (None: whole episodes)."""
        return wins(np.array([self.peak(e, length) for e in fail])[:, None], np.array([self.peak(e, length) for e in ok])[None, :])

    def equal_length(self, fail: list, ok: list, length: int) -> np.ndarray:
        """Every pair compared over the calls both have, inside the window."""
        return np.array([[wins(self.peak(f, n), self.peak(s, n)) for s in ok for n in [min(len(f.steps), len(s.steps), length)]] for f in fail])

    def after_onset(self, fail: list, ok: list, length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pairs compared up to the call onset + 4 of the failure (a finished success keeps its peak): wins, and the two peaks."""
        n = [min(e.onset_call + TIMELY_CALLS + 1, length) for e in fail]
        f = np.array([[self.peak(e, c)] * len(ok) for e, c in zip(fail, n)])
        s = np.array([[self.peak(e, c) for e in ok] for c in n])
        return wins(f, s), f, s


def matrix(w: np.ndarray):
    return lambda i, j: w[np.ix_(i, j)].mean()


def evaluate(monitor: Monitor, fail: list, ok: list, d: int, length: int | None) -> dict:
    """Metrics of the alarm raised within the first `length` calls (None: whole episodes)."""
    def alarmed(e):
        a = monitor.alarm(e)
        return a if a is None or length is None or a < length else None

    alarms = [alarmed(e) for e in fail]
    outcomes = [category(a, e.onset_call) for a, e in zip(alarms, fail)]
    hit = np.array([a is not None for a in alarms], float)
    not_early = np.array([o not in ("missed", "early") for o in outcomes], float)
    false = np.array([alarmed(e) is not None for e in ok], float)
    before_d = np.array([a is not None and a < d for a in alarms], float)
    return {"fail": len(fail), "ok": len(ok),
            "auroc": both(matrix(monitor.windowed(fail, ok, length)), fail, ok),
            "detection": both(lambda i, j: hit[i].mean(), fail, ok),
            "detection_without_early": both(lambda i, j: not_early[i].mean(), fail, ok),
            "false_alarms": both(lambda i, j: false[j].mean(), fail, ok),
            "alarm_before_D": both(lambda i, j: before_d[i].mean(), fail, ok),
            "outcomes": {o: outcomes.count(o) for o in OUTCOMES}}


def delays(monitor: Monitor, fail: list) -> dict:
    """Alarm - onset in calls, of the alarms at or after a known onset."""
    values = [monitor.alarm(e) - e.onset_call for e in fail if category(monitor.alarm(e), e.onset_call) in ("timely", "late")]
    early = [e.onset_call - monitor.alarm(e) for e in fail if category(monitor.alarm(e), e.onset_call) == "early"]
    if not values:
        return {"n": 0, "median": float("nan"), "iqr": float("nan"), "early_n": len(early)}
    rng = np.random.default_rng(0)
    medians = [np.median(rng.choice(values, len(values))) for _ in range(BOOTSTRAP)]
    return {"n": len(values), "median": float(np.median(values)), "median_interval": [float(x) for x in np.percentile(medians, [2.5, 97.5])],
            "iqr": float(np.subtract(*np.percentile(values, [75, 25]))), "values": [int(v) for v in values],
            "early_n": len(early), "early_median_calls_before": float(np.median(early)) if early else float("nan")}


def controls(monitor: Monitor, fail: list, ok: list, d: int, length: int) -> dict:
    """The three comparisons of failures against successes: whole window, equal length, up to onset + 4."""
    known = [e for e in fail if e.onset_call is not None]
    w, f, s = monitor.after_onset(known, ok, length)
    eta = monitor.k["eta"]
    return {"window": both(matrix(monitor.windowed(fail, ok, length)), fail, ok),
            "equal_length": both(matrix(monitor.equal_length(fail, ok, length)), fail, ok),
            "onset_plus_4": {"fail": len(known), "auroc": both(matrix(w), known, ok),
                             "detection_by_onset_plus_4": mean(f[:, 0] > eta), "false_alarms_same_calls": mean((s > eta).ravel())}}


def before_after(monitor: Monitor, fail: list, length: int) -> dict:
    """Mean accel of every failed episode before the onset and from it on, inside the window."""
    pairs = [(a[:e.onset_call].mean(), a[e.onset_call:length].mean()) for e in fail if e.onset_call
             for a in [monitor.scores[key(e)]] if e.onset_call < min(len(a), length)]
    before, after = np.array(pairs).T
    rng = np.random.default_rng(0)
    draws = [(after - before)[rng.integers(0, len(before), len(before))].mean() for _ in range(BOOTSTRAP)]
    return {"episodes": len(before), "before": float(before.mean()), "after": float(after.mean()),
            "difference": [float((after - before).mean()), *[float(x) for x in np.percentile(draws, [2.5, 97.5])]],
            "share_rising": float((after > before).mean())}


def split_of(episodes: list, name: str) -> list:
    return [e for e in episodes if e.split == name]


def recovered(monitor: Monitor, episodes: list) -> dict:
    events = pd.read_csv(EVENTS)
    first = {tuple(r[k] for k in KEY): r.start_step for _, r in events[events.event == 1].iterrows()}
    group = split_of(episodes, "test_recovered")
    delay = [monitor.alarm(e) - int(np.searchsorted(e.steps, first[key(e)], side="right") - 1) for e in group if monitor.alarm(e) is not None]
    return {"episodes": len(group), "alarm": mean([monitor.alarm(e) is not None for e in group]), "delays": [int(x) for x in delay],
            "on_the_error": sum(0 <= x <= TIMELY_CALLS for x in delay),
            "holdout_alarm": mean([monitor.alarm(e) is not None for e in split_of(episodes, "holdout_ok")])}


def verdicts(primary: dict, control: dict, baselines: dict, whole: dict, delay: dict) -> dict:
    point = lambda m: m["episodes"][0]  # noqa: E731
    checks = {"auroc>=0.85": point(primary["auroc"]) >= 0.85, "detection>=0.80": point(primary["detection"]) >= 0.8,
              "false_alarms<=0.10": point(primary["false_alarms"]) <= 0.1,
              "equal_length_above_0.5": control["equal_length"]["episodes"][1] > 0.5,
              "beats_chunk_norm_and_dispersion": all(point(b["accel_minus_it"]) > 0 for b in baselines.values())}
    h4 = "supported" if all(checks.values()) else "refuted" if point(primary["auroc"]) < 0.75 else "not supported"
    detection, false = point(whole["detection"]), point(whole["false_alarms"])
    checks5 = {"median<=4": delay["median"] <= 4, "detection>=0.80": detection >= 0.8, "false_alarms<=0.10": false <= 0.1}
    h5 = ("supported" if all(checks5.values()) else "refuted" if delay["median"] > 10 or detection < 0.5
          else "inconclusive" if delay["iqr"] > 8 else "not supported")
    return {"H4": h4, "H4_checks": {k: bool(v) for k, v in checks.items()}, "H5": h5, "H5_checks": {k: bool(v) for k, v in checks5.items()}}


def episode_rows(monitor: Monitor, episodes: list, length: int) -> pd.DataFrame:
    notes = pd.read_csv(ANNOTATIONS).set_index(KEY)
    rows = []
    for e in episodes:
        if e.split == "cal_ok":
            continue
        alarm, statistic = monitor.alarm(e), monitor.statistic[key(e)]
        outcome = (category(alarm, e.onset_call) if e.split == "test_fail" else "quiet" if alarm is None
                   else "false_alarm" if e.split == "holdout_ok" else "alarm")
        rows.append({**dict(zip(KEY, key(e))), "split": e.split, "category": notes.loc[key(e)].category, "calls": len(statistic),
                     "onset_call": e.onset_call, "alarm_call": alarm, "delay": None if alarm is None or e.onset_call is None else alarm - e.onset_call,
                     "outcome": outcome, "peak_window": monitor.peak(e, length), "peak": monitor.peak(e), "resets": resets(statistic)})
    return pd.DataFrame(rows).astype({c: "Int64" for c in ("onset_call", "alarm_call", "delay")})


def figure_auroc(result: dict) -> None:
    groups = {"all tasks": result["H4"]["controls"], **{t: result["by_task"][t]["controls"] for t in MONITOR_TASKS}}
    series = (("window", "window D + 4 (lengths differ)", BLUE, lambda c: c["window"]),
              ("equal", "equal length (verdict control)", ORANGE, lambda c: c["equal_length"]),
              ("onset", "up to onset + 4 (added)", AQUA, lambda c: c["onset_plus_4"]["auroc"]))
    fig, ax = plt.subplots(figsize=(6, 3))
    for n, (_, label, color, get) in enumerate(series):
        for x, c in enumerate(groups.values()):
            value, low, high = get(c)["scenes"]
            ax.errorbar(x + 0.22 * (n - 1), value, yerr=[[value - low], [high - value]], fmt="o", color=color, capsize=3,
                        label=label if x == 0 else None)
            ax.annotate(f"{value:.2f}", (x + 0.22 * (n - 1), value), textcoords="offset points", xytext=(5, -3), fontsize=7)
    ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
    ax.axhline(0.85, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(groups)), list(groups))
    ax.set_ylabel("AUROC (95% interval over scenes)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, RESULTS / "e7_auroc")


def figure_peaks(monitor: Monitor, fail: list, ok: list, length: int) -> None:
    fig, axes = plt.subplots(len(MONITOR_TASKS), 2, figsize=(7, 4.5), sharex=True)
    for row, task in zip(axes, MONITOR_TASKS):
        f, s = [e for e in fail if e.task == task and e.onset_call is not None], [e for e in ok if e.task == task]
        _, fp, sp = monitor.after_onset(f, s, length)
        data = (([monitor.peak(e, length) for e in f], [monitor.peak(e, length) for e in s], "window D + 4"),
                (fp[:, 0], sp.ravel(), "up to onset + 4"))
        top = max(max(a) for a, _, _ in data)
        for ax, (failed, success, title) in zip(row, data):
            bins = np.linspace(0, max(top, monitor.k["eta"] * 1.5), 30)
            for values, color, label in ((success, BLUE, "success"), (failed, ORANGE, "failure")):
                ax.hist(values, bins, weights=np.full(len(values), 1 / len(values)), color=color, alpha=0.6, label=label)
            ax.axvline(monitor.k["eta"], color=MUTED, linestyle="--", linewidth=1)
            ax.set_title(f"{task}, {title}")
    for ax in axes[-1]:
        ax.set_xlabel(r"CUSUM peak (dashed: $\eta$)")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of episodes")
    axes[0, 0].legend()
    fig.tight_layout()
    save(fig, RESULTS / "e7_peaks")


def figure_delays(table: pd.DataFrame) -> None:
    """The alarm as a detector: any alarm up to onset + 4, however early, counts as correct; a later one is late; an alarm on a
    successful episode is wrong. A reading chosen after seeing the results: the H5 verdict keeps its own definition."""
    fail, ok = table[table.split == "test_fail"], table[table.split == "holdout_ok"]
    known = fail[fail.delay.notna()]
    bins = np.arange(known.delay.min() - 0.5, known.delay.max() + 1.5)
    fig, axes = plt.subplots(len(MONITOR_TASKS), 2, figsize=(9, 4.6), width_ratios=(1.5, 1))
    for (left, right), task in zip(axes, MONITOR_TASKS):
        f, s = fail[fail.task == task], ok[ok.task == task]
        delay = f.delay.dropna().astype(int)
        left.hist([delay[delay <= TIMELY_CALLS], delay[delay > TIMELY_CALLS]], bins, stacked=True, color=[AQUA, ORANGE],
                  label=["correct (early or within 4 calls)", "late"])
        left.axvline(0, color=MUTED, linewidth=0.8, linestyle="--")
        left.set_xlim(bins[0], bins[-1])
        left.set_title(f"{task}: failures with an alarm and a known onset")
        left.set_ylabel("episodes")
        unknown = int((f.outcome == "detected").sum())
        bars = (("failure: correct", int((delay <= TIMELY_CALLS).sum()), len(f), AQUA),
                ("failure: late", int((delay > TIMELY_CALLS).sum()), len(f), ORANGE),
                ("failure: alarm, onset unknown", unknown, len(f), MUTED),
                ("failure: missed", int((f.outcome == "missed").sum()), len(f), MUTED),
                ("success: false alarm", int(s.alarm_call.notna().sum()), len(s), ORANGE))
        for y, (_, n, total, color) in enumerate(bars):
            right.barh(y, 100 * n / total, color=color)
            right.annotate(f"{n}/{total}", (100 * n / total, y), textcoords="offset points", xytext=(4, -3), fontsize=7.5)
        right.set_yticks(range(len(bars)), [b[0] for b in bars])
        right.invert_yaxis()
        right.set_xlim(0, 120)
        right.set_xticks(range(0, 101, 25))
        right.set_title("all test episodes (%)")
    axes[0, 0].set_ylim(0, 1.6)
    axes[0, 0].legend(fontsize=7.5)
    axes[-1, 0].set_xlabel("alarm - onset (calls; dashed: onset)")
    fig.tight_layout()
    save(fig, RESULTS / "e7_delays")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(tasks=list(MONITOR_TASKS))
    d, length = deadline(episodes), window(episodes)
    fail, ok = split_of(episodes, "test_fail"), split_of(episodes, "holdout_ok")
    monitors = {name: Monitor(episodes, name, length) for name in SIGNALS}
    accel = monitors["accel"]
    reference = json.loads((RESULTS / "e6_sensitivity.json").read_text())["reference"]
    assert np.isclose(accel.k["eta"], reference["eta"]) and np.isclose(accel.k["mu0"], reference["mu0"]), "not the calibration of E6"

    primary = evaluate(accel, fail, ok, d, length)
    control = controls(accel, fail, ok, d, length)
    w = accel.windowed(fail, ok, length)
    baselines = {}
    for name in SIGNALS[1:]:
        m = monitors[name]
        baselines[name] = {"calibration": m.k, "result": evaluate(m, fail, ok, d, length), "controls": controls(m, fail, ok, d, length),
                           "accel_minus_it": both(matrix(w - m.windowed(fail, ok, length)), fail, ok)}
    whole = evaluate(accel, fail, ok, d, None)
    delay = delays(accel, fail)

    by_task = {}
    for task in MONITOR_TASKS:
        f, s = [e for e in fail if e.task == task], [e for e in ok if e.task == task]
        by_task[task] = {"window": evaluate(accel, f, s, d, length), "whole": evaluate(accel, f, s, d, None), "delay": delays(accel, f),
                         "controls": controls(accel, f, s, d, length), "before_after_onset": before_after(accel, f, length),
                         "D_of_the_task_alone": deadline([e for e in episodes if e.task == task])}
        by_task[task]["alarm_before_task_D"] = mean([accel.alarm(e) is not None and accel.alarm(e) < by_task[task]["D_of_the_task_alone"] for e in f])

    secondary = {}
    level0 = Monitor(episodes, "accel", length, cal=[e for e in split_of(episodes, "cal_ok") if e.level == 0])
    f, s = [e for e in fail if e.level == 2], [e for e in ok if e.level == 2]
    secondary["calibrated_on_level0_tested_on_level2"] = {"calibration": level0.k, "window": evaluate(level0, f, s, d, length),
                                                          "whole": evaluate(level0, f, s, d, None), "delay": delays(level0, f)}
    category_of = pd.read_csv(ANNOTATIONS).set_index(KEY).category
    f = [e for e in fail if category_of.loc[key(e)] != "stuck_after_grasp"]
    secondary["without_stuck_after_grasp"] = {"window": evaluate(accel, f, ok, d, length), "whole": evaluate(accel, f, ok, d, None),
                                              "delay": delays(accel, f)}
    notes = pd.read_csv(ANNOTATIONS)
    mixed = make_splits(notes, clean=False).set_index(KEY).split
    every = load_episodes(tasks=list(MONITOR_TASKS))
    every = [replace(e, split=mixed.loc[key(e)]) for e in every]
    d2, length2 = deadline(every), window(every)
    m = Monitor(every, "accel", length2)
    f, s = split_of(every, "test_fail"), split_of(every, "holdout_ok")
    secondary["recovered_counted_as_successes"] = {"calibration": m.k, "D": d2, "window": evaluate(m, f, s, d2, length2),
                                                   "whole": evaluate(m, f, s, d2, None), "delay": delays(m, f)}
    secondary["recovered_errors"] = recovered(accel, episodes)

    table = episode_rows(accel, episodes, length)
    failed = table[table.split == "test_fail"]
    result = {"tasks": list(MONITOR_TASKS), "D": d, "window": length, "calibration": accel.k,
              "verdicts": verdicts(primary, control, baselines, whole, delay),
              "H4": {"primary": primary, "controls": control, "baselines": baselines},
              "H5": {"whole": whole, "delay": delay},
              "before_after_onset": before_after(accel, fail, length),
              "by_outcome": {o: {"n": len(g), "resets": float(g.resets.mean()), "categories": g.category.value_counts().to_dict()}
                             for o, g in failed.groupby("outcome")},
              "by_task": by_task, "secondary": secondary}
    (RESULTS / "e7_diagnosis.json").write_text(json.dumps(result, indent=1))
    table.to_csv(RESULTS / "e7_episodes.csv", index=False)
    figure_auroc(result)
    figure_peaks(accel, fail, ok, length)
    figure_delays(table)
    print(json.dumps(result["verdicts"], indent=1))


if __name__ == "__main__":
    assert np.isclose(auroc(np.array([2, 3]), np.array([1, 3])), wins(np.array([2, 3])[:, None], np.array([1, 3])[None, :]).mean())
    main()
