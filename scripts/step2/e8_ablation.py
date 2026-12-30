"""E8-C: raw accel against accel + CUSUM, on the alarms that CUSUM misses or raises late. CPU only, after e7_diagnosis.py.

    source env.sh
    python scripts/step2/e8_ablation.py

Same episodes, window and alpha as E7; only the CUSUM is taken away (tenth amendment of docs/hypotheses.md, no verdict).
Writes results/step2/e8_ablation.json, e8_episodes.csv and e8_ablation.{png,pdf}.
"""

import json

import numpy as np
import pandas as pd

from e7_diagnosis import OUTCOMES, RESULTS, Monitor, both, controls, delays, evaluate, key, matrix, mean, split_of
from track6.accel import conformal_peak_threshold, first_above, resets
from track6.episodes import ANNOTATIONS, KEY, MONITOR_TASKS, load_episodes
from track6.evaluation import category, deadline, window
from track6.plots import AQUA, BLUE, MUTED, ORANGE, plt, save


class Raw(Monitor):
    """accel itself against the conformal quantile of the per-episode maxima of Cal_OK: the monitor without the CUSUM."""

    def __init__(self, episodes: list, length: int):
        super().__init__(episodes, "accel", length)
        cal = [e for e in episodes if e.split == "cal_ok"]
        eta = conformal_peak_threshold([self.scores[key(e)][:length].max() for e in cal], self.k["alpha"], groups=[e.task for e in cal])
        self.k = {"eta": eta, "alpha": self.k["alpha"], "M": len(cal)}
        self.statistic = self.scores


def within(alarm: int | None, length: int | None) -> int | None:
    return alarm if alarm is None or length is None or alarm < length else None


def differences(raw: Monitor, cus: Monitor, fail: list, ok: list, length: int | None) -> dict:
    """CUSUM minus raw on the same episodes, with intervals."""
    def alarmed(m, group):
        return np.array([within(m.alarm(e), length) is not None for e in group], float)

    hit = alarmed(cus, fail) - alarmed(raw, fail)
    false = alarmed(cus, ok) - alarmed(raw, ok)
    return {"auroc": both(matrix(cus.windowed(fail, ok, length) - raw.windowed(fail, ok, length)), fail, ok),
            "detection": both(lambda i, j: hit[i].mean(), fail, ok),
            "false_alarms": both(lambda i, j: false[j].mean(), fail, ok)}


def episode_rows(raw: Monitor, cus: Monitor, episodes: list, length: int) -> pd.DataFrame:
    notes = pd.read_csv(ANNOTATIONS).set_index(KEY)
    rows = []
    for e in episodes:
        if e.split not in ("test_fail", "holdout_ok"):
            continue
        row = {**dict(zip(KEY, key(e))), "split": e.split, "category": notes.loc[key(e)].category, "calls": len(e.steps), "onset_call": e.onset_call}
        for name, m in (("raw", raw), ("cusum", cus)):
            for suffix, limit in (("", None), ("_window", length)):
                alarm = within(m.alarm(e), limit)
                row[f"{name}_alarm{suffix}"] = alarm
                row[f"{name}_outcome{suffix}"] = (category(alarm, e.onset_call) if e.split == "test_fail"
                                                  else "quiet" if alarm is None else "false_alarm")
        statistic, alarm = cus.statistic[key(e)], cus.alarm(e)
        row["cusum_resets"] = resets(statistic)
        row["cusum_resets_until_alarm"] = resets(statistic[:None if alarm is None else alarm + 1])
        row["cusum_peak_over_eta"] = float(statistic.max() / cus.k["eta"])
        rows.append(row)
    integers = ["onset_call", "raw_alarm", "raw_alarm_window", "cusum_alarm", "cusum_alarm_window"]
    return pd.DataFrame(rows).astype({c: "Int64" for c in integers})


def focus(table: pd.DataFrame, suffix: str) -> dict:
    """What raw accel does on the failures that CUSUM misses or raises late, and the reverse."""
    fail = table[table.split == "test_fail"]
    out = {}
    for outcome in ("missed", "late"):
        g = fail[fail[f"cusum_outcome{suffix}"] == outcome]
        other = g[f"raw_outcome{suffix}"]
        out[f"cusum_{outcome}"] = {"n": len(g), "raw_outcomes": {o: int((other == o).sum()) for o in OUTCOMES},
                                   "categories": g.category.value_counts().to_dict()}
    gained = g.raw_alarm_window if suffix else g.raw_alarm  # g: the late ones
    earlier = (g.cusum_alarm - gained).dropna()
    out["cusum_late"]["raw_alarms_earlier"] = int((earlier > 0).sum())
    lost = fail[fail[f"raw_outcome{suffix}"] == "timely"]
    out["raw_timely_under_cusum"] = {o: int((lost[f"cusum_outcome{suffix}"] == o).sum()) for o in OUTCOMES}
    return out


def reset_summary(table: pd.DataFrame) -> dict:
    groups = {f"fail_{o}": table[(table.split == "test_fail") & (table.cusum_outcome == o)] for o in OUTCOMES}
    groups["success"] = table[table.split == "holdout_ok"]
    return {name: {"n": len(g), "resets": mean(g.cusum_resets), "resets_until_alarm": mean(g.cusum_resets_until_alarm),
                   "share_with_a_reset": mean(g.cusum_resets_until_alarm > 0), "peak_over_eta_median": float(g.cusum_peak_over_eta.median())}
            for name, g in groups.items() if len(g)}


def figure(table: pd.DataFrame) -> None:
    """Whole episodes: share of failures per outcome and of successes with an alarm, raw accel and accel + CUSUM."""
    fail, ok = table[table.split == "test_fail"], table[table.split == "holdout_ok"]
    labels = [f"failure: {o}" for o in OUTCOMES] + ["success: false alarm"]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for shift, name, label, color in ((-0.2, "raw", "raw accel", ORANGE), (0.2, "cusum", "accel + CUSUM", BLUE)):
        counts = [(int((fail[f"{name}_outcome"] == o).sum()), len(fail)) for o in OUTCOMES]
        counts.append((int(ok[f"{name}_alarm"].notna().sum()), len(ok)))
        for y, (n, total) in enumerate(counts):
            ax.barh(y + shift, 100 * n / total, 0.38, color=color, label=label if y == 0 else None)
            ax.annotate(f"{n}/{total}", (100 * n / total, y + shift), textcoords="offset points", xytext=(4, -3), fontsize=7)
    ax.axhline(len(OUTCOMES) - 0.5, color=MUTED, linewidth=0.8)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("episodes (%), whole episodes")
    ax.legend(loc="upper right")
    save(fig, RESULTS / "e8_ablation")


def main() -> None:
    episodes = load_episodes(tasks=list(MONITOR_TASKS))
    d, length = deadline(episodes), window(episodes)
    fail, ok = split_of(episodes, "test_fail"), split_of(episodes, "holdout_ok")
    raw, cus = Raw(episodes, length), Monitor(episodes, "accel", length)
    reference = json.loads((RESULTS / "e7_diagnosis.json").read_text())["calibration"]
    assert np.isclose(cus.k["eta"], reference["eta"]), "not the calibration of E7"
    assert first_above(np.array([0.0, 2.0]), 1.0) == 1

    result = {"D": d, "window": length, "calibration": {"raw": raw.k, "cusum": cus.k}}
    for name, m in (("raw", raw), ("cusum", cus)):
        result[name] = {"window": evaluate(m, fail, ok, d, length), "whole": evaluate(m, fail, ok, d, None),
                        "controls": controls(m, fail, ok, d, length), "delay": delays(m, fail),
                        "by_task": {t: evaluate(m, [e for e in fail if e.task == t], [e for e in ok if e.task == t], d, None)
                                    for t in MONITOR_TASKS}}
    result["cusum_minus_raw"] = {"window": differences(raw, cus, fail, ok, length), "whole": differences(raw, cus, fail, ok, None)}
    table = episode_rows(raw, cus, episodes, length)
    result["focus"] = {"window": focus(table, "_window"), "whole": focus(table, "")}
    result["resets"] = reset_summary(table)

    (RESULTS / "e8_ablation.json").write_text(json.dumps(result, indent=1))
    table.to_csv(RESULTS / "e8_episodes.csv", index=False)
    figure(table)

    for name in ("raw", "cusum"):
        for part in ("window", "whole"):
            r = result[name][part]
            print(name, part, {k: round(r[k]["episodes"][0], 3) for k in ("auroc", "detection", "detection_without_early", "false_alarms")}, r["outcomes"])
        print(name, "delay", result[name]["delay"])
        print(name, "equal_length", result[name]["controls"]["equal_length"]["scenes"], "onset+4", result[name]["controls"]["onset_plus_4"])
        print(name, "by_task", {t: (r["outcomes"], r["false_alarms"]["episodes"][0]) for t, r in result[name]["by_task"].items()})
    print(json.dumps({k: result[k] for k in ("calibration", "cusum_minus_raw", "focus", "resets")}))


if __name__ == "__main__":
    main()
