"""Tables, figures and the answer to H1 from the distances of E2.

    python scripts/step1/e2_report.py   -> results/step1/e2_summary.json, e2_curves.csv, e2_*.png/.pdf
"""

import csv
import json
from pathlib import Path

import numpy as np

from track6.data import TASKS
from track6.metrics import bootstrap
from track6.plots import AQUA, BLUE, INK, MUTED, ORANGE, curve, layer_axis, plt, save

RESULTS = Path("results/step1")
EARLY, LATE = range(0, 10), range(18, 28)
FAMILIES = {"same": "same task (only the image differs)", "cross": "different task (image and instruction differ)"}


def load() -> dict:
    pairs = {int(p["pair"]): p for p in csv.DictReader(open(RESULTS / "e1_pairs.csv"))}
    parts = [np.load(f"outputs/step1/e2/{t}.npz") for t in TASKS]
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("pair", "condition", "site", "d", "d_b")}
    data["metrics"] = list(parts[0]["metrics"])
    for key in ("family", "task", "episode"):
        data[key] = np.array([pairs[i][key] for i in data["pair"]])
    return data


def main() -> None:
    data = load()
    share = data["d"] / data["d_b"]  # what is left (or lost, rev_*) of the distance between a_B and a_A
    r = np.where(np.char.startswith(data["condition"], "rev_")[:, None], share, 1 - share)  # rev_*: fraction lost; the others: R
    conditions = list(dict.fromkeys(data["condition"]))

    def table(condition, family, metric=0, tasks=None):
        """(pairs, sites) matrix of R, with the episode and the task of every pair."""
        pick = (data["condition"] == condition) & (data["family"] == family) & (np.isin(data["task"], tasks) if tasks else True)
        sites = np.unique(data["site"][pick])
        ids = np.unique(data["pair"][pick])
        out = np.full((len(ids), len(sites)), np.nan)
        out[np.searchsorted(ids, data["pair"][pick]), np.searchsorted(sites, data["site"][pick])] = r[pick, metric]
        first = {i: k for k, i in reversed(list(enumerate(data["pair"])))}
        rows = [first[i] for i in ids]
        return sites, out, data["episode"][rows], data["task"][rows]

    curves, rows = {}, []
    for family in FAMILIES:
        for c in conditions:
            sites, m, ep, task = table(c, family)
            est, low, high = bootstrap(m, ep, task)
            curves[family, c] = (sites, est, low, high)
            rows += [[family, c, int(s), len(m), *(f"{v:.4f}" for v in x)] for s, *x in zip(sites, est, low, high)]
    with open(RESULTS / "e2_curves.csv", "w", newline="") as f:
        csv.writer(f).writerows([["family", "condition", "site", "pairs", "value", "low", "high"], *rows])

    def blocks(condition, family, metric=0, tasks=None):
        sites, m, ep, task = table(condition, family, metric, tasks)
        b = np.stack([m[:, np.isin(sites, EARLY)].mean(1), m[:, np.isin(sites, LATE)].mean(1)], 1)
        est, low, high = bootstrap(np.column_stack([b, b[:, 0] - b[:, 1]]), ep, task)
        return {n: [round(float(v), 4) for v in x] for n, x in zip(("early", "late", "early_minus_late"), np.stack([est, low, high], 1))} | {"pairs": len(m)}

    def verdict(total, per_task):
        """H1 as written in docs/hypotheses.md."""
        ok = lambda b: b["early"][0] > 0.5 and b["late"][0] < 0.1 and b["early"][1] > b["late"][2]
        inverted = [t for t, b in per_task.items() if b["early_minus_late"][2] < 0]
        if total["late"][0] >= 0.3 or total["early"][0] < 0.2:
            return "refuted", inverted
        return ("supported" if ok(total) and sum(map(ok, per_task.values())) >= 4 and not inverted else "inconclusive"), inverted

    summary = {"H1": {}, "blocks": {}, "sensitivity_img": {}}
    for family in FAMILIES:
        per_task = {t: blocks("img", family, tasks=[t]) for t in TASKS if len(table("img", family, tasks=[t])[1])}
        total = blocks("img", family)
        answer, inverted = verdict(total, per_task)
        summary["H1"][family] = {"verdict": answer, "tasks_inverted": inverted, "all": total, "tasks": per_task}
        summary["blocks"][family] = {c: blocks(c, family) for c in conditions if c != "img_ds"}
        summary["sensitivity_img"][family] = {m: blocks("img", family, i) for i, m in enumerate(data["metrics"])} | {
            "with_deepstack_of_A_sites_0_1": [round(float(v), 4) for v in curves[family, "img_ds"][1]], "residual_only_sites_0_1": [round(float(v), 4) for v in curves[family, "img"][1][:2]]}
        print(f"\nH1, {family}: {answer}", "inverted in" if inverted else "", *inverted)
        for c, b in summary["blocks"][family].items():
            print(f"  {c:11s} n={b['pairs']:3d}  early {b['early'][0]:6.3f} [{b['early'][1]:.3f}, {b['early'][2]:.3f}]   late {b['late'][0]:6.3f} [{b['late'][1]:.3f}, {b['late'][2]:.3f}]")
        for t, b in per_task.items():
            print(f"  img {t:13s} n={b['pairs']:3d}  early {b['early'][0]:6.3f}   late {b['late'][0]:6.3f} [{b['late'][1]:.3f}, {b['late'][2]:.3f}]")
        print("  metrics", {m: (b["early"][0], b["late"][0]) for m, b in summary["sensitivity_img"][family].items() if isinstance(b, dict)})
        print("  deepstack", summary["sensitivity_img"][family]["with_deepstack_of_A_sites_0_1"], "residual only", summary["sensitivity_img"][family]["residual_only_sites_0_1"])
    (RESULTS / "e2_summary.json").write_text(json.dumps(summary, indent=1))

    def panels(series, path, ylabel, dots=False):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3), sharey=True)
        for ax, (family, title) in zip(axes, FAMILIES.items()):
            for c, color, label in series:
                curve(ax, *curves[family, c], color, label, "o-" if dots else "-")
            ax.axhline(0, color=MUTED, linewidth=0.8)
            layer_axis(ax, "VLM layer after which the tokens are replaced")
            ax.set_title(title)
        axes[0].set_ylabel(ylabel)
        axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
        save(fig, RESULTS / path)

    panels([("img", BLUE, "image tokens"), ("lang", ORANGE, "text tokens"), ("last", AQUA, "last token")], "e2_groups", "recovery R")
    panels([("img", BLUE, "image patch, total"), ("img_text", ORANGE, "read through the text tokens"), ("img_direct", AQUA, "read from the image tokens")], "e2_img_routes", "recovery R")
    panels([("img", BLUE, "image tokens of A"), ("rand_img", ORANGE, "random frame, same norm"), ("wrong_img", AQUA, "A, site 14 layers away")], "e2_controls", "recovery R")
    panels([("rev_img", BLUE, "image tokens"), ("rev_lang", ORANGE, "text tokens"), ("rev_last", AQUA, "last token")], "e2_reverse", "distance created / D(a_B)")
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 4.4), sharex=True, sharey=True)
    for ax, t in zip(axes.flat, TASKS):
        for c, color, label in (("img", BLUE, "image tokens"), ("lang", ORANGE, "text tokens"), ("last", AQUA, "last token")):
            sites, m, ep, _ = table(c, "same", tasks=[t])
            curve(ax, sites, *bootstrap(m, ep), color, label)
        ax.axhline(0, color=INK, linewidth=0.6)
        layer_axis(ax, "")
        ax.set_title(f"{t} ({len(m)} pairs)")
    fig.supylabel("recovery R", fontsize=9)
    fig.supxlabel("VLM layer after which the tokens are replaced", fontsize=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
    fig.tight_layout()
    save(fig, RESULTS / "e2_tasks")


if __name__ == "__main__":
    main()
