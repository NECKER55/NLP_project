"""Distribution of the Step 2 rollouts: outcomes, kinds of success and failure, splits, per task and level.

    python scripts/step2/data_overview.py

Reads data/step2/{annotations,splits}.csv, writes results/step2/data_overview.{png,pdf} and data_seeds.{png,pdf}.
The seed of a rollout is its `attempt` (scripts/step2/campaign.py: attempt i uses noise seed i); every task and level
is a full grid of 10 seeds x 10 initial conditions (`episode`).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ["task", "level", "episode", "attempt"]
ROWS = [("OpenTrashCan", 0), ("OpenTrashCan", 2), ("PushOfficeChair", 0), ("PushOfficeChair", 2)]
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
GREEN, VIOLET, RED, GRAY = "#008300", "#4a3aa7", "#e34948", "#b5b4ac"

# panel title -> [(value, legend label, color)]
PANELS = {
    "outcome": ("Esito (successo di SIMPLE)", [
        ("success", "successo", BLUE),
        ("failure", "fallimento", RED),
        ("excluded", "escluso (1, L2)", GRAY),
    ]),
    "success_type": ("Tipi di successo", [
        ("clean", "pulito", BLUE),
        ("recovered", "con tracce di fallimento (presa mancata, poi recuperata)", ORANGE),
        ("tipped", "con sedia inclinata all'arrivo", AQUA),
    ]),
    "failure_type": ("Tipi di fallimento", [
        ("failed_grasp", "presa fallita", BLUE),
        ("bad_approach", "avvicinamento sbagliato", ORANGE),
        ("dropped", "sedia sfuggita", AQUA),
        ("stuck_after_grasp", "bloccato dopo la presa", YELLOW),
        ("other", "sedia ribaltata", MAGENTA),
    ]),
    "split": ("Split per il monitor", [
        ("cal_ok", "calibrazione (successi)", BLUE),
        ("holdout_ok", "holdout (successi)", AQUA),
        ("test_recovered", "test recuperati", YELLOW),
        ("test_fail", "test fallimenti", RED),
        ("unused", "non usato (l'escluso)", GRAY),
    ]),
}


def load() -> pd.DataFrame:
    data = pd.read_csv(ROOT / "data/step2/annotations.csv")
    splits = pd.read_csv(ROOT / "data/step2/splits.csv")
    data = data.merge(splits[KEY + ["split"]], on=KEY, how="left", validate="one_to_one")
    assert data["split"].notna().all(), "rollouts without a split"

    used, ok = data.exclude == 0, data.success == 1
    data["outcome"] = "excluded"
    data.loc[used & ok, "outcome"] = "success"
    data.loc[used & ~ok, "outcome"] = "failure"

    data["success_type"] = None
    data.loc[used & ok, "success_type"] = "clean"
    data.loc[used & ok & (data.category == "ok_recovered"), "success_type"] = "recovered"
    # the tilted chair is only recorded in the free-text notes
    data.loc[used & ok & data.notes.str.contains("tipped on arrival", na=False), "success_type"] = "tipped"

    data["failure_type"] = data.category.where(used & ~ok)
    return data


def panel(ax, data: pd.DataFrame, column: str, title: str, series: list) -> None:
    table = pd.crosstab([data.task, data.level], data[column]).reindex(ROWS, fill_value=0)
    unknown = set(table.columns) - {value for value, _, _ in series}
    assert not unknown, f"{column}: values without a color: {unknown}"

    y = [0, 1, 2.4, 3.4]  # gap between the two tasks
    left = pd.Series(0, index=table.index)
    widest = table.sum(axis=1).max()
    for value, label, color in series:
        if value not in table:
            continue
        width = table[value]
        ax.barh(y, width, left=left, height=0.68, color=color, edgecolor=SURFACE, linewidth=1.5, label=label)
        for yi, start, n in zip(y, left, width):
            if n >= 0.03 * widest:
                ax.text(start + n / 2, yi, str(n), ha="center", va="center", fontsize=9,
                        color="white" if color in (BLUE, RED, GREEN, VIOLET) else INK)
        left = left + width
    for yi, total in zip(y, left):
        ax.text(total + 0.012 * widest, yi, f"n={total}", va="center", fontsize=8.5, color=MUTED)

    ax.set_yticks(y, [f"{task}  L{level}" for task, level in ROWS])
    ax.invert_yaxis()
    ax.set_xlim(0, widest * 1.09)
    ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.99), ncol=5, frameon=False, fontsize=8.5,
              handlelength=1, handleheight=1, labelcolor=MUTED, columnspacing=1.2)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.set_facecolor(SURFACE)


SEED_SERIES = [
    ("clean", "successo pulito", BLUE),
    ("traces", "successo con tracce (presa recuperata o sedia inclinata)", YELLOW),
    ("failure", "fallimento", RED),
    ("excluded", "escluso", GRAY),
]
FACTORS = {"attempt": ("seme", "condizione iniziale"), "episode": ("condizione iniziale", "seme")}
PERMUTATIONS = 20000


def spread(cell: pd.DataFrame, factor: str) -> tuple:
    """Standard deviation of the success rate between the levels of `factor`, its mean under the null hypothesis that
    the factor has no effect, and the permutation p-value. Outcomes are shuffled only inside each level of the other
    factor of the grid, so that its effect is kept."""
    other = "episode" if factor == "attempt" else "attempt"
    grid = cell.assign(y=cell.success.where(cell.exclude == 0)).pivot(index=other, columns=factor, values="y").to_numpy(float)
    observed = np.nanmean(grid, axis=0).std(ddof=1)
    rng = np.random.default_rng(0)
    null = np.array([np.nanmean(rng.permuted(grid, axis=1), axis=0).std(ddof=1) for _ in range(PERMUTATIONS)])
    p = (1 + (null >= observed - 1e-12).sum()) / (1 + PERMUTATIONS)
    return observed, null.mean(), p


def seed_figure(data: pd.DataFrame) -> pd.DataFrame:
    data = data.assign(kind=data.outcome)
    data.loc[data.success_type == "clean", "kind"] = "clean"
    data.loc[data.success_type.isin(["recovered", "tipped"]), "kind"] = "traces"

    fig, axes = plt.subplots(len(ROWS), 2, figsize=(11, 11.5), sharey=True, layout="constrained", facecolor=SURFACE)
    stats = []
    for axes_row, (task, level) in zip(axes, ROWS):
        cell = data[(data.task == task) & (data.level == level)]
        for ax, (factor, (name, _)) in zip(axes_row, FACTORS.items()):
            table = pd.crosstab(cell[factor], cell.kind)
            bottom = np.zeros(len(table))
            for value, label, color in SEED_SERIES:
                height = table.get(value, pd.Series(0, index=table.index)).to_numpy()
                ax.bar(table.index, height, bottom=bottom, width=0.72, color=color, edgecolor=SURFACE, linewidth=1.2, label=label)
                bottom += height
            observed, expected, p = spread(cell, factor)
            stats.append({"task": task, "level": level, "factor": name, "std": observed, "std_null": expected, "p": p})
            ax.axhline(10 * cell[cell.exclude == 0].success.mean(), color=INK, linewidth=1, linestyle="--")
            ax.set_title(f"{task} L{level}, per {name}\nstd {100 * observed:.0f} punti (dal caso: {100 * expected:.0f}), "
                         + ("p < 0.001" if p < 0.001 else f"p = {p:.3f}"), loc="left", fontsize=9.5, color=INK)
            ax.set_xticks(table.index)
            ax.set_xlabel(name, fontsize=8.5, color=MUTED, labelpad=1)
            ax.set_ylim(0, 10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(GRAY)
            ax.tick_params(length=0, labelsize=8.5, labelcolor=MUTED)
            ax.set_facecolor(SURFACE)
        axes_row[0].set_ylabel("rollout (su 10)", fontsize=8.5, color=MUTED)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=9,
               handlelength=1, handleheight=1, labelcolor=MUTED)
    fig.suptitle("Passo 2: variazione tra semi (sinistra) e tra condizioni iniziali (destra)\n"
                 "linea tratteggiata: tasso di successo medio", fontsize=12.5, color=INK)
    save(fig, "data_seeds")
    return pd.DataFrame(stats)


def save(fig, name: str) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(ROOT / f"results/step2/{name}.{suffix}", dpi=180, facecolor=SURFACE)


def main() -> None:
    data = load()
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(9.5, 11.5), layout="constrained", facecolor=SURFACE)
    for ax, (column, (title, series)) in zip(axes, PANELS.items()):
        panel(ax, data, column, title, series)
    fig.suptitle(f"Passo 2: distribuzione dei {len(data)} rollout per task e livello", fontsize=13.5, color=INK)

    save(fig, "data_overview")
    for column in PANELS:
        print(pd.crosstab([data.task, data.level], data[column], margins=True), end="\n\n")
    print(seed_figure(data).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
