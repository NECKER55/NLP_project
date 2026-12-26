"""E4: what is readable at every layer (linear probes), how much every layer changes the stream, and CKA between consecutive layers.

    python scripts/step1/e4_probes.py [--report-only]   -> outputs/step1/e4_features.npz, results/step1/e4_summary.json, e4_*.png/.pdf

Targets: the task (six classes) and the mean of the predicted chunk over time (normalized). The R2 of the action is measured inside
the task: activations and targets are centered with the train means of their task, or recognizing the task would be enough.
Needs the results of E2 (R of the patching) and E3 (layer skip) for the answers to H2 and H3.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from track6.data import TASKS, load_bank
from track6.metrics import bootstrap
from track6.plots import AQUA, BLUE, ORANGE, curve, layer_axis, plt, save
from track6.probes import center_by_task, episode_folds, linear_cka, probe_task, ridge_fold

K, FOLDS, N_LAYERS = 4, 5, 28
OUT, RESULTS = Path("outputs/step1/e4_features.npz"), Path("results/step1")


def record() -> None:
    from track6.model import GROUPS, Psi0Bench

    bank = load_bank()
    bench = Psi0Bench(next(iter(TASKS)))
    rows = {k: [] for k in ("row", "img", "last", "action", "valid", "update")}
    for task in TASKS: # per ogni frame di ogni episodio di ogni task salva tuto questo
        bench.use_task(task)
        valid = bench.valid_dims()
        for r in bank.rows(task):
            enc = bench.encode(bank.images[r], bank.instruction(r))
            updates = []
            bench.run(enc, updates=updates)
            states = enc.states.float()
            rows["row"].append(r)
            rows["img"].append(states[:, enc.img].mean(1).cpu().numpy()) # media dei token d'immagine: si passa da avere n token (immagine) con il proprio embedding a avere la media di tutti gli n embedding dei token immagine in un solo embedding.
            rows["last"].append(states[:, -1].cpu().numpy())
            rows["update"].append([[float(u[enc.group(g)].mean()) for g in GROUPS] for u in updates])
            rows["action"].append(bench.act(enc.states[-1:], bench.state(bank.states[r]), bench.noises(r, K)).mean((0, 1)))
            rows["valid"].append(valid)
        print(task, "recorded", flush=True)
    np.savez(OUT, **{k: np.array(v) for k, v in rows.items()})


def r2_rows(y: torch.Tensor, pred: torch.Tensor, valid: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Squared error and squared target of every row over its valid dimensions: R2 = 1 - sum(error) / sum(target)."""
    return (((y - pred) ** 2) * valid).sum(1).cpu().numpy(), ((y ** 2) * valid).sum(1).cpu().numpy()


def report() -> None:
    bank, data = load_bank(), np.load(OUT)
    tasks, episodes = bank.task[data["row"]], bank.episode[data["row"]]
    labels = np.unique(tasks, return_inverse=True)[1]
    groups = np.unique([f"{t}/{e}" for t, e in zip(tasks, episodes)], return_inverse=True)[1]
    folds = episode_folds(groups, labels, FOLDS)
    valid = torch.as_tensor(data["valid"]).double().cuda()
    action = torch.as_tensor(data["action"]).cuda().double() * valid
    label_of = np.array([labels[groups == g][0] for g in range(groups.max() + 1)])
    fake = np.random.default_rng(0).permutation(label_of)[groups]  # control: the task labels shuffled between episodes
    fake_folds = episode_folds(groups, fake, FOLDS)
    r2 = lambda m: 1 - m[0] / m[1]

    def action_r2(x, target):
        """R2 inside the task, the mean over the tasks of 1 - error / variance (clusters: episodes)."""
        error, total = np.empty(len(x)), np.empty(len(x))
        for k in range(FOLDS):
            train = folds != k
            xc, yc = center_by_task(x, tasks, train), center_by_task(target, tasks, train)
            pred = ridge_fold(xc, yc, groups, train, seed=k)
            error[~train], total[~train] = r2_rows(yc[~train], pred, valid[~train])
        return error, total
# Flusso completo da e4_probes.py (stesso motore ridge_fold -> _fit_predict):
# - Task:  e4 report() -> probe_task() -> one-hot -> ridge_cv() -> ridge_fold() -> _fit_predict() -> argmax == label -> bootstrap().
# - Chunk: e4 report() -> action_r2() (action mediato e centrato intra-task) -> ridge_fold() -> _fit_predict() -> R^2 + bootstrap manuale.
# Dentro ridge_fold():
#   1) val:  _fit_predict(fit, val, LAMBDAS) -> MSE per scegliere best_lambda.
#   2) test: _fit_predict(train, test, best_lambda)[0] -> predizione finale out-of-fold.
    results = {}
    for site in ("last", "img"):
        x_all = torch.as_tensor(data[site]).cuda()
        out = {k: [] for k in ("task", "task_shuffled", "action_r2", "action_r2_shuffled", "cka_next", "cka_next_within_task")}
        shuffled_rows = np.concatenate([np.random.default_rng(1).permutation(np.flatnonzero(tasks == t)) for t in np.unique(tasks)])
        back = np.empty(len(tasks), int)
        back[np.concatenate([np.flatnonzero(tasks == t) for t in np.unique(tasks)])] = shuffled_rows
        everything = np.ones(len(tasks), bool)
        for l in range(N_LAYERS):
            x = x_all[:, l]
            out["task"].append(bootstrap(probe_task(x, labels, groups, folds), episodes, tasks))
            out["task_shuffled"].append(bootstrap(probe_task(x, fake, groups, fake_folds), episodes, tasks))
            for name, target in (("action_r2", action), ("action_r2_shuffled", action[back])):
                error, total = action_r2(x, target)
                per_task = {t: 1 - error[tasks == t].sum() / total[tasks == t].sum() for t in TASKS}
                boot = []
                rng = np.random.default_rng(0)
                sums = {t: np.array([[error[(tasks == t) & (episodes == e)].sum(), total[(tasks == t) & (episodes == e)].sum()] for e in np.unique(episodes[tasks == t])]) for t in TASKS}
                for _ in range(2000):
                    boot.append(np.mean([r2(s[rng.integers(0, len(s), len(s))].sum(0)) for s in sums.values()]))
                out[name].append((np.mean(list(per_task.values())), *np.percentile(boot, [2.5, 97.5])))
            if l + 1 < N_LAYERS:
                out["cka_next"].append(linear_cka(x, x_all[:, l + 1]))
                out["cka_next_within_task"].append(linear_cka(center_by_task(x, tasks, everything), center_by_task(x_all[:, l + 1], tasks, everything)))
        results[site] = {k: np.round(np.array(v, float), 4).tolist() for k, v in out.items()}
        print(site, "probed", flush=True)

    update = {}
    for i, g in enumerate(("img", "lang", "last")):
        est, low, high = bootstrap(data["update"][:, :, i], episodes, tasks)
        update[g] = np.round(np.stack([est, low, high], 1), 4).tolist()

    # ---- H2: skip (E3), update norm, CKA
    skip = json.loads((RESULTS / "e3_summary.json").read_text())
    u = {g: np.array(update[g])[:, 0] for g in update}
    norm_ratio = {g: float(v[18:].mean() / v[:10].mean()) for g, v in u.items()}
    cka_late = {s: float(np.min(results[s]["cka_next"][18:])) for s in results}
    cka_late_within = {s: float(np.min(results[s]["cka_next_within_task"][18:])) for s in results}
    parts = {"skip": skip["H2_skip_condition"] == "met", "update_norm": all(norm_ratio[g] < 0.5 for g in ("img", "last")), "cka": all(v > 0.9 for v in cka_late.values())}
    h2 = "supported" if all(parts.values()) else "refuted" if skip["H2_skip_condition"] == "opposite" else "inconclusive"

    # ---- H3: probe next to R of the patching, same token group
    rows = list(csv.DictReader(open(RESULTS / "e2_curves.csv")))
    h3 = {"layers": {}}
    for family in ("same", "cross"):
        for site in ("last", "img"):
            r = {int(x["site"]): (float(x["value"]), float(x["low"]), float(x["high"])) for x in rows if x["family"] == family and x["condition"] == site}
            high_probe = [l for l in range(N_LAYERS) if results[site]["task"][l][0] > 0.9 or results[site]["action_r2"][l][0] > 0.7]
            h3["layers"][f"{family}/{site}"] = {"probe_high": high_probe, "probe_high_and_R_below_0.1": [l for l in high_probe if r[l][0] < 0.1],
                                                "same_with_interval_below_0.1": [l for l in high_probe if r[l][2] < 0.1],
                                                "action_probe_high_and_R_below_0.1": [l for l in high_probe if results[site]["action_r2"][l][0] > 0.7 and r[l][0] < 0.1]}

    # Tre filtri a imbuto sui layer con probe alto (high_probe: task > 0.9 o action_r2 > 0.7):
    # 1. probe_high_and_R_below_0.1: punto stima R < 0.1 (candidati base a basso recupero).
    # 2. same_with_interval_below_0.1: anche il bordo superiore high < 0.1 (basso R robusto all'incertezza; in pratica se hai R basso ma high bound anche lui basso, allora R nel complesso è alto).
    # 3. action_probe_high_and_R_below_0.1: come (1) ma con action_r2 > 0.7 e R < 0.1 (focus sull'azione, non sul task dato che a volte il task è più decodificabile).

    summary = {"frames": len(tasks), "probes": results, "update_norm": update,
               "H2": {"verdict": h2, "conditions": parts, "skip_late_over_early": skip["metrics"]["l2/all"]["late_over_early"], "update_norm_late_over_early": norm_ratio,
                      "min_cka_late": cka_late, "min_cka_late_within_task": cka_late_within}, "H3": h3}
    (RESULTS / "e4_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("H2", "H3")}, indent=1))
    for s in results:
        for k in ("task", "task_shuffled", "action_r2", "action_r2_shuffled"):
            print(f"{s:4s} {k:18s}", " ".join(f"{v[0]:.2f}" for v in results[s][k]))
        for k in ("cka_next", "cka_next_within_task"):
            print(f"{s:4s} {k:18s}", " ".join(f"{v:.2f}" for v in results[s][k]))
    for g in u:
        print(f"update {g:5s}", " ".join(f"{v:.2f}" for v in u[g]))

    layers = np.arange(N_LAYERS)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3), sharey=True)
    for ax, site, title in zip(axes, ("last", "img"), ("last token", "image tokens (mean for the probe)")):
        for k, color, label in (("task", AQUA, "probe: task accuracy"), ("action_r2", ORANGE, "probe: action R², inside the task")):
            curve(ax, layers, *np.array(results[site][k]).T, color, label)
        r = np.array([[float(x[k]) for k in ("value", "low", "high")] for x in rows if x["family"] == "same" and x["condition"] == site])
        curve(ax, layers, *r.T, BLUE, "patching: recovery R, same task")
        layer_axis(ax)
        ax.set_title(title)
    axes[0].set_ylabel("accuracy, R² or R")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, RESULTS / "e4_present_vs_used")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3))
    for g, color, label in (("img", BLUE, "image tokens"), ("lang", ORANGE, "text tokens"), ("last", AQUA, "last token")):
        curve(axes[0], layers, *np.array(update[g]).T, color, label)
    axes[0].set_ylabel("|h(l) − h(l−1)| / |h(l−1)|")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].set_title("how much each layer changes the stream")
    for s, color, label in (("img", BLUE, "image tokens"), ("last", AQUA, "last token")):
        axes[1].plot(layers[:-1], results[s]["cka_next"], color=color, linewidth=2, label=label)
        axes[1].plot(layers[:-1], results[s]["cka_next_within_task"], "--", color=color, linewidth=1.5, label=f"{label}, inside the task")
    axes[1].set_title("CKA between a layer and the next")
    axes[1].legend()
    for ax in axes:
        layer_axis(ax)
    fig.tight_layout()
    save(fig, RESULTS / "e4_updates_cka")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    if not parser.parse_args().report_only:
        record()
    report()
