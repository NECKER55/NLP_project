"""E3: skip four VLM layers at a time (their output is their input) and measure how far the action moves.

    python scripts/step1/e3_skip.py [--report-only]   -> outputs/step1/e3.npz, results/step1/e3_summary.json, e3_skip.png/.pdf
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from track6.data import TASKS, load_bank
from track6.metrics import bootstrap, distance, part_dims, seed_distance
from track6.plots import BLUE, INK, MUTED, plt, save

K, FRAMES = 4, 4  # noises, frames per episode
WINDOWS = [tuple(range(s, s + 4)) for s in range(0, 28, 4)]
METRICS = [("l2", "all"), ("cos", "all"), ("l2", "arms_hands"), ("l2", "locomotion")]
OUT, RESULTS = Path("outputs/step1/e3.npz"), Path("results/step1")


def measure() -> None:
    from track6.model import Psi0Bench

    bank, rng = load_bank(), np.random.default_rng(3)
    bench = Psi0Bench(next(iter(TASKS)))
    rows = {k: [] for k in ("task", "episode", "row", "d", "d_seed")}
    for task in TASKS:
        bench.use_task(task)
        dims = [(kind, part_dims(bench.valid_dims(), part)) for kind, part in METRICS]
        for e in bank.episodes(task):
            frames = bank.rows(task, e)
            for r in rng.choice(frames, min(FRAMES, len(frames)), replace=False):
                enc = bench.encode(bank.images[r], bank.instruction(r))
                runs = torch.stack([enc.states[-1]] + [bench.run(enc, skip=w)[-1] for w in WINDOWS])
                chunks = bench.act(runs.repeat_interleave(K, 0), bench.state(bank.states[r]), bench.noises(r, K).repeat(len(runs), 1, 1))
                chunks = chunks.reshape(len(runs), K, *chunks.shape[1:])
                rows["task"].append(task)
                rows["episode"].append(int(e))
                rows["row"].append(int(r))
                rows["d"].append(np.stack([distance(chunks[1:], chunks[0], d, kind).mean(1) for kind, d in dims], -1))  # (windows, metrics)
                rows["d_seed"].append([seed_distance(chunks[0], d, kind) for kind, d in dims])
        print(task, "done", flush=True)
    np.savez(OUT, **{k: np.array(v) for k, v in rows.items()})


def report() -> None:
    data = np.load(OUT)
    d, ep, task = data["d"], data["episode"], data["task"]
    reference = json.loads((RESULTS / "e1_summary.json").read_text())["tasks"]["all"]["same"]["d_b"]["mean"]
    early, late = [0, 1], [5, 6]  # windows L0-7, L20-27
    summary = {"frames": len(d), "windows": [f"L{w[0]}-{w[-1]}" for w in WINDOWS], "metrics": {}}
    for m, name in enumerate("/".join(x) for x in METRICS):
        columns = np.column_stack([d[:, :, m], d[:, early, m].mean(1), d[:, late, m].mean(1), data["d_seed"][:, m]])
        est, low, high = bootstrap(columns, ep, task)
        ratio = bootstrap(columns, ep, task, stat=lambda x: x[8] / x[7])
        last = bootstrap(columns, ep, task, stat=lambda x: x[6] / x[7])
        pack = lambda i: [round(float(v[i]), 4) for v in (est, low, high)]
        summary["metrics"][name] = {"D_skip": {w: pack(i) for i, w in enumerate(summary["windows"])}, "early": pack(7), "late": pack(8), "D_seed": pack(9),
                                    "late_over_early": [round(float(v), 4) for v in ratio], "L24-27_over_early": [round(float(v), 4) for v in last]}
    main_ = summary["metrics"]["l2/all"]
    main_["tasks"] = {t: {"D_skip": [round(float(v), 4) for v in d[task == t][:, :, 0].mean(0)],
                          "late_over_early": round(float(d[task == t][:, late, 0].mean() / d[task == t][:, early, 0].mean()), 4)} for t in TASKS}
    summary["H2_skip_condition"] = "met" if main_["late_over_early"][0] < 0.1 and main_["late"][2] < main_["early"][1] else (
        "opposite" if main_["late"][0] >= main_["early"][0] else "not met")
    (RESULTS / "e3_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))

    fig, ax = plt.subplots(figsize=(5.2, 3))
    est, low, high = (np.array([main_["D_skip"][w][i] for w in summary["windows"]]) for i in range(3))
    ax.bar(range(7), est, 0.62, color=BLUE)
    ax.errorbar(range(7), est, [est - low, high - est], fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    for y, label in ((main_["D_seed"][0], "another noise, same input"), (reference, "another image of the same task")): # media tra tutte le immagini del task
        ax.axhline(y, color=MUTED, linewidth=1, linestyle="--")
        ax.text(6.55, y, label, va="bottom", ha="right", fontsize=7.5, color=MUTED)
    ax.set_xticks(range(7), summary["windows"])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("VLM layers skipped")
    ax.set_ylabel("distance from the normal action")
    save(fig, RESULTS / "e3_skip")

# Dentro una singola metrica m (es. l2/all) e una singola finestra w (es. L0-3):
#   diff_0 = dist_m(normale_k0, skip_w_k0)
#   diff_1 = dist_m(normale_k1, skip_w_k1)
#   diff_2 = dist_m(normale_k2, skip_w_k2)
#   diff_3 = dist_m(normale_k3, skip_w_k3)
#   d[frame, w, m] = (diff_0 + diff_1 + diff_2 + diff_3) / 4
#
# Con le altre 3 metriche:
#   Ripeti esattamente lo stesso loop per cos/all, l2/arms_hands e l2/locomotion.
#   Alla fine hai un tensore d di forma (n_frames, 7_finestre, 4_metriche).
#
# late_over_early viene calcolato separatamente su ciascuna delle 4 metriche (mai fuse insieme);


# l2/all: quanto sono lontani i due punti nello spazio dei giunti. Se moltiplichi un movimento per $2$ (stessa identica traiettoria, ma il doppio più veloce/ampio), l2/all sale parecchio.
# cos/all: (o equivalente angolare): guarda solo l'angolo tra $u$ e $v$. Se moltiplichi un movimento per $2$ tenendo la stessa direzione, cos/all resta vicino a 0.
# l2/arms_hands vs l2/locomotion: impatto su manipolazione vs gambe/base; evita che un solo sotto-sistema mascheri l'altro.

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    if not parser.parse_args().report_only:
        measure()
    report()
