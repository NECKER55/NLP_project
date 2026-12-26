"""E1: noise floor D_seed, distances between the actions of different inputs, and the valid pairs for E2.

    python scripts/step1/e1_noise_pairs.py   -> results/step1/e1_pairs.csv, e1_summary.json; every distance in outputs/step1/e1_distances.npz

For every task, one random frame A per episode. Against it, a pool of frames: the same task (other episodes) and the other five tasks.
The expert, the normalization and the robot state are always those of A: only the input of the VLM changes.
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from track6.data import TASKS, load_bank
from track6.metrics import bootstrap, distance, seed_distance
from track6.model import Psi0Bench

K = 8  # noises
POOL = {"same": 24, "cross": 15}  # frames compared with every A
PAIRS = {"same": 2, "cross": 1}  # valid pairs kept per A (at most)
RATIO = 3.0  # valid: D(a_B) >= RATIO * D_seed
FIELDS = ["pair", "family", "task", "episode", "a", "b", "c", "d_b", "d_c", "d_seed"]


def main() -> None:
    bank, rng = load_bank(), np.random.default_rng(1)
    bench = Psi0Bench(next(iter(TASKS)))
    pairs, rows = [], []  # rows: one per (A, other frame)
    seeds, state_effect = [], []
    for task in TASKS:
        bench.use_task(task)
        dims, episodes = bench.valid_dims(), bank.episodes(task)
        feats = {}

        def features(r):  # site 27; each frame is encoded once per task
            if r not in feats:
                feats[r] = bench.encode(bank.images[r], bank.instruction(r)).states[-1].clone()  # not a view: it would keep the 28 sites alive
            return feats[r]

        for e in episodes:
            a = int(rng.choice(bank.rows(task, e)))
            state, noise = bench.state(bank.states[a]), bench.noises(a, K)
            a_A = bench.act(features(a)[None], state, noise)
            d_seed = seed_distance(a_A, dims)
            seeds.append((task, e, a, d_seed))
            others = {"same": [int(rng.choice(bank.rows(task, o))) for o in rng.choice(np.delete(episodes, np.flatnonzero(episodes == e)), POOL["same"])],
                      "cross": [int(rng.choice(bank.rows(t, rng.choice(bank.episodes(t))))) for t in TASKS if t != task for _ in range(POOL["cross"] // 5)]}
            for family, pool in others.items():
                # frames of the same length share a batch: the instruction is the same inside a task
                d = np.empty(len(pool))
                for length in {len(features(r)) for r in pool}:
                    ids = [i for i, r in enumerate(pool) if len(features(r)) == length]
                    views = torch.stack([features(pool[i]) for i in ids]).repeat_interleave(K, 0)
                    chunks = bench.act(views, state, noise.repeat(len(ids), 1, 1)).reshape(len(ids), K, *a_A.shape[1:])
                    d[ids] = distance(chunks, a_A, dims).mean(1)
                rows += [(task, family, int(e), a, r, v, d_seed) for r, v in zip(pool, d)]
                valid = [i for i in range(len(pool)) if d[i] >= RATIO * d_seed]
                for i in valid[:PAIRS[family]]:
                    far = [j for j in range(len(pool)) if j != i and d[j] >= d[i] and bank.task[pool[j]] == bank.task[pool[i]]]
                    j = int(rng.choice(far)) if far else None  # C: random frame, at least as far from A as B
                    pairs.append([len(pairs), family, task, int(e), a, pool[i], "" if j is None else pool[j], f"{d[i]:.5f}", "" if j is None else f"{d[j]:.5f}", f"{d_seed:.5f}"])
            # how much the robot state alone moves the action: the image of A with the states of the first 8 frames of the pool
            swapped = bench.act(features(a)[None], torch.cat([bench.state(bank.states[r]) for r in others["same"][:8]]).repeat_interleave(K, 0), noise.repeat(8, 1, 1))
            state_effect.append((task, e, distance(swapped.reshape(8, K, *a_A.shape[1:]), a_A, dims).mean()))
        print(task, "done,", sum(p[2] == task for p in pairs), "pairs", flush=True)

    Path("results/step1").mkdir(parents=True, exist_ok=True)
    with open("results/step1/e1_pairs.csv", "w", newline="") as f:
        csv.writer(f).writerows([FIELDS, *pairs])
    table = np.array(rows, dtype=[("task", "U16"), ("family", "U8"), ("episode", int), ("a", int), ("b", int), ("d_b", float), ("d_seed", float)])
    np.savez("outputs/step1/e1_distances.npz", table=table)

    summary = {"K": K, "ratio": RATIO, "tasks": {}}
    for task in [*TASKS, "all"]:
        pick = lambda names: np.ones(len(names), bool) if task == "all" else np.array(names) == task
        s = [x for x in seeds if task in ("all", x[0])]
        ci = lambda values, clusters, strata: dict(zip(("mean", "low", "high"), map(float, bootstrap(values, clusters, strata))))
        entry = {"d_seed": ci([x[3] for x in s], [x[1] for x in s], [x[0] for x in s]), "d_seed_median": float(np.median([x[3] for x in s])),
                 "d_state": ci(*zip(*[(x[2], x[1], x[0]) for x in state_effect if task in ("all", x[0])]))}
        for family in POOL:
            t = table[(table["family"] == family) & pick(table["task"])]
            entry[family] = {"d_b": ci(t["d_b"], t["episode"], t["task"]), "d_b_median": float(np.median(t["d_b"])),
                             "share_valid": float((t["d_b"] >= RATIO * t["d_seed"]).mean()),
                             "pairs": sum(p[1] == family and task in ("all", p[2]) for p in pairs), "pairs_with_C": sum(p[1] == family and p[6] != "" and task in ("all", p[2]) for p in pairs)}
        summary["tasks"][task] = entry
        print(f"{task:13s} D_seed {entry['d_seed']['mean']:.3f} (median {entry['d_seed_median']:.3f}) | state {entry['d_state']['mean']:.3f} | "
              + " | ".join(f"{f}: D(a_B) {entry[f]['d_b']['mean']:.3f}, valid {entry[f]['share_valid']:.0%}, pairs {entry[f]['pairs']} (C: {entry[f]['pairs_with_C']})" for f in POOL))
    Path("results/step1/e1_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()


# A: frame di partenza (task, episodio).
# B: in 'same' è dello stesso task (altro episodio); in 'cross' è di un altro task.
# C: sempre dello stesso task di B, scelto a caso tra i candidati con d_c >= d_b.

# Task pair/triple quality summary (K=8, ratio=3.0):
#
#   Task         | d_seed (med/mean) | same valid | same C | cross C | Note
#   -------------+-----------------+------------+--------+---------+-----------------------------------------------
#   OpenTrashCan | 0.020 / 0.043   | 96.7%      | 40/40  | 12/19   | Very clean; low noise, full same-task C pool
#   BendPick     | 0.017 / 0.096   | 65.0%      | 33/36  | 7/14    | Skewed noise (outlier episodes), ok same C
#   BendHandover | 0.034 / 0.085   | 66.3%      | 31/35  | 10/16   | Similar to BendPick; cross C starts getting thin
#   Locomotion   | 0.062 / 0.073   | 61.9%      | 34/38  | 4/16    | Compact space, scarce cross C (small N risk)
#   HugContainer | 0.120 / 0.128   | 76.0%      | 34/38  | 6/16    | Highest noise, high d_b, tight cross C pool
#   XMovePick    | 0.046 / 0.073   | 72.9%      | 39/40  | 12/20   | Low d_state (0.181) vs d_b (0.462), good C coverage
#
# Field notes:
#   d_seed (med/mean) : action jitter from flow noise alone; big gap = outlier episodes
#   same valid        : share of same-task pairs passing d_b >= 3 * d_seed
#   same C            : pairs_with_C / pairs in same-task pool (no cross-task fallback)
#   cross C           : pairs_with_C / pairs in cross-task pool (harder to beat d_b)