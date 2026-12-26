"""E0: the checks to pass before trusting any number. Exits with an error if one fails.

    python scripts/step1/e0_checks.py        -> results/step1/e0_checks.json
"""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from track6.data import TASKS, load_bank, run_dir
from track6.metrics import bootstrap, distance, recovery, seed_distance
from track6.model import GROUPS, N_LAYERS, Psi0Bench, graft
from track6.probes import episode_folds, probe_task

K, PAIRS = 4, 5  # noises per pair, pairs per task
OUT = Path("results/step1/e0_checks.json")


def valid_triples(bank, bench, task, rng, n):
    """n triples of rows (A, B, C) of a task, three episodes, with D(a_B) >= 3 D_seed and C at least as far from A as B."""
    dims, found = bench.valid_dims(), []
    for _ in range(40):
        eps = rng.permutation(bank.episodes(task))[:8]
        rows = [int(rng.choice(bank.rows(task, e))) for e in eps]
        state, noise = bench.state(bank.states[rows[0]]), bench.noises(rows[0], K)
        acts = [bench.act(bench.encode(bank.images[r], bank.instruction(r)).states[-1:], state, noise) for r in rows]
        d = np.array([distance(x, acts[0], dims).mean() for x in acts])
        far = [r for r, v in zip(rows[2:], d[2:]) if v >= d[1]]
        if d[1] >= 3 * seed_distance(acts[0], dims) and far:
            found.append((rows[0], rows[1], far[0]))
        if len(found) == n:
            return found
    raise SystemExit(f"{task}: only {len(found)} valid triples")


def main() -> None:
    results = []

    def check(name: str, passed: bool, **values) -> None:
        results.append({"check": name, "passed": bool(passed), **values})
        print(f"[{'ok' if passed else 'FAIL'}] {name} {values}", flush=True)

    bank = load_bank()
    bench = Psi0Bench(next(iter(TASKS)))
    rng = np.random.default_rng(0)

    parity, loop, identity, determinism, restored, lang_same, share, r_right, r_random = [], [], [], [], [], [], [], [], []
    sites = list(range(0, N_LAYERS, 3))
    for task in TASKS:
        bench.use_task(task)
        dims = bench.valid_dims()
        for i, (a, b, c) in enumerate(valid_triples(bank, bench, task, rng, PAIRS)):
            A, B, C = (bench.encode(bank.images[r], bank.instruction(r)) for r in (a, b, c))
            state, noise = bench.state(bank.states[a]), bench.noises(a, K)
            a_A = bench.act(A.states[-1:], state, noise)
            d_B = distance(bench.act(B.states[-1:], state, noise), a_A, dims).mean()
            spread = lambda finals: np.array([distance(bench.act(f[None], state, noise), a_A, dims).mean() for f in finals])  # D of every run, mean over the noises

            if i == 0:  # bit for bit, one run at a time
                one = noise[:1]
                ref = bench.act(A.states[-1:], state, one)
                loop.append(torch.equal(A.states[-1], A.native)) #it checks if our pipeline and the normal vlm produce the same output
                torch.manual_seed(bench.noise_seed(a, 0))  # the authors draw the same noise from the global generator
                official = bench.model.predict_action(observations=[[Image.fromarray(bank.images[a])]], states=state, instructions=[bank.instruction(a)],
                                                      num_inference_steps=bench.num_steps, traj2ds=None).cpu().numpy()
                parity.append(np.array_equal(official, ref)) #it checks if our pipeline and the normal psi-zero (then vlm + flow-matching) produce the same output
                determinism.append(np.array_equal(ref, bench.act(bench.encode(bank.images[a], bank.instruction(a)).states[-1:], state, one)))
                identity.append(all(np.array_equal(ref, bench.act(bench.run_from_sites(A, [(l, graft(A.states[l], A.states[l], A.group(g)))]), state, one))
                                    for l in range(N_LAYERS) for g in GROUPS))
                restored.append(np.array_equal(ref, bench.act(bench.run_from_sites(B, [(l, A.states[l]) for l in (3,)]), state, one)))
                lang_same.append(torch.equal(A.embeds[0][~B.img], B.embeds[0][~B.img]))  # control (c) of E2, at the embeddings

            share.append(spread(bench.run_from_sites(A, [(l, A.states[l]) for l in sites])).mean() / d_B)
            img = B.group("img")
            r_right.append(recovery(spread(bench.run_from_sites(B, [(l, graft(B.states[l], A.states[l], img)) for l in sites])), d_B).mean())
            r_random.append(recovery(spread(bench.run_from_sites(B, [(l, graft(B.states[l], C.states[l], img, match_norm=A.states[l][img])) for l in sites])), d_B).mean())

    check("layer loop = authors' forward, bit for bit", all(loop))
    check("chunk = Psi0Model.predict_action, bit for bit", all(parity))
    check("E0.1 identity patch, bit for bit (28 sites x 3 groups x 6 tasks)", all(identity))
    check("E0.1 identity patch in a batch: mean rounding below 2% of D(a_B)", np.mean(share) < 0.02, mean_share=float(np.mean(share)), worst_pair=float(np.max(share)))
    check("E0.2 determinism, bit for bit", all(determinism))
    check("whole stream of A copied into B after the last deepstack restores a_A, bit for bit", all(restored))
    check("same instruction -> same text embeddings", all(lang_same))
    check("E0.3 random frame: mean R of the img patch <= 0.1", np.mean(r_random) <= 0.1, pairs=len(r_random), R_random=float(np.mean(r_random)),
          R_random_median=float(np.median(r_random)), R_right=float(np.mean(r_right)))

    # E0.4 and E0.5: probe of the task on the last token, true and shuffled labels, folds by episode
    rows = np.concatenate([rng.choice(bank.rows(t), 60, replace=False) for t in TASKS])
    x = torch.stack([bench.encode(bank.images[r], bank.instruction(r)).states[-1, -1].float() for r in rows])
    labels = np.unique(bank.task[rows], return_inverse=True)[1]
    groups = np.unique([f"{t}/{e}" for t, e in zip(bank.task[rows], bank.episode[rows])], return_inverse=True)[1]
    folds = episode_folds(groups, labels, 5)
    leaks = sum(len(np.intersect1d(groups[folds == k], groups[folds != k])) for k in range(5))
    check("E0.5 no episode in both train and test", leaks == 0)
    true = probe_task(x, labels, groups, folds).mean()
    shuffled = []
    for s in range(20):
        r = np.random.default_rng(s)
        of_group = np.array([labels[groups == g][0] for g in range(groups.max() + 1)])
        fake = r.permutation(of_group)[groups]
        shuffled.append(probe_task(x, fake, groups, episode_folds(groups, fake, 5, seed=s)).mean())
    check("E0.4 probe with shuffled labels is at chance (1/6, within 0.05)", abs(np.mean(shuffled) - 1 / 6) < 0.05, true=float(true), shuffled=float(np.mean(shuffled)))

    # metrics on made-up data
    ref = rng.normal(size=(30, 36))
    d = np.ones(36, bool)
    est, low, high = bootstrap(np.repeat(rng.normal(size=20), 5), np.repeat(np.arange(20), 5))
    check("metrics: R(a_A) = 1, R(a_B) = 0, interval contains the mean", recovery(distance(ref, ref, d), 2.0) == 1 and recovery(2.0, 2.0) == 0 and low < est < high)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"checkpoints": {t: run_dir(t).name for t in TASKS}, "checks": results}, indent=1))
    if not all(r["passed"] for r in results):
        raise SystemExit("E0 not passed: do not go on")
    print(f"E0 passed -> {OUT}")


if __name__ == "__main__":
    main()
