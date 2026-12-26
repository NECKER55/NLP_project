"""E2: activation patching of the VLM residual stream, by token group and layer, on the valid pairs of E1.

    python scripts/step1/e2_patching.py [--limit N]   -> outputs/step1/e2/<task>.npz (one file per task: a finished task is not run again)
    python scripts/step1/e2_report.py                 -> tables and figures

Every row is one condition at one site, for one pair (A reference, B different). Conditions:
    img, lang, last       tokens of A copied into the run on B (main direction), 28 sites
    img_text, img_direct  the img patch split by what the expert reads: only the text tokens of the patched run (image tokens of the
                          plain run on B), or only its image tokens (text tokens of the plain run on B)
    img_ds                img patch that also carries the deepstack features of A (differs from img only at sites 0 and 1)
    rand_*                control: the tokens come from a random frame C, with the norms of those of A
    wrong_*               control: the tokens come from A, but from the site 14 layers away, with the norms of the right site
    rev_*                 other direction: tokens of B copied into the run on A (one pair out of 3); its distance is what the patch loses
Distances are from a_A, averaged over K noises that are the same in every condition.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from track6.data import TASKS, load_bank
from track6.metrics import distance, part_dims
from track6.model import GROUPS, N_LAYERS, Encoded, Psi0Bench, graft

K = 4
SITES = list(range(N_LAYERS))
CONTROL_SITES = SITES[::3]  # 0, 3, ..., 27
METRICS = [("l2", "all"), ("cos", "all"), ("l2", "arms_hands"), ("l2", "locomotion")]
OUT = Path("outputs/step1/e2")


def rescale(values: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """values with the norms of reference: token by token, or on average if the two have a different number of tokens."""
    v, r = values.float().norm(dim=-1, keepdim=True), reference.float().norm(dim=-1, keepdim=True)
    return (values.float() * (r / v if len(v) == len(r) else r.median() / v.median())).to(values.dtype)


def transplant(base: Encoded, source: Encoded, group: str, site: int, source_site: int | None = None, norms: Encoded | None = None) -> tuple[Encoded, torch.Tensor]:
    """Residual stream of base at site, with the tokens of a group taken from source: (run whose positions it uses, (S, D)).

    The text of two tasks has a different length: a lang patch then takes the layout of source, with the image and last tokens of base.
    """
    tokens = source.states[site if source_site is None else source_site][source.group(group)]
    if norms is not None:
        tokens = rescale(tokens, norms.states[site][norms.group(group)])
    if group != "lang" or len(source.img) == len(base.img):
        out = base.states[site].clone()
        out[base.group(group)] = tokens
        return base, out
    out = source.states[site].clone()
    out[source.group("lang")] = tokens
    for other in ("img", "last"):
        out[source.group(other)] = base.states[site][base.group(other)]
    return source, out


def run_pair(bench: Psi0Bench, A: Encoded, B: Encoded, C: Encoded | None, state, noise, reverse: bool) -> tuple[list, np.ndarray, np.ndarray, np.ndarray]:
    """Action chunks of every condition: ([(condition, site)], (rows, K, Tp, Da)), and those of A and B, (K, Tp, Da)."""
    plan = []  # (condition, site, layout, stream, deepstack)
    for site in SITES:
        for g in GROUPS:
            plan.append((g, site, *transplant(B, A, g, site), B.deepstack))
    plan += [("img_ds", site, *transplant(B, A, "img", site), A.deepstack) for site in (0, 1)]
    for site in CONTROL_SITES:
        for g in GROUPS:
            if C is not None:
                plan.append((f"rand_{g}", site, *transplant(B, C, g, site, norms=A), B.deepstack))
            plan.append((f"wrong_{g}", site, *transplant(B, A, g, site, source_site=(site + N_LAYERS // 2) % N_LAYERS, norms=A), B.deepstack))
            if reverse:
                plan.append((f"rev_{g}", site, *transplant(A, B, g, site), A.deepstack))

    finals = [None] * len(plan)
    for layout in {id(p[2]): p[2] for p in plan}.values():
        ids = [i for i, p in enumerate(plan) if p[2] is layout]
        for i, f in zip(ids, bench.run_from_sites(layout, [(plan[i][1], plan[i][3]) for i in ids], [plan[i][4] for i in ids])):
            finals[i] = f
    names = [(p[0], p[1]) for p in plan]
    for (name, site), f in list(zip(names, finals)):
        if name == "img":  # same image positions in f and B: the two halves of what the expert reads
            names += [("img_text", site), ("img_direct", site)]
            finals += [graft(f, B.states[-1], B.img), graft(B.states[-1], f, B.img)]

    chunks = [None] * len(finals)
    for length in {len(f) for f in finals}:
        ids = [i for i, f in enumerate(finals) if len(f) == length]
        x = bench.act(torch.stack([finals[i] for i in ids]).repeat_interleave(K, 0), state, noise.repeat(len(ids), 1, 1))
        for i, c in zip(ids, x.reshape(len(ids), K, *x.shape[1:])):
            chunks[i] = c
    return names, np.stack(chunks), bench.act(A.states[-1:], state, noise), bench.act(B.states[-1:], state, noise)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Pairs per task (default: all).")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bank = load_bank()
    pairs = list(csv.DictReader(open("results/step1/e1_pairs.csv")))
    bench = Psi0Bench(next(iter(TASKS)))
    for task in TASKS:
        if (out / f"{task}.npz").exists():
            print(task, "already done", flush=True)
            continue
        bench.use_task(task)
        dims = [(kind, part_dims(bench.valid_dims(), part)) for kind, part in METRICS]
        measure = lambda x, ref: np.stack([distance(x, ref, d, kind).mean(-1) for kind, d in dims], -1)  # (..., K, Tp, Da) -> (..., metrics)
        rows = {k: [] for k in ("pair", "condition", "site", "d", "d_b")}
        start, todo = time.time(), [p for p in pairs if p["task"] == task][:args.limit]
        for n, p in enumerate(todo):
            a, b = int(p["a"]), int(p["b"])
            A, B = (bench.encode(bank.images[r], bank.instruction(r)) for r in (a, b))
            C = bench.encode(bank.images[int(p["c"])], bank.instruction(int(p["c"]))) if p["c"] else None
            names, chunks, a_A, a_B = run_pair(bench, A, B, C, bench.state(bank.states[a]), bench.noises(a, K), reverse=n % 3 == 0)
            rows["pair"] += [int(p["pair"])] * len(names)
            rows["condition"] += [c for c, _ in names]
            rows["site"] += [s for _, s in names]
            rows["d"] += list(measure(chunks, a_A))
            rows["d_b"] += [measure(a_B, a_A)] * len(names)
            if n % 10 == 9 or n + 1 == len(todo):
                print(f"{task} {n + 1}/{len(todo)}, {(time.time() - start) / (n + 1):.1f} s per pair", flush=True)
        np.savez(out / f"{task}.npz", metrics=["/".join(m) for m in METRICS], **{k: np.array(v) for k, v in rows.items()})

# transplant: trapianta un gruppo di token a un layer intermedio e fa proseguire il VLM (causale).
# graft: taglia-e-cuci post-hoc sull'ultimo layer (senza ripassare il VLM) per separare via img/testo verso l'expert.
if __name__ == "__main__":
    main()
