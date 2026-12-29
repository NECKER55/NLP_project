"""E5: correctness of the accel monitor, to pass before any number of Step 2 is used.

    source env.sh
    python scripts/step2/e5_checks.py            # everything (the last check needs the GPU)
    python scripts/step2/e5_checks.py --no-gpu

1. Synthetic data: accel, CUSUM and conformal threshold behave as defined.
2. Recorded rollouts: the rows accel discards are exactly those the sampler freezes on the previous chunk;
   the monitor fed one call at a time gives bit by bit the values of the batch version.
3. Live policy: the recorded velocities generate the actions; the actions are identical with and without the recording.
4. Description, on Cal_OK only (no success/failure comparison): accel by joint group and by number of denoising steps.

Writes results/step2/e5_checks.json and e5_groups_prefix.{png,pdf}; exits with an error if a check fails.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from track6.accel import (PREFIX, AccelMonitor, accel_signal, calibrate, conformal_peak_threshold, cusum, episode_accel,
                          executed_rows, first_above, resets)
from track6.episodes import load_episodes
from track6.metrics import PARTS
from track6.plots import AQUA, BLUE, ORANGE, plt, save

RESULTS = Path("results/step2")
TASKS = ("OpenTrashCan", "PushOfficeChair")
PREFIXES = (7, 8, 9, 10)  # the range of E6
SAME_ROW = 0.01  # a frozen row differs from its source by bfloat16 rounding and the last Euler step (0.001 v) only
LIVE_CALLS = 6
checks = {}


def check(name: str, passed: bool, **info) -> None:
    checks[name] = {"passed": bool(passed), **info}
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {info or ''}", flush=True)


def synthetic() -> None:
    rng = np.random.default_rng(0)
    start, turn = rng.normal(size=(2, 4, 1, 30, 36))  # 4 calls
    steps = np.linspace(0, 1, 10)[None, :, None, None]
    straight = np.broadcast_to(start, (4, 10, 30, 36))
    bent = start + turn * steps
    check("accel_zero_on_a_straight_flow", np.all(accel_signal(straight) == 0))
    check("accel_positive_on_a_bent_flow", np.all(accel_signal(bent) > 0))
    check("accel_scale_free", np.allclose(accel_signal(7.5 * bent), accel_signal(bent), rtol=1e-12))
    # by hand: velocities 1, 2, 4 -> p * (1 + 2) / (1 + 2 + 4) = 9 / 7
    check("accel_hand_computed", np.isclose(accel_signal(np.array([1.0, 2, 4]).reshape(1, 3, 1, 1), prefix=3)[0], 9 / 7))
    ignored = bent.copy()
    ignored[:, PREFIX:] += 100  # steps after the prefix
    ignored[:, :, :10] += 100  # rows outside the selection
    check("accel_reads_only_prefix_and_rows",
          np.array_equal(accel_signal(ignored, rows=slice(10, 20)), accel_signal(bent, rows=slice(10, 20))))
    check("executed_rows", executed_rows(0, 20, 10) == slice(0, 20) and executed_rows(3, 20, 10) == slice(10, 20))

    spike = cusum(np.array([0, 0, 3, 0, 0, 0, 0, 0.0]), mu0=0, sigma=1, c=1)
    check("cusum_absorbs_a_spike", spike.max() == 2 and spike[-1] == 0 and resets(spike) == 1, resets=resets(spike))
    persistent = cusum(np.full(8, 2.0), mu0=0, sigma=1, c=1)
    check("cusum_grows_with_a_persistent_excess", np.array_equal(persistent, np.arange(1, 9.0)) and resets(persistent) == 0)
    check("eta_infinite_below_9_episodes", np.isinf(conformal_peak_threshold(np.arange(8.0))) and conformal_peak_threshold(np.arange(9.0)) == 8)


def recorded(episodes: list) -> None:
    """Over every annotated rollout of the two tasks."""
    found, worst = {}, 0.0
    for e in episodes:
        tail = e.chunks[:-1, e.horizon:]  # what is left of the chunk before: the sampler freezes its first rows
        error = np.abs(e.chunks[1:, :tail.shape[1]] - tail) / np.maximum(np.abs(tail), 1)
        error = error.max(axis=(0, 2))  # per row, over calls and dimensions
        d = int(np.argmax(error > SAME_ROW)) if (error > SAME_ROW).any() else len(error)
        found[d] = found.get(d, 0) + 1
        worst = max(worst, float(error[:e.frozen].max()))
    next_row = min(float((np.abs(e.chunks[1:, e.frozen] - e.chunks[:-1, e.horizon + e.frozen])).max()) for e in episodes)
    check("frozen_rows_are_as_assumed", list(found) == [episodes[0].frozen], rows_frozen_per_episode=found, max_error_frozen=worst,
          min_over_episodes_of_the_max_error_on_the_first_free_row=next_row)

    different, calls, alarms = 0, 0, 0
    for task in TASKS:
        mine = [e for e in episodes if e.task == task]
        k = calibrate([e.signal("accel") for e in mine if e.split == "cal_ok"])
        for e in mine:
            a = episode_accel(e.velocities, e.horizon, e.frozen)
            s = cusum(a, k["mu0"], k["sigma"], k["c"])
            monitor = AccelMonitor(k, e.horizon, e.frozen)
            out = [monitor.update(v) for v in e.velocities]
            alarm = first_above(s, k["eta"])
            same = (np.array_equal([o[0] for o in out], a) and np.array_equal([o[1] for o in out], s) and monitor.alarm_call == alarm
                    and [o[2] for o in out] == [alarm is not None and t >= alarm for t in range(len(a))])
            different += not same
            calls += len(a)
            alarms += alarm is not None
    check("streaming_equals_batch", different == 0, episodes=len(episodes), calls=calls, episodes_that_differ=different,
          episodes_with_alarm=alarms)


def live(episodes_frozen: int) -> None:
    """Same demonstration frames and seed, first with everything Step 2 records, then with the bare server of the authors."""
    from psi0.activations import Psi0ActivationRecorder
    from psi0.demonstrations import Demonstrations
    from psi0.policy_server import SAMPLING_METHODS, HarnessServer
    from track6.data import dataset_dir, run_dir

    parser = argparse.ArgumentParser()
    Psi0ActivationRecorder.add_args(parser)
    recorder_args = parser.parse_args(["--save-activations", "--vlm-layers", "13", "27", "--expert-layers", "all"])
    for task in TASKS:
        server = HarnessServer(run_dir(task), rtc=True, action_exec_horizon=20, recorder_args=recorder_args, uncertainty_samples=3)
        demo = Demonstrations(dataset_dir(task)).episode(0)

        inputs = []  # the noisy chunk the expert receives at every denoising step
        hook = server.model.action_header.register_forward_pre_hook(
            lambda module, args, kwargs: inputs.append(kwargs["joint_attention_kwargs"]["action_hidden_embeds"].float().cpu().numpy()[0]),
            with_kwargs=True)

        def run() -> np.ndarray:
            server.begin_episode(0)
            return np.stack([server.act(demo.frame(t), demo.states[t], demo.instruction, reset=t == 0)
                             for t in range(0, LIVE_CALLS * server.Ta, server.Ta)])

        with_recording = run()
        hook.remove()
        frames = server.recorder._frames
        recorded_calls = len(frames)
        sigmas = server.model.noise_scheduler.sigmas.cpu().numpy()  # (S + 1,)
        per_call, steps, frozen = 3 * (len(sigmas) - 1), len(sigmas) - 1, server.rtc_inference_delay  # 3 samples, the first is executed
        errors = []
        for i, frame in enumerate(frames):
            integrated = inputs[i * per_call] + np.tensordot(np.diff(sigmas), frame["denoise_velocities"], axes=1)
            free = 0 if i == 0 else frozen
            errors.append(np.abs(integrated[free:] - frame["action_chunk"][free:]).max())
        check(f"recorded_velocities_generate_the_actions_{task}",
              len(inputs) == LIVE_CALLS * per_call and frame["denoise_velocities"].shape[0] == steps and max(errors) < 0.05
              and frozen == episodes_frozen, max_error=float(max(errors)), frozen_rows=frozen)
        server.recorder.close()
        server.recorder, server.uncertainty_samples = None, 1
        for name in SAMPLING_METHODS:  # drop the wrappers of the server: the samplers of the model as the authors wrote them
            server.model.__dict__.pop(name, None)
        bare = run()
        difference = float(np.abs(with_recording - bare).max())
        check(f"actions_identical_with_and_without_recording_{task}", np.array_equal(with_recording, bare) and recorded_calls == LIVE_CALLS,
              max_difference=difference, calls=LIVE_CALLS)
        del server


def describe(episodes: list) -> dict:
    """accel on the successful calibration episodes: by joint group, by prefix, and where along the denoising the flow bends."""
    out = {}
    for task in TASKS:
        cal = [e for e in episodes if e.task == task and e.split == "cal_ok"]
        accel = pd.DataFrame({part: np.concatenate([e.signal("accel", dims=dims) for e in cal]) for part, dims in PARTS.items()})
        by_prefix = pd.DataFrame({p: np.concatenate([e.signal("accel", prefix=p) for e in cal]) for p in PREFIXES})
        bend = {}
        for part, dims in PARTS.items():
            # ||v_i - v_{i-1}|| over the mean speed, one row per call, over the rows accel reads
            v = [e.velocities[t][:, executed_rows(t, e.horizon, e.frozen)][..., dims].reshape(e.velocities.shape[1], -1).astype(np.float64)
                 for e in cal for t in range(len(e.velocities))]
            bend[part] = np.mean([np.linalg.norm(np.diff(x, axis=0), axis=1) / np.linalg.norm(x, axis=1).mean() for x in v], axis=0).tolist()
        old = np.concatenate([replace(e, frozen=e.velocities.shape[2] - e.horizon).signal("accel") for e in cal])  # rows 10-19
        out[task] = {"episodes": len(cal), "calls": len(accel),
                     "rows_10_19_instead": {"mean": float(old.mean()), "spearman_with_fixed": float(accel["all"].corr(pd.Series(old), method="spearman"))},
                     "groups": {part: {"mean": float(accel[part].mean()), "std": float(accel[part].std()),
                                       "spearman_with_all": float(accel[part].corr(accel["all"], method="spearman"))} for part in PARTS},
                     "prefix": {str(p): {"mean": float(by_prefix[p].mean()), "std": float(by_prefix[p].std()),
                                         "spearman_with_fixed": float(by_prefix[p].corr(by_prefix[PREFIX], method="spearman"))} for p in PREFIXES},
                     "bend_per_step": bend}
        print(task, json.dumps({k: out[task][k] for k in ("calls", "groups", "prefix", "rows_10_19_instead")}, indent=1))
    return out


def figure(description: dict) -> None:
    labels = {"all": "all 36 dims", "arms_hands": "arms and hands", "locomotion": "locomotion"}
    fig, axes = plt.subplots(1, len(TASKS), figsize=(8, 2.8), sharey=True)
    for ax, task in zip(axes, TASKS):
        for (part, label), color in zip(labels.items(), (BLUE, ORANGE, AQUA)):
            y = description[task]["bend_per_step"][part]
            ax.plot(range(1, len(y) + 1), y, color=color, linewidth=2, marker="o", markersize=3, label=label)
        ax.axvline(PREFIX - 0.5, color="#666666", linewidth=0.8, linestyle=":")
        ax.set_title(f"{task} (Cal_OK)")
        ax.set_xlabel("denoising step i")
        ax.set_yscale("log")
    axes[0].set_ylabel(r"$\|v_i - v_{i-1}\|$ / mean $\|v\|$")
    axes[0].legend()
    save(fig, RESULTS / "e5_groups_prefix")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-gpu", action="store_true", help="Skip the check on the live policy.")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    synthetic()
    episodes = load_episodes(tasks=list(TASKS))
    recorded(episodes)
    if not args.no_gpu:
        live(episodes[0].frozen)
    description = describe(episodes)
    figure(description)
    (RESULTS / "e5_checks.json").write_text(json.dumps({"checks": checks, "cal_ok_description": description}, indent=1))
    failed = [name for name, c in checks.items() if not c["passed"]]
    if failed:
        raise SystemExit(f"E5 FAILED: {failed}")
    print(f"E5 passed: {len(checks)} checks{' (live policy skipped)' if args.no_gpu else ''}")


if __name__ == "__main__":
    main()
