"""E6, second part: how much accel, and the calibration with it, depends on the seed of the noise. Cal_OK only; needs the GPU.

    source env.sh
    python scripts/step2/e6_seeds.py capture --task OpenTrashCan     # rerun its Cal_OK rollouts in SIMPLE, keep what the policy read
    python scripts/step2/e6_seeds.py replay --task OpenTrashCan      # the same requests again, with the recorded seed and K others
    python scripts/step2/e6_seeds.py report                          # CPU: results/step2/e6_seeds.json and e6_seeds.{png,pdf}

The Step 2 recordings do not hold the exact image and robot state of a call, so capture reruns every Cal_OK rollout (same task, level,
condition and seed) and stores the requests with the previous chunk of the real-time chunking. A rerun does not repeat the recorded
episode (the simulator is not deterministic after the first call), so only reruns that succeed are kept, at most TRIES per episode;
nobody watched them, so a success after a missed attempt can be among them. replay sends the requests to the policy again:
observation and previous chunk stay fixed, only the noise changes.
capture and replay go one task at a time (one checkpoint each); report pools all tasks into one calibration, one D and one threshold, every task weighing the same. It measures the noise of one call given what came before, not how a
whole closed loop would drift with another seed. Both steps skip the files already written.
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from fastapi import Body, Request

from track6.accel import calibrate, cusum, episode_accel, first_above
from track6.episodes import MONITOR_TASKS as TASKS, ROLLOUTS, load_episodes
from track6.evaluation import window

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path("results/step2")
DATA = ROLLOUTS / "e6"
HORIZON = 20
LOG = ["level", "state", "attempt", "try", "success", "calls", "campaign_calls"]
SEEDS = tuple(range(100, 110))  # K = 10, none of them used by the campaign
TRIES = 3


def path(kind: str, task: str, e) -> Path:
    return DATA / kind / task / f"level{e.level}_state{e.episode}_attempt{e.attempt}.npz"


def cal_ok(task: str) -> list:
    return [e for e in load_episodes(tasks=[task]) if e.split == "cal_ok"]


def captured(task: str) -> list:
    """Cal_OK episodes with a successful rerun."""
    return [e for e in cal_ok(task) if path("observations", task, e).exists()]


def server_class():
    from psi.deploy.helpers import RequestMessage

    from psi0.policy_server import HarnessServer

    class CaptureServer(HarnessServer):
        """Keeps, for every call, the request as it arrived, the chunk the RTC conditioned on and the velocities."""

        calls_read: list

        def begin_episode(self, seed: int):
            super().begin_episode(seed)
            self.calls_read = []

        def predict_action(self, payload: dict = Body(...), http_request: Request = None):  # type: ignore[assignment]
            request = RequestMessage.deserialize(copy.deepcopy(payload))
            history = request.history if isinstance(request.history, dict) else {}
            previous = None if self.previous_action is None or "reset" in history else self.previous_action.copy()
            response = super().predict_action(payload, http_request)
            self.calls_read.append({"images": {k: np.asarray(v, np.uint8) for k, v in request.image.items()},
                                    "state": np.asarray(request.state["states"], np.float32), "previous": previous,
                                    "instruction": self.last_instruction, "velocities": np.stack(self._velocities)})
            return response

    return CaptureServer


def capture(task: str, port: int) -> None:
    sys.path.insert(0, str(ROOT / "scripts/psi0"))
    from run_rollouts import run_episode

    from track6.data import ALL_TASKS, PSI_HOME, run_dir

    todo = [e for e in cal_ok(task) if not path("observations", task, e).exists()]
    if not todo:
        return
    server = server_class()(run_dir(task), rtc=True, action_exec_horizon=HORIZON)
    server.run_in_thread(port=port)
    args = argparse.Namespace(simple_dir="materials/SIMPLE", simple_python=os.path.abspath("materials/SIMPLE/.venv/bin/python"),
                              eval_data=str(PSI_HOME / "data/simple-eval"), port=port, sim_mode="mujoco", headless=True, max_episode_steps=None)
    log = DATA / f"capture_{task}.csv"  # every try, the failed ones included
    log.parent.mkdir(parents=True, exist_ok=True)
    tried = pd.read_csv(log) if log.exists() else pd.DataFrame(columns=LOG)
    for i, e in enumerate(todo):
        done = int(((tried.level == e.level) & (tried.state == e.episode) & (tried.attempt == e.attempt)).sum())
        for k in range(done, TRIES):
            server.begin_episode(e.attempt)  # the campaign seeds attempt a with a
            success, _ = run_episode(args, ALL_TASKS[task][0], e.level, e.episode)
            calls = server.calls_read
            row = [e.level, e.episode, e.attempt, k, success, len(calls), len(e.steps)]
            pd.DataFrame([row], columns=LOG).to_csv(log, mode="a", header=not log.exists(), index=False)
            print(f"[{i + 1}/{len(todo)}] {task} level {e.level} state {e.episode} attempt {e.attempt} try {k}: success {success}, "
                  f"{len(calls)} calls (campaign: {len(e.steps)})", flush=True)
            if success:
                save_requests(path("observations", task, e), calls)
                break


def save_requests(out: Path, calls: list) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"image_{k}": np.stack([c["images"][k] for c in calls]) for k in calls[0]["images"]}
    previous = next(c["previous"] for c in calls if c["previous"] is not None)
    np.savez_compressed(out, **arrays, states=np.stack([c["state"] for c in calls]),
                        previous=np.stack([np.full_like(previous, np.nan) if c["previous"] is None else c["previous"] for c in calls]),
                        velocities=np.stack([c["velocities"] for c in calls]), instruction=calls[0]["instruction"])


def replay(task: str) -> None:
    from psi.deploy.helpers import RequestMessage

    from track6.data import run_dir

    episodes = captured(task)
    todo = [e for e in episodes if not path("replay", task, e).exists()]
    if not todo:
        return
    server = server_class()(run_dir(task), rtc=True, action_exec_horizon=HORIZON)
    for i, e in enumerate(todo):
        with np.load(path("observations", task, e)) as data:
            obs = {k: data[k] for k in data.files}
        images = {k.removeprefix("image_"): v for k, v in obs.items() if k.startswith("image_")}
        requests = [RequestMessage(image={k: v[t] for k, v in images.items()}, instruction=str(obs["instruction"]),
                                   history={"reset": True} if t == 0 else {}, state={"states": obs["states"][t]}, condition={},
                                   gt_action=[], dataset_name="simple", timestamp="").serialize() for t in range(len(obs["states"]))]
        runs = []
        for seed in (e.attempt, *SEEDS):  # the first run repeats the recorded seed
            server.begin_episode(seed)
            for t, request in enumerate(requests):
                server.previous_action = None if np.isnan(obs["previous"][t]).all() else obs["previous"][t].copy()
                server.predict_action(copy.deepcopy(request), SimpleNamespace(client=None))
            runs.append(np.stack([c["velocities"] for c in server.calls_read]))
        accel = np.stack([episode_accel(v, e.horizon, e.frozen) for v in runs])  # (1 + K, T)
        out = path("replay", task, e)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, accel_same_seed=accel[0], accel=accel[1:], max_velocity_difference_same_seed=np.abs(runs[0] - obs["velocities"]).max())
        print(f"[{i + 1}/{len(todo)}] {task} level {e.level} state {e.episode} attempt {e.attempt}: replayed", flush=True)


def analyse() -> dict:
    episodes = load_episodes(tasks=list(TASKS))
    length = window(episodes)
    cal = [e for task in TASKS for e in captured(task)]
    replays, same_seed = [], []
    for e in cal:
        with np.load(path("replay", e.task, e)) as rep:
            replays.append(rep["accel"])
            same_seed.append(float(rep["max_velocity_difference_same_seed"]))
    tries = {task: pd.read_csv(DATA / f"capture_{task}.csv") for task in TASKS}
    tasks = np.array([e.task for e in cal])

    def noise(mine: list) -> dict:
        """Variance of accel over all calls of the window: what the seed explains against everything else (calls and episodes)."""
        accel = np.concatenate([a[:, :length] for a in mine], axis=1)  # (K, calls)
        seed_variance, total_variance = float(accel.var(axis=0, ddof=1).mean()), float(accel.var(ddof=1))
        return {"calls_in_window": accel.shape[1], "std_across_seeds": float(np.sqrt(seed_variance)),
                "std_total": float(np.sqrt(total_variance)), "share_of_variance_from_the_seed": seed_variance / total_variance}

    fits = [calibrate([a[k, :length] for a in replays], groups=tasks) for k in range(len(SEEDS))]  # the whole calibration with seed k
    campaign = [e for e in episodes if e.split == "cal_ok"]  # the campaign recordings, all of Cal_OK
    reference = calibrate([e.signal("accel")[:length] for e in campaign], groups=[e.task for e in campaign])
    same = calibrate([e.signal("accel")[:length] for e in cal], groups=tasks)  # the campaign again, on the replayed episodes only
    alarms, peaks = np.zeros((len(SEEDS), len(cal)), bool), np.zeros((len(SEEDS), len(cal)))
    for k in range(len(SEEDS)):
        for i, a in enumerate(replays):
            statistic = cusum(a[k, :length], reference["mu0"], reference["sigma"], reference["c"])
            peaks[k, i], alarms[k, i] = statistic.max(), first_above(statistic, reference["eta"]) is not None
    values = lambda name: np.array([f[name] for f in fits])
    return {
        "episodes": len(cal), "K": len(SEEDS), "window": length,
        "reruns": {task: {"cal_ok_episodes": len(cal_ok(task)), "reruns": len(t), "successful_reruns": int(t.success.sum()),
                          "calls_median_rerun_successes": float(t[t.success].calls.median()),
                          "calls_median_campaign": float(np.median([len(e.steps) for e in cal_ok(task)]))} for task, t in tries.items()},
        "replay_max_velocity_difference_same_seed": max(same_seed),
        "accel": {"all": noise(replays), **{task: noise([r for r, t in zip(replays, tasks) if t == task]) for task in TASKS}},
        "calibration_per_seed": {name: {"mean": float(values(name).mean()), "std": float(values(name).std(ddof=1)),
                                        "min": float(values(name).min()), "max": float(values(name).max()),
                                        "campaign": reference[name], "campaign_same_episodes": same[name]} for name in ("mu0", "sigma", "eta")},
        "with_the_campaign_threshold": {
            "cusum_peak_std_across_seeds_over_eta": float(peaks.std(axis=0, ddof=1).mean() / reference["eta"]),
            "false_alarms_per_seed": alarms.mean(axis=1).tolist(),
            "false_alarms_by_task": {task: float(alarms[:, tasks == task].mean()) for task in TASKS},
            "episodes_whose_alarm_depends_on_the_seed": int((alarms.any(axis=0) & ~alarms.all(axis=0)).sum())},
        "_plot": {task: np.concatenate([r[:, :length] for r, t in zip(replays, tasks) if t == task], axis=1) for task in TASKS},
    }


def report() -> None:
    from track6.plots import BLUE, ORANGE, plt, save

    result = analyse()
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for (task, accel), color in zip(result.pop("_plot").items(), (BLUE, ORANGE)):
        ax.plot(accel.mean(axis=0), accel.std(axis=0, ddof=1), ".", color=color, markersize=2, alpha=0.5, label=task)
    ax.set_title("All tasks together (Cal_OK)")
    ax.set_xlabel("accel of the call, mean over 10 seeds")
    ax.set_ylabel("std across seeds")
    ax.legend(markerscale=4)
    RESULTS.mkdir(parents=True, exist_ok=True)
    save(fig, RESULTS / "e6_seeds")
    (RESULTS / "e6_seeds.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("capture", "replay", "report"))
    parser.add_argument("--task", choices=TASKS, help="capture and replay run one task per process (one checkpoint on the GPU).")
    parser.add_argument("--port", type=int, default=22085)
    args = parser.parse_args()
    if args.step != "report" and not args.task:
        parser.error("capture and replay need --task")
    {"capture": lambda: capture(args.task, args.port), "replay": lambda: replay(args.task), "report": report}[args.step]()


if __name__ == "__main__":
    main()
