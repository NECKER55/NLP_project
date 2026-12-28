"""Open-loop run of Psi0 on recorded demonstrations: at every chunk the policy sees the frame and the state of the demonstration,
its actions are compared with the demonstrated ones and its activations are recorded. No simulator is needed.

    python scripts/psi0/replay_demonstrations.py --episodes 0-9 --save-activations --all-layers

The demonstrations are all complete executions and the policy never acts on the scene: this run shows what the network
does along a correct episode, not whether it would succeed (that is scripts/psi0/run_rollouts.py, in the simulator).
"""

import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np

from psi0.activations import CAMERAS, Psi0ActivationRecorder
from psi0.demonstrations import Demonstrations
from psi0.policy_server import HarnessServer
from psi0.runs import parse_ids

CSV_FIELDS = ["suite", "episode", "task", "steps", "calls", "l1", "l1_hold", "seconds", "head_video"]  # one row of results.csv = one demonstration


def main() -> None:
    """Command-line entry point: run the selected demonstrations and write errors, videos and activations.

    Preconditions:
        - env.sh has been sourced; a CUDA GPU is available; the checkpoint was trained on the task of the dataset.
        - The selected episode ids exist in the dataset.

    Postconditions:
        - <out>/results.csv has one row per demonstration (overwritten): l1 is the mean absolute error between the predicted
          and the demonstrated actions over the executed part of every chunk, l1_hold the same error for the trivial
          policy that repeats the demonstrated action of the first step of the chunk (how much the actions move in a chunk).
        - Unless --no-videos, the head camera video of each demonstration is copied to <out>/videos/<suite>/task0/head/state<e>_attempt0.mp4.
        - With --save-activations, <out>/videos/<suite>/task0/activations/state<e>_attempt0.npz exists (also with --no-videos),
          one row per call of the policy, marked as a success.
    """
    parser = argparse.ArgumentParser(description="Open-loop run of Psi0 on recorded demonstrations.")
    parser.add_argument("--dataset", required=True, help="Demonstrations in LeRobot format (a task of USC-PSI-Lab/psi-data).")
    parser.add_argument("--episodes", default="0-4", help="Demonstrations to run: ids like 0-4,7.")
    parser.add_argument("--seed", type=int, default=0, help="Episode e uses seed + e for the noise the actions are sampled from.")
    parser.add_argument("--out", default="outputs/psi0_replay")
    parser.add_argument("--no-videos", action="store_true", help="Don't copy the videos of the demonstrations.")
    HarnessServer.add_args(parser)
    Psi0ActivationRecorder.add_args(parser)
    args = parser.parse_args()

    data = Demonstrations(args.dataset)
    server = HarnessServer.from_args(args)
    task_dir = Path(args.out) / "videos" / data.name / "task0"  # same layout as run_rollouts: <suite>/task<id>/{camera,activations}/
    rows = []
    for e in parse_ids(args.episodes):
        episode = data.episode(e)
        start = time.perf_counter()
        server.begin_episode(args.seed + e)
        errors, hold = [], []
        for t in range(0, len(episode.states), server.Ta):  # the policy is called when the previous chunk is over, as in the simulator
            actions = server.act(episode.frame(t), episode.states[t], episode.instruction, reset=t == 0)
            target = episode.actions[t:t + server.Ta]  # shorter than the chunk at the end of the episode
            errors.append(np.abs(actions[:len(target)] - target).mean())
            hold.append(np.abs(target[:1] - target).mean())
        video = task_dir / CAMERAS[0] / f"state{e}_attempt0.mp4"
        if not args.no_videos:
            video.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(episode.video, video)
        calls = server.end_episode(
            task_dir / "activations" / f"state{e}_attempt0.npz", task=episode.instruction, success=True, suite=data.name, task_id=0,
            init_state=e, attempt=0, name=f"{data.name.removeprefix('G1Wholebody').removesuffix('-v0')}/demo{e}",
            task_key=f"{data.name}/demonstrations", fps=episode.fps, source="demonstration, open loop")
        rows.append({"suite": data.name, "episode": e, "task": episode.instruction, "steps": len(episode.states), "calls": calls,
                     "l1": f"{np.mean(errors):.5f}", "l1_hold": f"{np.mean(hold):.5f}", "seconds": f"{time.perf_counter() - start:.1f}",
                     "head_video": "" if args.no_videos else str(video)})
        print(f"episode {e:3d} | {len(episode.states)} steps, {calls} calls | L1 {np.mean(errors):.4f} (holding the first action: {np.mean(hold):.4f}) | {rows[-1]['seconds']} s", flush=True)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"mean L1 {np.mean([float(r['l1']) for r in rows]):.4f} over {len(rows)} demonstrations -> {Path(args.out) / 'results.csv'}")


if __name__ == "__main__":
    main()
