"""Closed-loop MuJoCo rollouts of Psi0 (and replays of the Isaac demonstrations for E9), recording the velocities of the expert.

    source env.sh
    python scripts/step2/campaign.py --tasks BendPick OpenTrashCan --episodes 0-9 --levels 0 --attempts 1
    python scripts/step2/campaign.py --tasks BendPick --isaac 0-19

The server, the recorder and the SIMPLE runner are those of lib/psi0 and scripts/psi0 (run_rollouts.py and
replay_demonstrations.py), called as they are; everything is written under outputs/step2/ of this repository, except the
scratch files SIMPLE leaves in its own data/ folder. One task at a time: SIMPLE appends to a single log.
Rollouts already in results.csv are not run again.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

from track6.data import ALL_TASKS, demo_instruction, run_dir
from track6.episodes import ROLLOUTS

ROOT = Path(__file__).resolve().parents[2]
# The deployment setting of Step 2, the same for calibration and test (docs/hypotheses.md)
SETTINGS = ["--rtc", "--action-exec-horizon", "20", "--uncertainty-samples", "3", "--save-activations", "--ckpt-step", "40000",
            "--vlm-layers", "13", "27", "--expert-layers", "all"]


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", nargs="+", choices=list(ALL_TASKS), required=True)
    parser.add_argument("--episodes", default="0-9", help="Evaluation initial conditions of SIMPLE (0-9).")
    parser.add_argument("--levels", default="0", help="Domain randomization levels (0-2).")
    parser.add_argument("--attempts", type=int, default=1, help="Attempts per condition, attempt i uses noise seed i.")
    parser.add_argument("--isaac", default=None, metavar="EPISODES", help="Replay these Isaac demonstrations instead (E9).")
    parser.add_argument("--training-instruction", action="store_true",
                        help="Give the policy the text of its demonstrations instead of the one SIMPLE sends (they differ on XMovePick).")
    args = parser.parse_args()

    out = (ROLLOUTS / ("isaac" if args.isaac else "mujoco")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "campaign.json").write_text(json.dumps({"settings": SETTINGS, "commit": git("rev-parse", "HEAD"),
                                                   "uncommitted": git("status", "--short").splitlines()}, indent=1))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "lib")}  # without .deps: the runner uses the packages of the Psi0 environment only
    failed = []
    for task in args.tasks:
        common = [*SETTINGS, "--run-dir", str(run_dir(task).resolve()), "--out", str(out / task)]
        if args.isaac:
            command = ["python", "scripts/psi0/replay_demonstrations.py", "--dataset", str((Path(os.environ["PSI_HOME"]) / "data/simple" / ALL_TASKS[task][0]).resolve()),
                       "--episodes", args.isaac, *common]
        else:
            command = ["python", "scripts/psi0/run_rollouts.py", "--tasks", ALL_TASKS[task][0], "--sim-mode", "mujoco",
                       "--levels", args.levels, "--episodes", args.episodes, "--n-attempts", str(args.attempts), *common]
        if args.training_instruction:
            command += ["--instruction", demo_instruction(task)]
        print(f"=== {task}", flush=True)
        if subprocess.run(command, cwd=ROOT, env=env).returncode != 0:
            failed.append(task)
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main()
