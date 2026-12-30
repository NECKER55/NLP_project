"""Rollouts of Psi0 in the SIMPLE simulator: n attempts for every (task, randomization level, evaluation episode).

    python scripts/psi0/run_rollouts.py --simple-dir materials/SIMPLE --simple-python materials/SIMPLE/.venv/bin/python
    python scripts/psi0/run_rollouts.py ... --tasks G1WholebodyXMovePickTeleop-v0 --levels 0-2 --episodes 0-9 --n-attempts 5 --save-activations

The policy is served from this process (lib/psi0/policy_server.py) and SIMPLE runs one episode at a time in its own environment,
with its own evaluation command. Every attempt is appended to results.csv as soon as it finishes: re-running the same
command resumes from where it stopped.
In results.csv the SIMPLE task is the suite and the randomization level is task_id.

Run so far only with --sim-mode mujoco (the checkpoints were trained on the images of Isaac Sim, so they fail there).
"""

import argparse
import csv
import os
import shutil
import subprocess
import time
from pathlib import Path

from psi0.activations import CAMERAS, Psi0ActivationRecorder
from psi0.policy_server import DEFAULT_PORT, HarnessServer
from psi0.runs import load_done, parse_ids
from track6.data import PSI_HOME

CSV_FIELDS = ["suite", "task_id", "task", "init_state", "attempt", "seed", "success", "steps", "head_video"]  # one row of results.csv = one attempt
SIM_CAMERA = "head_stereo_left"  # observation of SIMPLE that Psi0 reads, saved here as the camera CAMERAS[0]
FPS = 50  # control and video rate of the whole-body tasks of SIMPLE


def copy_video(source: Path, target: Path):
    """Copy a video of SIMPLE re-encoding it as H.264, which browsers play: without ffmpeg SIMPLE leaves MPEG-4 Part 2 files.

    Postconditions:
        - target exists (parent folder created) with the same frames and frame rate; if the re-encoding fails, it is a plain copy.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        import av

        with av.open(str(source)) as reader, av.open(str(target), "w") as writer:
            stream_in = reader.streams.video[0]
            stream_out = writer.add_stream("libx264", rate=stream_in.average_rate)
            stream_out.width, stream_out.height, stream_out.pix_fmt = stream_in.width, stream_in.height, "yuv420p"
            for frame in reader.decode(stream_in):
                writer.mux(stream_out.encode(frame.reformat(format="yuv420p")))
            writer.mux(stream_out.encode())
    except Exception as e:
        print(f"warning: could not re-encode {source} ({e}), copying it as it is", flush=True)
        shutil.copyfile(source, target)


def run_episode(args, task: str, level: int, episode: int) -> tuple[bool, Path | None]:
    """Run one evaluation episode in SIMPLE against the server of this process.

    Preconditions:
        - The server is listening on args.port; <args.eval_data>/<task>/dr-level-<level> is the evaluation set of the task.

    Postconditions:
        - Returns (success, video of the head camera or None).
        - SIMPLE's own outputs of the episode are under <args.simple_dir>/data/evals/ (videos) and data/evals_decoupled_wbc/ (log).
        - Raises RuntimeError if SIMPLE fails or leaves no result for the episode.
    """
    teleop = task.removesuffix("-v0").endswith("Teleop")  # the tasks collected by teleoperation use the decoupled whole-body controller
    module, agent = ("simple.cli.eval_decoupled_wbc", "psi0_decoupled_wbc") if teleop else ("simple.cli.eval", "psi0")
    data_dir = Path(args.eval_data).resolve() / task / f"dr-level-{level}"
    simple_dir = Path(args.simple_dir).resolve()
    stats = simple_dir / "data" / ("evals_decoupled_wbc" if teleop else "evals") / "eval_stats.txt"
    offset = stats.stat().st_size if stats.exists() else 0
    started = time.time()
    command = [args.simple_python, "-m", module, f"simple/{task}", agent, f"dr-level-{level}", "--host=127.0.0.1", f"--port={args.port}",
               f"--sim-mode={args.sim_mode}", "--headless" if args.headless else "--no-headless", "--data-format=lerobot",
               f"--data-dir={data_dir}", f"--episode-start={episode}", "--num-episodes=1"]
    if args.max_episode_steps:
        command.append(f"--max-episode-steps={args.max_episode_steps}")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}  # SIMPLE runs in its own environment, not in the one of Psi0
    result = subprocess.run(command, cwd=simple_dir, env={**env, "OMNI_KIT_ACCEPT_EULA": "Y"})
    line = next((l for l in stats.read_text()[offset:].splitlines() if l.startswith(f"episode_{episode}:")), None) if stats.exists() else None
    if line is None:  # the log has one line "episode_<i>: True|False" per finished episode; SIMPLE can exit with an error after writing it (its final report fails when the output is not a terminal)
        raise RuntimeError(f"SIMPLE (exit code {result.returncode}) left no result for episode {episode} in {stats}: {' '.join(command)}")
    success = line.split(":")[1].strip() == "True"
    videos = [v for v in simple_dir.glob(f"data/evals/{agent}/*/dr-level-{level}/episode_{episode}/{SIM_CAMERA}_*.mp4") if v.stat().st_mtime >= started - 1]
    return success, (max(videos, key=lambda v: v.stat().st_mtime) if videos else None)


def main() -> None:
    """Command-line entry point: run every attempt of the selection that is not in results.csv yet, 

    Preconditions:
        - env.sh has been sourced; a CUDA GPU with room for the model and the simulator is available.
        - SIMPLE is installed in its own environment (--simple-dir, --simple-python) and the evaluation sets of the tasks are
          in --eval-data (scripts/setup/psi0.sh); the checkpoint was trained on the tasks that are run.
        - If <out>/results.csv exists, it was written by this script (rows are matched only by task, level, episode and attempt).

    Postconditions:
        - <out>/results.csv has one row per attempt: suite is the SIMPLE task, task_id the randomization level, init_state the
          evaluation episode; rows already present are not rerun nor modified.
        - Unless --no-videos, the head camera video of each new attempt is in <out>/videos/<task>/task<level>/head/state<e>_attempt<a>.mp4.
        - With --save-activations, the activations of each new attempt are in .../activations/state<e>_attempt<a>.npz (also with --no-videos).
    """
    parser = argparse.ArgumentParser(description="Rollouts of Psi0 in SIMPLE.")
    parser.add_argument("--tasks", nargs="+", default=["G1WholebodyXMovePickTeleop-v0"], help="SIMPLE tasks (the checkpoint must have been trained on them).")
    parser.add_argument("--levels", default="0", help="Domain randomization levels to run: ids like 0-2 (0: distractors and materials, 1: + lighting, 2: + object position).")
    parser.add_argument("--episodes", default="0-4", help="Evaluation episodes (initial conditions) to run: ids like 0-9.")
    parser.add_argument("--n-attempts", type=int, default=5, help="Attempts per episode.")
    parser.add_argument("--seed", type=int, default=0, help="Attempt i uses seed + i for the noise the actions are sampled from.")
    parser.add_argument("--out", default="outputs/psi0_benchmark")
    parser.add_argument("--no-videos", action="store_true", help="Don't copy the videos of the attempts.")
    parser.add_argument("--simple-dir", default="materials/SIMPLE", help="Checkout of SIMPLE, the simulator runs from there.")
    parser.add_argument("--simple-python", default="materials/SIMPLE/.venv/bin/python", help="Python of the environment SIMPLE is installed in.")
    parser.add_argument("--eval-data", default=str(PSI_HOME / "data/simple-eval"), help="Folder with the evaluation sets, <task>/dr-level-<n>.")
    parser.add_argument("--sim-mode", default="mujoco_isaac", help="mujoco_isaac: Isaac Sim renders the cameras (what the checkpoints were trained on); mujoco: MuJoCo renders them, untextured.")
    parser.add_argument("--no-headless", dest="headless", action="store_false", help="Show the simulator window.")
    parser.add_argument("--max-episode-steps", type=int, default=None, help="Default: the limit of each task.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    HarnessServer.add_args(parser)
    Psi0ActivationRecorder.add_args(parser)
    args = parser.parse_args()
    args.simple_python = os.path.abspath(args.simple_python)  # not resolve(): the python of a venv is a symlink, following it leaves the venv

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "results.csv"
    done = load_done(csv_path)  # attempts of a previous (interrupted) run, they are skipped
    selection = [(task, level, episode) for task in args.tasks for level in parse_ids(args.levels) for episode in parse_ids(args.episodes)]
    todo = [(t, l, e, a) for t, l, e in selection for a in range(args.n_attempts) if (t, l, e, a) not in done]
    print(f"{len(selection)} episodes x {args.n_attempts} attempts: {len(todo)} to run, {len(selection) * args.n_attempts - len(todo)} already in {csv_path}", flush=True)

    if todo:
        server = HarnessServer.from_args(args)
        server.run_in_thread(port=args.port)
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        for i, (task, level, episode, attempt) in enumerate(todo):
            seed = args.seed + attempt
            server.begin_episode(seed)
            success, sim_video = run_episode(args, task, level, episode)
            instruction = server.last_instruction  # the one the policy was asked: SIMPLE's, or --instruction
            task_dir = out / "videos" / task / f"task{level}"
            video = task_dir / CAMERAS[0] / f"state{episode}_attempt{attempt}.mp4"
            if sim_video is not None and not args.no_videos:
                copy_video(sim_video, video)
            server.end_episode(
                task_dir / "activations" / f"state{episode}_attempt{attempt}.npz", task=instruction, success=success, suite=task, task_id=level,
                init_state=episode, attempt=attempt, seed=seed, fps=FPS, task_key=f"{task}/level-{level}", sim_mode=args.sim_mode,
                name=f"{task.removeprefix('G1Wholebody').removesuffix('-v0')}/lv{level}/s{episode}/a{attempt}")
            row = {"suite": task, "task_id": level, "task": instruction, "init_state": episode, "attempt": attempt, "seed": seed,
                   "success": success, "steps": server.step, "head_video": str(video) if video.exists() else ""}
            writer.writerow(row)
            f.flush()  # every attempt is on disk as soon as it ends
            done[(task, level, episode, attempt)] = row
            print(f"[{i + 1}/{len(todo)}] {task} level {level} episode {episode} attempt {attempt}: {'success' if success else 'failure'} ({server.calls} calls)", flush=True)


if __name__ == "__main__":
    main()
