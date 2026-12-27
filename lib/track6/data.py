"""Frames of the Isaac demonstrations, at the steps where Psi0 would be called (one call per chunk of 30 actions)."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHUNK = 30
TASKS = {  # short name -> (dataset folder, prefix of the checkpoint folder)
    "BendPick": ("G1WholebodyBendPickTeleop-v0", "g1wholebodybendpickteleop-v0"),
    "BendHandover": ("G1WholebodyBendHandoverTeleop-v0", "g1wholebodybendhandoverteleop-v0"),
    "Locomotion": ("G1WholebodyLocomotionPickBetweenTablesTeleop-v0", "g1wholebodylocomotionpickbetweentablesteleop-v0"),
    "OpenTrashCan": ("G1WholebodyOpenTrashCanTeleop-v0", "g1wholebodyopentrashcanteleop-v0"),
    "HugContainer": ("G1WholebodyPickAndPlaceAndHugContainerTeleop-v0", "g1wholebodypickandplaceandhugcontainerteleop-v0"),
    "XMovePick": ("G1WholebodyXMovePickTeleop-v0", "g1wholebodyxmovepick-v0"),
}
# Added in Step 2 to look for more tasks to monitor; Step 1 stays on the six above
EXTRA_TASKS = {name: (f"G1Wholebody{name}Teleop-v0", f"g1wholebody{name.lower()}teleop-v0")
               for name in ("OpenFaucet", "CloseDoor", "OpenOven", "PushOfficeChair")}
ALL_TASKS = {**TASKS, **EXTRA_TASKS}
PSI_HOME = Path(os.environ.get("PSI_HOME", ".cache/psi0"))
IMAGE_SIZE = (180, 320)  # resize of the model transform, the same in the six checkpoints (Psi0Bench checks it)


def dataset_dir(task: str) -> Path:
    return PSI_HOME / "data/simple" / ALL_TASKS[task][0]


def run_dir(task: str) -> Path:
    found = sorted((PSI_HOME / "cache/checkpoints/psi0/simple-checkpoints").glob(ALL_TASKS[task][1] + ".*"))
    if len(found) != 1:
        raise FileNotFoundError(f"{task}: expected one checkpoint folder, found {found}")
    return found[0]


@dataclass
class FrameBank:
    """One row per call of the policy: images (N, 180, 320, 3) uint8, states (N, Ds), task, episode and step of each row."""
    images: np.ndarray
    states: np.ndarray
    task: np.ndarray
    episode: np.ndarray
    step: np.ndarray
    instructions: dict

    def rows(self, task: str, episode: int | None = None) -> np.ndarray:
        mask = self.task == task
        return np.flatnonzero(mask if episode is None else mask & (self.episode == episode))

    def episodes(self, task: str) -> np.ndarray:
        return np.unique(self.episode[self.task == task])

    def instruction(self, row: int) -> str:
        return self.instructions[str(self.task[row])]


def dataset_meta(root: Path) -> tuple[dict, dict, str]:
    """(info, {task_index: instruction}, key of the video stream) of a LeRobot dataset."""
    info = json.loads((root / "meta/info.json").read_text())
    tasks = [json.loads(line) for line in (root / "meta/tasks.jsonl").read_text().splitlines() if line.strip()]
    video_key = next(k for k, v in info["features"].items() if v.get("dtype") == "video")
    return info, {t["task_index"]: t["task"] for t in tasks}, video_key


def demo_instruction(task: str) -> str:
    """Text of the demonstrations of a task, as written in the dataset."""
    return next(iter(dataset_meta(dataset_dir(task))[1].values()))


def episode_table(root: Path, info: dict, episode: int):
    import pandas as pd

    return pd.read_parquet(root / info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode))


def episode_video(root: Path, info: dict, video_key: str, episode: int) -> Path:
    return root / info["video_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode, video_key=video_key)


def video_frames(path: Path):
    """The frames of a video, (H, W, 3) uint8, one at a time."""
    import av

    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def load_bank(path: str | Path = "outputs/step1/frames.npz", episodes: int = 20) -> FrameBank:
    """Read the frame bank, or build it from the first `episodes` demonstrations of every task if the file does not exist."""
    path = Path(path)
    if not path.exists():
        build_bank(path, episodes)
    data = np.load(path)
    if int(data["n_episodes"]) != episodes:
        raise ValueError(f"{path} was built with {int(data['n_episodes'])} episodes per task, not {episodes}: delete it")
    return FrameBank(**{k: data[k] for k in ("images", "states", "task", "episode", "step")}, instructions=json.loads(str(data["instructions"])))


def build_bank(path: Path, episodes: int) -> None:
    from PIL import Image
    from torchvision.transforms import v2

    resize = v2.Compose([v2.Resize(IMAGE_SIZE), v2.CenterCrop(IMAGE_SIZE)])  # what the authors' server applies to the PIL frame
    columns = {k: [] for k in ("images", "states", "task", "episode", "step")}
    instructions = {}
    for task in TASKS:
        root = dataset_dir(task)
        info, texts, video_key = dataset_meta(root)
        instructions[task] = next(iter(texts.values())).lower()  # the authors' server lowercases it
        for e in range(episodes):
            states = np.stack(episode_table(root, info, e)["states"].to_numpy()).astype(np.float32)
            for t, frame in enumerate(video_frames(episode_video(root, info, video_key, e))):
                if t % CHUNK == 0 and t < len(states):
                    columns["images"].append(np.asarray(resize(Image.fromarray(frame))))
                    columns["states"].append(states[t])
                    columns["task"].append(task)
                    columns["episode"].append(e)
                    columns["step"].append(t)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.stack(v) for k, v in columns.items()}, instructions=json.dumps(instructions), n_episodes=episodes)
