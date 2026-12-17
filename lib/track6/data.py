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
PSI_HOME = Path(os.environ.get("PSI_HOME", ".cache/psi0"))
IMAGE_SIZE = (180, 320)  # resize of the model transform, the same in the six checkpoints (Psi0Bench checks it)


def dataset_dir(task: str) -> Path:
    return PSI_HOME / "data/simple" / TASKS[task][0]


def run_dir(task: str) -> Path:
    found = sorted((PSI_HOME / "cache/checkpoints/psi0/simple-checkpoints").glob(TASKS[task][1] + ".*"))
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
    import av
    import pandas as pd
    from PIL import Image
    from torchvision.transforms import v2

    resize = v2.Compose([v2.Resize(IMAGE_SIZE), v2.CenterCrop(IMAGE_SIZE)])  # what the authors' server applies to the PIL frame
    columns = {k: [] for k in ("images", "states", "task", "episode", "step")}
    instructions = {}
    for task in TASKS:
        root = dataset_dir(task)
        info = json.loads((root / "meta/info.json").read_text())
        instructions[task] = json.loads((root / "meta/tasks.jsonl").read_text().splitlines()[0])["task"].lower()  # the authors' server lowercases it
        video_key = next(k for k, v in info["features"].items() if v.get("dtype") == "video")
        for e in range(episodes):
            where = {"episode_chunk": e // info["chunks_size"], "episode_index": e, "video_key": video_key}
            states = np.stack(pd.read_parquet(root / info["data_path"].format(**where))["states"].to_numpy()).astype(np.float32)
            with av.open(str(root / info["video_path"].format(**where))) as container:
                for t, frame in enumerate(container.decode(video=0)):
                    if t % CHUNK == 0 and t < len(states):
                        columns["images"].append(np.asarray(resize(Image.fromarray(frame.to_ndarray(format="rgb24")))))
                        columns["states"].append(states[t])
                        columns["task"].append(task)
                        columns["episode"].append(e)
                        columns["step"].append(t)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.stack(v) for k, v in columns.items()}, instructions=json.dumps(instructions), n_episodes=episodes)
