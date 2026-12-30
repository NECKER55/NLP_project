"""Recorded demonstrations of the SIMPLE tasks, one episode at a time, read with the functions of track6.data."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from track6.data import dataset_meta, episode_table, episode_video, video_frames


@dataclass
class Demonstration:
    """One recorded episode: what the policy would have seen at every step, and what the demonstrator did."""
    index: int
    instruction: str
    states: np.ndarray  # (L, Ds) float32, the state the Psi0 checkpoints of SIMPLE are trained on (hands, arms, torso rpy, base height)
    actions: np.ndarray  # (L, Da) float32, the demonstrated action at every step
    video: Path  # video of the head camera, one frame per step
    fps: int
    _frames: list | None = None

    def frame(self, step: int) -> np.ndarray:
        """Head camera frame of a step, (H, W, 3) uint8. The video is decoded once, at the first call."""
        if self._frames is None:
            self._frames = list(video_frames(self.video))
        return self._frames[min(step, len(self._frames) - 1)]


class Demonstrations:
    """A dataset of demonstrations of one SIMPLE task."""

    def __init__(self, root: str | Path):
        """root is a LeRobot dataset of USC-PSI-Lab/psi-data (scripts/setup/psi0.sh)."""
        self.root = Path(root)
        self.info, self._tasks, self._video_key = dataset_meta(self.root)
        self.name, self.fps = self.root.name, int(self.info["fps"])

    def episode(self, index: int) -> Demonstration:
        """Load one demonstration; the video is decoded only when a frame is asked."""
        table = episode_table(self.root, self.info, index)
        return Demonstration(index=index, instruction=self._tasks[int(table["task_index"].iloc[0])],
                             states=np.stack(table["states"].to_numpy()).astype(np.float32),
                             actions=np.stack(table["action"].to_numpy()).astype(np.float32),
                             video=episode_video(self.root, self.info, self._video_key, index), fps=self.fps)
