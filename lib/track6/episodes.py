"""Closed-loop rollouts of Step 2, their annotations and the calibration / test splits.

outputs/step2/<domain>/<Task>/ is written by scripts/step2/campaign.py (results.csv, videos, activations);
data/step2/annotations.csv is written by hand (docs/annotation_guide.md) and is what is under version control.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from track6.accel import PREFIX, episode_accel

ROLLOUTS = Path("outputs/step2")
ANNOTATIONS = Path("data/step2/annotations.csv")
SPLITS = Path("data/step2/splits.csv")
KEY = ["task", "level", "episode", "attempt"]
FPS = 50
MONITOR_TASKS = ("OpenTrashCan", "PushOfficeChair")  # one monitor for all of them: pooled calibration, D and verdict
MIN_CALIBRATION = 9  # with alpha = 0.1 fewer episodes give an infinite threshold
MIN_HOLDOUT = 9
RTC_DELAY = 7  # rows frozen by the RTC of training, min(Ta // 2, Tp - Ta, max_delay - 1); for recordings that do not store it


@dataclass
class Episode:
    task: str
    level: int
    episode: int
    attempt: int
    success: bool
    split: str  # cal_ok, holdout_ok, test_fail or unused
    onset_step: int | None  # environment step where the failure begins (None: success, or not identifiable)
    steps: np.ndarray  # (T,) environment step of each call
    velocities: np.ndarray  # (T, S, Tp, Da)
    chunks: np.ndarray  # (T, Tp, Da)
    dispersion: np.ndarray  # (T,)
    horizon: int
    frozen: int

    @property
    def onset_call(self) -> int | None:
        return None if self.onset_step is None else int(np.searchsorted(self.steps, self.onset_step, side="right") - 1)

    def signal(self, name: str, prefix: int = PREFIX, dims: slice = slice(None)) -> np.ndarray:
        """One value per call: accel, dispersion (spread of 3 samples) or chunk_norm (RMS of the predicted chunk)."""
        if name == "accel":
            return episode_accel(self.velocities, self.horizon, self.frozen, prefix, dims)
        if name == "dispersion":
            return self.dispersion.astype(np.float64)
        if name == "chunk_norm":
            return np.sqrt((self.chunks.astype(np.float64) ** 2).mean(axis=(1, 2)))
        raise ValueError(name)


def activation_path(root: Path, row) -> Path:
    return root / row.task / "videos" / row.suite / f"task{row.level}" / "activations" / f"state{row.episode}_attempt{row.attempt}.npz"


def results(domain: str = "mujoco", root: Path = ROLLOUTS) -> pd.DataFrame:
    """One row per rollout found in outputs/step2/<domain>/*/results.csv."""
    tables = []
    for path in sorted((root / domain).glob("*/results.csv")):
        table = pd.read_csv(path).rename(columns={"task_id": "level", "init_state": "episode", "task": "instruction"})
        tables.append(table.assign(task=path.parent.name))
    if not tables:
        raise FileNotFoundError(f"no results.csv under {root / domain}: run scripts/step2/campaign.py")
    return pd.concat(tables, ignore_index=True)


def read_recording(path: Path) -> dict:
    with np.load(path) as data:
        import json

        meta = json.loads(str(data["metadata"]))
        velocities = data["denoise_velocities"]
        frozen = meta.get("rtc_inference_delay", RTC_DELAY) if meta["rtc_mode"] == "train" else 0
        return {"steps": data["step"], "velocities": velocities, "chunks": data["action_chunk"], "dispersion": data["action_dispersion"],
                "horizon": int(meta["action_exec_horizon"]), "frozen": int(frozen)}


def load_episodes(domain: str = "mujoco", tasks: list[str] | None = None, root: Path = ROLLOUTS) -> list[Episode]:
    """Annotated rollouts with their recordings. Rows whose split is "unused" are skipped."""
    notes, splits = pd.read_csv(ANNOTATIONS), pd.read_csv(SPLITS)
    table = results(domain, root).merge(notes[KEY + ["onset_step"]], on=KEY, how="left").merge(splits[KEY + ["split"]], on=KEY, how="inner")
    episodes = []
    for row in table.itertuples():
        if row.split == "unused" or (tasks and row.task not in tasks):
            continue
        episodes.append(Episode(row.task, row.level, row.episode, row.attempt, bool(row.success), row.split,
                                None if pd.isna(row.onset_step) else int(row.onset_step), **read_recording(activation_path(root / domain, row))))
    return episodes


def make_splits(annotations: pd.DataFrame, seed: int = 0, clean: bool = True) -> pd.DataFrame:
    """Per task and level: successes shuffled with `seed`, half to Cal_OK and the rest to Holdout_OK, so that both sets
    hold every level in the same proportion; every failure to Test_Fail.
    With clean, successes that needed a retry (category ok_recovered) go to Test_Recovered and are not used to calibrate;
    clean=False is the division fixed before the annotations, reported as a secondary result.
    Rows annotated exclude=1 (simulator glitch, ambiguous outcome) are unused. H4/H5 need eligible() on the pool of MONITOR_TASKS."""
    out = annotations[KEY + ["success"]].copy()
    out["split"] = "test_fail"
    out["success"] = out.success.astype(bool)  # 0/1 in the CSV: as integers they would be read as row labels
    out.loc[out.success, "split"] = "holdout_ok"
    if clean:
        out.loc[out.success & (annotations.category == "ok_recovered"), "split"] = "test_recovered"
    out.loc[annotations.exclude == 1, "split"] = "unused"
    for _, group in out[out.split == "holdout_ok"].groupby(["task", "level"]):
        order = np.random.default_rng(seed).permutation(group.sort_values(KEY).index.to_numpy())
        out.loc[order[:len(order) // 2], "split"] = "cal_ok"
    return out


def eligible(counts) -> bool:
    """counts maps a split to its number of episodes in the pool: enough successes to calibrate and to hold out."""
    return counts.get("cal_ok", 0) >= MIN_CALIBRATION and counts.get("holdout_ok", 0) >= MIN_HOLDOUT
