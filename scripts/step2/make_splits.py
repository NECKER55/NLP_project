"""Cal_OK / Holdout_OK / Test_Fail from the annotations, and the counts per task and in the pool of the monitor.

    python scripts/step2/make_splits.py
"""

import pandas as pd

from track6.episodes import ANNOTATIONS, MIN_CALIBRATION, MIN_HOLDOUT, MONITOR_TASKS, SPLITS, eligible, make_splits

splits = make_splits(pd.read_csv(ANNOTATIONS))
splits.to_csv(SPLITS, index=False)
table = splits.groupby(["task", "split"]).size().unstack(fill_value=0)
print(table)
pool = table.loc[list(MONITOR_TASKS)].sum()
print(f"all tasks together: {pool.to_dict()}, in H4: {eligible(pool)}")
print(f"H4 needs at least {MIN_CALIBRATION} successes in cal_ok and {MIN_HOLDOUT} in holdout_ok")
