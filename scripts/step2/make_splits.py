"""Cal_OK / Holdout_OK / Test_Fail from the annotations, and the counts per task.

    python scripts/step2/make_splits.py
"""

import pandas as pd

from track6.episodes import ANNOTATIONS, MIN_CALIBRATION, MIN_HOLDOUT, SPLITS, eligible, make_splits

splits = make_splits(pd.read_csv(ANNOTATIONS))
splits.to_csv(SPLITS, index=False)
table = splits.groupby(["task", "split"]).size().unstack(fill_value=0)
table["in_H4"] = [eligible(row) for _, row in table.iterrows()]
print(table)
print(f"in_H4 needs at least {MIN_CALIBRATION} successes in cal_ok and {MIN_HOLDOUT} in holdout_ok")
