"""Ids on the command line and the attempts already saved in results.csv."""

import csv
from pathlib import Path

def parse_ids(spec: str) -> list[int]:
    """Parse a list of ids written as single ids and inclusive ranges, e.g. '0-4,7,9' -> [0, 1, 2, 3, 4, 7, 9].

    Preconditions:
        - spec is non-empty and contains only non-negative integers and ranges a-b separated by commas
          (otherwise ValueError).

    Postconditions:
        - Returns the ids in the order written; duplicates are kept; a range with a > b gives no ids.
        - Ids are not checked against the number of tasks or init states of a suite.
    """
    ids = []
    for part in spec.split(","): # comma separates single ids or ranges
        if "-" in part: # range with both ends included
            start, end = part.split("-")
            ids.extend(range(int(start), int(end) + 1))
        else:
            ids.append(int(part))
    return ids

def load_done(csv_path: Path) -> dict[tuple, dict]:
    """Read the attempts already saved in results.csv, used to resume a run and to build the summary.

    Preconditions:
        - csv_path does not exist, or it was written by this script (header = CSV_FIELDS).

    Postconditions:
        - Returns {(suite, task_id, init_state, attempt): row}, empty if the file does not exist.
        - Keys are typed (str, int, int, int); row values are strings as read from the CSV (e.g. success is "True").
        - If the same attempt appears twice, the last row wins.
    """
    if not csv_path.exists():
        return {}
    with open(csv_path, newline="") as f:
        return {(r["suite"], int(r["task_id"]), int(r["init_state"]), int(r["attempt"])): r for r in csv.DictReader(f)} # DictReader returns every value as a string
