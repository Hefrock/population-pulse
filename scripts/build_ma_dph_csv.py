"""Convert a manually-downloaded MA DPH "Respiratory Disease Reporting" Excel
workbook into the ``timestamp,metric,value`` CSV that ``hospital.py``'s Tier 1
(``CACHED_PATH``) reads.

Source: https://www.mass.gov/info-details/viral-respiratory-illness-reporting
(previously at .../weekly-flu-report). The all-seasons workbook has a stable
download link: https://www.mass.gov/doc/respiratory-illness-reporting-dashboard-data/download
MA DPH has published two workbook
layouts, and both are accepted:

- "Respiratory Disease Reporting": a "Visits by week" sheet covering all
  prior seasons, counts in "Number of broad acute respiratory visits".
- "Viral Respiratory Illness" page export (from Dec 2026): a
  "Respiratory hospital visits" sheet covering the *current season only*,
  counts in "Number of acute respiratory visits". Same underlying series --
  settled weeks match the older layout to within ~0.5%.

Usage:
    python scripts/build_ma_dph_csv.py [--replace] path/to/workbook.xlsx [more files...]

By default the existing ``data/ma_dph_respiratory.csv`` is kept as the
lowest-priority input, so a current-season-only workbook adds and revises
weeks without erasing earlier seasons. Pass ``--replace`` to rebuild from
the given workbooks alone. Rows are de-duplicated by (timestamp, metric),
preferring the *last* file listed for any overlapping week -- pass the most
up-to-date file last. A newer file always wins, which is how upward
revisions to the provisional tail (see hospital.py) are picked up.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

OUT_PATH = Path("data/ma_dph_respiratory.csv")

# "Visits by week" Visit type -> our metric name (cities/boston.yaml hospital_demand.metrics)
_VISIT_TYPE_TO_METRIC = {
    "ED visits": "ed_visits_respiratory",
    "Admissions": "hospital_admissions_respiratory",
}


# Known workbook layouts: (sheet name, weekly-count column).
_LAYOUTS = [
    ("Visits by week", "Number of broad acute respiratory visits"),
    ("Respiratory hospital visits", "Number of acute respiratory visits"),
]


def _extract(path: Path) -> pd.DataFrame:
    sheets = pd.ExcelFile(path).sheet_names
    for sheet, value_col in _LAYOUTS:
        if sheet in sheets:
            break
    else:
        raise SystemExit(
            f"{path}: no recognised sheet (expected one of "
            f"{[s for s, _ in _LAYOUTS]}, found {sheets})"
        )
    df = pd.read_excel(path, sheet_name=sheet)
    df = df[(df["Group"] == "Statewide") & (df["Subgroup"] == "Statewide")]
    df = df[df["Visit type"].isin(_VISIT_TYPE_TO_METRIC)]

    return pd.DataFrame({
        "timestamp": pd.to_datetime(df["Week Start Date"]).dt.strftime("%Y-%m-%d"),
        "metric": df["Visit type"].map(_VISIT_TYPE_TO_METRIC),
        "value": df[value_col].astype(int),
    })


def main(argv: list[str]) -> None:
    replace = "--replace" in argv
    paths = [a for a in argv if a != "--replace"]
    if not paths:
        raise SystemExit("Usage: python scripts/build_ma_dph_csv.py [--replace] <workbook.xlsx> [...]")

    frames = [_extract(Path(p)) for p in paths]
    if not replace and OUT_PATH.exists():
        frames.insert(0, pd.read_csv(OUT_PATH, dtype={"timestamp": str}))
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["timestamp", "metric"], keep="last")
    combined = combined.sort_values(["metric", "timestamp"]).reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(combined)} rows to {OUT_PATH}")
    for metric, group in combined.groupby("metric"):
        print(f"  {metric}: {len(group)} weeks, {group['timestamp'].min()} -> {group['timestamp'].max()}")


if __name__ == "__main__":
    main(sys.argv[1:])
