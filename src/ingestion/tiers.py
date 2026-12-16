"""Mark a fetched frame as coming from a fallback tier rather than the real source.

Every fetcher degrades gracefully (real source -> sometimes a second source ->
bundled sample) so one bad source can't kill the daily run. But ``run.py``
then *merges* each fetch into an accumulated history where the newer fetch
wins, so without a marker a fallback silently becomes "history":

- ``SAMPLE``: synthetic data. When Open-Meteo returned errors on three
  daily runs in Nov-Dec 2026, synthetic weather overwrote the real archive.
  The next runs repaired most of it, but three whole days survived because
  each run's window starts one day later than the previous one's.
- ``SNAPSHOT``: a real but *different* measure used as a stand-in (MBTA live
  vehicles in service for gated-entry ridership; Bluebikes bikes docked for
  daily trip counts). That's fine for a one-off view, but stored in a flow
  series it puts a stock in the wrong units (see CLAUDE.md's flow-vs-stock rule).

Fetchers call ``mark(df, SAMPLE | SNAPSHOT)`` on any fallback return.
``run.py`` keeps an existing archive unchanged when it gets a marked frame,
and only writes one when there is no history yet (offline/CI runs).
"""

from __future__ import annotations

import pandas as pd

ATTR = "fallback_tier"
SAMPLE = "sample"
SNAPSHOT = "snapshot"


def mark(df: pd.DataFrame, tier: str) -> pd.DataFrame:
    """Tag ``df`` (in place, and return it) as coming from fallback ``tier``."""
    df.attrs[ATTR] = tier
    return df


def tier_of(df: pd.DataFrame) -> str | None:
    """The fallback tier ``df`` was marked with, or ``None`` for real-source data."""
    return getattr(df, "attrs", {}).get(ATTR)
