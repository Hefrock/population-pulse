"""Academic-calendar population-driver fetcher.

Boston's population swells by roughly 150,000 students each fall and spring
semester — a population-flow driver at least as large as any single sporting
event, and one with a textbook epidemiological link ("school comes back into
session -> ILI ticks up a couple weeks later" is one of the most reliable
seasonal patterns in surveillance data). It's currently absent from the
pipeline's events/weather/transit trio.

Most of these schools publish term dates as PDFs or HTML pages that change
layout every year, so scraping them would be the most fragile fetcher in the
pipeline. This is a hand-curated reference CSV
(``data/boston_academic_calendar.csv``, columns: school, enrollment, term,
start_date, end_date, source) — the same "manual baseline" pattern already
used for ``boston_events.csv``. It needs a ~10-minute refresh once a year when
each school publishes its next academic calendar; a scheduled reminder (see
``.github/workflows/academic-calendar-reminder.yml``) opens an issue
annually so this doesn't silently drift stale between refreshes, which is
exactly what happened before that existed (see the project's 2026-08 sitrep).

Two schools are a known exception worth revisiting: Harvard and MIT both
publish a real ICS/iCalendar feed for their academic calendar (confirmed via
web research, not yet integrated — see the reminder issue template for the
candidate Harvard feed URL and why it wasn't wired in blind). If that gets
built out, those two rows could come from real ingestion instead of manual
entry; the other schools still need a genuine source-availability check
before assuming they're stuck as PDFs forever.

Date conventions, so the curated rows stay consistent:
  * ``start_date`` = first day of classes (move-in is a few days earlier; the
    ramp below absorbs that).
  * ``end_date``   = last day of final exams — the day students actually leave,
    which is the right edge for a "students in the city" signal (not the last
    day of *classes*, which is up to a week earlier).
The ``source`` column records provenance: ``verified-YYYY-MM`` means the dates
were cross-checked against the school's official registrar calendar; ``estimate``
means they follow the school's usual pattern but couldn't be confirmed; and
``prior-year-pattern`` marks historical terms reconstructed from typical timing.
The fetcher ignores this column — it's purely a curation aid.

For each school+term we build a daily 0..1 "in session" weight that ramps
linearly over RAMP_DAYS at move-in and move-out, rather than stepping
abruptly — that better matches how a real population surge arrives and
departs, and avoids an artificial one-day spike/cliff in the aligned series.
``enrollment * weight`` estimates how many of that school's students are
physically in the city on a given day; ``align()`` then sums the per-school
rows into one composite "students in city" index, exactly as it already sums
MBTA's per-route ridership into a single transit signal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAMP_DAYS = 7


def fetch_population_index(
    path: str | Path,
    start: str,
    end: str,
    timezone: str,
    ramp_days: int = RAMP_DAYS,
) -> pd.DataFrame:
    """Return a daily per-school "students present" series.

    Columns: ``timestamp``, ``school``, ``value`` (enrollment x in-session
    weight). Missing file returns an empty (correctly-typed) frame so the
    pipeline keeps running — this signal is optional, like manual events.
    """
    cols = ["timestamp", "school", "value"]
    csv_path = Path(path)
    if not csv_path.exists():
        print(f"[academic_calendar] No calendar file at {csv_path}; skipping population-driver signal.")
        return pd.DataFrame(columns=cols)

    terms = pd.read_csv(csv_path, parse_dates=["start_date", "end_date"])
    if terms.empty:
        return pd.DataFrame(columns=cols)

    days = pd.date_range(start, end, freq="D", tz=timezone)
    if days.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for school, group in terms.groupby("school"):
        enrollment = float(group["enrollment"].iloc[0])
        weight = np.zeros(len(days))
        for _, term in group.iterrows():
            weight = np.maximum(
                weight,
                _term_weight(days, term["start_date"], term["end_date"], ramp_days, timezone),
            )
        # Emit out-of-session days *within the span this school's calendar
        # covers* as 0. Skipping them left whole summers missing rather than
        # zero after align(), so they were dropped from the analysis instead
        # of counting as "students gone" -- the very signal this driver
        # measures. Outside the covered span (before the first listed term,
        # after the last) the school's status is unknown, so still no row.
        pad = pd.Timedelta(days=ramp_days)
        first = pd.Timestamp(group["start_date"].min()).tz_localize(timezone) - pad
        last = pd.Timestamp(group["end_date"].max()).tz_localize(timezone) + pad
        covered = (days >= first) & (days <= last)
        for ts, w in zip(days[covered], weight[covered]):
            rows.append({"timestamp": ts, "school": school, "value": enrollment * w})

    if not rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows).reset_index(drop=True)
    print(
        f"[academic_calendar] {df['school'].nunique()} schools, {len(df)} school-days "
        f"({df['timestamp'].min().date()} -> {df['timestamp'].max().date()})."
    )
    return df


def _term_weight(
    days: pd.DatetimeIndex,
    term_start,
    term_end,
    ramp_days: int,
    timezone: str,
) -> np.ndarray:
    """0..1 in-session weight: linear ramp up at move-in, down at move-out."""
    start = pd.Timestamp(term_start).tz_localize(timezone)
    end = pd.Timestamp(term_end).tz_localize(timezone)
    ramp = pd.Timedelta(days=ramp_days)

    weight = np.zeros(len(days))
    weight[(days >= start) & (days <= end)] = 1.0

    if ramp_days > 0:
        ramp_in = (days >= start - ramp) & (days < start)
        weight[ramp_in] = np.clip((days[ramp_in] - (start - ramp)) / ramp, 0, 1)

        ramp_out = (days > end) & (days <= end + ramp)
        weight[ramp_out] = np.clip(1 - (days[ramp_out] - end) / ramp, 0, 1)

    return weight
