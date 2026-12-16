"""Ingestion entry point.

Usage:
    python -m src.ingestion.run --city boston --start 2025-01-01 --end 2025-03-31

Pulls every signal for the given city via its provider, writes each to a Parquet
file under data/<city>/, and prints a short summary. Designed to be safe to run
repeatedly (it overwrites the per-signal files) and to be the thing a scheduled
GitHub Action calls.

The ``events`` signal additionally maintains ``events_archive.parquet``: each
day's upcoming-events snapshot is folded into a running history (see
``src/ingestion/events_archive.py``) rather than overwritten, so the events
signal slowly accumulates real date overlap with historical hospital_demand.

``transit``, ``transit_service_level``, ``weather``, ``bikeshare``,
``academic_calendar``, ``wastewater``, and ``hospital_demand`` all merge each
fetch into their existing parquet file in place (see
``src/ingestion/timeseries_archive.py``) instead of overwriting it, so a wide
one-time backfill plus the daily rolling fetch accumulate permanently rather
than being capped at the rolling window. This is also how
``transit_service_level`` (a single "right now" snapshot as its *primary*
source) builds up a history over time, and how ``wastewater`` absorbs
upstream revisions to already-fetched dates instead of getting stuck with a
stale value forever (the merge's "newer fetch wins" tie-break applies here on
purpose).

**Fallback tiers are never merged into existing history.** A fetcher that
falls back to synthetic sample data, or to a stand-in that measures something
different (MBTA live vehicles for ridership, Bluebikes bikes docked for trips),
marks its frame via ``src/ingestion/tiers.py``. For such a frame this keeps the
existing archive unchanged and only writes the fallback when there is no
history yet (offline/CI runs). Before this, synthetic weather overwrote three
real days, and vehicle and dock counts landed in the ridership series. Rows of
daily-stamped signals that aren't at local midnight (leftover snapshot rows)
are purged on every run, and each run records which signals fell back or
failed in ``data/<city>/ingest_status.json`` for the completeness check.

``transit_service_level`` is a *separate* signal from ``transit``, not a
fallback folded into it: it measures vehicles currently in service (a stock),
not fare-gate taps (a flow), so summing the two together in ``align()`` would
corrupt ``transit``'s meaning even though their route-label vocabularies
don't overlap enough to literally collide. See
``src/ingestion/mbta.py::fetch_transit_service_level`` for the full reasoning
-- this exists specifically because ``transit`` has a genuine 1-2 month
publication lag (MBTA's documented cadence) that no amount of retrying fixes.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv

from src.ingestion import completeness, events_archive, tiers, timeseries_archive
from src.providers import load_provider

load_dotenv()

DATA_BRANCH_BASE = os.environ.get(
    "POPULATION_PULSE_DATA_URL",
    "https://raw.githubusercontent.com/hefrock/population-pulse/data",
)

# Key columns for deduplicating accumulated timeseries signals (see
# timeseries_archive.merge). transit has multiple routes per timestamp;
# weather and bikeshare are one row per timestamp; wastewater has multiple
# pathogens per timestamp; hospital_demand has multiple metrics per
# timestamp; academic_calendar has multiple schools per timestamp.
#
# Every signal not listed here is overwritten outright by each run with
# whatever window was requested -- harmless for events (handled separately
# via events_archive) but a real bug for anything whose fetcher already
# returns real historical data: the daily cron's default trailing-365-day
# window would silently erode years of accumulated history back down to one
# year on its very next run. All six signals below already return full
# historical data from their live/curated sources, so all six need to
# accumulate rather than be overwritten.
TIMESERIES_KEY_COLUMNS = {
    "transit": ["timestamp", "route"],
    "transit_service_level": ["timestamp", "route"],
    "weather": ["timestamp"],
    "bikeshare": ["timestamp"],
    "academic_calendar": ["timestamp", "school"],
    "wastewater": ["timestamp", "pathogen"],
    "hospital_demand": ["timestamp", "metric"],
}

# The one legitimate exception: an *upcoming-events* snapshot with its own
# events_archive.parquet mechanism (see events_archive.py) instead of
# TIMESERIES_KEY_COLUMNS.
NOT_ACCUMULATED = {"events"}


def _check_archiving_coverage(signal_names) -> None:
    """Fail loudly if a signal is wired into ``run()`` but not accumulated.

    This is the exact bug class that silently erased years of wastewater and
    hospital_demand history: a signal returning real historical data that
    wasn't in ``TIMESERIES_KEY_COLUMNS``, so the daily cron's default
    trailing-365-day window overwrote it down to one year on every run. A new
    signal must be added to ``TIMESERIES_KEY_COLUMNS`` or ``NOT_ACCUMULATED``
    before it can ship.
    """
    uncovered = set(signal_names) - set(TIMESERIES_KEY_COLUMNS) - NOT_ACCUMULATED
    if uncovered:
        raise RuntimeError(
            f"{sorted(uncovered)} not in TIMESERIES_KEY_COLUMNS or NOT_ACCUMULATED -- "
            "every run, including the daily cron's default trailing-365-day "
            "window, would silently overwrite any accumulated history for "
            "this signal. Add it to one of the two in src/ingestion/run.py."
        )


def resolve_window(start: str | None, end: str | None) -> tuple[str, str]:
    """Fill a missing or blank ``start``/``end`` with the default window.

    A blank value is what a workflow_dispatch run passes when a field is left
    empty. Passed straight through, it became an invalid date for every
    fetcher: on 2026-12-15 that made the bikeshare and transit history fetches
    fail and fall back, and the academic calendar crash. ``start`` defaults to
    365 days before ``end``; ``end`` defaults to today.
    """
    start = (start or "").strip() or None
    end = (end or "").strip() or None
    end = end or date.today().isoformat()
    if start is None:
        start = (date.fromisoformat(end) - timedelta(days=365)).isoformat()
    return start, end


def run(city: str, start: str | None, end: str | None) -> dict:
    start, end = resolve_window(start, end)
    provider = load_provider(city)
    out_dir = Path("data") / city
    out_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, dict] = {}

    signals = {
        "transit": provider.fetch_transit,
        "transit_service_level": provider.fetch_transit_service_level,
        "bikeshare": provider.fetch_bikeshare,
        "weather": provider.fetch_weather,
        "events": provider.fetch_events,
        "academic_calendar": provider.fetch_academic_calendar,
        "wastewater": provider.fetch_wastewater,
        "hospital_demand": provider.fetch_hospital_demand,
    }
    _check_archiving_coverage(signals)

    print(f"Ingesting {provider.name} from {start} to {end}")
    for name, fetch in signals.items():
        try:
            df = fetch(start, end)
            tier = tiers.tier_of(df)
            status[name] = {"status": "fallback", "tier": tier} if tier else {"status": "ok"}
            path = out_dir / f"{name}.parquet"

            if name in TIMESERIES_KEY_COLUMNS:
                archive_url = f"{DATA_BRANCH_BASE}/data/{city}/{name}.parquet"
                existing = timeseries_archive.load_existing(path, archive_url, list(df.columns))
                if tier and not existing.empty:
                    print(
                        f"  {name:16s} fell back to {tier} data -- keeping the existing "
                        "archive unchanged (fallback data is never merged into history)."
                    )
                    df = existing
                else:
                    df = timeseries_archive.merge(existing, df, TIMESERIES_KEY_COLUMNS[name])
                df, dropped = completeness.drop_off_grid_rows(name, df, provider.timezone)
                if dropped:
                    print(f"  {name:16s} dropped {dropped} off-grid row(s) (not stamped at local midnight).")
                    status[name]["dropped_off_grid_rows"] = dropped

            df.to_parquet(path, index=False)
            print(f"  {name:16s} {len(df):6d} rows -> {path}")

            if name == "events":
                archive_path = out_dir / "events_archive.parquet"
                archive_url = f"{DATA_BRANCH_BASE}/data/{city}/events_archive.parquet"
                existing = events_archive.load_existing(archive_path, archive_url)
                archive = events_archive.merge(existing, df)
                archive.to_parquet(archive_path, index=False)
                print(f"  {'events_archive':16s} {len(archive):6d} rows -> {archive_path}")
        except Exception as exc:  # noqa: BLE001 - we want one bad source to not kill the run
            print(f"  {name:16s} FAILED: {exc}")
            status[name] = {"status": "failed", "error": str(exc)[:300]}

    (out_dir / completeness.STATUS_FILE).write_text(
        json.dumps({"start": start, "end": end, "signals": status}, indent=2), encoding="utf-8"
    )
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest population-pulse signals.")
    parser.add_argument("--city", default="boston", help="City slug (default: boston)")
    parser.add_argument("--start", default=None, help="ISO start date (default: 365 days before --end)")
    parser.add_argument("--end", default=None, help="ISO end date (default: today)")
    args = parser.parse_args()
    run(args.city, args.start, args.end)


if __name__ == "__main__":
    main()
