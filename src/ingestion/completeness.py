"""Data-completeness check for the accumulated ``data/<city>/*.parquet`` files.

Every fetcher fails soft: a month that 404s or a source that times out is
logged and skipped so one bad source can't kill the daily run. The flip side
is that a skipped month disappears *silently* -- nothing downstream notices
an interior hole, because each series still ends on time. That is how
Bluebikes' Nov 2025 trip data went missing for a year (the operator uploaded
it under a different file name), and how academic-calendar summers came out
as missing weeks instead of zeros.

This module checks what's actually on disk after an ingest run:

- **gap**: missing days (daily signals) or missing Sunday-Saturday weeks
  (weekly signals) *inside* a series' history, checked per sub-series
  (route / school / pathogen / metric), since one missing route silently
  lowers ``align()``'s summed composite.
- **stale**: the latest data point is older than that source's normal
  publication delay.
- **empty** / **missing_file**: nothing there at all.
- **off_grid**: rows of a midnight-stamped daily signal at some other time,
  i.e. leftover snapshot rows from a fallback tier.

It also reports, as warnings, any signal that fell back or failed on this
run (from ``run.py``'s ``ingest_status.json``).

Which signals are daily vs. weekly and what they're split by is generic (it
lives in ``SIGNAL_SPECS`` here). How stale each *source* is allowed to get,
how many missing periods a snapshot signal tolerates, sub-series to skip,
and genuine upstream gaps that should no longer be reported (each with a
reason) are city/source facts, so they live
in ``cities/<city>.yaml`` under ``completeness:``.

Run ``python -m src.ingestion.completeness --city boston`` for a report; the
daily ingest workflow runs it after every fetch and keeps a
``[blocked-human]`` issue open while anything is flagged.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import yaml



# Generic, city-independent shape of each self-archiving signal.
# ``subseries``: column whose groups must each be complete on their own.
# ``midnight_stamped``: every real row is a whole day stamped at local
# midnight, so a row at any other time is a leftover snapshot from a fallback
# tier (e.g. MBTA live vehicles at 14:51 in the ridership series) -- see
# ``drop_off_grid_rows``.
SIGNAL_SPECS: dict[str, dict] = {
    "transit": {"cadence": "daily", "subseries": "route", "midnight_stamped": True},
    "transit_service_level": {"cadence": "daily", "subseries": None},
    "bikeshare": {"cadence": "daily", "subseries": None, "midnight_stamped": True},
    "weather": {"cadence": "daily", "subseries": None},
    "academic_calendar": {"cadence": "daily", "subseries": "school", "midnight_stamped": True},
    "wastewater": {"cadence": "weekly", "subseries": "pathogen"},
    "hospital_demand": {"cadence": "weekly", "subseries": "metric"},
}

# Written by run.py after each ingest: which signals fell back or failed.
STATUS_FILE = "ingest_status.json"

STEP = {"daily": pd.Timedelta(days=1), "weekly": pd.Timedelta(weeks=1)}


@dataclass
class Finding:
    signal: str
    kind: str  # "gap" | "stale" | "empty" | "missing_file" | "off_grid" | "fallback" | "fetch_failed"
    subseries: str | None = None
    start: str | None = None      # first missing day/week (gap), or last data date (stale)
    end: str | None = None        # last missing day/week (gap)
    missing: int | None = None    # missing periods in the gap / days since last data
    detail: str = ""


@dataclass
class Report:
    city: str
    as_of: str
    checked: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    # This run's fallbacks/failures (from run.py's status file). Shown in the
    # report but they don't by themselves keep the issue open: a source that
    # is down for a day is harmless now that fallbacks never reach history,
    # and one that stays down shows up as "stale" soon enough.
    warnings: list[Finding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings


def off_grid_mask(df: pd.DataFrame, timezone: str | None) -> pd.Series:
    """Rows whose timestamp isn't exactly local midnight."""
    t = pd.to_datetime(df["timestamp"])
    if t.dt.tz is not None and timezone:
        t = t.dt.tz_convert(timezone)
    return (t.dt.hour != 0) | (t.dt.minute != 0) | (t.dt.second != 0) | (t.dt.microsecond != 0)


def drop_off_grid_rows(signal: str, df: pd.DataFrame, timezone: str | None) -> tuple[pd.DataFrame, int]:
    """For midnight-stamped signals, drop rows that aren't at local midnight.

    Returns the cleaned frame and how many rows were dropped. Other signals
    (hourly weather, snapshot transit_service_level, weekly series) are
    returned unchanged.
    """
    spec = SIGNAL_SPECS.get(signal, {})
    if not spec.get("midnight_stamped") or df.empty or "timestamp" not in df.columns:
        return df, 0
    mask = off_grid_mask(df, timezone)
    n = int(mask.sum())
    return (df.loc[~mask].reset_index(drop=True) if n else df), n


def _periods(ts: pd.Series, cadence: str, timezone: str | None) -> pd.DatetimeIndex:
    """Distinct days (daily) or week-start Sundays (weekly) covered by ``ts``."""
    t = pd.to_datetime(ts)
    if t.dt.tz is not None:
        t = t.dt.tz_convert(timezone) if timezone else t
        t = t.dt.tz_localize(None)
    days = t.dt.normalize()
    if cadence == "weekly":
        # Sunday-Saturday epi weeks, identified by their start Sunday, the same
        # bins align() uses (correlate.WEEKLY labels them by the Saturday).
        days = days - pd.to_timedelta((days.dt.dayofweek + 1) % 7, unit="D")
    return pd.DatetimeIndex(days.drop_duplicates()).sort_values()


def _gaps(periods: pd.DatetimeIndex, cadence: str) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Runs of missing periods strictly inside ``periods``' span."""
    if len(periods) < 2:
        return []
    step = STEP[cadence]
    full = pd.date_range(periods[0], periods[-1], freq=step)
    missing = full.difference(periods)
    runs, run = [], []
    for p in missing:
        if run and p - run[-1] != step:
            runs.append(run)
            run = []
        run.append(p)
    if run:
        runs.append(run)
    return [(r[0], r[-1], len(r)) for r in runs]


def _is_known(gap_start, gap_end, signal, sub, known: list[dict]) -> bool:
    for k in known:
        if k.get("signal") != signal:
            continue
        if k.get("subseries") not in (None, sub):
            continue
        if pd.Timestamp(k["start"]) <= gap_start and gap_end <= pd.Timestamp(k["end"]):
            return True
    return False


def check_signal(
    signal: str,
    df: pd.DataFrame,
    as_of: pd.Timestamp,
    timezone: str | None = None,
    spec: dict | None = None,
    city_cfg: dict | None = None,
    known_gaps: list[dict] | None = None,
) -> list[Finding]:
    """Completeness findings for one signal's accumulated frame."""
    spec = spec or SIGNAL_SPECS[signal]
    city_cfg = city_cfg or {}
    cadence = spec["cadence"]
    tolerance = int(city_cfg.get("gap_tolerance", 0))
    max_age = city_cfg.get("max_staleness_days")
    known_gaps = known_gaps or []

    if df is None or df.empty or "timestamp" not in df.columns:
        return [Finding(signal, "empty", detail="no rows")]

    findings: list[Finding] = []
    if spec.get("midnight_stamped"):
        off = df.loc[off_grid_mask(df, timezone), "timestamp"]
        if len(off):
            findings.append(Finding(
                signal, "off_grid", start=str(pd.to_datetime(off).min()), missing=len(off),
                detail=f"{len(off)} row(s) not stamped at local midnight "
                       "(fallback snapshot rows in a daily series)",
            ))

    sub_col = spec.get("subseries")
    groups = (
        df.groupby(sub_col)["timestamp"]
        if sub_col and sub_col in df.columns
        else [(None, df["timestamp"])]
    )
    ignored = set(city_cfg.get("ignore_subseries", []) or [])
    fmt = "%Y-%m-%d"
    for sub, ts in groups:
        if sub in ignored:
            continue
        periods = _periods(ts, cadence, timezone)
        unit = "day" if cadence == "daily" else "week"
        for start, end, n in _gaps(periods, cadence):
            if n <= tolerance or _is_known(start, end, signal, sub, known_gaps):
                continue
            span = start.strftime(fmt) if n == 1 else f"{start.strftime(fmt)} to {end.strftime(fmt)}"
            label = f"week starting {span}" if cadence == "weekly" and n == 1 else span
            findings.append(Finding(
                signal, "gap", subseries=sub, start=start.strftime(fmt), end=end.strftime(fmt),
                missing=n, detail=f"{n} missing {unit}{'s' if n > 1 else ''}: {label}",
            ))
        if max_age is not None and len(periods):
            last = periods[-1] + (pd.Timedelta(days=6) if cadence == "weekly" else pd.Timedelta(0))
            age = (as_of.normalize() - last).days
            if age > int(max_age):
                findings.append(Finding(
                    signal, "stale", subseries=sub, start=last.strftime(fmt), missing=age,
                    detail=f"latest data {last.strftime(fmt)} is {age} days old "
                           f"(expected within {int(max_age)})",
                ))
    return findings


def check_city(
    data_dir: str | Path,
    config: dict,
    as_of: pd.Timestamp | None = None,
    signals: list[str] | None = None,
) -> Report:
    """Check every self-archiving signal's parquet under ``data_dir``."""
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    timezone = config.get("city", {}).get("timezone")
    comp = config.get("completeness", {}) or {}
    per_signal = comp.get("signals", {}) or {}
    known = comp.get("known_gaps", []) or []
    report = Report(city=config.get("city", {}).get("slug", "?"), as_of=as_of.strftime("%Y-%m-%d"))
    report.warnings = _status_warnings(Path(data_dir) / STATUS_FILE)
    for signal in signals or list(SIGNAL_SPECS):
        path = Path(data_dir) / f"{signal}.parquet"
        report.checked.append(signal)
        if not path.exists():
            report.findings.append(Finding(signal, "missing_file", detail=f"{path} not found"))
            continue
        df = pd.read_parquet(path)
        report.findings.extend(check_signal(
            signal, df, as_of, timezone, SIGNAL_SPECS[signal],
            per_signal.get(signal, {}), known,
        ))
    return report


def _status_warnings(path: Path) -> list[Finding]:
    """This run's fallbacks and failures, from run.py's status file (if any)."""
    if not path.exists():
        return []
    try:
        signals = json.loads(path.read_text(encoding="utf-8")).get("signals", {})
    except (OSError, ValueError):
        return [Finding("ingest", "fetch_failed", detail=f"unreadable {path.name}")]
    out = []
    for name, st in signals.items():
        if st.get("status") == "fallback":
            out.append(Finding(name, "fallback", detail=(
                f"real source unavailable; fell back to {st.get('tier')} data "
                "(not merged into history)"
            )))
        elif st.get("status") == "failed":
            out.append(Finding(name, "fetch_failed", detail=st.get("error", "")))
    return out


def _warnings_markdown(report: Report) -> list[str]:
    if not report.warnings:
        return []
    lines = ["", "### This run's fetch problems", "",
             "History was left unchanged for these; a one-off is harmless, a repeat "
             "eventually shows up above as stale.", "",
             "| Signal | Problem | Detail |", "|---|---|---|"]
    for w in report.warnings:
        lines.append(f"| `{w.signal}` | {w.kind} | {w.detail} |")
    return lines


def to_markdown(report: Report) -> str:
    lines = [f"## Data completeness — {report.city} (as of {report.as_of})", ""]
    if report.ok:
        lines.append(f"All {len(report.checked)} signals complete: no interior gaps, nothing stale.")
        return "\n".join(lines + _warnings_markdown(report)) + "\n"
    lines += [
        f"**{len(report.findings)} issue(s)** across "
        f"{len({f.signal for f in report.findings})} of {len(report.checked)} signals.",
        "",
        "| Signal | Sub-series | Problem | Detail |",
        "|---|---|---|---|",
    ]
    for f in report.findings:
        lines.append(f"| `{f.signal}` | {f.subseries or '—'} | {f.kind} | {f.detail} |")
    gap_starts = [f.start for f in report.findings if f.kind == "gap"]
    lines += ["", "### What to do", ""]
    if gap_starts:
        lines.append(
            "- **Gaps:** first find out *why* the data is missing (a fetcher that "
            "skipped it, e.g. a renamed upstream file, or data never published "
            "upstream). If upstream has it, fix the fetcher if needed, then re-run "
            "**Daily Ingestion** via *Run workflow* with `start` = "
            f"`{min(gap_starts)}` (the earliest gap) to backfill — the daily run "
            "only re-fetches the trailing 365 days. If upstream genuinely never "
            "published it, add it to `completeness.known_gaps` in the city YAML "
            "with the reason."
        )
    if any(f.kind == "stale" for f in report.findings):
        lines.append(
            "- **Stale:** check the source is still publishing and the fetcher's "
            "logs in the latest Daily Ingestion run; for curated CSVs (e.g. the "
            "academic calendar) add the next term's dates."
        )
    if any(f.kind in ("empty", "missing_file") for f in report.findings):
        lines.append("- **Empty / missing file:** every fetch tier failed; check the ingest logs.")
    if any(f.kind == "off_grid" for f in report.findings):
        lines.append(
            "- **Off-grid rows:** fallback snapshot rows got into a daily series. "
            "`run.py` drops them on its next run; if they keep appearing, a "
            "fallback tier isn't marked with `tiers.mark()`."
        )
    lines += _warnings_markdown(report)
    lines += ["", "_Generated by `python -m src.ingestion.completeness`._"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--city", default="boston")
    parser.add_argument("--data-dir", default=None, help="defaults to data/<city>")
    parser.add_argument("--as-of", default=None, help="ISO date; defaults to today (UTC)")
    parser.add_argument("--markdown", default=None, help="write the markdown report here")
    parser.add_argument("--json", default=None, help="write findings as JSON here")
    parser.add_argument("--strict", action="store_true", help="exit 1 if anything is flagged")
    args = parser.parse_args(argv)

    with open(Path("cities") / f"{args.city}.yaml", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    report = check_city(args.data_dir or Path("data") / args.city, config, args.as_of)
    md = to_markdown(report)
    print(md)
    if args.markdown:
        Path(args.markdown).write_text(md, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"ok": report.ok, "as_of": report.as_of,
             "findings": [asdict(f) for f in report.findings],
             "warnings": [asdict(w) for w in report.warnings]}, indent=2,
        ), encoding="utf-8")
    return 1 if (args.strict and not report.ok) else 0


if __name__ == "__main__":
    raise SystemExit(main())
