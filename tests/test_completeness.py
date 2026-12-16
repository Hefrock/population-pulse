"""Tests for the post-ingest data-completeness check (src/ingestion/completeness.py)."""

import json

import pandas as pd
import pytest
import yaml

from src.ingestion import completeness
from src.ingestion.completeness import SIGNAL_SPECS, check_city, check_signal, to_markdown
from src.ingestion.run import TIMESERIES_KEY_COLUMNS

TZ = "America/New_York"
AS_OF = pd.Timestamp("2026-12-15")


def _daily(start, end, drop=(), **extra):
    days = pd.date_range(start, end, freq="D", tz=TZ)
    days = days[~days.strftime("%Y-%m-%d").isin(list(drop))]
    return pd.DataFrame({"timestamp": days, "value": 1.0, **extra})


def _weekly_sundays(start, end, drop=(), **extra):
    sundays = pd.date_range(start, end, freq="W-SUN", tz=TZ)
    sundays = sundays[~sundays.strftime("%Y-%m-%d").isin(list(drop))]
    return pd.DataFrame({"timestamp": sundays, "value": 1.0, **extra})


def test_every_archived_signal_has_a_completeness_spec():
    """Like check_archiving_coverage: a new self-archiving signal must be checked too."""
    assert set(TIMESERIES_KEY_COLUMNS) <= set(SIGNAL_SPECS)


def test_complete_daily_series_has_no_findings():
    df = _daily("2026-01-01", "2026-12-14")
    assert check_signal("bikeshare", df, AS_OF, TZ, city_cfg={"max_staleness_days": 75}) == []


def test_missing_month_inside_daily_series_is_one_gap():
    """The Bluebikes case: a whole month silently skipped by the fetcher."""
    nov = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-11-01", "2025-11-30")]
    df = _daily("2025-10-01", "2025-12-31", drop=nov)
    [f] = check_signal("bikeshare", df, AS_OF, TZ)
    assert (f.kind, f.start, f.end, f.missing) == ("gap", "2025-11-01", "2025-11-30", 30)


def test_gaps_are_checked_per_subseries():
    """One missing route lowers align()'s summed composite even though other
    routes cover that day, so it must be caught."""
    red = _daily("2026-01-01", "2026-01-31", route="Red Line")
    blue = _daily("2026-01-01", "2026-01-31", drop=["2026-01-10"], route="Blue Line")
    findings = check_signal("transit", pd.concat([red, blue]), AS_OF, TZ)
    assert [(f.subseries, f.start) for f in findings] == [("Blue Line", "2026-01-10")]


def test_ignore_subseries_and_gap_tolerance():
    blue = _daily("2026-01-01", "2026-01-31", drop=["2026-01-10"], route="Mattapan Line")
    assert check_signal("transit", blue, AS_OF, TZ,
                        city_cfg={"ignore_subseries": ["Mattapan Line"]}) == []
    one_missing = _daily("2026-12-01", "2026-12-14", drop=["2026-12-02"])
    assert check_signal("transit_service_level", one_missing, AS_OF, TZ,
                        city_cfg={"gap_tolerance": 1}) == []
    two_missing = _daily("2026-12-01", "2026-12-14", drop=["2026-12-02", "2026-12-03"])
    assert len(check_signal("transit_service_level", two_missing, AS_OF, TZ,
                            city_cfg={"gap_tolerance": 1})) == 1


def test_weekly_signal_gap_uses_sunday_saturday_weeks():
    """Wastewater samples land on Mon/Wed/Fri; several per week is not a gap,
    a whole missing epi week is."""
    days = pd.date_range("2026-01-04", "2026-03-28", freq="D", tz=TZ)
    samples = days[days.dayofweek.isin([0, 2, 4])]
    samples = samples[~((samples >= "2026-02-08") & (samples <= "2026-02-14"))]
    df = pd.DataFrame({"timestamp": samples, "pathogen": "RSV", "value": 1.0})
    [f] = check_signal("wastewater", df, AS_OF, TZ)
    assert (f.kind, f.subseries, f.start, f.missing) == ("gap", "RSV", "2026-02-08", 1)


def test_known_gap_is_suppressed_only_when_fully_covered():
    df = _weekly_sundays("2023-10-01", "2023-12-31", drop=["2023-11-19"], pathogen="Influenza A")
    known = [{"signal": "wastewater", "subseries": "Influenza A",
              "start": "2023-11-19", "end": "2023-11-25", "reason": "upstream"}]
    assert check_signal("wastewater", df, AS_OF, TZ, known_gaps=known) == []
    # same dates on a different pathogen are still reported
    rsv = df.assign(pathogen="RSV")
    assert len(check_signal("wastewater", rsv, AS_OF, TZ, known_gaps=known)) == 1


def test_stale_series_flagged_and_weekly_age_measured_from_week_end():
    df = _daily("2026-01-01", "2026-11-01")
    [f] = check_signal("weather", df, AS_OF, TZ, city_cfg={"max_staleness_days": 7})
    assert f.kind == "stale" and f.start == "2026-11-01" and f.missing == 44

    weekly = _weekly_sundays("2026-01-04", "2026-11-29", metric="ed_visits_respiratory")
    # week of Sun 2026-11-29 runs to Sat 2026-12-05 -> 10 days old on Dec 15
    assert check_signal("hospital_demand", weekly, AS_OF, TZ,
                        city_cfg={"max_staleness_days": 10}) == []
    [f] = check_signal("hospital_demand", weekly, AS_OF, TZ, city_cfg={"max_staleness_days": 9})
    assert f.kind == "stale" and f.missing == 10


def test_empty_and_missing_file(tmp_path):
    assert [f.kind for f in check_signal("weather", pd.DataFrame(), AS_OF, TZ)] == ["empty"]
    cfg = {"city": {"slug": "x", "timezone": TZ}}
    report = check_city(tmp_path, cfg, AS_OF, signals=["weather"])
    assert [f.kind for f in report.findings] == ["missing_file"]


def test_check_city_reads_yaml_config_and_markdown_suggests_backfill(tmp_path):
    nov = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-11-01", "2025-11-30")]
    _daily("2025-10-01", "2026-12-14", drop=nov).to_parquet(tmp_path / "bikeshare.parquet")
    _daily("2025-10-01", "2026-12-14").to_parquet(tmp_path / "weather.parquet")
    cfg = {"city": {"slug": "testville", "timezone": TZ},
           "completeness": {"signals": {"weather": {"max_staleness_days": 7}}}}
    report = check_city(tmp_path, cfg, AS_OF, signals=["bikeshare", "weather"])
    assert not report.ok and [f.signal for f in report.findings] == ["bikeshare"]
    md = to_markdown(report)
    assert "testville" in md and "`start` = `2025-11-01`" in md


def test_clean_report_markdown(tmp_path):
    _daily("2026-01-01", "2026-12-14").to_parquet(tmp_path / "weather.parquet")
    report = check_city(tmp_path, {"city": {"slug": "x", "timezone": TZ}}, AS_OF, signals=["weather"])
    assert report.ok and "complete" in to_markdown(report)


def test_cli_writes_json_and_strict_exit_code(tmp_path, monkeypatch):
    data = tmp_path / "data" / "testville"
    data.mkdir(parents=True)
    for signal in SIGNAL_SPECS:
        _daily("2026-12-01", "2026-12-14").to_parquet(data / f"{signal}.parquet")
    (tmp_path / "cities").mkdir()
    (tmp_path / "cities" / "testville.yaml").write_text(
        yaml.safe_dump({"city": {"slug": "testville", "timezone": TZ}})
    )
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "report.json"
    assert completeness.main(["--city", "testville", "--as-of", "2026-12-15", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["ok"] is True

    (data / "weather.parquet").unlink()
    assert completeness.main(["--city", "testville", "--as-of", "2026-12-15"]) == 0
    assert completeness.main(["--city", "testville", "--as-of", "2026-12-15", "--strict"]) == 1


def test_boston_config_known_gaps_have_reasons():
    cfg = yaml.safe_load(open("cities/boston.yaml", encoding="utf-8"))
    comp = cfg["completeness"]
    assert set(comp["signals"]) <= set(SIGNAL_SPECS)
    for gap in comp["known_gaps"]:
        assert gap["signal"] in SIGNAL_SPECS and gap.get("reason")
        assert pd.Timestamp(gap["start"]) <= pd.Timestamp(gap["end"])


def test_off_grid_rows_flagged_in_midnight_stamped_series():
    df = _daily("2026-12-01", "2026-12-14", route="Red Line")
    snap = pd.DataFrame({"timestamp": [pd.Timestamp("2026-12-15 14:51:50", tz=TZ)],
                         "route": ["Red"], "value": [21.0]})
    findings = check_signal("transit", pd.concat([df, snap]), AS_OF, TZ)
    assert [f.kind for f in findings] == ["off_grid"] and findings[0].missing == 1
    # hourly weather is not midnight-stamped: no false positive
    hourly = pd.DataFrame({"timestamp": pd.date_range("2026-12-01", "2026-12-14 23:00", freq="h", tz=TZ),
                           "value": 1.0})
    assert check_signal("weather", hourly, AS_OF, TZ) == []


def test_drop_off_grid_rows_only_touches_midnight_stamped_signals():
    df = pd.DataFrame({"timestamp": [pd.Timestamp("2026-12-14", tz=TZ),
                                     pd.Timestamp("2026-12-15 14:51", tz=TZ)], "value": [1, 2]})
    cleaned, n = completeness.drop_off_grid_rows("bikeshare", df, TZ)
    assert n == 1 and cleaned["value"].tolist() == [1]
    same, n = completeness.drop_off_grid_rows("transit_service_level", df, TZ)
    assert n == 0 and len(same) == 2


def test_run_status_fallbacks_are_warnings_not_findings(tmp_path):
    _daily("2026-01-01", "2026-12-14").to_parquet(tmp_path / "weather.parquet")
    (tmp_path / completeness.STATUS_FILE).write_text(json.dumps({"signals": {
        "weather": {"status": "fallback", "tier": "sample"},
        "academic_calendar": {"status": "failed", "error": "boom"},
        "transit": {"status": "ok"},
    }}))
    report = check_city(tmp_path, {"city": {"slug": "x", "timezone": TZ}}, AS_OF, signals=["weather"])
    assert report.ok
    assert [(w.signal, w.kind) for w in report.warnings] == [
        ("weather", "fallback"), ("academic_calendar", "fetch_failed")]
    md = to_markdown(report)
    assert "fetch problems" in md and "fell back to sample" in md
