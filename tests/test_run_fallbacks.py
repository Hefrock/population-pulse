"""run.py must never let fallback-tier data (synthetic samples, or stand-in
snapshots of a different measure) into accumulated history, must tolerate
blank --start/--end, and must purge leftover snapshot rows from daily series.
These are regressions for the 2026-12-15 backfill and the Nov-Dec 2026
synthetic-weather days."""

import json

import pandas as pd
import pytest

from src.ingestion import bluebikes, completeness, mbta, run, tiers, weather

TZ = "America/New_York"


class _FakeProvider:
    name = "Testville"
    timezone = TZ

    def __init__(self, frames):
        self._frames = frames

    def __getattr__(self, attr):
        if not attr.startswith("fetch_"):
            raise AttributeError(attr)
        signal = attr[len("fetch_"):]

        def fetch(start, end):
            value = self._frames.get(signal)
            if isinstance(value, Exception):
                raise value
            return value.copy() if value is not None else pd.DataFrame(columns=["timestamp", "value"])
        return fetch


def _real_daily(days=5, start="2026-12-01", value=100.0, **extra):
    ts = pd.date_range(start, periods=days, freq="D", tz=TZ)
    return pd.DataFrame({"timestamp": ts, **extra, "value": value})


@pytest.fixture
def city_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "DATA_BRANCH_BASE", "http://127.0.0.1:9/none")  # no remote archive
    monkeypatch.setattr(run.timeseries_archive.requests, "get",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    out = tmp_path / "data" / "testville"
    out.mkdir(parents=True)
    return out


def _run_with(monkeypatch, frames, start="2026-12-01", end="2026-12-05"):
    monkeypatch.setattr(run, "load_provider", lambda city: _FakeProvider(frames))
    return run.run("testville", start, end)


def test_resolve_window_treats_blank_as_default():
    assert run.resolve_window("2024-08-01", "")[0] == "2024-08-01"
    start, end = run.resolve_window("", "2026-01-31")
    assert (start, end) == ("2025-01-31", "2026-01-31")
    assert run.resolve_window(None, None)[1] == pd.Timestamp.today().date().isoformat()


def test_synthetic_fallback_never_overwrites_existing_history(city_dir, monkeypatch):
    real = _real_daily(value=100.0)
    real.to_parquet(city_dir / "weather.parquet", index=False)
    synthetic = tiers.mark(_real_daily(value=-999.0), tiers.SAMPLE)

    status = _run_with(monkeypatch, {"weather": synthetic})

    kept = pd.read_parquet(city_dir / "weather.parquet")
    assert kept["value"].tolist() == [100.0] * 5
    assert status["weather"] == {"status": "fallback", "tier": "sample"}
    saved = json.loads((city_dir / completeness.STATUS_FILE).read_text())
    assert saved["signals"]["weather"]["status"] == "fallback"


def test_fallback_is_written_when_there_is_no_history_yet(city_dir, monkeypatch):
    """Offline/CI first runs still get sample data to work with."""
    synthetic = tiers.mark(_real_daily(value=-999.0), tiers.SAMPLE)
    _run_with(monkeypatch, {"weather": synthetic})
    assert pd.read_parquet(city_dir / "weather.parquet")["value"].tolist() == [-999.0] * 5


def test_real_data_still_merges(city_dir, monkeypatch):
    _real_daily(days=3, value=1.0).to_parquet(city_dir / "weather.parquet", index=False)
    _run_with(monkeypatch, {"weather": _real_daily(days=5, start="2026-12-03", value=2.0)})
    merged = pd.read_parquet(city_dir / "weather.parquet").sort_values("timestamp")
    assert merged["value"].tolist() == [1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0]


def test_leftover_snapshot_rows_are_purged_from_daily_series(city_dir, monkeypatch):
    """The 2026-12-15 run left 7 live-vehicle rows (14:51) in transit and one
    bikes-docked row in bikeshare; the next run must drop them."""
    transit = _real_daily(route="Red Line")
    snapshot = pd.DataFrame({
        "timestamp": [pd.Timestamp("2026-12-15 14:51:50", tz=TZ)] * 2,
        "route": ["Red", "Blue"], "value": [21.0, 4.0],
    })
    pd.concat([transit, snapshot]).to_parquet(city_dir / "transit.parquet", index=False)
    failing = tiers.mark(snapshot.copy(), tiers.SNAPSHOT)

    status = _run_with(monkeypatch, {"transit": failing})

    cleaned = pd.read_parquet(city_dir / "transit.parquet")
    assert len(cleaned) == 5 and set(cleaned["route"]) == {"Red Line"}
    assert status["transit"]["dropped_off_grid_rows"] == 2


def test_failed_fetch_is_recorded_and_other_signals_continue(city_dir, monkeypatch):
    status = _run_with(monkeypatch, {
        "academic_calendar": AttributeError("'NaTType' object has no attribute 'unit'"),
        "weather": _real_daily(),
    })
    assert status["academic_calendar"]["status"] == "failed"
    assert status["weather"] == {"status": "ok"}


# --- the fetchers actually mark their fallback tiers --------------------------

def test_mbta_live_snapshot_fallback_is_marked(monkeypatch):
    monkeypatch.setattr(mbta, "fetch_gated_entries", lambda **k: pd.DataFrame())
    snap = pd.DataFrame({"timestamp": [pd.Timestamp.now(tz=TZ)], "route": ["Red"], "value": [21]})
    monkeypatch.setattr(mbta, "fetch_live_vehicle_counts", lambda *a: snap)
    df = mbta.fetch_ridership("https://x", ["Red"], "2026-12-01", "2026-12-05", TZ,
                              historical={"item_id": "x"}, live=True)
    assert tiers.tier_of(df) == tiers.SNAPSHOT


def test_mbta_gated_entries_are_not_marked(monkeypatch):
    real = _real_daily(route="Red Line")
    monkeypatch.setattr(mbta, "fetch_gated_entries", lambda **k: real)
    df = mbta.fetch_ridership("https://x", ["Red"], "2026-12-01", "2026-12-05", TZ,
                              historical={"item_id": "x"})
    assert tiers.tier_of(df) is None


def test_bluebikes_gbfs_fallback_is_marked(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("archive down")
    monkeypatch.setattr(bluebikes, "fetch_trip_history", boom)
    monkeypatch.setattr(bluebikes, "fetch_station_status",
                        lambda **k: pd.DataFrame({"timestamp": [pd.Timestamp.now(tz=TZ)], "value": [5020]}))
    df = bluebikes.fetch_bikeshare("2026-12-01", "2026-12-05", TZ,
                                   trip_history={"base_url": "x"}, gbfs={"base_url": "y"})
    assert tiers.tier_of(df) == tiers.SNAPSHOT


def test_weather_synthetic_fallback_is_marked(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("503 Service Unavailable")
    monkeypatch.setattr(weather.requests, "get", boom)
    df = weather.fetch_open_meteo("https://x", 42.36, -71.06, ["temperature_2m"],
                                  "2026-01-01", "2026-01-05", TZ)
    assert tiers.tier_of(df) == tiers.SAMPLE
