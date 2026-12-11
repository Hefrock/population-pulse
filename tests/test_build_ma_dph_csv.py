"""Tests for scripts/build_ma_dph_csv.py — both MA DPH workbook layouts and merge mode."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "build_ma_dph_csv", Path(__file__).resolve().parents[1] / "scripts" / "build_ma_dph_csv.py"
)
build = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build)


def _write_workbook(path: Path, sheet: str, value_col: str, rows: list[tuple]) -> Path:
    df = pd.DataFrame(rows, columns=["Week Start Date", "Visit type", value_col])
    df["Group"] = "Statewide"
    df["Subgroup"] = "Statewide"
    # A non-statewide row that must be filtered out.
    extra = df.iloc[[0]].assign(Group="Age", Subgroup="0-4")
    extra[value_col] = 999_999
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame({"x": [1]}).to_excel(xw, sheet_name="Introduction", index=False)
        pd.concat([df, extra]).to_excel(xw, sheet_name=sheet, index=False)
    return path


def test_extract_reads_older_visits_by_week_layout(tmp_path):
    wb = _write_workbook(
        tmp_path / "old.xlsx", "Visits by week", "Number of broad acute respiratory visits",
        [("2026-10-04", "ED visits", 6065), ("2026-10-04", "Admissions", 2351)],
    )
    out = build._extract(wb).sort_values("metric").reset_index(drop=True)
    assert out.to_dict("records") == [
        {"timestamp": "2026-10-04", "metric": "ed_visits_respiratory", "value": 6065},
        {"timestamp": "2026-10-04", "metric": "hospital_admissions_respiratory", "value": 2351},
    ]


def test_extract_reads_newer_respiratory_hospital_visits_layout(tmp_path):
    wb = _write_workbook(
        tmp_path / "new.xlsx", "Respiratory hospital visits", "Number of acute respiratory visits",
        [("2026-11-29", "ED visits", 8373)],
    )
    out = build._extract(wb)
    assert out.to_dict("records") == [
        {"timestamp": "2026-11-29", "metric": "ed_visits_respiratory", "value": 8373},
    ]


def test_extract_rejects_unknown_layout(tmp_path):
    path = tmp_path / "other.xlsx"
    pd.DataFrame({"a": [1]}).to_excel(path, sheet_name="Something else", index=False)
    with pytest.raises(SystemExit, match="no recognised sheet"):
        build._extract(path)


def test_main_merges_into_existing_csv_with_newer_file_winning(tmp_path, monkeypatch):
    out_path = tmp_path / "ma_dph_respiratory.csv"
    pd.DataFrame({
        "timestamp": ["2019-06-30", "2026-10-25"],
        "metric": ["ed_visits_respiratory"] * 2,
        "value": [100, 5821],  # 2026-10-25 is a stale provisional value
    }).to_csv(out_path, index=False)
    monkeypatch.setattr(build, "OUT_PATH", out_path)

    wb = _write_workbook(
        tmp_path / "new.xlsx", "Respiratory hospital visits", "Number of acute respiratory visits",
        [("2026-10-25", "ED visits", 6491), ("2026-11-01", "ED visits", 7350)],
    )
    build.main([str(wb)])

    result = pd.read_csv(out_path)
    assert result["timestamp"].tolist() == ["2019-06-30", "2026-10-25", "2026-11-01"]
    assert result["value"].tolist() == [100, 6491, 7350]  # history kept, tail revised


def test_main_replace_drops_existing_rows(tmp_path, monkeypatch):
    out_path = tmp_path / "ma_dph_respiratory.csv"
    pd.DataFrame({"timestamp": ["2019-06-30"], "metric": ["ed_visits_respiratory"], "value": [100]}).to_csv(
        out_path, index=False
    )
    monkeypatch.setattr(build, "OUT_PATH", out_path)
    wb = _write_workbook(
        tmp_path / "new.xlsx", "Respiratory hospital visits", "Number of acute respiratory visits",
        [("2026-11-01", "ED visits", 7350)],
    )
    build.main(["--replace", str(wb)])
    assert pd.read_csv(out_path)["timestamp"].tolist() == ["2026-11-01"]
