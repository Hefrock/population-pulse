# population-pulse

[![Tests](https://github.com/hefrock/population-pulse/actions/workflows/test.yml/badge.svg)](https://github.com/hefrock/population-pulse/actions/workflows/test.yml)
[![Daily Ingestion](https://github.com/hefrock/population-pulse/actions/workflows/ingest.yml/badge.svg)](https://github.com/hefrock/population-pulse/actions/workflows/ingest.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](requirements.txt)

**Does a city's population activity — events, weather, disease — predict pressure on hospital emergency departments?**

This project builds a data pipeline and dashboard to explore that question for Boston, with the architecture ready for other cities. It ingests real signals daily, aligns them on a common timeline, and lets you run lagged correlation analysis between any driver signal and hospital demand.

**Current scope:** the only real `hospital_demand` data available today is
**respiratory-illness** ED visits/admissions (MA DPH, with CDC FluView ILI as a
fallback) — not all-cause hospital demand. Predicting *overall* hospital demand is
the long-term goal of this project; until an all-cause source is added, every
"hospital demand" result here (charts, dashboard, correlations below) is a
respiratory-demand proxy. See "Known limitations" for details.

---

## Contents

- [Live dashboard](#live-dashboard)
- [What it does](#what-it-does)
- [The hypothesis](#the-hypothesis)
- [Data sources](#data-sources)
- [Quickstart (local development)](#quickstart-local-development)
- [Automated pipeline](#automated-pipeline)
- [Architecture](#architecture)
- [Interpreting results](#interpreting-results)
- [What we've found so far](#what-weve-found-so-far)
- [Known limitations](#known-limitations)
- [Project status](#project-status)

---

## Live dashboard

**[population-pulse on Streamlit Community Cloud](https://population-pulse-konbsodxqwl3ebz5kdwzxp.streamlit.app/)**

It reads the `data` branch directly, so it reflects the latest daily ingest with no API keys. To deploy your own copy, connect this repo on [Streamlit Community Cloud](https://share.streamlit.io) with main file `src/dashboard/app.py`.

---

## What it does

1. **Ingests eight signals daily** via GitHub Actions:
   - Transit volume (MBTA gated station entries — historical daily ridership, 2014–present)
   - Transit service level (MBTA live-vehicle snapshot, accumulated daily — a same-day complement to gated-entry volume's 1-2 month publication lag; see "Data sources")
   - Bikeshare volume (Bluebikes trip-history archive — real daily ride counts, 2018–present, with a GBFS station-status fallback)
   - Weather (temperature, apparent temperature, precipitation)
   - Events (Sports and Music events via Ticketmaster; civic events via Boston.gov)
   - Academic calendar (student population in/out of the city — ~150K students across 8 universities)
   - Wastewater viral surveillance (SARS-CoV-2, Influenza A/B, RSV — real Deer Island data via WastewaterSCAN; hypothesised as a leading indicator of respiratory demand, and so far the strongest *same-week* signal)
   - Hospital demand — **respiratory-illness** ED visits + admissions (MA DPH weekly data, 2019–present — the dependent variable; CDC FluView ILI is the automated fallback). Not all-cause hospital demand; see "Known limitations"

2. **Stores data on a `data` branch** — the dashboard reads from there, so the app has no secrets or API calls of its own.

3. **Visualizes signals on a shared weekly timeline** and runs lagged cross-correlation to find whether, and by how many weeks, a driver signal leads respiratory ED demand. Significance is tested in a way that accounts for autocorrelation, and every driver is compared against the trivial forecast "last week's demand".

---

## The hypothesis

Four sub-hypotheses, each with a different expected lag:

| Driver | Mechanism | Signals | Expected lag |
|--------|-----------|---------|-------------|
| Large gatherings | Acute injuries, alcohol, cardiac events | Events, academic calendar | Hours to same-day |
| Weather | Heat stress, cold, asthma, falls | Weather | Same-day to a few days |
| Disease surges | Infection incubation → illness | Wastewater (leading), academic calendar | Days to ~2 weeks |
| Daily commute | Accidents, baseline exposure | Transit, bikeshare | Same-day |

These are analyzed separately because they'd confound each other in a single correlation — everything trends together in winter.

**Wastewater is the standout leading indicator:** respiratory virus shed in stool appears in municipal sewage ~4–10 days *before* the matching clinical surge, so it's expected to *precede* hospital demand (a positive lead lag is the result we look for). So far, at weekly resolution, it moves in the same week as ED demand rather than ahead of it — see "What we've found so far". The **academic calendar** is a large population driver — the ~150K students who arrive and leave each semester move the city's denominator on the scale of a major event.

---

## Data sources

| Signal | Source | Cadence | Key required |
|--------|--------|---------|-------------|
| Transit | MBTA Gated Station Entries (MassDOT open data) | Daily, 2014–present, but published with a 1-2 month lag | None |
| Transit (fallback) | MBTA V3 API | Real-time snapshot | Free — `api-v3.mbta.com` |
| Transit service level | MBTA V3 API live-vehicle counts, accumulated daily into its own signal (never merged into `transit` — see `mbta.py::fetch_transit_service_level`) | Real-time snapshot, building its own history since introduction | Free — `api-v3.mbta.com` |
| Bikeshare | Bluebikes trip-history archive (S3) | Daily ride counts, 2018–present (~1-2 month publication lag) | None |
| Bikeshare (fallback) | Bluebikes GBFS `station_status` | Real-time snapshot (bikes docked; never stored as history) | None |
| Weather | Open-Meteo archive | Hourly historical | None |
| Events | Ticketmaster Discovery API | Upcoming, rolling 365 days | Free — `developer.ticketmaster.com` |
| Events (civic) | Boston.gov public calendar (Drupal JSON:API) | Upcoming, rolling 365 days | None |
| Academic calendar | Curated term dates (8 universities), validated against registrars | Per semester | None — curated CSV |
| Wastewater (SARS-CoV-2, Flu A/B, RSV) | WastewaterSCAN (Stanford/Emory), Deer Island plant | Twice-weekly, 2022–present | None (undocumented public endpoint) |
| Wastewater (fallback, SARS-CoV-2) | MWRA Deer Island / Biobot (metro-Boston) | ~Daily | None — needs `data_url` set, see below |
| Wastewater (fallback, multi-pathogen) | CDC NWSS Wastewater Viral Activity Level (Socrata) | Weekly | None |
| Hospital demand (respiratory-illness only) | MA DPH Respiratory Dashboard ("Visits by week") | Weekly ED visits + admissions, 2019–present | None — refreshed by a weekly automated PR (`ma-dph-refresh.yml`) |
| Hospital demand (fallback) | CDC FluView via Delphi Epidata | Weekly ILI counts | None |

**On hospital data:** `data/ma_dph_respiratory.csv` (statewide weekly ED visits and admissions for "broad acute respiratory" diagnoses, 2019–present, 782 rows through the week of 2026-12-20) is checked in and is the pipeline's Tier 1 — CDC FluView's ILI proxy is now only a fallback. To refresh it, download the current Excel workbook from [mass.gov/info-details/viral-respiratory-illness-reporting](https://www.mass.gov/info-details/viral-respiratory-illness-reporting) and run the command below. The file to download is **"Respiratory Illness Reporting Dashboard Data"** — a stable link, [`mass.gov/doc/respiratory-illness-reporting-dashboard-data/download`](https://www.mass.gov/doc/respiratory-illness-reporting-dashboard-data/download), which carries every season since 2019 (verified Dec 2026: identical to the checked-in CSV, all 776 rows). Both layouts MA DPH has published work: the older "Respiratory Disease Reporting" workbook ("Visits by week" sheet, all seasons) and the newer page export ("Respiratory hospital visits" sheet, current season only). The script keeps the existing CSV's earlier seasons and lets the newer file overwrite overlapping weeks, which is how revised provisional weeks get picked up; pass `--replace` to rebuild from the workbooks alone.

```bash
python scripts/build_ma_dph_csv.py path/to/workbook.xlsx
```

MA DPH has moved this page before (it used to live at `mass.gov/info-details/weekly-flu-report`) and has changed the workbook layout too (Dec 2026: new sheet name and count column, current season only) — `build_ma_dph_csv.py` recognises both known layouts and stops with a clear error naming the sheets it found if a third one appears. If the link above goes dead, search mass.gov for "respiratory illness reporting" rather than assuming the data source itself is gone.

**On the academic calendar:** there is no API for university term dates, so `data/boston_academic_calendar.csv` is a hand-curated reference (the same "manual baseline" pattern as the events CSV). Term dates are validated against each school's registrar and carry a `source` column (`verified-*`, `estimate`, or `prior-year-pattern`); refresh it ~10 minutes once a year when schools publish their next calendar. `.github/workflows/academic-calendar-reminder.yml` opens a `[blocked-human]`-labeled GitHub issue every July so this refresh doesn't get forgotten between years — see `.github/academic-calendar-reminder-body.md` for the per-school checklist.

**On wastewater:** [WastewaterSCAN](https://www.wastewaterscan.org/) publishes real twice-weekly viral concentrations for the Deer Island (metro-Boston) plant back to December 2022, covering all four target pathogens — this is now Tier 1 and is the source behind the correlation results below. It's reached through an undocumented-but-public JSON endpoint (no key, but no SLA either), so MWRA and CDC NWSS remain as fallbacks if it goes away. MWRA's tier is currently inert in practice — its machine-readable export URL moves over time and `wastewater.mwra.data_url` has never been set in `cities/boston.yaml`, so that fallback has not actually been exercised against live data.

**Note:** Real-time, hospital-specific bed counts are not publicly available. Weekly syndromic data sets the natural time resolution of the analysis.

---

## Quickstart (local development)

```bash
# Install dependencies
pip install -r requirements.txt

# Generate synthetic sample data (lets you run the dashboard immediately)
python -m src.ingestion.make_samples

# Launch the dashboard
streamlit run src/dashboard/app.py
```

To ingest **real data**, copy `.env.example` to `.env`, add your API keys, then run:

```bash
python -m src.ingestion.run --city boston
```

---

## Automated pipeline

GitHub Actions runs the full ingestion daily at 06:00 UTC (2 AM Eastern during daylight saving time, 1 AM otherwise). After each run, the fresh Parquet files are pushed to the `data` branch. The dashboard reads from there — no server-side secrets needed.

To trigger a manual run: **Actions → Daily Ingestion → Run workflow**. The daily run only refetches the trailing 365 days; to backfill older history, set `start` (and optionally `end`) when running it by hand. Leaving either blank uses the default (365 days before `end`; today).

A run never stores fallback data as history. If a source fails and its fetcher falls back to a synthetic sample or a live "right now" snapshot, the existing archive for that signal is kept unchanged (the fallback is only written when there's no history at all). Each run records which signals fell back or failed in `data/boston/ingest_status.json`, and the completeness report lists them under "This run's fetch problems".

After each fetch, the same job runs a **data-completeness check** (`python -m src.ingestion.completeness --city boston`). It looks for missing days or weeks *inside* every signal's history (per route, school, pathogen and metric) and for sources that have gone quiet for longer than their normal publication delay. The result goes in the run's job summary. While anything is flagged, the job keeps one `[blocked-human] Data completeness check found gaps` issue open with the current report and the backfill command, and closes it once everything is complete. Fetchers fail soft by design, so without this check a skipped month leaves a silent hole. Per-source delays, and gaps confirmed as genuinely missing upstream (each with a reason), are listed under `completeness:` in `cities/boston.yaml`.

A separate weekly job, `.github/workflows/ma-dph-refresh.yml`, refreshes `data/ma_dph_respiratory.csv` every Friday (MA DPH usually publishes on Thursdays): it downloads the all-seasons workbook, rebuilds the CSV, runs the tests, and opens (or refreshes) a PR for a human to merge if anything changed. If any step fails — the link moved, the workbook layout changed, or Actions isn't allowed to open PRs — it opens a `[blocked-human]` issue saying what to fix instead. It can also be run on demand: **Actions → Weekly MA DPH Refresh → Run workflow**.

API keys (MBTA, Ticketmaster) are stored as GitHub Secrets and never touch the codebase.

---

## Architecture

City-specific logic is isolated behind a `CityDataProvider` interface. Adding a second city means writing one new provider and one new YAML config — nothing else changes.

```
population-pulse/
├── cities/              # per-city config (boston.yaml)
├── src/
│   ├── providers/       # abstract base + city implementations
│   ├── ingestion/       # source fetchers (mbta, weather, ticketmaster,
│   │                    #   academic_calendar, wastewater, ...)
│   ├── analysis/        # timeline alignment, lagged correlation, count/surge
│   │                    #   regression, multiple-comparisons correction
│   └── dashboard/       # Streamlit app
├── tests/               # pytest suite (200 tests)
├── docs/                # narrated walkthrough
└── .github/workflows/   # daily ingestion, PR test gate, academic-calendar
                          #   annual refresh reminder
```

**Tech stack:** Python, pandas, scipy/statsmodels, Streamlit, Parquet, GitHub Actions.

---

## Interpreting results

Correlation here is suggestive, not causal. Transit ridership, ED visits, and disease all rise and fall with the seasons, so the analysis deseasonalizes by default before computing lags. Treat early results as leads to investigate, not conclusions.

Phase 2 (planned) will run matched-baseline event studies — comparing event days against similar non-event days — to tighten the estimates.

---

## What we've found so far

**tl;dr (Jan 2027, rerun on the complete backfilled data):** Influenza A,
RSV and SARS-CoV-2 wastewater track respiratory ED demand in the same week
(RSV and SARS-CoV-2 follow it by ~1 week); nothing else has solid evidence
yet, and no driver beats simply knowing last week's demand.

383 usable weeks of respiratory ED demand (through the week ending
2026-10-31, excluding the 8-week provisional tail), 7 drivers, lags −8 to +8
weeks, deseasonalized. Every signal had complete history for this run (no
gaps, no synthetic days; see "Known limitations"). "Robust p" is the autocorrelation-aware test
described in "Correction 2" below, Benjamini-Hochberg-corrected across
drivers; "naive p" is the older test, kept for comparison:

| Driver | Best lag | r | Weeks (≈ independent) | Robust p | Naive p | Verdict |
|---|---|---|---|---|---|---|
| `wastewater: Influenza A` | 0 | +0.67 | 202 (65) | **0.015** | 3e-25 | Real, same week |
| `wastewater: RSV` | −1 | +0.42 | 202 (121) | **0.015** | 1e-8 | Real, follows by ~1 week |
| `wastewater: SARS-CoV-2` | −1 | +0.36 | 202 (116) | **0.015** | 2e-6 | Probably real, smaller margin (see below) |
| `academic_calendar` | −1 | −0.34 | 114 (41) | **0.027** | 0.002 | Passes, but it's the winter break (see below) |
| `bikeshare` | +1 | −0.20 | 382 (225) | 0.17 | 6e-4 | Not distinguishable from chance |
| `weather` | −6 | −0.15 | 377 (280) | 0.18 | 0.017 | Not distinguishable from chance |
| `transit` | 0 | −0.18 | 383 (161) | 0.44 | 0.005 | Not distinguishable from chance |

- **The three wastewater results all sit at the test's floor.** With ~200
  weeks there are only 152 distinct shifts to compare against, so 1/153 ≈
  0.007 per driver (0.015 after correction) is the smallest p-value
  possible. Influenza A clears its strongest shifted copy easily (r = 0.67 vs.
  0.50) and RSV clearly (0.42 vs. 0.32). SARS-CoV-2 clears it by a smaller
  margin (0.365 vs. 0.339). In mid-Dec, before the backfill, it cleared by
  only 0.001, so it's more convincing now but still the weakest of the three.
- **Academic calendar passes, but it isn't a finding.** With the summer and
  winter breaks now stored as 0 instead of missing, it reaches robust p =
  0.027 (r = −0.34, lag −1: the driver *follows* demand). The whole effect
  is the winter break. Drop the weeks from Dec 10 to Jan 20 and the lag −1
  correlation falls to 0.00. Students leave in mid/late December, which is
  exactly when the respiratory peak hits, and there are only two winters in
  the data (the calendar starts Aug 2024). Its test also has only 64
  shifts, so the floor is 0.015 and there's little room to rank it. Read it
  as the calendar lining up with the holiday peak, not as campuses driving
  ED demand.
- **The naive p-values said all seven drivers were significant.** They treat
  every week as independent, but neighbouring weeks are strongly alike, so
  Influenza A's 199 weeks carry about as much information as 64 independent
  ones. Every non-wastewater driver drops out once that's accounted for.
- **A negative lag means the driver moves *after* ED demand**, so it can't
  predict it. At weekly resolution wastewater is a strong *concurrent*
  measure of respiratory activity, not the 1–2 week leading indicator this
  project hypothesised.
- **Nothing beats persistence.** Knowing last week's ED count gives an
  out-of-sample surge AUC of 0.83–0.90. Influenza A wastewater alone scores
  about the same (0.87 vs. 0.83 on identical weeks), and adding it to last
  week's count doesn't improve on the count alone (0.82). See "Is anything
  better than last week's demand?" below.
- `transit_service_level` overlaps only 13 non-provisional ED weeks (it
  starts Aug 2026), too few for the robust test, so it's left out.

**Correction 2 (mid-Dec 2026): overconfident p-values, and data gaps spliced
together.** A from-scratch re-check of the results below found three more
problems. None changes the Influenza A or RSV finding, but they removed every
other driver's apparent significance:

1. **P-values ignored autocorrelation.** `lagged_cross_correlation`'s
   p-values (and the Benjamini-Hochberg correction on top of them) assume
   independent weeks. Weekly epidemiological series are far from that, so the
   p-values were many orders of magnitude too small. Influenza A goes from ~1e-25 to
   ~2e-9 with a simple effective-sample-size adjustment. Benjamini-Hochberg
   corrects for *how many* tests were run, not for each test being
   overconfident. **Fix:** `src/analysis/robust.py` adds an exact
   circular-shift permutation test. It rotates the driver against demand by
   every offset of at least 26 weeks, which keeps the driver's own
   autocorrelation but destroys any real alignment. It then rescans all 17
   lags each time. Because it compares best lag against best lag, it also
   accounts for lag selection. `robust_scan()` applies Benjamini-Hochberg
   across drivers on top. The dashboard now leads with this test.
2. **Missing weeks were spliced over.** `lagged_cross_correlation` dropped
   missing weeks and then shifted by *position*. Bikeshare was missing all of
   Nov 2025 and Sep 2026 (a fetcher bug, since fixed; see "Known
   limitations"), so across those holes "lag 1" compared weeks a
   month or more apart, and the seasonal smoothing ran straight across them.
   That alone inflated bikeshare from r = −0.16 to −0.27. **Fix:**
   `correlate.prepare_pair()` keeps missing weeks as gaps on the regular
   weekly index, so lags are calendar weeks.
3. **Academic-calendar summers were missing, not zero.** The fetcher only
   wrote rows for in-session days, so after `align()` every summer was a
   *missing* week and was dropped from the analysis. That threw away the
   biggest swing this driver measures (students leaving). **Fix:** it now
   writes 0 for out-of-session days within each school's listed terms.
   The Jan 2027 backfill filled in the old breaks. That moved academic
   calendar from robust p = 0.40 to 0.027, but the effect turns out to be
   the winter break coinciding with the holiday respiratory peak (see the
   tl;dr above).

**Correction 1 (early Dec 2026): the earlier "Influenza A wastewater at lag 4,
r = −0.45" headline was an artifact, not a finding.** Two bugs combined:

1. **A one-week date misalignment.** MA DPH (and CDC FluView) stamp each
   Sunday–Saturday week with its start Sunday, but `align()` used pandas'
   default weekly bins (Monday–Sunday, labelled by Sunday), which filed that
   Sunday under the *previous* week. Hospital demand therefore sat one week
   earlier than every daily driver measured over the same days, shifting
   every lag result by one week. `align()` now bins Sunday–Saturday
   epidemiological weeks (`correlate.WEEKLY = "W-SAT"`).
2. **A lead-only lag scan.** `lagged_cross_correlation` only tested lags
   0..8 (driver leading). Deseasonalizing subtracts a 13-week rolling mean,
   which gives every winter peak negative "side lobes" a few weeks either
   side. The real Influenza A peak sat at a negative lag (just outside the
   scan), so the largest |correlation| the scan *could* see was a side lobe:
   a strong-looking but meaningless negative correlation at lag 4. The scan
   now covers −8..+8 by default, and the dashboard says when a driver follows
   demand rather than leading it. `tests/test_correlate.py` has regression
   tests for both.

With both fixes, the same data gives Influenza A a same-week correlation of
+0.67, and the walk-forward surge AUC goes from 0.35 (worse than chance) to
0.87. The same-week relationship was then checked independently of the
project's own code. It holds with and without deseasonalizing (r = +0.78
raw), across 9–26-week seasonal windows (+0.59 to +0.76), with weekly means
instead of sums, and on ranks (Spearman +0.76). In each of the last three
seasons the wastewater and ED peaks fell within a week of each other. This also explains the "lag flip" puzzle in the sections below: the
lag-0 wastewater signal never went away. The automatic lag pick was choosing
between a real peak just outside its window and a side lobe inside it, so a
small data revision was enough to swap them.

Read the older sections below as history: their lag numbers came from the
pre-fix code, which shifted every lag by one week and only scanned leading
lags. Where a section's conclusion depends on that, it carries a note.

> **Historical (pre-Dec 2026 code).** The lag-4 / lag-7 picks discussed in
> this subsection were side-lobe artifacts of the lead-only scan plus the
> one-week date misalignment described in "Correction 1" above. The lag-0
> results in the first column were the real signal all along.

This is the honest result of running the pipeline end-to-end on ~3.5 years of
real data (WastewaterSCAN wastewater + MA DPH respiratory ED visits, Dec 2022 –
May 2026, ~180 weekly observations). `src/analysis/regression.py` turns each
week into a binary "surge" label (deseasonalized respiratory ED-visit residual
in the top quartile — i.e. running hot *for that time of year*) and fits a
logistic regression of each wastewater pathogen against it. Two different
lags matter here, for two different reasons:

| Pathogen | At lag 0 (forced) — AUC-ROC (p) | NB count-model p-value | Auto-selected "best lag" today | AUC-ROC (p) at that lag |
|---|---|---|---|---|
| Influenza A | 0.74 (p=0.0001) | 0.0092 | 4 weeks | 0.41 (p=0.48, not significant) |
| RSV | 0.73 (p<0.0001) | 0.0118 | 7 weeks | 0.61 (p=0.53, not significant) |
| SARS-CoV-2 | 0.63 (p=0.18, n.s.) | — | 2 weeks | 0.42 (p=0.95, not significant) |

**Reads as a real signal at lag 0 — but the pipeline's automatic lag
selection currently picks the wrong lag.** Same-week Influenza A and RSV
wastewater levels meaningfully separate "surge" from "normal" weeks both in
the surge-logistic AUC and, with the current data, in the Negative-Binomial
count model too. But `lagged_cross_correlation` picks the "best lag" purely
by the largest `|Pearson correlation|` across lags 0–8, and right now lag 4
(Influenza A, corr −0.448) and lag 7 (RSV, corr −0.150) edge out lag 0 (corr
+0.439 / +0.137) by a tiny margin in that one statistic, even though lag 0 is
clearly the more *predictive* lag by every other measure (AUC, both
p-values). That's a real limitation of `argmax(abs(corr))` as a
lag-selection rule on a close call, not evidence the relationship
disappeared — and it means the dashboard's auto-suggested lag for these two
pathogens is, right now, the less useful one. SARS-CoV-2 wastewater shows
nothing useful for surge prediction at any lag — a negative result, not a
bug, unchanged from before.

**A methodology lesson that's now baked into the code:** at lag 0, both
pathogens fit with a Poisson GLM (`fit_count_regression(..., family="poisson")`)
come out *highly* "significant" (p≈0) with an AIC an order of magnitude worse
than the Negative-Binomial fit (Influenza A: Poisson AIC 74,404 vs. NB 3,581;
RSV: 87,538 vs. 3,603), because weekly ED-visit counts are heavily
overdispersed and Poisson assumes variance = mean. Once that's corrected,
both pathogens are *still* significant in the Negative-Binomial fit at lag 0
(p=0.009, p=0.012) — but neither is at the lag the automatic selector
currently picks instead (p=0.38, p=0.49), the same lag-0-vs-auto-lag split as
above. Lesson: **don't trust a Poisson p-value on real syndromic count
data** — always compare against `family="negative_binomial"`, and don't
assume the automatically-selected lag is the most informative one to fit.

### The other three sub-hypotheses, on real data

A one-time wide `workflow_dispatch` backfill (2018-07-01 → present) has now
run for transit, weather, and the new bikeshare signal — see "Known
limitations" for how — so these three go from 47–81 weeks of real history to
~7 years, finally longer than wastewater's ~3.5. Each is tested the same way:
best lag picked by `lagged_cross_correlation` (max lag 8, confirmed against a
wider 16-week search — none of the "best" lags below are search-boundary
artifacts), then fit with `fit_logistic_regression` (surge AUC-ROC) and
`fit_count_regression` (Poisson vs. Negative-Binomial):

| Driver | Real-data window | Weeks | Best lag | Surge AUC-ROC (p) | Poisson AIC | NB AIC | NB p-value |
|---|---|---|---|---|---|---|---|
| Academic calendar (large gatherings) | Aug 2024 – May 2026 | 81 | 0 | 0.64 (p=0.048) | 60,771 | 1,632 | 0.65 |
| Bikeshare (active/leisure mobility) | Jun 2019 – May 2026 | 358 | 0 | 0.66 (p<0.0001) | 348,257 | 7,130 | 0.07 |
| Transit (commute) | Jun 2019 – May 2026 | 358 | 8 | 0.57 (p=0.021) | 346,385 | 7,187 | 0.011 |
| Weather (temperature) | Jun 2019 – May 2026 | 361 | 5 | 0.62 (p=0.001) | 340,487 | 7,187 | 0.024 |

**The backfill changed the answer, not just the sample size:** with ~7 years
of real data instead of <1, transit and weather **both reach significance**
in the Negative-Binomial count model (p=0.011 and p=0.024) — reversing the
earlier "none of the three survive correction" conclusion from when this
table only had 47–48 weeks per driver. Bikeshare's surge-logistic AUC (0.66)
is the strongest of any driver tested so far, including wastewater, though
its NB p-value (0.07) falls just short of conventional significance.
Academic calendar is unchanged from before (its real history wasn't part of
this backfill) and remains the same single borderline result it was.

> **Note (Dec 2026):** these lags predate the date-alignment and two-sided
> scan fixes. Under the corrected code transit's best lag is 0 (r = −0.17) and
> weather's is −6; see the tl;dr table for current values.

**Caveat on transit's lag:** lag 8 (two months) is a long delay for a
"commute crowding now, ED visits later" causal story to be mechanistically
plausible — incubation and care-seeking don't usually take two months. A more
likely explanation is a confounded second-order seasonal pattern (both
series move with the academic year/winter approach on a multi-week offset)
rather than a real leading-indicator relationship. Worth treating as
descriptive, not as evidence for the commute hypothesis specifically, until a
matched-baseline study (Phase 2) can separate the two.

> **Superseded (Dec 2026):** the accumulation bug described here was real
> and is fixed, but the explanation for the lag flip was not. The flip came
> from the one-sided lag scan picking a deseasonalization side lobe, made
> worse by a one-week date misalignment (see "Correction 1" above). With both
> fixed, Influenza A's automatic pick is lag 0 again.

**Update — the accumulation bug is fixed, but the lag-0 finding still
doesn't auto-reproduce:** re-running the wastewater lag search above (same
`lagged_cross_correlation` call, same real data) stopped picking lag 0 as the
best lag for Influenza A or RSV — it picks lag 4 (corr −0.448, vs. +0.439 at
lag 0) and lag 7 (corr −0.150, vs. +0.137 at lag 0) respectively, both close
in magnitude but opposite in sign to the lag-0 result this section's original
headline number was based on. Ruled out first: it wasn't a search-boundary or
tail/reporting-lag artifact (persisted after trimming the most recent 12
weeks and after widening the search to 16 weeks). One real cause, now fixed:
`run.py` only merged `transit`/`weather`/`bikeshare` fetches into their
existing parquet in place — `wastewater` and `hospital_demand` were still
being *overwritten* by every run, including the daily cron, which always
runs with the default trailing-365-day window. GitHub Actions history
confirms 8 scheduled runs executed between the headline table being written
(Jun 10) and this discrepancy being investigated (Jun 18), each silently
re-clipping both files down to the trailing year. `wastewater`,
`hospital_demand`, and `academic_calendar` now accumulate via
`timeseries_archive.merge()` like the other signals do (see "Known
limitations"), so the next scheduled run won't silently erase years of
history again.

**What that fix does *not* do: restore the original Jun 10 wastewater
snapshot.** The wide `--start 2018-07-01` backfill on Jun 18 re-pulled
wastewater's values fresh from the live WastewaterSCAN feed rather than
recovering what was originally fetched on Jun 10 — and wastewater
surveillance values are routinely revised after first publication, so
today's archive reflects the revised values, not the original ones.
Re-checking after the bug fix (same code, same data, run again today)
confirms the lag-4/lag-7 pick is the current, live state, not a transient
blip the fix corrected: `argmax(abs(corr))` genuinely still selects lag 4
and lag 7 on today's data. The lag-0 relationship itself hasn't weakened —
tested directly it's stronger than before (see the table above) — so the
practical lesson is narrower than "the finding disappeared": a single scalar
`|correlation|` pick is not a robust substitute for checking nearby lags'
downstream predictive value (AUC, regression p-value) when two lags are this
close, and that's true for any driver, not just wastewater.

**Events now overlap hospital demand — no detectable signal yet:**
Ticketmaster and Boston.gov civic events are *upcoming-events* APIs
(rolling ~365 days forward), so any single day's `events` snapshot has zero
date overlap with historical `hospital_demand`. `run.py` therefore maintains
`events_archive.parquet`: each day's snapshot is folded into a running
history (deduplicated by date + event name) instead of being overwritten.
Started 2025-10-21, the archive now overlaps non-provisional
`hospital_demand` by **54 weeks** (weeks ending 2025-10-25 to 2026-10-31).
Weekly event count vs. respiratory ED demand is a textbook case of the
seasonal trap from `docs/01-getting-started.md` §7: raw, r = −0.56, because
events cluster in spring/summer while respiratory demand peaks in winter.
Deseasonalized (`lagged_cross_correlation`'s default), nothing exceeds
|r| = 0.03 at any lag from −4 to +4 (best p = 0.83): **no detectable event
signal** (Jan 2027). Treat this as preliminary: it's barely a year of overlap, the
rolling seasonal mean can only remove local trend, and a weekly event
*count* dilutes single-day gatherings. Phase 2's matched-baseline event
studies remain the real test.

### The full cross-driver picture: correction, robustness, and a baseline

Every result above tests one driver at a time, scanning a range of lags and
picking the best. That raises three questions:

1. Does a result survive the number of tests run?
2. Does it survive neighbouring weeks being alike?
3. Is it any more useful than a trivial forecast?

The dashboard's Correlation & Regression tab answers all three live. This
section is a dated snapshot (Jan 2027, complete backfilled data).

**Multiple comparisons (naive).** `src/analysis/multiple_comparisons.py`
runs the full driver × lag family through Benjamini-Hochberg correction and
flags a best lag as **ambiguous** when its confidence interval overlaps the
runner-up's. 36 of 136 driver-lag tests survive (49 before correcting), and
seven of the eight best lags are ambiguous (this scan also includes
`transit_service_level`'s 13 weeks). On its own this looks like every
driver has *something*, but that's the overconfidence described in
"Correction 2".

**Autocorrelation-robust.** `src/analysis/robust.py`'s exact circular-shift
test (see the tl;dr table) keeps the three wastewater pathogens, passes
academic calendar only because of the winter break, and removes bikeshare,
weather and transit. In simulation, on unrelated but slowly wandering series
(the situation weekly epi data is in), the naive test calls 31 of 40 pairs
"significant" and the robust test 2 of 40, about its nominal 5%
(`tests/test_robust.py`).

**Is anything better than last week's demand?** Surges last several weeks,
so anything that tracks *this* week's demand also looks like it predicts
next week's surge label. The honest bar is persistence: last week's
respiratory ED count as the only predictor. `regression.compare_to_persistence()`
fits three walk-forward (expanding-window, out-of-sample) surge-logistic
models on identical weeks. Prediction needs a driver known in advance, so
each driver is used at its best lag if ≥ 0, otherwise at lag 0:

| Driver @ lag | Weeks | Driver alone | Last week's demand alone | Both | Driver's per-fold spread |
|---|---|---|---|---|---|
| `wastewater: Influenza A` @ 0 | 202 | 0.89 | 0.86 | 0.85 | 0.72–0.97 |
| `wastewater: SARS-CoV-2` @ 0 | 203 | 0.74 | 0.84 | 0.77 | 0.38–0.98 |
| `weather` @ 0 | 382 | 0.71 | 0.86 | 0.80 | 0.54–0.96 |
| `wastewater: RSV` @ 0 | 203 | 0.70 | 0.84 | 0.80 | 0.28–0.99 |
| `academic_calendar` @ 0 | 115 | 0.67 | 0.84 | 0.84 | 0.40–0.94 |
| `bikeshare` @ 1 | 382 | 0.63 | 0.86 | 0.86 | 0.45–0.96 |
| `transit` @ 0 | 382 | 0.43 | 0.86 | 0.86 | 0.27–0.56 |

Values are out-of-sample surge AUC-ROC; 0.5 is chance. Only Influenza A
wastewater matches persistence on its own (0.89 vs. 0.86, within the noise
described below), and **no driver improves on
persistence when added to it**. Same-week Influenza A wastewater is
therefore a credible *independent* real-time gauge of respiratory activity,
useful wherever ED counts arrive late or not at all. It is not an early
warning, and it isn't extra information once you already have ED counts.

Fold-level AUCs are noisy. Influenza A's five test folds contain 3, 23, 1,
9 and 6 surge weeks, so a 0.03–0.04 difference between models is well inside
the noise. How the seasonal baseline is warmed up also matters: computing it
from only the ~4 years of wastewater overlap, instead of the full ED history
back to 2019, dropped Influenza A's out-of-sample AUC to 0.68 (mid-Dec 2026
check).
`compare_to_persistence` always uses the full history, and these numbers
will keep moving as data accumulates.

**How the walk-forward avoids leaking the future.** `walk_forward_validate_logistic`
uses the causal (trailing-only) `seasonal_residual` for the surge label and
recomputes the surge threshold from each fold's training weeks only, so no
future data reaches a training fold.

---

## Known limitations

In the spirit of an honest status report, not just a feature list:

- **`hospital_demand` is respiratory-illness specific, not all-cause hospital
  demand.** The pipeline's only real source (`data/ma_dph_respiratory.csv`, MA
  DPH "broad acute respiratory" ED visits/admissions) and its automated
  fallback (CDC FluView ILI) both cover respiratory illness only. Predicting
  *overall* hospital/ED demand is the project's long-term goal, not its
  current state — every result in "What we've found so far" and every
  "hospital demand" label in the dashboard is a respiratory-demand proxy.
  Testing the broader hypothesis would need an all-cause ED-visit or
  admissions source added alongside this one.
- **`hospital_demand` likely conflates two demographically distinct
  populations with different drivers, and nothing in the pipeline can
  separate them.** Per CDC's National Hospital Ambulatory Medical Care Survey
  (NHAMCS), all-cause ED visit rates by age are U-shaped even *within*
  adults. In 2019 the rates, as **visits per 100 people in that age group
  per year** (not shares of all visits), were: under 1 year, 123; 1–17, 43;
  18–44, 47; 45–74, 41; 75 and over, 66
  ([NCHS Data Brief 434](https://www.cdc.gov/nchs/products/databriefs/db434.htm);
  [MMWR QuickStats 71(42)](https://www.cdc.gov/mmwr/volumes/71/wr/mm7142a5.htm)).
  The two adult humps also differ in *how* people arrive, not just in rate:
  roughly a third of ED visits by people 65 and over arrive by ambulance
  (33–35% in the NHAMCS 2016–2021 ED summary tables), well above younger
  adults (e.g. 20.8% for ages 45–64 in 2021). These are national all-cause figures, not
  respiratory-specific or Boston-specific — they motivate the concern but
  don't measure it here. So a
  single weekly `hospital_demand` series is plausibly a superposition of a
  "young-adult" component (low-acuity, walk-in, maybe correlated with
  `events`/`academic_calendar`) and an "elderly" component (high-acuity,
  ambulance-heavy, maybe correlated with `weather`/`wastewater`) — pooling
  both in one regression could wash out a real effect in either. Neither
  `data/ma_dph_respiratory.csv` nor CDC FluView carry age breakdowns to test
  this. **Possible future exploration:** if an age-stratified
  `hospital_demand` source (or an elderly-skewed proxy like ambulance trip
  volume — see MATRIS/Health Care Capacity dashboard) becomes available, rerun
  `lagged_cross_correlation` / `fit_count_regression` per age band as a subset
  analysis to check whether driver relationships differ by population.
- **The MWRA wastewater fallback has never run against live data.** Its
  machine-readable export URL moves over time and `wastewater.mwra.data_url`
  has never been set, so that tier is unexercised code. WastewaterSCAN (Tier
  1) covers all four pathogens, so this is low-priority — but it's not the
  "tested fallback" the docstrings imply.
- **Second city is unbuilt.** The `CityDataProvider` abstraction is designed
  to make a second city "one YAML + one provider class," but that claim has
  never actually been tested against a real second city.
- **Bikeshare's GBFS fallback is a stock measure, not a flow measure.** The
  primary signal (`fetch_trip_history`) is a real daily ride count pulled from
  Bluebikes' public S3 trip-data archive, but monthly files are published with
  a ~1-2 month lag (e.g. as of Jan 1 2027 the `data` branch's bikeshare
  history ends 2026-11-30). The GBFS `station_status` fallback only
  reports bikes currently docked system-wide *right now*, which is not the
  same quantity as rides/day, so it is never stored in the history (Dec 2026:
  it used to be, and one such row has been purged).
- **Live-API fetchers are tested against mocked payloads, not real endpoints,
  in development.** The sandbox's network allowlist returns 403 for most data
  hosts (Ticketmaster, MBTA ArcGIS, mass.gov, Open-Meteo), so `pytest` covers
  these with captured payloads and the daily GitHub Actions run (full network
  access) is the actual integration test — confirmed working: as of Dec 2026
  the `data` branch has 16,753 rows of real MBTA gated-entry ridership
  (2018-07 → 2026-10) and 3,078 archived events (1,993 Ticketmaster + 1,082
  Boston.gov civic + 3 manual). Bluebikes'
  S3 trip-data archive *is* reachable from this sandbox, though (confirmed:
  ~185 days of real ride counts fetched directly in development).
- **Transit, weather, and bikeshare history is no longer capped at ~1
  year, and a one-time backfill has now run for all three.** `run.py` used
  to overwrite `transit.parquet` / `weather.parquet` with each day's fetch
  window; it now merges each fetch into the existing file in place
  (`src/ingestion/timeseries_archive.py`), so the daily rolling fetch
  accumulates permanently going forward. A `workflow_dispatch --start
  2018-07-01` run backfilled real history for all three: bikeshare and
  transit to 2018-07-01 (through ~Apr–May 2026, limited by each source's
  publication lag), weather to 2018-07-01 through the present (Open-Meteo has
  no publication lag). That's why "The other three sub-hypotheses, on real
  data" above now reports ~358–361 weeks for these three instead of 47–48.
  MBTA's gated-entry data actually goes back further (to 2014) and
  Open-Meteo's archive decades further still — neither has been pulled back
  that far, since 2018-07-01 already fully covers `hospital_demand`'s real
  history (MA DPH data starts 2019-06-30), so there's little marginal value
  in going earlier than the dependent variable itself.
- **`transit`'s gated-entry source still has a genuine 1-2 month publication
  lag — that's MBTA's own documented cadence, not a bug this project can fix
  directly.** `transit_service_level` (MBTA's live-vehicle-count API,
  accumulated daily, kept as a deliberately separate signal — see
  `mbta.py::fetch_transit_service_level`) is a same-day complement, not a
  replacement: it measures vehicles in service (a stock), not fare-gate taps
  (a flow), and it's a new signal still building its own history, so it
  doesn't yet have `transit`'s multi-year depth. It can't be tested in the
  full driver scan yet: its history (from Aug 2026) doesn't overlap any
  non-provisional `hospital_demand` week (see "What we've found so far").
  Worth re-checking once MA DPH data refreshes past its start.
- ~~**`wastewater`, `hospital_demand`, and `academic_calendar` had the same
  ~1-year-cap bug, and it silently erased the data behind the wastewater
  headline result.**~~ **Fixed.** Only `transit`/`weather`/`bikeshare` were
  ever added to `run.py`'s merge-on-fetch path — `wastewater` and
  `hospital_demand` (the dependent variable!) were still being overwritten
  outright by every run, including the **daily cron**, which always runs
  with the default trailing-365-day window. Confirmed in the Actions history:
  8 scheduled runs executed between the wastewater table being written
  (Jun 10) and the next time it was re-checked (Jun 18), each one silently
  re-clipping `wastewater.parquet`/`hospital_demand.parquet` down to the
  trailing year. The Jun 18 backfill happened to restore full history as a
  side effect (it fetches every signal with the same wide `--start`/`--end`),
  but that restoration re-pulled wastewater's historical values fresh from
  the live WastewaterSCAN feed rather than recovering whatever was
  originally fetched on Jun 10 — and wastewater surveillance values are
  routinely revised after publication. That combination (a `lagged_cross_correlation`
  pick that was already a near-tie — lag 0 at +0.44 vs. lag 4 at -0.45, see
  below — plus a guaranteed-different historical snapshot) was the
  explanation given at the time for the lag flip. *Superseded (Dec 2026):*
  the flip was actually a side-lobe artifact of the lead-only lag scan plus
  a one-week date misalignment — see "Correction 1" in "What we've found so
  far". All three signals are now in `run.py`'s
  `TIMESERIES_KEY_COLUMNS` and accumulate the same way transit/weather/bikeshare
  do, so the *next* scheduled run won't repeat this. This fixes the
  *accumulation* bug going forward, but it can't undo the Jun 18 revision
  already baked into today's wastewater values — see "What we've found so
  far" for how that revision, not the bug, is what's currently flipping the
  wastewater lag pick.
- **Events overlap historical hospital demand by less than a year.**
  Ticketmaster and Boston.gov civic events are upcoming-events APIs (rolling
  ~365 days forward); `events_archive.parquet` has been folding each day's
  snapshot into a running history since 2025-10-21, giving 51 weeks of
  overlap with non-provisional `hospital_demand` as of Dec 2026. A first
  deseasonalized look finds nothing (see "What we've found so far"), but
  with no full prior year in the overlap the result is preliminary. Overlap
  grows each time the MA DPH data is refreshed.
- **Stored history was repaired by a backfill (Jan 2027).** Four problems
  were fixed in code and then repaired in the stored data by a manual
  **Daily Ingestion** run with `start: 2024-08-01` on 2027-01-01. After it,
  the completeness check found every signal complete:
  - *Bikeshare's two missing months.* Bluebikes uploaded Nov 2025 as
    `.csv.zip` and Sep 2026 as a bare `.csv` instead of the usual `.zip`. The
    fetcher only tried `.zip` and skipped both months as "unavailable", which
    is why the completeness check now exists. `bluebikes.TRIP_FILE_NAMES` now
    tries all three names. With both months filled, bikeshare is r = −0.20 at
    lag +1, robust p = 0.17: the conclusion doesn't change.
  - *Academic-calendar breaks.* The fetcher now writes 0 for out-of-session
    days, and older history was missing the breaks (~88 weeks instead of
    114). Filling them in made academic calendar pass the robust test, but
    only through the winter break (see "What we've found so far").
  - *Three days of synthetic weather.* On days Open-Meteo failed, the
    synthetic sample used to be merged into the archive. 2025-11-02,
    2025-11-11 and 2025-12-02 were synthetic (24 identical hours each) and now
    hold real readings. Fallbacks are no longer stored.
  - *Live-snapshot rows.* A failed backfill on 2026-12-15 (a blank `end`
    input, now handled) stored 7 MBTA live-vehicle rows in `transit` and 1
    GBFS row in `bikeshare`. The next run purged them automatically.

  Separately, `align()` *sums* daily values into weeks, so any week with
  missing days still reads low. The completeness check flags those holes, but
  `align()` doesn't rescale for them. Wastewater (sampled 1–4 times a week) is
  summed too; summing vs. averaging makes no measurable difference to the
  result (r = 0.67 either way).
- **The robust test has a resolution floor.** With ~200 weeks of wastewater
  overlap there are only 152 distinct circular shifts, so no driver can score
  below p ≈ 0.007 (≈ 0.015 after correcting across 7 drivers). Academic
  calendar, with 114 weeks, has only 64 shifts and a floor of 0.015. It also
  assumes the deseasonalized series are roughly stationary. Both improve
  with more history.
- **Only ~3.5 flu seasons of wastewater overlap, and a geographic mismatch.**
  Wastewater is Deer Island (Boston area), while ED demand is statewide MA,
  so "≈ 64 independent weeks" is the real sample size behind the Influenza A
  result.
- ~~**Boston.gov civic events appear to be contributing zero rows in
  production.**~~ **Fixed.** The fetcher was sending
  `sort=field_event_date_recur_value`, which Drupal's JSON:API rejects with
  `400 Bad Request` (confirmed in production logs) — `civic_events.fetch_events`
  failed soft to empty on every run. Removing the unsupported `sort` param (and
  sorting client-side instead) immediately recovered 229 civic events
  (marathons, parades, festivals, public health fairs) on the next run.

---

## Project status

| Component | Status |
|-----------|--------|
| Ingestion pipeline | Working — transit, transit service level, weather, bikeshare, events, academic calendar, wastewater, hospital demand. All eight signals have a sample-data fallback. |
| Daily GitHub Actions | Working — daily ingestion with a post-ingest data-completeness check (`ingest.yml`), PR test gate (`test.yml`), annual academic-calendar refresh reminder (`academic-calendar-reminder.yml`), weekly MA DPH data refresh PR (`ma-dph-refresh.yml`) |
| Dashboard | Working — reads from data branch, no secrets needed; per-pathogen wastewater series, lagged regression panel, driver correlation matrix, walk-forward validation |
| Cross-correlation analysis | Working — `src/analysis/correlate.py`, used by the dashboard |
| Multiple-comparisons correction | Working — `src/analysis/multiple_comparisons.py` (Benjamini-Hochberg FDR correction + lag-selection ambiguity detection across the full driver × lag family), used by the dashboard |
| Robust significance + persistence baseline | Working — `src/analysis/robust.py` (exact circular-shift permutation test + effective sample size, accounting for autocorrelation and lag selection) and `regression.compare_to_persistence` (drivers vs. last week's demand), used by the dashboard |
| Count + surge regression | Working, in the dashboard — `src/analysis/regression.py` (Poisson/NB count models, surge-label logistic regression with AUC-ROC, walk-forward out-of-sample validation), tested against real data for all four sub-hypotheses |
| Test suite | 200 tests, all passing |
| Phase 2 event studies | Planned |
| Second city | Architecture ready, untested |

---

## License

MIT — see `LICENSE`.
