# Policy path vs market pricing — ECB and BoE

Personal project (P3), public data only. Before each ECB and Bank of England meeting, it asks one
question: **is the market pricing too much or too little tightening compared with a reaction rule
estimated in real time?** The answer takes the form strategists use in their previews: *the curve
prices +X bp by March, the rule says +Y bp*.

A three-page summary in English, `docs/P3_method_summary_en.pdf`, covers the method, the protocol
and the results. The full theory note (French), `docs/P3_theorie_et_methode_v1.3.pdf`, froze every
choice and threshold before any run on real data (section 8). The few changes made after the first results (data
completion, no threshold) are listed on its page 2. This code implements it.

## Status (16 December 2026)

* **ECB**: the central test passes. The rule-minus-market gap predicts the next month's revision of
  the fixed-date price (Clark-West 2.22, p = 0.013, 131 out-of-sample months), and the result holds
  in every pre-registered robustness check (Tobit, basis from the 3-month rate, lower-bound window
  from 2012). The information is in the direction more than the size: out-of-sample R² is −5 %.
  A trade sized by the gap earns a Sharpe ratio of 0.59 after costs (0.90 with the 3-month-rate
  basis, which removes a curve artefact in October 2008).
* **BoE**: the rule is not identified. MPR projections are conditioned on the market path for
  Bank Rate, so they already contain the policy response; the rule fails criteria 1 and 2.
* **Live test, 17 December 2026**: dated preview frozen on 16 December, before both decisions:
  [docs/P3_preview_2026-12-17.pdf](docs/P3_preview_2026-12-17.pdf),
  SHA-256 `9a05971a59d8c1dada775ec10bdae6469c82a3688e5188465fb73e1aca3db8d6`.
  ECB: correctly priced (the rule sits 14 bp above the curve at six months; threshold 15 bp).
  BoE, for the record only: the rule sits 28 bp below the curve. Next live test: 4 February 2027.

## Method in one screen

| Step | ECB | BoE |
|---|---|---|
| Policy rate in the rule | EONIA, then €STR + 8.5 bp (official splice, 2 Oct 2019) | Bank Rate |
| Expected inflation (12 m) | ECB Survey of Professional Forecasters (SPF) | MPC projection by vintage (archived fan-chart workbooks, then Report tables) |
| Growth gap | SPF next-year growth − SPF 5-year growth | MPC GDP projection − 10-year average of realised growth |
| Monthly indicator (variant F+N) | European Commission ESI, z-scored on its own past | ONS monthly GDP, 3m/3m |
| Market curve | ECB AAA Svensson curve (daily parameters) | BoE OIS (SONIA) forward curve; gilts before |

* **Rule** (Clarida, Galí and Gertler, 2000): `i_t = a + rho i_{t-1} + b_pi (pi_e - 2) + b_y g [+ b_N gN] + e_t`,
  OLS with Newey-West errors, estimated recursively, lower-bound years excluded (Tobit as robustness).
* **Market path**: average priced overnight rate between two dates, `A(a,b) = [b y(b) - a y(a)] / (b - a)`,
  minus the basis `b = f(0) - overnight` and the overnight-to-policy spread.
* **Gap**: `G(h) = 100 (rule - market)` in bp, for h = 3, 6, 12 months.
* **Central test**: does G predict the next month's revision of the price of a fixed date six months
  ahead, out of sample? Clark-West against "no revision", Holm across the two banks.
* **Criterion 2**: Diebold-Mariano, rule vs market, for the realised rate. **Criterion 3**: a trade sized by
  the gap (pay or receive the fixed-date rate), Sharpe after costs and deflated Sharpe.
* **Live tests**: dated previews before the 17 December 2026 and 4 February 2027 meetings, with a SHA-256
  hash written to the journal.

## Layout

```
src/policypath/
  config.py      frozen protocol, series keys, meeting calendars (2026-2027)
  data.py        downloads and tolerant parsers (ECB, Eurostat, BoE, ONS), manual overrides
  curves.py      Svensson algebra, forward grids, basis, market paths
  dataset.py     real-time monthly panels (as-of joins, lower-bound flags, input paths)
  rule.py        OLS + HAC, recursive estimation, Tobit, model path, uncertainty band
  evaluation.py  criteria 1-3, Holm, deflated Sharpe, sub-periods
  pipeline.py    one bank / one variant end to end, cross-bank verdict
  preview.py     dated preview: meeting-by-meeting table, chart, HTML + SHA-256
  demo.py        synthetic panels (demo mode and tests)
  journal.py     session journal and HTML copy of the notebook
  cli.py         p3 fetch | status | run | preview  [--demo]
notebooks/02_seance_de_travail.ipynb   work-session notebook (French): one parameter cell, then Run All
scripts/p3_monte_carlo.py              Monte Carlo of the theory note (section 6)
tests/                                 28 tests (formulas, parsers, rule, criteria, end to end)
```

## Quick start

```bash
pip install -e .[notebook,test]
p3 run --demo          # whole protocol on simulated data
p3 fetch               # download the real data
p3 preview             # dated preview on the latest curves
pytest -q
```

On Windows, rename `installer.txt`, `tests.txt` and `telecharger.txt` to `.bat`.

## Data sources

ECB Data Portal (Svensson curve, €STR, EONIA, deposit rate, SPF), Eurostat (ESI, with the ECB
real-time database as fallback), Bank of England (Bank Rate, SONIA, yield-curve archives), ONS (CPI,
monthly GDP, unemployment). Any series can be replaced by a manual CSV in `data/raw/manual/`.

## Limits

Short samples outside the lower bound; government-curve basis on the ECB side; BoE projections
conditioned on market rates; the ECB curve's short end is extrapolated (shortest bonds ~3 months),
so the next ECB meeting is read with caution. See section 9 of the theory note.

## Changelog

**1.0.2 (4 Dec 2026, after the first results)** - logged as post-results changes:
- BoE projections by vintage assembled automatically (`policypath.mpr`): the Bank's fan-chart
  parameter workbooks (RPIX 1997-2004, shifted by -0.5 pp to keep the gap to target; CPI
  2004-2013; GDP), downloaded from the Bank's old addresses or the Internet Archive, plus the
  forecast-summary tables of the Reports from November 2021 to November 2026 (typed in, with the
  previous Report's figures shown in parentheses). Market-rate mode preferred. The April 2026
  Report published scenarios only. A manual `boe_mpr_projections.csv` still overrides everything.
  This is the input the theory note specifies; the first run used the documented fallback.
- BoE inputs, second pass: the oldest workbooks label quarters with two-digit years ('97Q3');
  the downloader keeps the most complete archived copy; the 10-year average of realised UK
  growth uses quarterly GDP (ABMI, from 1955) so that it exists over the whole sample.
- Outcomes (revisions, realised rate, trade P&L) no longer use the current, unfinished month
  (effect on the ECB central test: CW 2.218 -> 2.219).
- Stale-series flag: thresholds per series (UK labour data are normally 4-5 months old).

**1.0.1 (4 Dec 2026)** - fixes from the first real-data download (it stopped before any estimate, so
the pre-registration holds; no threshold changed):
- SPF expected growth uses the GDP rolling horizon `P9M` (one year after the latest published
  quarter); `P12M` exists only for HICP.
- SPF rolling-horizon series are dated by target period on the ECB portal; they are moved back to
  their survey round and treated as published at the end of the quarter's second month.
- ESI: the EA20 aggregate stops in Dec 2025 (Bulgaria joined on 1 Jan 2026); EA21 is spliced over EA20.
- ONS: JSON behind each time-series page first, CSV generator as fallback; UK unemployment (3-month
  average dated by its middle month) enters with a 3-month lag.
- Download log flags stale series; failed estimations no longer stop the notebook; cut
  probabilities are shown as cuts in the preview.

**1.0.0 (4 Dec 2026)** - first release.
