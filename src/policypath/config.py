"""Configuration: paths, series keys, meeting calendars and the frozen protocol.

Every value in `PROTOCOL` comes from section 8 of the theory note (v1.3, 4 Dec 2026; thresholds unchanged since v1.1).
Change nothing there without logging it in the journal as a protocol deviation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------- paths

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_MANUAL = DATA_RAW / "manual"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
JOURNAL_DIR = ROOT / "journal"

BANKS = ("ECB", "BOE")

# ----------------------------------------------------------------------------- frozen protocol


@dataclass(frozen=True)
class Protocol:
    """Frozen choices of the theory note, section 8."""

    est_start: dict = field(default_factory=lambda: {"ECB": "1999-01", "BOE": "1997-06"})
    # lower-bound windows excluded from estimation (inclusive months)
    elb_window: dict = field(default_factory=lambda: {
        "ECB": ("2014-06", "2022-07"),
        "BOE": ("2009-03", "2021-12"),
    })
    elb_window_robust_ecb: tuple = ("2012-07", "2022-07")
    min_rule_months: int = 60
    min_pairs: int = 36
    nw_lags_rule: int = 12
    eonia_estr_spread: float = 0.085          # EONIA = EONIA-equivalent = €STR + 8.5 bp from 2 Oct 2019
    estr_start: str = "2019-10-02"
    spread_window_days: int = 20              # mean of (overnight - policy) over 20 business days
    basis_alert_bp: float = 15.0              # |b - median_60d(b)| > 15 bp
    basis_median_days: int = 60
    target_h: int = 6                         # fixed date T = t + 6 months
    deltas: tuple = (1, 3)                    # revision horizons; central = 1
    central_delta: int = 1
    test_level: float = 0.10                  # Clark-West, one-sided, Holm across the two banks
    dm_lags: int = 6
    trade_cost_bp: float = 1.0
    trade_min_sd_obs: int = 12
    sharpe_pass: float = 0.30
    dsr_trials: int = 4
    call_threshold_bp: float = 15.0
    gap_horizons: tuple = (3, 6, 12)
    max_horizon: int = 12
    esi_min_obs: int = 36                     # months before the ESI z-score is used
    band_draws: int = 1000
    band_pct: tuple = (16, 84)


PROTOCOL = Protocol()

# ----------------------------------------------------------------------------- data sources

ECB_API = "https://data-api.ecb.europa.eu/service/data/{flow}/{key}?format=csvdata"
EUROSTAT_SDMX = ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
                 "{flow}/{key}?format=SDMX-CSV")
BOE_IADB = ("https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?"
            "csv.x=yes&Datefrom={start}&Dateto=now&SeriesCodes={codes}&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N")
BOE_YIELD_CURVE_ZIPS = {
    # daily OIS (SONIA) curve archive and the latest-month file; nominal gilt curve as fallback
    "ois": ["https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/oisddata.zip",
            "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/latest-yield-curve-data.zip"],
    "gilt": ["https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/glcnominalddata.zip"],
}
# ONS: the JSON behind each time-series page first, the CSV generator as a fallback
ONS_JSON = "https://www.ons.gov.uk{uri}/data"
ONS_SERIES = "https://www.ons.gov.uk/generator?format=csv&uri={uri}"

# ECB keys: several candidates are tried in order (the first that answers wins)
ECB_KEYS = {
    "svensson": {p: [("YC", f"B.U2.EUR.4F.G_N_A.SV_C_YM.{p}")]
                 for p in ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2")},
    "estr": [("EST", "B.EU000A2X2A25.WT")],
    "eonia": [("EON", "D.EONIA_TO.RATE"), ("FM", "D.U2.EUR.4F.MM.EONIA.HSTA")],
    "dfr": [("FM", "D.U2.EUR.4F.KR.DFR.LEV")],
    "mro": [("FM", "D.U2.EUR.4F.KR.MRR_FR.LEV"), ("FM", "D.U2.EUR.4F.KR.MRR_RT.LEV")],
    # SPF, rolling horizons. These series are dated by their TARGET period, not by the survey
    # round: HICP targets are months (key starts with M), GDP targets are quarters (key starts
    # with Q). One year ahead is P12M for HICP and P9M for GDP (the quarter one year after the
    # latest published GDP quarter). dataset.spf_available() re-dates them to publication.
    "spf_infl_12m": [("SPF", "M.U2.HICP.POINT.P12M.Q.AVG"), ("SPF", "Q.U2.HICP.POINT.P12M.Q.AVG")],
    "spf_infl_24m": [("SPF", "M.U2.HICP.POINT.P24M.Q.AVG"), ("SPF", "Q.U2.HICP.POINT.P24M.Q.AVG")],
    "spf_gdp_12m": [("SPF", "Q.U2.RGDP.POINT.P9M.Q.AVG")],
    "spf_gdp_lt": [("SPF", "Q.U2.RGDP.POINT.LT.Q.AVG")],        # dated by survey round
    # ESI fallback through the ECB real-time database
    "esi_rtd": [("RTD", "M.S0.S.Y_ESIND.F")],
}
# ESI: Bulgaria joined the euro area on 1 Jan 2026, so the EA20 aggregate stops in Dec 2025.
# EA21 (current composition) is spliced over EA20; "EA" is a last resort.
ESI_KEYS = [("ei_bssi_m_r2", "M.BS-ESI-I.SA.EA21"), ("ei_bssi_m_r2", "M.BS-ESI-I.SA.EA20"),
            ("ei_bssi_m_r2", "M.BS-ESI-I.SA.EA")]
# months after the survey quarter's start at which an SPF round is treated as published
# (rounds come out between the end of the 1st month and early in the 2nd: end of the 2nd month is safe)
SPF_PUBLICATION_MONTH = 1
# series older than this (days) are flagged as stale in the download log
STALE_DAYS = 120
# UK labour-market figures are 3-month averages dated by their middle month and published
# ~6 weeks after the window: 4-5 months old is normal
STALE_DAYS_BY = {"ons_unemployment": 170, "ons_gdp_monthly": 130, "ons_gdp_quarterly": 280}
STALE_EXEMPT = ("ecb_eonia",)  # discontinued on purpose
BOE_CODES = {"bank_rate": "IUDBEDR", "sonia": "IUDSOIA"}
ONS_URIS = {
    "cpi_yoy": "/economy/inflationandpriceindices/timeseries/d7g7/mm23",
    "gdp_monthly": "/economy/grossdomesticproductgdp/timeseries/ecy2/mgdp",
    "unemployment": "/employmentandlabourmarket/peoplenotinwork/unemployment/timeseries/mgsx/lms",
    # quarterly real GDP since 1955: the 10-year average of realised growth is then available
    # over the whole BoE sample (the monthly series only starts in 1997)
    "gdp_quarterly": "/economy/grossdomesticproductgdp/timeseries/abmi/qna",
}

# ----------------------------------------------------------------------------- calendars

# (decision date, effective date). ECB: start of the next reserve maintenance period
# (ECB press release of 30 June 2026). BoE: effective on the announcement day.
MEETINGS = {
    "ECB": [
        ("2026-12-17", "2026-12-23"),
        ("2027-02-04", "2027-02-10"),
        ("2027-03-18", "2027-03-24"),
        ("2027-04-29", "2027-05-06"),
        ("2027-06-10", "2027-06-16"),
        ("2027-07-22", "2027-07-28"),
        ("2027-09-09", "2027-09-15"),
        ("2027-10-28", "2027-11-03"),
        ("2027-12-16", "2027-12-22"),
    ],
    "BOE": [
        ("2026-12-17", "2026-12-17"),
        ("2027-02-04", "2027-02-04"),
        ("2027-03-18", "2027-03-18"),
        ("2027-04-29", "2027-04-29"),
        ("2027-06-17", "2027-06-17"),
        ("2027-07-29", "2027-07-29"),
        ("2027-09-16", "2027-09-16"),
        ("2027-11-04", "2027-11-04"),
        ("2027-12-16", "2027-12-16"),
    ],
}

BANK_LABEL = {"ECB": "BCE (taux de dépôt)", "BOE": "BoE (Bank Rate)"}


def meetings(bank: str) -> pd.DataFrame:
    df = pd.DataFrame(MEETINGS[bank], columns=["decision", "effective"])
    return df.apply(pd.to_datetime)


def elb_months(bank: str, robust_2012: bool = False) -> pd.PeriodIndex:
    start, end = PROTOCOL.elb_window[bank]
    if robust_2012 and bank == "ECB":
        start, end = PROTOCOL.elb_window_robust_ecb
    return pd.period_range(start, end, freq="M")
