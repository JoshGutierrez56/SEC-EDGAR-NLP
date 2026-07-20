"""Point-in-time CIK-to-CRSP return adapter for SEC filing research."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
from typing import Mapping

import pandas as pd


PROFILES = {
    "legacy": {
        "company": "comp.company",
        "links": "crsp.ccmxpf_linktable",
        "returns": "crsp.dsf",
    },
    "annual": {
        "company": "comp_na_daily_all.company",
        "links": "crsp_a_ccm.ccmxpf_lnkhist",
        "returns": "crsp_a_stock.dsf",
    },
    "quarterly": {
        "company": "comp_na_daily_all.company",
        "links": "crsp_q_ccm.ccmxpf_lnkhist",
        "returns": "crsp_q_stock.dsf",
    },
}
_CIK = re.compile(r"^[0-9]{10}$")
_TICKER = re.compile(r"^[A-Z][A-Z0-9.-]{0,11}$")


@dataclass(frozen=True)
class SECWRDSRequest:
    cik_to_ticker: tuple[tuple[str, str], ...]
    start: date
    end: date
    profile: str

    @classmethod
    def create(
        cls,
        cik_to_ticker: Mapping[str, str],
        start: str | date,
        end: str | date,
        profile: str = "legacy",
    ) -> "SECWRDSRequest":
        pairs = tuple(sorted((str(cik).zfill(10), str(ticker).upper()) for cik, ticker in cik_to_ticker.items()))
        if not pairs or len(pairs) > 500:
            raise ValueError("WRDS request requires 1-500 CIK/ticker pairs")
        if any(not _CIK.fullmatch(cik) or not _TICKER.fullmatch(ticker) for cik, ticker in pairs):
            raise ValueError("invalid CIK or ticker")
        start_date = pd.Timestamp(start).date()
        end_date = pd.Timestamp(end).date()
        if start_date > end_date:
            raise ValueError("start must not be after end")
        if (end_date - start_date).days > 365 * 35:
            raise ValueError("WRDS request window is capped at 35 years")
        if profile not in PROFILES:
            raise ValueError(f"unsupported WRDS profile: {profile}")
        return cls(pairs, start_date, end_date, profile)


def build_query(request: SECWRDSRequest) -> str:
    tables = PROFILES[request.profile]
    cik_values = ", ".join(str(int(cik)) for cik, _ in request.cik_to_ticker)
    return f"""
        WITH primary_links AS (
            SELECT RIGHT('0000000000' || CAST(company.cik AS VARCHAR), 10) AS cik,
                   links.lpermno AS permno,
                   links.linkdt,
                   links.linkenddt
            FROM {tables['links']} AS links
            JOIN {tables['company']} AS company
              ON links.gvkey = company.gvkey
            WHERE CAST(company.cik AS BIGINT) IN ({cik_values})
              AND links.linktype IN ('LC', 'LU')
              AND links.linkprim = 'P'
        )
        SELECT primary_links.cik,
               daily.date,
               daily.ret,
               daily.dlret
        FROM primary_links
        JOIN {tables['returns']} AS daily
          ON primary_links.permno = daily.permno
         AND daily.date BETWEEN primary_links.linkdt
                            AND COALESCE(primary_links.linkenddt, daily.date)
        WHERE daily.date BETWEEN '{request.start.isoformat()}'
                             AND '{request.end.isoformat()}'
        ORDER BY primary_links.cik, daily.date
    """.strip()


def normalize_rows(rows: pd.DataFrame, request: SECWRDSRequest) -> pd.DataFrame:
    required = {"cik", "date", "ret", "dlret"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"WRDS rows missing columns: {sorted(missing)}")
    labels = dict(request.cik_to_ticker)
    frame = rows.loc[:, ["cik", "date", "ret", "dlret"]].copy()
    frame["cik"] = frame["cik"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)
    frame["ticker"] = frame["cik"].map(labels)
    frame = frame.dropna(subset=["ticker"])
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["ret"] = pd.to_numeric(frame["ret"], errors="coerce")
    frame["dlret"] = pd.to_numeric(frame["dlret"], errors="coerce")
    frame = frame[frame["ret"].notna() | frame["dlret"].notna()]
    if frame.duplicated(["ticker", "date"]).any():
        raise ValueError("multiple primary CRSP securities map to one CIK/date")
    frame["total_ret"] = (
        (1.0 + frame["ret"].fillna(0.0))
        * (1.0 + frame["dlret"].fillna(0.0))
        - 1.0
    )
    return frame.sort_values(["ticker", "date"]).reset_index(drop=True)


def price_index(rows: pd.DataFrame, request: SECWRDSRequest) -> pd.DataFrame:
    frame = normalize_rows(rows, request)
    frame["close"] = frame.groupby("ticker")["total_ret"].transform(
        lambda values: 100.0 * (1.0 + values).cumprod()
    )
    wide = frame.pivot(index="date", columns="ticker", values="close").sort_index()
    if wide.empty:
        raise ValueError("WRDS returned no linked CRSP observations")
    return wide


def connect_wrds():
    try:
        import wrds
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install requirements-live.txt before using WRDS") from exc
    return wrds.Connection(verbose=False)


def fetch_price_index(request: SECWRDSRequest, connection=None) -> pd.DataFrame:
    owned = connection is None
    db = connection or connect_wrds()
    try:
        rows = db.raw_sql(build_query(request), date_cols=["date"])
        return price_index(rows, request)
    finally:
        if owned and hasattr(db, "close"):
            db.close()
