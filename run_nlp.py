#!/usr/bin/env python3
"""
run_nlp.py  ·  sec-edgar-nlp
==============================
SEC EDGAR 10-K NLP Signal Pipeline.

Zero API keys — uses SEC's official free REST API (data.sec.gov).

Pipeline
--------
1. Resolve tickers → CIKs via SEC submissions API
2. Download 10-K filing metadata (accession numbers, dates)
3. Fetch raw 10-K HTML from EDGAR archives
4. Extract MD&A section (Item 7) via regex
5. Compute 6 NLP signals per filing (Loughran-McDonald + TF-IDF)
6. Attach forward returns from yfinance
7. IC analysis: Spearman rank correlation at 21d and 63d horizons
8. Long-short backtest: top vs bottom quintile by composite signal
9. 6 publication figures + CSV tables

Usage
-----
    # Live run (downloads from SEC EDGAR + yfinance)
    python run_nlp.py --tickers AAPL MSFT GOOGL AMZN META NVDA

    # Offline demo (synthetic data, no internet)
    python run_nlp.py --offline

    # Custom universe
    python run_nlp.py --tickers XOM CVX COP SLB EOG --years 5
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sec_nlp")
OUT = Path("outputs")

# Default universe — large-cap S&P 500 with good EDGAR coverage
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "NVDA", "JPM",  "JNJ",   "XOM",  "KO",
]


def _configure_console() -> None:
    """Use UTF-8 when the host console supports stream reconfiguration."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main(args: argparse.Namespace) -> None:
    _configure_console()
    sys.path.insert(0, "src")
    from nlp.edgar    import fetch_mda_for_ticker
    from nlp.features import build_signal_panel, cross_section_zscore, attach_forward_returns
    from nlp.signal   import ic_summary, build_composite, longshort_backtest, backtest_metrics
    from nlp.charts   import save_all

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)

    logger.info("=" * 64)
    logger.info("  SEC EDGAR NLP Signal — 10-K MD&A Analysis")
    logger.info("  Data: data.sec.gov (no API key) + yfinance")
    logger.info("=" * 64)

    tickers = args.tickers
    years   = args.years

    # ── 1. Fetch MD&A text from EDGAR ────────────────────────────────
    if args.offline:
        logger.warning("OFFLINE mode — using synthetic filing data")
        all_filings = _synthetic_filings(tickers, years)
    else:
        logger.info("Fetching 10-K filings for %d tickers (%d years each)...",
                    len(tickers), years)
        all_filings = []
        for ticker in tickers:
            filings = fetch_mda_for_ticker(ticker, years=years, cache_dir="data/cache")
            all_filings.extend(filings)
            logger.info("  %-6s  →  %d filings", ticker, len(filings))

    if not all_filings:
        logger.error("No filings retrieved — check internet connection or use --offline")
        sys.exit(1)

    logger.info("Total filings: %d", len(all_filings))

    # ── 2. Build signal panel ─────────────────────────────────────────
    logger.info("Computing NLP signals...")
    panel_raw = build_signal_panel(all_filings, min_word_count=args.min_words)

    if panel_raw.empty:
        logger.error("Signal panel is empty — filings may not have extractable MD&A text")
        sys.exit(1)

    panel_z = cross_section_zscore(panel_raw)

    # Summary of raw signals
    sig_cols = ["tone", "uncertainty", "fog_index", "text_change",
                "litigiousness", "modal_hedge", "word_count"]
    avail_sigs = [c for c in sig_cols if c in panel_raw.columns]
    print("\n┌─ NLP Signal Summary ──────────────────────────────────────")
    print(panel_raw[avail_sigs].describe().round(4).to_string())
    print("└───────────────────────────────────────────────────────────\n")

    # ── 3. Attach forward returns ─────────────────────────────────────
    if args.wrds and args.offline:
        raise SystemExit("Choose either --offline or --wrds")

    if args.wrds:
        logger.info("Loading bounded CRSP total returns through WRDS...")
        from nlp.wrds_data import SECWRDSRequest, fetch_price_index
        cik_to_ticker = {
            str(row["cik"]).zfill(10): str(row["ticker"]).upper()
            for row in all_filings if row.get("cik")
        }
        start = (pd.to_datetime(panel_raw["filing_date"]).min() - pd.Timedelta(days=10)).date()
        end = (pd.to_datetime(panel_raw["filing_date"]).max() + pd.Timedelta(days=120)).date()
        request = SECWRDSRequest.create(cik_to_ticker, start, end, args.wrds_profile)
        prices = fetch_price_index(request)
    elif not args.offline:
        logger.info("Downloading prices from yfinance...")
        try:
            import yfinance as yf
            start = panel_raw["filing_date"].min().strftime("%Y-%m-%d")
            raw   = yf.download(tickers, start=start, auto_adjust=True,
                                progress=False)
            prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
            prices.index = pd.DatetimeIndex(prices.index)
            if hasattr(prices.index, "tz") and prices.index.tz:
                prices.index = prices.index.tz_localize(None)
        except Exception as exc:
            logger.warning("yfinance failed (%s) — using synthetic returns", exc)
            prices = _synthetic_prices(tickers, panel_raw["filing_date"].min())
    else:
        prices = _synthetic_prices(tickers, panel_raw["filing_date"].min())

    panel_z = attach_forward_returns(panel_z, prices, horizons=[21, 63])
    panel_raw = attach_forward_returns(panel_raw, prices, horizons=[21, 63])

    n_with_ret = panel_z["fwd_ret_21d"].notna().sum()
    logger.info("Panel: %d rows | %d with 21d return", len(panel_z), n_with_ret)

    # ── 4. IC analysis ────────────────────────────────────────────────
    logger.info("Computing IC analysis...")
    ic_sum = ic_summary(panel_z, horizons=[21, 63])

    if not ic_sum.empty:
        print("\n┌─ IC Summary ───────────────────────────────────────────────")
        print(ic_sum[["IC_mean", "t_stat", "ICIR", "hit_rate", "significant"]].to_string())
        print("└───────────────────────────────────────────────────────────\n")

    # ── 5. Composite signal + backtest ────────────────────────────────
    panel_z["composite"] = build_composite(panel_z)
    bt  = longshort_backtest(panel_z, signal="composite", ret_col="fwd_ret_21d")
    mtr = backtest_metrics(bt)

    if mtr:
        print("┌─ Long-Short Backtest (Composite NLP, 21d) ────────────────")
        for k, v in mtr.items():
            print(f"  {k:<20}: {v}")
        print("└───────────────────────────────────────────────────────────\n")

    # ── 6. Save outputs ───────────────────────────────────────────────
    save_all(panel_z, ic_sum, bt, mtr, OUT)

    tbl = OUT / "tables"
    panel_raw[avail_sigs + ["ticker","filing_date","period"]].to_csv(
        tbl / "signals_raw.csv", index=False)
    if not ic_sum.empty:
        ic_sum.to_csv(tbl / "ic_summary.csv")
    if not bt.empty:
        bt.to_csv(tbl / "backtest.csv")
    pd.Series(mtr).to_csv(tbl / "backtest_metrics.csv", header=False)

    logger.info("=" * 64)
    logger.info("  Complete  |  Outputs: %s/", OUT)
    logger.info("=" * 64)


# ── Synthetic data helpers ────────────────────────────────────────────────────

def _synthetic_mda(ticker: str, year: int, rng: np.random.Generator) -> str:
    """Generate plausible-looking fake MD&A text for testing."""
    pos_words = ["strong", "growth", "achieved", "record", "improved",
                 "expanded", "successful", "efficient", "delivered", "profitable"]
    neg_words = ["declined", "challenging", "adverse", "uncertainty", "risk",
                 "volatility", "pressure", "headwinds", "shortage", "concern"]
    unc_words = ["may", "could", "approximately", "potentially", "expect",
                 "estimate", "believe", "might", "should", "likely"]

    sentiment_bias = rng.uniform(-1, 1)
    n_sentences = rng.integers(50, 120)
    sentences   = []

    for _ in range(n_sentences):
        n_words = rng.integers(8, 25)
        words   = []
        for _ in range(n_words):
            r = rng.uniform()
            if r < 0.15:
                w = rng.choice(pos_words if sentiment_bias > 0 else neg_words)
            elif r < 0.25:
                w = rng.choice(unc_words)
            else:
                w = rng.choice([
                    "the", "company", "our", "year", "revenue", "operating",
                    "management", "market", "business", "financial", "results",
                    "strategy", "customers", "products", "services", "investment",
                    "capital", "assets", "cash", "net", "income", "expenses",
                    "percent", "million", "billion", "fiscal", "quarter",
                    ticker.lower(), str(year),
                ])
            words.append(w)
        sentences.append(" ".join(words) + ".")

    return " ".join(sentences)


def _synthetic_filings(tickers: list, years: int) -> list:
    """Generate synthetic filings panel for offline demo."""
    rng     = np.random.default_rng(42)
    filings = []
    base_yr = 2024 - years

    for ticker in tickers:
        for y in range(base_yr, 2024):
            mda = _synthetic_mda(ticker, y, rng)
            filings.append({
                "ticker":       ticker,
                "cik":          "0000000000",
                "filing_date":  f"{y+1}-02-15",
                "period":       f"{y}-12-31",
                "accession_no": f"0000000000-{y+1}-000000",
                "mda_text":     mda,
                "mda_chars":    len(mda),
            })
    return filings


def _synthetic_prices(tickers: list, start_date) -> pd.DataFrame:
    """Synthetic price series aligned to the panel."""
    rng   = np.random.default_rng(99)
    dates = pd.bdate_range(start=start_date, end="2025-12-31")
    n, k  = len(dates), len(tickers)
    ret   = rng.normal(0.0003, 0.015, (n, k))
    prices = pd.DataFrame(
        100.0 * np.cumprod(1 + ret, axis=0),
        index=dates, columns=tickers,
    )
    return prices


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="SEC EDGAR 10-K NLP Signal Pipeline")
    p.add_argument("--tickers",   nargs="+", default=DEFAULT_TICKERS,
                   help="Ticker list to analyse")
    p.add_argument("--years",     type=int, default=5,
                   help="Number of annual 10-K filings per ticker")
    p.add_argument("--min-words", type=int, default=100,
                   help="Min MD&A word count to include a filing")
    p.add_argument("--offline",   action="store_true",
                   help="Use synthetic data — no internet required")
    p.add_argument("--wrds", action="store_true",
                   help="Use point-in-time CIK links and CRSP total returns")
    p.add_argument("--wrds-profile", choices=["legacy", "annual", "quarterly"],
                   default="legacy")
    main(p.parse_args())
