"""
features.py  ·  sec-edgar-nlp
================================
Signal construction pipeline: raw MD&A text → cross-sectional panel of NLP signals.

Four primary signals
--------------------
1. tone          — (positive − negative) / total_words  [Tetlock 2007, LM 2011]
   Higher tone → management is optimistic → slightly positive IC historically

2. uncertainty   — uncertain_words / total_words  [LM 2011]
   Higher uncertainty → management hedging → negative IC (Jiang et al. 2019)

3. text_change   — 1 − cosine_similarity(MD&A_t, MD&A_{t-1})  [Li 2008]
   Large rewrite → management is hiding something → negative IC

4. fog_index     — Gunning Fog readability  [Lo et al. 2017]
   Harder to read → more complex disclosures → negative IC

All signals are cross-sectionally z-scored at each filing date before
testing against forward returns. This removes market-wide level shifts
(e.g. all firms get more negative in a recession) and isolates the
within-date relative signal — the only component that generates
investable alpha in a long/short equity strategy.

Reference taxonomy
------------------
Tetlock (2007)           — media pessimism predicts returns
Loughran & McDonald (2011) — LM word lists for 10-K filings
Li (2008)               — annual report readability and earnings persistence
Lo, Ramos & Rogo (2017) — readability and earnings quality
Jiang et al. (2019)     — textual uncertainty and stock returns
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from nlp.sentiment import compute_lm_signals, TFIDFCorpus

logger = logging.getLogger(__name__)

SIGNAL_COLS = ["tone", "uncertainty", "fog_index", "text_change",
               "litigiousness", "modal_hedge", "avg_sentence_len", "word_count"]


def build_signal_panel(
    filings: List[Dict],
    min_word_count: int = 100,
) -> pd.DataFrame:
    """
    Convert a list of filing dicts (with mda_text) into a cross-sectional
    signal panel.

    Parameters
    ----------
    filings       : list of dicts with keys: ticker, filing_date, period, mda_text
    min_word_count: drop filings whose MD&A has fewer than this many words

    Returns
    -------
    pd.DataFrame  — rows = (ticker, filing_date), cols = SIGNAL_COLS
    """
    if not filings:
        logger.warning("Empty filings list — returning empty panel")
        return pd.DataFrame()

    # ── Compute per-filing LM signals ─────────────────────────────────
    rows = []
    for f in filings:
        text = f.get("mda_text", "")
        if not text:
            continue
        sigs = compute_lm_signals(text)
        if sigs["word_count"] < min_word_count:
            logger.debug("Skipping %s %s — only %d words",
                         f.get("ticker"), f.get("period"), sigs["word_count"])
            continue
        row = {
            "ticker":       f["ticker"],
            "filing_date":  pd.to_datetime(f["filing_date"]),
            "period":       f.get("period", ""),
            "cik":          str(f.get("cik", "")).zfill(10),
            "acceptance_datetime": pd.to_datetime(
                f.get("acceptance_datetime"), errors="coerce", utc=True
            ),
            "mda_chars":    f.get("mda_chars", len(text)),
            **sigs,
        }
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df = df.sort_values(["ticker", "filing_date"]).reset_index(drop=True)

    # ── YoY text change (cosine) ──────────────────────────────────────
    df["text_change"] = np.nan
    ticker_groups = df.groupby("ticker")

    # Build TF-IDF corpus per ticker (fit on all docs, then compare consecutive)
    for ticker, group in ticker_groups:
        idx   = group.index.tolist()
        texts = [filings[i]["mda_text"]
                 for i in range(len(filings))
                 if filings[i].get("ticker") == ticker
                 and "mda_text" in filings[i]]

        if len(texts) < 2:
            continue

        corpus = TFIDFCorpus().fit(texts)
        vecs   = [corpus.transform(t) for t in texts]

        for j in range(1, len(idx)):
            change = 1.0 - float(np.dot(vecs[j], vecs[j-1]))
            df.loc[idx[j], "text_change"] = change

    logger.info("Signal panel: %d observations | %d tickers | %d signals",
                len(df), df["ticker"].nunique(), len(SIGNAL_COLS))
    return df


def cross_section_zscore(
    panel: pd.DataFrame,
    date_col: str = "filing_date",
    winsorise_pct: float = 0.025,
) -> pd.DataFrame:
    """
    Cross-sectionally z-score all signals at each filing date.
    Winsorise at [2.5%, 97.5%] before z-scoring.

    This is the standard quant pre-processing step that makes each signal
    a zero-mean, unit-variance cross-sectional score interpretable as
    "how many standard deviations above/below the cross-sectional mean."
    """
    result = panel.copy()
    signal_cols = [c for c in SIGNAL_COLS if c in panel.columns and c != "word_count"]

    for date, grp in panel.groupby(date_col):
        for col in signal_cols:
            s = grp[col].dropna()
            if len(s) < 3:
                continue
            lo, hi = s.quantile(winsorise_pct), s.quantile(1 - winsorise_pct)
            clipped = s.clip(lo, hi)
            mu, sd  = clipped.mean(), clipped.std(ddof=1)
            if sd > 1e-10:
                result.loc[grp.index, col] = (clipped - mu) / sd
            else:
                result.loc[grp.index, col] = 0.0

    return result


def attach_forward_returns(
    panel:     pd.DataFrame,
    prices:    pd.DataFrame,
    horizons:  List[int] = [21, 63],
) -> pd.DataFrame:
    """
    Attach forward return columns to the signal panel.

    For each filing date + ticker, look up the stock price on the filing
    date and h trading days later, compute the simple return.

    Parameters
    ----------
    panel    : signal panel with ticker and filing_date columns
    prices   : wide DataFrame of adjusted close prices (index=dates, cols=tickers)
    horizons : list of forward horizons in trading days

    Returns
    -------
    panel with additional columns: fwd_ret_{h}d for each h in horizons
    """
    result = panel.copy()
    for h in horizons:
        result[f"fwd_ret_{h}d"] = np.nan

    for _, row in panel.iterrows():
        ticker = row["ticker"]
        date   = row["filing_date"]
        if ticker not in prices.columns:
            continue

        normalized_index = pd.DatetimeIndex(prices.index).tz_localize(None)
        release_date = pd.Timestamp(date).tz_localize(None).normalize()
        t0 = int(normalized_index.searchsorted(release_date, side="right"))
        if t0 >= len(prices):
            continue

        for h in horizons:
            t1 = t0 + h
            if t1 >= len(prices):
                continue
            p0 = prices[ticker].iloc[t0]
            p1 = prices[ticker].iloc[t1]
            if pd.notna(p0) and pd.notna(p1) and p0 > 0:
                result.at[_, f"fwd_ret_{h}d"] = p1 / p0 - 1

    n_with_ret = result[f"fwd_ret_{horizons[0]}d"].notna().sum()
    logger.info("Attached forward returns: %d/%d rows have %dd return",
                n_with_ret, len(result), horizons[0])
    return result
