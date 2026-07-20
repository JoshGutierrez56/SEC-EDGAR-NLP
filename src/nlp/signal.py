"""
signal.py  ·  sec-edgar-nlp
=============================
Information Coefficient (IC) analysis for NLP signals from 10-K filings.

Methodology
-----------
IC_t = Spearman rank correlation between signal score and forward return
       measured at each cross-sectional date t.

We use Spearman (rank-based) rather than Pearson because:
  - Return distributions are fat-tailed
  - Outlier stocks can dominate Pearson IC
  - Spearman is invariant to monotonic transformations of the signal

Key metrics
-----------
IC Mean      — average predictive power across filing dates
IC t-stat    — IC_mean / (IC_std / sqrt(T)) — statistical significance
ICIR         — IC_mean / IC_std — like Sharpe ratio for the signal
Hit Rate     — fraction of periods with positive IC
Decay        — how IC degrades at longer horizons (21d vs 63d)

Long-short backtest
-------------------
At each annual rebalancing, go long top-quintile and short bottom-quintile
of the composite signal. Equally-weighted within each quintile.
10bps one-way transaction cost.

Academic context
----------------
Tetlock (2007): negative media tone predicts negative excess returns (IC ~0.03)
Loughran & McDonald (2011): LM negative tone IC ~0.02–0.04 for 10-K filings
Li (2008): less readable 10-Ks predict lower earnings persistence
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

SIGNAL_COLS = ["tone", "uncertainty", "fog_index", "text_change",
               "litigiousness", "modal_hedge"]


# ── IC computation ────────────────────────────────────────────────────────────

def compute_ic(
    panel:     pd.DataFrame,
    signal:    str,
    ret_col:   str = "fwd_ret_21d",
    date_col:  str = "filing_date",
) -> pd.Series:
    """
    Compute cross-sectional Spearman IC at each filing date.

    Returns
    -------
    pd.Series  — IC per date (may be sparse if few tickers per date)
    """
    ic_dict = {}
    for date, grp in panel.groupby(date_col):
        sub = grp[[signal, ret_col]].dropna()
        if len(sub) < 5:
            continue
        ic, _ = stats.spearmanr(sub[signal], sub[ret_col])
        ic_dict[date] = float(ic)

    return pd.Series(ic_dict, name=f"IC_{signal}")


def ic_summary(
    panel:    pd.DataFrame,
    signals:  Optional[List[str]] = None,
    horizons: List[int] = [21, 63],
) -> pd.DataFrame:
    """
    Full IC summary table: mean, std, t-stat, ICIR, hit rate for each signal × horizon.

    Parameters
    ----------
    panel   : signal panel with fwd_ret_{h}d columns attached
    signals : list of signal column names to evaluate (default: all)
    horizons: forecast horizons in trading days

    Returns
    -------
    pd.DataFrame  — MultiIndex (signal, horizon), cols = IC stats
    """
    if signals is None:
        signals = [c for c in SIGNAL_COLS if c in panel.columns]

    rows = []
    for sig in signals:
        if sig not in panel.columns:
            continue
        for h in horizons:
            ret_col = f"fwd_ret_{h}d"
            if ret_col not in panel.columns:
                continue

            ic_ts = compute_ic(panel, sig, ret_col)
            if len(ic_ts) < 3:
                continue

            n    = len(ic_ts)
            mu   = ic_ts.mean()
            std  = ic_ts.std(ddof=1)
            tstat = mu / (std / np.sqrt(n)) if std > 1e-10 else np.nan
            pval  = 2 * (1 - stats.t.cdf(abs(tstat), df=n-1)) \
                    if not np.isnan(tstat) else np.nan

            rows.append({
                "signal":   sig,
                "horizon":  h,
                "IC_mean":  round(mu, 5),
                "IC_std":   round(std, 5),
                "t_stat":   round(tstat, 3) if not np.isnan(tstat) else np.nan,
                "p_value":  round(pval, 4)  if not np.isnan(pval)  else np.nan,
                "ICIR":     round(mu / std, 3) if std > 1e-10 else np.nan,
                "hit_rate": round((ic_ts > 0).mean(), 3),
                "n_periods": n,
                "significant": pval < 0.10 if not np.isnan(pval) else False,
            })

    if not rows:
        logger.warning("No IC rows computed — panel may have too few observations")
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index(["signal", "horizon"])
    logger.info("\n%s", df[["IC_mean","t_stat","ICIR","hit_rate"]].to_string())
    return df


# ── Composite signal ──────────────────────────────────────────────────────────

def build_composite(
    panel:   pd.DataFrame,
    weights: Optional[Dict[str, float]] = None,
) -> pd.Series:
    """
    Weighted composite of all z-scored NLP signals.

    Default weights (based on empirical IC ordering from the literature):
        tone:          −1  (more positive → weaker returns, contrarian)
        uncertainty:   −2  (more uncertain → worse returns)
        fog_index:     −1  (harder to read → worse returns)
        text_change:   −2  (big rewrite → worse returns)
        litigiousness: −1
        modal_hedge:   −1

    All signals are z-scored within each cross-section before compositing.
    """
    default_weights = {
        "tone":          -1.0,
        "uncertainty":   -2.0,
        "fog_index":     -1.0,
        "text_change":   -2.0,
        "litigiousness": -1.0,
        "modal_hedge":   -1.0,
    }
    w = weights or default_weights
    avail = {k: v for k, v in w.items() if k in panel.columns}
    total_abs = sum(abs(v) for v in avail.values())

    composite = sum(
        panel[sig].fillna(0) * wt / total_abs
        for sig, wt in avail.items()
    )
    return composite.rename("composite")


# ── Long-short backtest ───────────────────────────────────────────────────────

def longshort_backtest(
    panel:      pd.DataFrame,
    signal:     str = "composite",
    ret_col:    str = "fwd_ret_21d",
    date_col:   str = "filing_date",
    top_q:      float = 0.20,   # top quintile = long
    bottom_q:   float = 0.20,   # bottom quintile = short
    tc_bps:     float = 10.0,
) -> pd.DataFrame:
    """
    Annual long-short backtest: long top-quintile, short bottom-quintile.

    Returns
    -------
    pd.DataFrame  — date, long_ret, short_ret, ls_ret (net of 20bps TC)
    """
    tc  = tc_bps / 10_000
    rows = []

    for date, grp in panel.groupby(date_col):
        sub = grp[[signal, ret_col]].dropna()
        if len(sub) < 10:
            continue

        lo_thresh = sub[signal].quantile(bottom_q)
        hi_thresh = sub[signal].quantile(1 - top_q)

        long_ret  = sub.loc[sub[signal] >= hi_thresh, ret_col].mean()
        short_ret = sub.loc[sub[signal] <= lo_thresh, ret_col].mean()
        ls_ret    = long_ret - short_ret - 2 * tc

        rows.append({
            "date":      date,
            "long_ret":  long_ret,
            "short_ret": short_ret,
            "ls_ret":    ls_ret,
            "n_long":    (sub[signal] >= hi_thresh).sum(),
            "n_short":   (sub[signal] <= lo_thresh).sum(),
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index("date").sort_index()
    df["cum_ls"] = (1 + df["ls_ret"]).cumprod()
    return df


def backtest_metrics(bt: pd.DataFrame, periods_per_year: float = 1.0) -> Dict:
    """
    Summary metrics for the long-short backtest.
    periods_per_year=1 for annual rebalancing (one 10-K per year).
    """
    r = bt["ls_ret"].dropna()
    if len(r) < 2:
        return {}

    mean_ann  = r.mean() * periods_per_year
    std_ann   = r.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe    = mean_ann / std_ann if std_ann > 0 else np.nan
    nav       = (1 + r).cumprod()
    peak      = nav.expanding().max()
    mdd       = float((nav / peak - 1).min())

    return {
        "Ann. Return":  round(mean_ann, 4),
        "Ann. Vol":     round(std_ann, 4),
        "Sharpe":       round(sharpe, 3),
        "Max Drawdown": round(mdd, 4),
        "Hit Rate":     round((r > 0).mean(), 3),
        "N Periods":    len(r),
    }
