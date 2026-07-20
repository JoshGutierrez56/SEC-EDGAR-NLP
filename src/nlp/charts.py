"""
charts.py  ·  sec-edgar-nlp
=============================
Figures
1.  Signal distributions — histograms of each NLP signal across all filings
2.  IC bar chart — mean IC per signal at 21d and 63d horizons
3.  IC time series — rolling IC of the composite signal over time
4.  IC decay — IC vs forecast horizon for top signals
5.  Scatter — signal vs forward return (one panel per signal)
6.  Long-short cumulative return — backtest equity curve
7.  MD&A heatmap — signal values across tickers and years
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SIGNAL_LABELS = {
    "tone":          "Tone\n(positive−neg/total)",
    "uncertainty":   "Uncertainty\n(uncertain words %)",
    "fog_index":     "Fog Index\n(readability)",
    "text_change":   "Text Change\n(1−cosine sim YoY)",
    "litigiousness": "Litigiousness\n(legal words %)",
    "modal_hedge":   "Modal Hedge\n(weak/all modals)",
}
SIGNAL_COLORS = {
    "tone":          "#2166ac",
    "uncertainty":   "#d6604d",
    "fog_index":     "#4dac26",
    "text_change":   "#762a83",
    "litigiousness": "#a6761d",
    "modal_hedge":   "#1a9641",
    "composite":     "#1a1a2e",
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False,    "axes.spines.right": False,
    "font.size": 10,             "axes.titlesize": 12,
    "axes.titleweight": "bold",  "figure.dpi": 130,
})


def _save(fig, out: Path, name: str) -> None:
    p = out / name
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Saved %s", p)


def fig1_signal_distributions(panel: pd.DataFrame, out: Path) -> None:
    signals = [c for c in SIGNAL_LABELS if c in panel.columns]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes_flat = axes.flatten()

    for ax, sig in zip(axes_flat, signals):
        vals = panel[sig].dropna()
        color = SIGNAL_COLORS.get(sig, "#888")
        ax.hist(vals, bins=40, color=color, alpha=0.8, edgecolor="white")
        ax.axvline(vals.mean(), color="black", lw=1.5, ls="--", label=f"μ={vals.mean():.3f}")
        ax.set_title(SIGNAL_LABELS.get(sig, sig), fontweight="bold")
        ax.set_xlabel("Signal Value")
        ax.set_ylabel("Count")
        ax.legend(frameon=False, fontsize=8)

    for ax in axes_flat[len(signals):]:
        ax.set_visible(False)

    fig.suptitle("Figure 1: NLP Signal Distributions Across All 10-K Filings\n"
                 "Loughran-McDonald word lists + Gunning Fog + TF-IDF cosine change",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out, "fig1_signal_distributions.png")


def fig2_ic_bar(ic_summary: pd.DataFrame, out: Path) -> None:
    if ic_summary.empty:
        return
    signals  = ic_summary.index.get_level_values("signal").unique().tolist()
    horizons = ic_summary.index.get_level_values("horizon").unique().tolist()

    fig, ax = plt.subplots(figsize=(13, 5))
    x  = np.arange(len(signals))
    bw = 0.35 / max(len(horizons), 1)

    for i, h in enumerate(horizons):
        sub = ic_summary.xs(h, level="horizon")["IC_mean"].reindex(signals).fillna(0)
        sig_markers = ic_summary.xs(h, level="horizon")["significant"].reindex(signals).fillna(False)
        bars = ax.bar(x + i * bw - bw * (len(horizons)-1)/2,
                      sub.values, bw * 0.9,
                      color="#2166ac" if i == 0 else "#d6604d",
                      alpha=0.85, label=f"{h}d horizon")
        for bar, is_sig in zip(bars, sig_markers):
            if is_sig:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.001 * np.sign(bar.get_height()),
                        "★", ha="center", fontsize=9, color="black")

    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([SIGNAL_LABELS.get(s, s).split("\n")[0] for s in signals], rotation=15)
    ax.set_ylabel("Mean IC (Spearman)")
    ax.set_title("Figure 2: Mean IC by Signal and Horizon\n"
                 "★ = significant at p<0.10  |  Expected direction: negative for all signals",
                 pad=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    _save(fig, out, "fig2_ic_bar.png")


def fig3_ic_time_series(panel: pd.DataFrame, out: Path) -> None:
    from nlp.signal import compute_ic
    if "composite" not in panel.columns or "fwd_ret_21d" not in panel.columns:
        return

    ic_ts = compute_ic(panel, "composite", "fwd_ret_21d")
    if len(ic_ts) < 3:
        return

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    ax = axes[0]
    colors = ["#276749" if v > 0 else "#c1121f" for v in ic_ts.values]
    ax.bar(range(len(ic_ts)), ic_ts.values, color=colors, alpha=0.75, width=0.7)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("IC per Filing Date")
    ax.set_title("Figure 3a: Composite NLP Signal — IC per Period", fontweight="bold")
    ax.set_xticks(range(len(ic_ts)))
    ax.set_xticklabels([str(d.year) for d in ic_ts.index], rotation=45, fontsize=8)

    ax2 = axes[1]
    cumIC = ic_ts.expanding().mean()
    ax2.plot(range(len(cumIC)), cumIC.values, color="#2166ac", lw=2.5, label="Expanding mean IC")
    ax2.fill_between(range(len(cumIC)), 0, cumIC.values,
                     where=cumIC > 0, alpha=0.2, color="#276749")
    ax2.fill_between(range(len(cumIC)), 0, cumIC.values,
                     where=cumIC < 0, alpha=0.2, color="#c1121f")
    ax2.axhline(0, color="black", lw=0.7)
    ax2.set_ylabel("Cumulative Mean IC")
    ax2.set_title("Figure 3b: Expanding Mean IC", fontweight="bold")
    ax2.legend(frameon=False, fontsize=9)
    ax2.set_xticks(range(len(ic_ts)))
    ax2.set_xticklabels([str(d.year) for d in ic_ts.index], rotation=45, fontsize=8)

    fig.suptitle("Figure 3: Composite NLP Signal IC Over Time", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out, "fig3_ic_time_series.png")


def fig4_signal_scatter(panel: pd.DataFrame, out: Path, ret_col: str = "fwd_ret_21d") -> None:
    signals = [c for c in SIGNAL_LABELS if c in panel.columns and ret_col in panel.columns]
    if not signals:
        return

    ncols = 3
    nrows = int(np.ceil(len(signals) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
    axes_flat = axes.flatten() if nrows > 1 else [axes] if ncols == 1 else axes.flatten()

    for ax, sig in zip(axes_flat, signals):
        sub = panel[[sig, ret_col]].dropna()
        if len(sub) < 5:
            ax.set_visible(False)
            continue
        color = SIGNAL_COLORS.get(sig, "#888")
        ax.scatter(sub[sig], sub[ret_col] * 100, alpha=0.4, s=15,
                   color=color, edgecolors="none")

        # Regression line
        try:
            m, b, r, *_ = __import__("scipy.stats", fromlist=["linregress"]).linregress(
                sub[sig], sub[ret_col])
            xr = np.linspace(sub[sig].min(), sub[sig].max(), 100)
            ax.plot(xr, (m * xr + b) * 100, color="black", lw=1.5,
                    label=f"β={m:.4f}  r={r:.3f}")
        except ValueError:
            pass

        ax.axhline(0, color="black", lw=0.5)
        ax.set_xlabel(SIGNAL_LABELS.get(sig, sig).split("\n")[0])
        ax.set_ylabel(f"Fwd {ret_col.split('_')[-1]} Return (%)")
        ax.set_title(SIGNAL_LABELS.get(sig, sig).split("\n")[0], fontweight="bold")
        ax.legend(frameon=False, fontsize=8)

    for ax in axes_flat[len(signals):]:
        ax.set_visible(False)

    fig.suptitle(f"Figure 4: Signal vs Forward Return Scatter\n"
                 f"Horizon: {ret_col.replace('fwd_ret_', '').replace('d', ' trading days')}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out, "fig4_signal_scatter.png")


def fig5_longshort(bt: pd.DataFrame, metrics: Dict, out: Path) -> None:
    if bt.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    ax = axes[0]
    ax.plot(range(len(bt)), bt["cum_ls"].values, color="#1a1a2e", lw=2.5,
            label="Long-Short Portfolio")
    ax.axhline(1, color="black", lw=0.7, ls="--")
    ax.fill_between(range(len(bt)), 1, bt["cum_ls"].values,
                    where=bt["cum_ls"] >= 1, alpha=0.2, color="#276749")
    ax.fill_between(range(len(bt)), 1, bt["cum_ls"].values,
                    where=bt["cum_ls"] < 1, alpha=0.2, color="#c1121f")
    ax.set_ylabel("Growth of $1")
    title = (f"Long-Short NLP Signal Portfolio\n"
             f"Sharpe={metrics.get('Sharpe','N/A')} | "
             f"Ann.Ret={metrics.get('Ann. Return','N/A'):.1%} | "
             f"MDD={metrics.get('Max Drawdown','N/A'):.1%}")
    ax.set_title(title, fontweight="bold")
    ax.legend(frameon=False, fontsize=9)

    ax2 = axes[1]
    colors = ["#276749" if v > 0 else "#c1121f" for v in bt["ls_ret"].values]
    ax2.bar(range(len(bt)), bt["ls_ret"].values * 100, color=colors, alpha=0.8, width=0.7)
    ax2.axhline(0, color="black", lw=0.7)
    ax2.set_ylabel("Period Return (%)")
    ax2.set_title("Period Returns (Long − Short)", fontweight="bold")
    if not bt.empty:
        ax2.set_xticks(range(len(bt)))
        ax2.set_xticklabels([str(d.year) for d in bt.index], rotation=45, fontsize=8)

    fig.suptitle("Figure 5: Long-Short NLP Backtest\n"
                 "Top quintile long, bottom quintile short | 10bps one-way TC",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out, "fig5_longshort_backtest.png")


def fig6_signal_heatmap(panel: pd.DataFrame, out: Path) -> None:
    signals = [c for c in ["tone", "uncertainty", "fog_index", "text_change"]
               if c in panel.columns]
    if not signals or "filing_date" not in panel.columns:
        return

    df = panel.copy()
    df["year"] = pd.to_datetime(df["filing_date"]).dt.year

    # Pivot: mean signal per ticker per year
    n_tickers = df["ticker"].nunique()
    if n_tickers < 2:
        return

    fig, axes = plt.subplots(1, len(signals), figsize=(5 * len(signals), max(6, n_tickers * 0.5 + 2)))
    if len(signals) == 1:
        axes = [axes]

    for ax, sig in zip(axes, signals):
        pivot = df.pivot_table(index="ticker", columns="year", values=sig, aggfunc="mean")
        vals  = pivot.values
        if vals.size == 0:
            continue
        im = ax.imshow(vals, cmap="RdBu", aspect="auto",
                       vmin=np.nanpercentile(vals, 5),
                       vmax=np.nanpercentile(vals, 95))
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns.astype(int), rotation=45, fontsize=8)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=7)
        ax.set_title(SIGNAL_LABELS.get(sig, sig).split("\n")[0], fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Figure 6: NLP Signal Heatmap — Tickers × Years\n"
                 "Red = high signal | Blue = low signal",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out, "fig6_signal_heatmap.png")


def save_all(panel, ic_summary, bt, metrics, out_dir):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig1_signal_distributions(panel, fig_dir)
    fig2_ic_bar(ic_summary, fig_dir)
    fig3_ic_time_series(panel, fig_dir)
    fig4_signal_scatter(panel, fig_dir)
    fig5_longshort(bt, metrics, fig_dir)
    fig6_signal_heatmap(panel, fig_dir)
    logger.info("All figures saved to %s", fig_dir)
