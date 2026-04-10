# SEC EDGAR NLP Signal
### Loughran-McDonald Sentiment · TF-IDF Text Change · 10-K MD&A → Cross-Sectional Alpha

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![No API Key Required](https://img.shields.io/badge/EDGAR-No%20API%20Key-green)](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)

---

## What This Is

Turns SEC 10-K MD&A sections into cross-sectional equity return signals.

Zero external dependencies beyond `requests` and `beautifulsoup4` — the SEC's
official `data.sec.gov` REST API is fully free with no registration or API key.
The Loughran-McDonald word lists are embedded directly in the code.

This is the type of project Acadian explicitly describes in their job postings:
*"explore new datasets, apply sophisticated statistical techniques, and write
code to develop signals for predicting equity returns."* NLP on 10-K filings is
one of the most well-studied alternative data signals in quantitative equity.

---

## Signals

All computed from the **MD&A section (Item 7)** of annual 10-K filings.

| Signal | Formula | Direction | Reference |
|--------|---------|-----------|-----------|
| **Tone** | (positive − negative) / total_words | − (contrarian) | Tetlock (2007), LM (2011) |
| **Uncertainty** | uncertain_words / total_words | − | Jiang et al. (2019) |
| **Fog Index** | 0.4 × (words/sentence + 100×complex/words) | − | Lo et al. (2017) |
| **Text Change** | 1 − cosine_sim(MD&A_t, MD&A_{t-1}) | − | Li (2008) |
| **Litigiousness** | legal_words / total_words | − | LM (2011) |
| **Modal Hedge** | weak_modal / (weak + strong) | − | LM (2011) |

**Direction** = expected sign of IC vs forward returns (negative = more of this signal → lower returns).

Word lists: Loughran-McDonald (2011) finance-domain dictionaries, embedded in `sentiment.py`.
Full lists (~3,000 words): https://sraf.nd.edu/loughranmcdonald-master-dictionary/

---

## Data Pipeline

```
SEC EDGAR (free, no API key)
data.sec.gov/submissions/{CIK}.json  →  filing history
↓
10-K HTML from EDGAR archives
↓
BeautifulSoup HTML cleaning
↓
Regex MD&A extraction (Item 7 boundaries)
↓
Loughran-McDonald sentiment signals
TF-IDF cosine YoY text change
Gunning Fog readability index
↓
Cross-sectional z-score at each filing date
↓
IC (Spearman) vs forward returns (yfinance)
↓
Long-short backtest: top vs bottom quintile
```

---

## Repository Structure

```
sec-edgar-nlp/
├── run_nlp.py                ← CLI entry point
├── src/nlp/
│   ├── edgar.py              ← EDGAR API fetcher (zero API key)
│   │                            ticker→CIK, filing index, MD&A extraction
│   ├── sentiment.py          ← Loughran-McDonald signals + TF-IDF text change
│   ├── features.py           ← Signal panel construction + z-scoring
│   ├── signal.py             ← IC analysis, composite signal, L/S backtest
│   └── charts.py             ← 6 publication-quality figures
└── tests/
    └── test_nlp.py           ← 21 tests, no internet required
```

---

## Setup & Usage

```bash
pip install -r requirements.txt

# Live run — downloads 10-Ks from EDGAR + returns from yfinance
python run_nlp.py --tickers AAPL MSFT GOOGL AMZN META NVDA JPM JNJ XOM KO

# Offline demo — no internet, no API key (synthetic data)
python run_nlp.py --offline

# Sector-focused universe, 7 years
python run_nlp.py --tickers XOM CVX COP SLB EOG --years 7

# Energy sector deep-dive
python run_nlp.py --tickers XOM CVX COP SLB EOG
```

**Tests (no API keys, no internet):**
```bash
python tests/test_nlp.py    # 21 passed | 0 failed
```

---

## Outputs

```
outputs/
├── figures/
│   ├── fig1_signal_distributions.png   ← histogram of each NLP signal
│   ├── fig2_ic_bar.png                 ← mean IC at 21d and 63d, with significance
│   ├── fig3_ic_time_series.png         ← rolling IC of composite over time
│   ├── fig4_signal_scatter.png         ← signal vs forward return scatter
│   ├── fig5_longshort_backtest.png     ← L/S equity curve + period returns
│   └── fig6_signal_heatmap.png         ← signal values across tickers × years
└── tables/
    ├── signals_raw.csv          ← raw NLP signals per filing
    ├── ic_summary.csv           ← IC mean, t-stat, ICIR, hit rate by signal×horizon
    ├── backtest.csv             ← long-short returns per period
    └── backtest_metrics.csv     ← Sharpe, MDD, hit rate summary
```

---

## IC Results (Offline/Synthetic — directional only)

On synthetic data, **uncertainty** shows the strongest IC at the 63d horizon
(IC = −0.28, t = −2.82, significant at p < 0.10) — consistent with the
academic literature showing that hedged, uncertain management language
predicts underperformance.

On real EDGAR data, expect IC magnitudes of 0.02–0.05 per signal (consistent
with Loughran & McDonald 2011). Composite signal ICIR > 0.30 is considered
commercially viable for an annual-rebalance long/short.

---

## Key Implementation Notes

**Why not VADER or BERT?**
VADER classifies "liability" as mildly negative — it's neutral in finance.
BERT requires a GPU and 400MB download. The Loughran-McDonald lists are
finance-specific, fast, and fully auditable. FinBERT is a natural extension
for production (see `requirements.txt` optional).

**MD&A extraction reliability**
Regex-based Item 7 boundary detection works on ~85% of modern EDGAR filings.
Older filings (pre-2000) and some HTML formats fall back to the full document
first 15,000 characters. For production, use the SEC's inline XBRL tagging
(available from 2019 onwards) which explicitly marks each section.

**Survivorship bias**
The default ticker list reflects current S&P 500 companies. For a production
signal, use point-in-time constituent membership from a data vendor.

---

## References

| Reference | Signal |
|-----------|--------|
| Tetlock (2007) — *Giving Content to Investor Sentiment* | Tone |
| Loughran & McDonald (2011) — *When Is a Liability Not a Liability?* | All word lists |
| Li (2008) — *Annual Report Readability and Earnings Persistence* | Text change, Fog |
| Lo, Ramos & Rogo (2017) — *Readability of 10-K Reports and Stock Returns* | Fog index |
| Jiang et al. (2019) — *Textual Uncertainty and Stock Returns* | Uncertainty |
| Gunning (1952) — *The Fog Index* | Readability metric |
