# SEC EDGAR 10-K NLP Signals

A research pipeline for extracting MD&A text, computing interpretable filing-language features, attaching forward returns, evaluating cross-sectional information coefficients, and testing a long-short composite signal.

The repository now includes the unpacked package and tests, a deterministic offline mode, Windows-safe console output, CI, and explicit result artifacts.

## Verified offline result

`python run_nlp.py --offline` creates 50 synthetic filings for 10 tickers across five filing years. Forty observations have usable forward returns. On that deterministic demonstration panel:

- composite 21-day long-short Sharpe: 0.146
- annualized return: 0.96%
- annualized volatility: 6.57%
- maximum drawdown: -6.66%
- hit rate: 50%
- evaluated filing periods: 4

The strongest exploratory coefficient was 63-day uncertainty IC of -0.285 (t = -2.815, unadjusted p = 0.067), but only four cross-sections were available. This is **not robust evidence of significance** and no multiple-testing correction is claimed.

All committed figures and tables are in [`results/`](results/README.md). They are synthetic software-validation outputs, not findings from actual SEC filings or market prices.

## Run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
python run_nlp.py --offline
```

For an authorized live request:

```bash
python run_nlp.py --tickers AAPL MSFT GOOGL AMZN META --years 5
```

Respect the SEC fair-access policy and identify your requests appropriately.

## Signals

- Loughran-McDonald positive/negative tone
- uncertainty and litigiousness
- modal hedging language
- Fog readability index
- TF-IDF text change between consecutive filings

## Real-data upgrade assessment

**Status: WRDS/CRSP adapter and acceptance-time fields are implemented; live historical results are pending login.**

- Keep SEC accession numbers and acceptance timestamps as the point-in-time event keys; do not use later filing dates when the document became available earlier or later intraday.
- `src/nlp/wrds_data.py` now maps SEC CIKs through primary CRSP/Compustat links and builds wealth indices from `RET` plus `DLRET`. Forward returns begin on the first trading session strictly after the filing date when only daily timestamps are available.
- Replace the compact bundled vocabulary with a versioned full Loughran-McDonald dictionary and preserve the exact dictionary hash in each run manifest.
- Licensed news can serve as a pre-filing information control, novelty benchmark, or competing signal. It must be timestamped and frozen before examining forward returns.
- Options data can support a separate post-filing implied-volatility event study, but it is not required for the equity NLP signal and should not be mixed into the primary specification after outcomes are known.

The EDGAR/yfinance path remains for convenience, while `--wrds` selects the research-grade return adapter. Licensed-news and options controls remain separate extensions. A real-data result must use an untouched holdout, multiple-testing correction, transaction costs, minimum cross-sectional breadth, and provider-compliant artifact storage.

### Credentialed setup

```bash
pip install -r requirements-live.txt
python scripts/check_wrds_access.py
```

The dry run lists candidate legacy and migrated WRDS table profiles without connecting. At the PC, run:

```bash
python scripts/check_wrds_access.py --live
```

Then select the profile reported as available:

```bash
python run_nlp.py --tickers AAPL MSFT GOOGL AMZN META NVDA JPM JNJ XOM KO --years 10 --wrds --wrds-profile legacy
```

Restricted WRDS rows and cached filing text stay outside Git; only aggregate, provider-compliant diagnostics may be published.

## Limitations

- The bundled Loughran-McDonald vocabulary is compact, not the full official dictionary.
- MD&A extraction is heuristic and should be validated filing by filing.
- Annual filing panels have low statistical power.
- Live results depend on point-in-time filing availability and price alignment.
- This is research software, not investment advice.
