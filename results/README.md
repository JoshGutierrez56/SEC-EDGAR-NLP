# Results

Generated with:

```bash
python run_nlp.py --offline
```

The data are deterministic synthetic filing text and prices. They exist to validate the pipeline and charts; they are not SEC or market observations.

- [`tables/signals_raw.csv`](tables/signals_raw.csv): raw text features
- [`tables/ic_summary.csv`](tables/ic_summary.csv): IC statistics at 21- and 63-day horizons
- [`tables/backtest.csv`](tables/backtest.csv): four-period composite spread series
- [`tables/backtest_metrics.csv`](tables/backtest_metrics.csv): headline performance metrics
- [`figures/`](figures/): six generated diagnostics

The composite Sharpe was 0.146 over only four periods. The 63-day uncertainty IC was -0.285 with t = -2.815 and unadjusted p = 0.067. The small sample and multiple signal/horizon comparisons prevent a strong statistical conclusion.
