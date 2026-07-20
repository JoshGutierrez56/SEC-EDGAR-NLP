"""
tests/test_nlp.py
=================
Unit tests for the SEC EDGAR NLP pipeline.
No internet, no API keys — all synthetic data.
"""
import sys
sys.path.insert(0, "src")

import numpy as np
import pandas as pd
from nlp.sentiment import (
    compute_lm_signals, TFIDFCorpus,
    LM_NEGATIVE, LM_POSITIVE, LM_UNCERTAIN,
    _tokenise, _sentence_count, _syllable_count,
)
from nlp.features import build_signal_panel, cross_section_zscore, attach_forward_returns
from nlp.signal   import compute_ic, ic_summary, build_composite, longshort_backtest


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_positive_text():
    return ("The company achieved record growth and strong profits. "
            "We delivered excellent results and expanded successfully. "
            "Our innovation leadership creates sustainable competitive advantage. "
            "Revenue improved significantly driven by efficient operations. ") * 5


def _make_negative_text():
    return ("The company experienced significant losses and adverse conditions. "
            "Risk factors include volatility uncertainty and regulatory violations. "
            "We suspended operations due to insufficient capital and bankruptcy concerns. "
            "Weakness in demand resulted in declining revenue and impairment charges. ") * 5


def _make_uncertain_text():
    return ("The company may achieve growth if market conditions improve. "
            "We believe revenue could approximately reach targets potentially. "
            "Results might vary depending on whether demand recovers. "
            "Management estimates costs will likely be impacted. ") * 5


def _make_filings(n_tickers=4, n_years=3):
    rng = np.random.default_rng(42)
    tickers = [f"T{i}" for i in range(n_tickers)]
    filings = []
    for ticker in tickers:
        for yr in range(2020, 2020 + n_years):
            words = " ".join(rng.choice(
                list(LM_NEGATIVE)[:20] + list(LM_POSITIVE)[:20] +
                ["the","company","revenue","year","market","business"] * 10,
                size=300
            ).tolist())
            filings.append({
                "ticker":       ticker,
                "filing_date":  f"{yr+1}-02-01",
                "period":       f"{yr}-12-31",
                "mda_text":     words,
                "mda_chars":    len(words),
            })
    return filings


def _make_panel(n_tickers=4, n_years=3):
    filings = _make_filings(n_tickers, n_years)
    return build_signal_panel(filings, min_word_count=50)


# ── Tokenisation ─────────────────────────────────────────────────────────────

def test_tokenise_lowercase():
    tokens = _tokenise("Hello WORLD")
    assert all(t == t.lower() for t in tokens)


def test_tokenise_strips_punctuation():
    tokens = _tokenise("revenue: $1.2M!")
    assert all(c.isalpha() or c == " " for t in tokens for c in t)


def test_sentence_count_basic():
    text = "This is a sentence. This is another. And a third one!"
    assert _sentence_count(text) == 3


def test_syllable_count_simple():
    assert _syllable_count("cat") == 1
    assert _syllable_count("business") >= 2
    assert _syllable_count("approximately") >= 4


# ── LM signal computation ─────────────────────────────────────────────────────

def test_positive_text_has_positive_tone():
    sigs = compute_lm_signals(_make_positive_text())
    assert sigs["tone"] > 0, f"Expected positive tone, got {sigs['tone']:.4f}"


def test_negative_text_has_negative_tone():
    sigs = compute_lm_signals(_make_negative_text())
    assert sigs["tone"] < 0, f"Expected negative tone, got {sigs['tone']:.4f}"


def test_uncertain_text_has_high_uncertainty():
    sigs_unc  = compute_lm_signals(_make_uncertain_text())
    sigs_pos  = compute_lm_signals(_make_positive_text())
    assert sigs_unc["uncertainty"] > sigs_pos["uncertainty"]


def test_all_signals_present():
    sigs = compute_lm_signals(_make_positive_text())
    for key in ["tone", "uncertainty", "fog_index", "modal_hedge",
                "litigiousness", "word_count", "avg_sentence_len"]:
        assert key in sigs, f"Missing signal: {key}"


def test_word_count_positive():
    sigs = compute_lm_signals(_make_positive_text())
    assert sigs["word_count"] > 0


def test_fog_index_positive():
    sigs = compute_lm_signals(_make_positive_text())
    assert sigs["fog_index"] > 0


# ── TF-IDF and text change ────────────────────────────────────────────────────

def test_tfidf_identical_text_zero_change():
    text   = _make_positive_text()
    corpus = TFIDFCorpus().fit([text, text])
    change = corpus.text_change(text, text)
    assert change < 0.01, f"Identical texts should have ~0 change, got {change:.4f}"


def test_tfidf_different_text_large_change():
    t1     = _make_positive_text()
    t2     = _make_negative_text()
    corpus = TFIDFCorpus().fit([t1, t2])
    change = corpus.text_change(t1, t2)
    assert change > 0.1, f"Different texts should have large change, got {change:.4f}"


def test_tfidf_change_bounded():
    t1, t2 = _make_positive_text(), _make_uncertain_text()
    corpus = TFIDFCorpus().fit([t1, t2])
    change = corpus.text_change(t1, t2)
    assert 0.0 <= change <= 1.0


def test_tfidf_vectors_unit_norm():
    text   = _make_positive_text()
    corpus = TFIDFCorpus().fit([text])
    vec    = corpus.transform(text)
    norm   = np.linalg.norm(vec)
    np.testing.assert_allclose(norm, 1.0, atol=1e-6)


# ── Feature pipeline ─────────────────────────────────────────────────────────

def test_build_signal_panel_returns_dataframe():
    panel = _make_panel()
    assert isinstance(panel, pd.DataFrame)
    assert len(panel) > 0


def test_signal_panel_has_required_columns():
    panel = _make_panel()
    for col in ["ticker", "filing_date", "tone", "uncertainty", "fog_index"]:
        assert col in panel.columns, f"Missing column: {col}"


def test_cross_section_zscore_zero_mean():
    panel  = _make_panel()
    zscored = cross_section_zscore(panel)
    for date, grp in zscored.groupby("filing_date"):
        for col in ["tone", "uncertainty"]:
            if col in grp.columns and grp[col].notna().sum() > 2:
                mean = grp[col].dropna().mean()
                assert abs(mean) < 1e-6, f"{col} at {date} mean={mean:.6f} ≠ 0"


def test_attach_forward_returns():
    panel  = _make_panel(n_tickers=3, n_years=3)
    tickers = panel["ticker"].unique().tolist()
    dates  = pd.bdate_range("2019-01-01", "2025-01-01")
    prices = pd.DataFrame(
        100.0 + np.cumsum(np.random.randn(len(dates), len(tickers)), axis=0),
        index=dates, columns=tickers,
    )
    result = attach_forward_returns(panel, prices, horizons=[21])
    assert "fwd_ret_21d" in result.columns


# ── IC and signal tests ───────────────────────────────────────────────────────

def test_compute_ic_returns_series():
    panel = _make_panel()
    # Add dummy returns
    np.random.seed(0)
    panel["fwd_ret_21d"] = np.random.randn(len(panel)) * 0.05
    ic_ts = compute_ic(panel, "tone", "fwd_ret_21d")
    assert isinstance(ic_ts, pd.Series)


def test_composite_signal_in_expected_range():
    panel = _make_panel()
    panel_z = cross_section_zscore(panel)
    comp = build_composite(panel_z)
    assert comp.notna().sum() > 0
    assert (comp.abs() < 10).all(), "Composite z-scores should be bounded"


def test_longshort_backtest_returns_dataframe():
    panel = _make_panel()
    panel_z = cross_section_zscore(panel)
    panel_z["composite"] = build_composite(panel_z)
    np.random.seed(1)
    panel_z["fwd_ret_21d"] = np.random.randn(len(panel_z)) * 0.05
    bt = longshort_backtest(panel_z, signal="composite", ret_col="fwd_ret_21d")
    assert isinstance(bt, pd.DataFrame)


if __name__ == "__main__":
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ✅  {name}")
            passed += 1
        except Exception as e:
            print(f"  ❌  {name}  →  {e}")
            failed += 1
    print(f"\n  {passed} passed | {failed} failed")
