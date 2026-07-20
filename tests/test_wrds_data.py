import pandas as pd
import pytest

from nlp.wrds_data import SECWRDSRequest, build_query, price_index


def test_wrds_query_is_bounded_and_uses_point_in_time_links():
    request = SECWRDSRequest.create({"0000320193": "AAPL"}, "2020-01-01", "2021-01-01")
    query = build_query(request)
    assert "ccmxpf_linktable" in query
    assert "linkprim = 'P'" in query
    assert "daily.dlret" in query
    assert "2020-01-01" in query and "2021-01-01" in query


def test_wrds_query_rejects_untrusted_ticker():
    with pytest.raises(ValueError):
        SECWRDSRequest.create({"0000320193": "AAPL'); DROP TABLE X;--"}, "2020-01-01", "2021-01-01")


def test_price_index_combines_delisting_return():
    request = SECWRDSRequest.create({"0000320193": "AAPL"}, "2020-01-01", "2021-01-01")
    rows = pd.DataFrame({
        "cik": ["0000320193", "0000320193"],
        "date": ["2020-01-02", "2020-01-03"],
        "ret": [0.10, 0.0],
        "dlret": [None, -0.50],
    })
    prices = price_index(rows, request)
    assert prices.iloc[0, 0] == pytest.approx(110.0)
    assert prices.iloc[1, 0] == pytest.approx(55.0)
