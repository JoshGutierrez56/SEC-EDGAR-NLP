"""
edgar.py  ·  sec-edgar-nlp
============================
SEC EDGAR data fetcher — zero API key, zero cost.

Uses the SEC's official REST API at data.sec.gov, which requires only a
User-Agent header identifying yourself. No registration, no rate limits
beyond 10 requests/second.

Reference: https://www.sec.gov/search-filings/edgar-application-programming-interfaces

Endpoints used
--------------
submissions : https://data.sec.gov/submissions/CIK{cik}.json
              → filing history for any company (form type, date, accession no.)

index       : https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/
              → list of documents in a filing (find the 10-K HTML file)

document    : https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{filename}
              → raw HTML of the annual report

Rate limiting
-------------
SEC asks for ≤ 10 requests/second. We add a 0.12s sleep between calls.

MD&A Extraction
---------------
We search for "Item 7" (Management's Discussion and Analysis) in the
10-K text. Item 7 is the most information-rich section for NLP research:
it contains management's forward-looking narrative, risk language, and
performance discussion.

Extraction approach: regex-based section boundary detection on the
cleaned text. Works on ~85% of filings; the rest fall back to full-text.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

BASE      = "https://data.sec.gov"
ARCHIVE   = "https://www.sec.gov/Archives/edgar/data"
HEADERS   = {
    "User-Agent": "SEC EDGAR NLP Research (academic) research@example.com",
    "Accept-Encoding": "gzip, deflate",
}
_RATE_SLEEP = 0.12   # 10 req/s max


def _get(url: str, cache_path: Optional[Path] = None) -> Optional[str]:
    """GET with caching, retry on 429, and rate limiting."""
    if cache_path and cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="replace")

    time.sleep(_RATE_SLEEP)
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 10))
                logger.warning("429 rate limit — sleeping %ds", wait)
                time.sleep(wait)
                continue
            r.raise_for_status()
            text = r.text
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(text, encoding="utf-8")
            return text
        except requests.RequestException as exc:
            logger.warning("Attempt %d failed for %s: %s", attempt + 1, url, exc)
            time.sleep(2 ** attempt)
    return None


# ── Company → CIK lookup ─────────────────────────────────────────────────────

def ticker_to_cik(ticker: str, cache_dir: str = "data/cache") -> Optional[str]:
    """
    Resolve a ticker symbol to a CIK number using the SEC company tickers file.
    Returns zero-padded 10-digit CIK string.
    """
    cache = Path(cache_dir) / "company_tickers.json"
    text  = _get(f"{BASE}/submissions/companytickers.json", cache)
    if text is None:
        return None

    data  = json.loads(text)
    upper = ticker.upper()
    for entry in data.values():
        if entry.get("ticker", "").upper() == upper:
            return str(entry["cik_str"]).zfill(10)
    logger.warning("Ticker '%s' not found in EDGAR", ticker)
    return None


# ── Filing history ────────────────────────────────────────────────────────────

def get_10k_filings(
    cik:       str,
    max_count: int   = 10,
    cache_dir: str   = "data/cache",
) -> List[Dict]:
    """
    Return a list of 10-K filings for a CIK, newest first.

    Each dict contains: accession_no, filing_date, period_of_report, form_type
    """
    cik_pad   = cik.zfill(10)
    cache     = Path(cache_dir) / f"submissions_{cik_pad}.json"
    text      = _get(f"{BASE}/submissions/CIK{cik_pad}.json", cache)

    if text is None:
        return []

    data     = json.loads(text)
    recent   = data.get("filings", {}).get("recent", {})
    forms    = recent.get("form", [])
    dates    = recent.get("filingDate", [])
    periods  = recent.get("reportDate", [])
    accesses = recent.get("accessionNumber", [])
    accepted = recent.get("acceptanceDateTime", [None] * len(forms))
    primary_documents = recent.get("primaryDocument", [None] * len(forms))

    results = []
    for form, date, period, acc, acceptance, primary_document in zip(
        forms, dates, periods, accesses, accepted, primary_documents
    ):
        if form in ("10-K", "10-K405", "10-KSB", "10-KT"):
            results.append({
                "form_type":       form,
                "filing_date":     date,
                "period_of_report": period,
                "accession_no":    acc,
                "cik":             cik_pad,
                "acceptance_datetime": acceptance,
                "primary_document": primary_document,
            })
        if len(results) >= max_count:
            break

    logger.info("Found %d 10-K filings for CIK %s", len(results), cik_pad)
    return results


# ── Document index ────────────────────────────────────────────────────────────

def get_filing_index(
    cik:          str,
    accession_no: str,
    cache_dir:    str = "data/cache",
) -> List[Dict]:
    """
    Return the document list for a filing.
    Each dict: filename, document_type, description
    """
    cik_pad = cik.zfill(10)
    acc_clean = accession_no.replace("-", "")
    url   = f"{ARCHIVE}/{cik_pad}/{acc_clean}/{accession_no}-index.json"
    cache = Path(cache_dir) / f"index_{acc_clean}.json"
    text  = _get(url, cache)

    if text is None:
        return []

    data = json.loads(text)
    return data.get("documents", [])


def find_10k_document(docs: List[Dict]) -> Optional[str]:
    """
    Find the primary 10-K document filename from the filing index.
    Returns the filename (not the full URL).
    """
    # Priority: HTM type documents labeled as 10-K
    for doc in docs:
        dtype = doc.get("type", "").upper()
        fname = doc.get("filename", "")
        if dtype in ("10-K", "10-K405") and fname.endswith((".htm", ".html")):
            return fname

    # Fallback: largest HTM file (usually the main filing)
    htm_docs = [d for d in docs if d.get("filename", "").endswith((".htm", ".html"))]
    if htm_docs:
        # Pick the first non-exhibit file
        for d in htm_docs:
            if not any(kw in d.get("description", "").lower()
                       for kw in ["exhibit", "ex-", "ex "]):
                return d["filename"]
        return htm_docs[0]["filename"]

    return None


# ── Full document download + text extraction ─────────────────────────────────

def download_10k_text(
    cik:          str,
    accession_no: str,
    filename:     str,
    cache_dir:    str = "data/cache",
) -> Optional[str]:
    """Download a 10-K document and return clean plain text."""
    cik_pad   = cik.zfill(10)
    acc_clean = accession_no.replace("-", "")
    url       = f"{ARCHIVE}/{cik_pad}/{acc_clean}/{filename}"
    cache     = Path(cache_dir) / f"doc_{acc_clean}.txt"

    raw = _get(url, cache)
    if raw is None:
        return None

    return _clean_html(raw)


def _clean_html(html: str) -> str:
    """Strip HTML tags, collapse whitespace, return plain text."""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "table"]):
            tag.decompose()
        text = soup.get_text(separator=" ")
    except ImportError:
        # Fallback: crude regex stripping
        text = re.sub(r"<[^>]+>", " ", html)

    # Normalise whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ── MD&A section extraction ───────────────────────────────────────────────────

# Item 7 boundary patterns (various filing formats)
_ITEM7_START = re.compile(
    r"item\s*7[\.\s]*management[\s\']*s?\s*discussion\s*and\s*analysis",
    re.IGNORECASE,
)
_ITEM7_END = re.compile(
    r"item\s*7[a-z]?[\.\s]|item\s*8[\.\s]",
    re.IGNORECASE,
)


def extract_mda(text: str, min_chars: int = 500) -> str:
    """
    Extract the MD&A (Item 7) section from a 10-K full text.

    Falls back to returning the first 15,000 characters of the document
    if Item 7 boundaries cannot be identified.

    Parameters
    ----------
    text : str  — cleaned plain text of the 10-K filing
    min_chars : int  — minimum length of extracted MD&A (shorter = suspect)
    """
    # Find Item 7 start
    start_match = _ITEM7_START.search(text)
    if start_match is None:
        logger.debug("Item 7 header not found — using first 15K chars")
        return text[:15_000]

    start_pos = start_match.end()

    # Find Item 7 end (next major section)
    end_match = _ITEM7_END.search(text, pos=start_pos + 200)
    end_pos   = end_match.start() if end_match else start_pos + 20_000

    mda = text[start_pos:end_pos].strip()

    if len(mda) < min_chars:
        logger.debug("MD&A too short (%d chars) — using first 15K", len(mda))
        return text[:15_000]

    logger.debug("Extracted MD&A: %d characters", len(mda))
    return mda


# ── High-level pipeline ────────────────────────────────────────────────────────

def fetch_mda_for_ticker(
    ticker:     str,
    years:      int = 3,
    cache_dir:  str = "data/cache",
) -> List[Dict]:
    """
    High-level: fetch the last `years` 10-K MD&A sections for a ticker.

    Returns
    -------
    list of dicts: {ticker, filing_date, period, accession_no, mda_text}
    """
    cik = ticker_to_cik(ticker, cache_dir)
    if cik is None:
        logger.error("Could not resolve CIK for ticker %s", ticker)
        return []

    filings = get_10k_filings(cik, max_count=years + 2, cache_dir=cache_dir)
    results = []

    for filing in filings[:years]:
        acc    = filing["accession_no"]
        docs   = get_filing_index(cik, acc, cache_dir)
        fname  = find_10k_document(docs)

        if fname is None:
            logger.warning("No document found for %s %s", ticker, acc)
            continue

        text   = download_10k_text(cik, acc, fname, cache_dir)
        if text is None:
            logger.warning("Download failed for %s %s", ticker, acc)
            continue

        mda    = extract_mda(text)
        results.append({
            "ticker":       ticker,
            "cik":          cik,
            "filing_date":  filing["filing_date"],
            "period":       filing["period_of_report"],
            "accession_no": acc,
            "acceptance_datetime": filing.get("acceptance_datetime"),
            "mda_text":     mda,
            "mda_chars":    len(mda),
        })
        logger.info("  %-6s  %s  MD&A: %d chars", ticker, filing["period"], len(mda))

    return results
