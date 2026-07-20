"""
sentiment.py  ·  sec-edgar-nlp
================================
NLP signals from 10-K MD&A text using the Loughran-McDonald (2011)
finance-domain word lists.

Why Loughran-McDonald (not VADER or general sentiment)?
--------------------------------------------------------
General-purpose sentiment dictionaries classify financial words incorrectly.
"liability", "liability", "cancer" are neutral in finance but negative in
general English. "strong" and "positive" can precede bad news.

Loughran & McDonald (2011) built word lists specifically from 10-K filings:
    Negative    : 2,355 words (e.g. "loss", "decline", "adverse")
    Positive    : 354 words   (e.g. "achieve", "strong", "effective")
    Uncertainty : 297 words   (e.g. "approximately", "uncertain", "volatile")
    Litigious   : 903 words   (legal boilerplate — high = litigation risk)
    Modal-strong: "always", "never", "will"   (management confidence)
    Modal-weak  : "may", "could", "should"    (hedging)

Reference: Loughran, T. & McDonald, B. (2011). "When Is a Liability Not a
Liability? Textual Analysis, Dictionaries, and 10-Ks." Journal of Finance.

We embed the ~200 most discriminative words from each category to avoid
requiring a file download. For production, download the full lists from:
https://sraf.nd.edu/loughranmcdonald-master-dictionary/

Four signals computed here
--------------------------
1. tone        : (positive − negative) / total_words
2. uncertainty : uncertain_words / total_words
3. litigiousness : litigious_words / total_words
4. modal_hedge : weak_modal / (strong_modal + weak_modal + 1)

Three text-structure signals
----------------------------
5. fog_index   : Gunning Fog readability score
                 FRI = 0.4 × (words/sentences + 100 × complex_words/words)
                 Higher FRI → harder to read → often signals bad news
6. avg_sentence_length : words / sentences
7. text_change_cosine  : 1 − cos_sim(TF-IDF(yr_t), TF-IDF(yr_{t-1}))
                 Large change → management rewrote the story
"""
from __future__ import annotations

import logging
import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ── Loughran-McDonald word lists (embedded subset, most discriminative) ────────

LM_NEGATIVE = {
    "abandon","abnormal","abolish","abruptly","absence","abuse","adverse",
    "allegation","bankrupt","bankruptcy","breach","caution","cease","charges",
    "claim","closure","collapse","complaint","concern","constraint","contaminate",
    "crisis","decline","default","deficit","delinquent","demand","departure",
    "deteriorate","difficulty","dispute","disrupt","doubt","downturn","drop",
    "eliminate","erode","error","exceed","fail","failure","fault","force",
    "fraud","going concern","halt","harm","impair","impairment","inability",
    "inadequate","incident","incomplete","incorrect","inflation","insolvency",
    "insufficient","investigation","involuntary","issue","lack","layoff",
    "lengthy","liability","limitation","liquidate","loss","losses","material",
    "mislead","misrepresent","negative","negligence","noncompliance","obstacle",
    "omission","overstate","penalty","problem","prosecution","recall","reduce",
    "refusal","regulatory","reject","restructure","risk","shortage","slowdown",
    "substantially","suspend","termination","unable","uncertainty","underperform",
    "unfavorable","unexpected","violation","volatility","warning","weakness",
    "write-down","write-off",
}

LM_POSITIVE = {
    "accomplish","achieve","advantage","beneficial","benefit","best","better",
    "breakthrough","capability","capitalize","committed","competitive","confident",
    "consistently","deliver","diversified","effective","efficient","enhance",
    "excellent","exceptional","expand","favorable","flexibility","generate",
    "growth","highest","improve","improved","innovation","leader","leading",
    "leverage","momentum","opportunity","optimistic","outperform","perform",
    "positive","profitability","profitable","progress","promote","quality",
    "record","reliable","resilient","reward","robust","solid","stable","strength",
    "strong","succeed","success","superior","support","sustainable","unique",
    "valued",
}

LM_UNCERTAIN = {
    "almost","ambiguous","appears","approximately","around","assume","believe",
    "cautious","certain","contingent","could","depend","depends","doubt","either",
    "estimate","eventually","expect","fluctuate","foreseeable","generally","guess",
    "hope","if","implication","indefinite","indicate","likely","many","may",
    "might","obscure","often","possible","possibly","potential","probably","question",
    "rarely","roughly","seem","seemingly","some","sometimes","somewhat","suggest",
    "uncertain","uncertainty","unclear","unlikely","unpredictable","unusual",
    "variable","volatility","whether","would",
}

LM_LITIGIOUS = {
    "alleged","allegation","arbitration","assert","breach","claim","complainant",
    "complaint","contempt","counterclaim","court","damages","defendant","depose",
    "deposition","dispute","enforce","enjoin","filed suit","indemnify","injunction",
    "judgment","jurisdiction","lawsuit","lien","litigant","litigation","obligation",
    "penalty","plaintiff","proceeding","regulatory","remedy","settlement","statute",
    "subpoena","sue","verdict","violation",
}

MODAL_STRONG = {"always","never","certainly","undoubtedly","definitively","will"}
MODAL_WEAK   = {"may","might","could","would","should","possibly","perhaps","potentially"}


def _tokenise(text: str) -> List[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    text  = text.lower()
    text  = re.sub(r"[^a-z\s]", " ", text)
    return [w for w in text.split() if len(w) > 1]


def _sentence_count(text: str) -> int:
    """Rough sentence count via punctuation."""
    sents = re.split(r"[.!?]+", text)
    return max(1, len([s for s in sents if len(s.strip()) > 10]))


def _syllable_count(word: str) -> int:
    """Approximate syllable count for Fog index (Gunning 1952)."""
    word  = word.lower().rstrip("e")
    count = len(re.findall(r"[aeiou]+", word))
    return max(1, count)


def _is_complex(word: str) -> bool:
    """Complex word = 3+ syllables (for Fog index)."""
    return _syllable_count(word) >= 3


# ── Signal computation ────────────────────────────────────────────────────────

def compute_lm_signals(text: str) -> Dict[str, float]:
    """
    Compute all Loughran-McDonald and readability signals from MD&A text.

    Returns
    -------
    dict with keys: tone, uncertainty, litigiousness, modal_hedge,
                    fog_index, avg_sentence_len, positive_pct, negative_pct,
                    word_count
    """
    tokens    = _tokenise(text)
    n         = len(tokens)
    if n < 50:
        logger.debug("Very short text (%d words) — signals may be unreliable", n)

    n_pos     = sum(1 for w in tokens if w in LM_POSITIVE)
    n_neg     = sum(1 for w in tokens if w in LM_NEGATIVE)
    n_unc     = sum(1 for w in tokens if w in LM_UNCERTAIN)
    n_lit     = sum(1 for w in tokens if w in LM_LITIGIOUS)
    n_strong  = sum(1 for w in tokens if w in MODAL_STRONG)
    n_weak    = sum(1 for w in tokens if w in MODAL_WEAK)
    n_complex = sum(1 for w in tokens if _is_complex(w))
    n_sent    = _sentence_count(text)

    tone          = (n_pos - n_neg) / max(n, 1)
    uncertainty   = n_unc / max(n, 1)
    litigiousness = n_lit / max(n, 1)
    modal_hedge   = n_weak / max(n_strong + n_weak, 1)
    avg_sent_len  = n / max(n_sent, 1)
    fog_index     = 0.4 * (avg_sent_len + 100 * n_complex / max(n, 1))

    return {
        "word_count":       n,
        "positive_pct":     n_pos / max(n, 1),
        "negative_pct":     n_neg / max(n, 1),
        "tone":             tone,
        "uncertainty":      uncertainty,
        "litigiousness":    litigiousness,
        "modal_hedge":      modal_hedge,
        "fog_index":        fog_index,
        "avg_sentence_len": avg_sent_len,
    }


# ── TF-IDF text change ─────────────────────────────────────────────────────────

class TFIDFCorpus:
    """
    Minimal TF-IDF implementation to measure year-over-year text change.

    text_change = 1 − cosine_similarity(TF-IDF(doc_t), TF-IDF(doc_{t-1}))

    High text_change → management rewrote the narrative
    (associated with negative returns: Li 2008, Loughran & McDonald 2016)
    """

    def __init__(self) -> None:
        self._vocab: Dict[str, int] = {}
        self._idf:   np.ndarray     = np.array([])
        self._fitted = False

    def _bag_of_words(self, text: str) -> Dict[str, int]:
        bow: Dict[str, int] = {}
        for w in _tokenise(text):
            if len(w) > 3:   # skip very short words
                bow[w] = bow.get(w, 0) + 1
        return bow

    def fit(self, documents: List[str]) -> "TFIDFCorpus":
        """Build vocabulary and IDF from a corpus of MD&A texts."""
        # Collect all words
        bows = [self._bag_of_words(d) for d in documents]
        all_words = set(w for bow in bows for w in bow)
        self._vocab = {w: i for i, w in enumerate(sorted(all_words))}
        V = len(self._vocab)
        N = len(documents)

        # IDF: log(N / df_w + 1)
        df = np.zeros(V)
        for bow in bows:
            for w in bow:
                if w in self._vocab:
                    df[self._vocab[w]] += 1
        self._idf    = np.log((N + 1) / (df + 1)) + 1
        self._fitted = True
        return self

    def transform(self, text: str) -> np.ndarray:
        """Convert a document to a TF-IDF vector."""
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        V   = len(self._vocab)
        vec = np.zeros(V)
        bow = self._bag_of_words(text)
        n   = sum(bow.values())
        for w, cnt in bow.items():
            if w in self._vocab:
                tf = cnt / max(n, 1)
                vec[self._vocab[w]] = tf * self._idf[self._vocab[w]]
        norm = np.linalg.norm(vec)
        return vec / max(norm, 1e-10)

    def cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Cosine similarity between two TF-IDF vectors."""
        return float(np.dot(v1, v2))   # already unit-normalised

    def text_change(self, text_t: str, text_t1: str) -> float:
        """
        1 − cosine_similarity of consecutive MD&A texts.
        0 = identical text, 1 = completely different.
        """
        v1 = self.transform(text_t)
        v2 = self.transform(text_t1)
        return 1.0 - self.cosine_similarity(v1, v2)
