"""Text representations R1..R6 as sklearn transformers."""
from __future__ import annotations

import logging

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import Normalizer

from . import config

log = logging.getLogger(__name__)

NONNEG_SPARSE = {"bow_word", "tfidf_word_12", "tfidf_char_35", "tfidf_word_char"}


class Truncate(BaseEstimator, TransformerMixin):
    """Truncate documents to n characters (used before char n-grams)."""

    def __init__(self, n: int = 5000):
        self.n = n

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [d[: self.n] for d in X]


def _word_tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True,
                           max_features=100000)


def _char_tfidf():
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True,
                          max_features=150000, dtype=np.float32)
    if config.CHAR_TRUNCATE:
        return make_pipeline(Truncate(config.CHAR_TRUNCATE_LEN), vec)
    return vec


class SBert(BaseEstimator, TransformerMixin):
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model_name = model_name

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        import hashlib
        docs = list(X)
        h = hashlib.sha1((self.model_name + "\x00" + "\x00".join(docs)).encode("utf-8")).hexdigest()
        cache = config.CACHE_DIR / f"sbert_{h}.npy"
        if cache.exists():
            return np.load(cache)
        from sentence_transformers import SentenceTransformer
        if not hasattr(self, "_m"):
            self._m = SentenceTransformer(self.model_name)
        emb = self._m.encode(docs, batch_size=64, show_progress_bar=False,
                             normalize_embeddings=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, emb)
        return emb


def build_representation(name: str):
    if name == "bow_word":
        return CountVectorizer(ngram_range=(1, 1), min_df=3, max_df=0.9, max_features=50000)
    if name == "tfidf_word_12":
        return _word_tfidf()
    if name == "tfidf_char_35":
        return _char_tfidf()
    if name == "tfidf_word_char":
        return FeatureUnion([("word", _word_tfidf()), ("char", _char_tfidf())])
    if name == "lsa_300":
        return make_pipeline(_word_tfidf(), TruncatedSVD(300, random_state=config.SEED), Normalizer(copy=False))
    if name == "sbert_minilm":
        return SBert()
    raise ValueError(name)


def representation_names(with_embeddings: bool = False) -> list[str]:
    names = ["bow_word", "tfidf_word_12", "tfidf_char_35", "tfidf_word_char", "lsa_300"]
    if with_embeddings:
        try:
            import sentence_transformers  # noqa: F401
            names.append("sbert_minilm")
        except Exception as e:  # pragma: no cover
            log.warning("Skipping sbert_minilm: sentence-transformers unavailable (%s)", e)
    return names
