import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple
import numpy as np

from src.corpus import OPERATIONS_CORPUS, PolicyDocument

STOPWORDS: Set[str] = {
    "what", "which", "when", "where", "who", "how", "many", "much", "often",
    "up", "to", "is", "are", "can", "do", "does", "must", "the", "a", "an",
    "for", "of", "in", "on", "at", "by", "with", "without", "under", "after",
    "above", "beyond", "more", "than", "and", "or", "per", "current", "standard",
    "active", "apply", "applies", "permitted", "allowed", "required", "policy",
    "monthly", "annual", "day", "days", "business", "hour", "hours", "minute",
    "minutes", "percentage", "dollar", "amount", "rate", "limit", "target",
    "threshold", "sku", "skus", "be", "from", "that", "this",
}


def stem_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 5 and tok.endswith(("ches", "shes", "xes")):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith(("ss", "ous", "is", "us")):
        return tok[:-1]
    return tok


def tokenize(text: str) -> List[str]:
    cleaned = text.lower().replace("°c", "c")
    raw_tokens = re.findall(r"[a-z0-9]+", cleaned)
    return [stem_token(t) for t in raw_tokens if len(t) >= 2 or t.isdigit()]


def extract_domain_tokens(text: str) -> Set[str]:
    return {tok for tok in tokenize(text) if tok not in STOPWORDS}


@dataclass(frozen=True)
class RetrievedChunk:
    doc: PolicyDocument
    score: float
    bm25_rank: int = 0
    vector_rank: int = 0


class NaiveVectorRetriever:
    """Baseline unigram bag-of-words cosine retriever without metadata awareness."""

    def __init__(self, docs: Sequence[PolicyDocument] = OPERATIONS_CORPUS) -> None:
        self.docs = list(docs)
        tokenized_docs = [tokenize(f"{d.title} {d.content}") for d in self.docs]
        vocab = sorted({tok for doc_toks in tokenized_docs for tok in doc_toks})
        self.vocab_index: Dict[str, int] = {w: idx for idx, w in enumerate(vocab)}

        mat = np.zeros((len(self.docs), len(vocab)), dtype=float)
        for row_idx, doc_toks in enumerate(tokenized_docs):
            for tok in doc_toks:
                mat[row_idx, self.vocab_index[tok]] += 1.0
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self.doc_matrix = np.divide(mat, np.maximum(norms, 1e-9))

    def search(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        q_vec = np.zeros(len(self.vocab_index), dtype=float)
        for tok in tokenize(query):
            if tok in self.vocab_index:
                q_vec[self.vocab_index[tok]] += 1.0
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec /= q_norm

        sims = self.doc_matrix @ q_vec
        ranked_idx = np.argsort(-sims)[:top_k]
        return [
            RetrievedChunk(
                doc=self.docs[int(idx)],
                score=round(float(sims[int(idx)]), 4),
                vector_rank=rank + 1,
            )
            for rank, idx in enumerate(ranked_idx)
        ]


class HybridRRFRetriever:
    """Hybrid Okapi BM25 + smoothed TF-IDF cosine retriever fused via Reciprocal Rank Fusion."""

    def __init__(
        self,
        docs: Sequence[PolicyDocument] = OPERATIONS_CORPUS,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
    ) -> None:
        self.docs = list(docs)
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k

        self.doc_tokens = [tokenize(f"{d.title} {d.content}") for d in self.docs]
        self.doc_lens = np.array([len(t) for t in self.doc_tokens], dtype=float)
        self.avgdl = float(np.mean(self.doc_lens)) if len(self.doc_lens) > 0 else 1.0

        vocab = sorted({tok for toks in self.doc_tokens for tok in toks})
        self.vocab_index: Dict[str, int] = {w: idx for idx, w in enumerate(vocab)}

        n_docs = len(self.docs)
        tf_mat = np.zeros((n_docs, len(vocab)), dtype=float)
        for row_idx, toks in enumerate(self.doc_tokens):
            for tok in toks:
                tf_mat[row_idx, self.vocab_index[tok]] += 1.0

        df = np.sum(tf_mat > 0, axis=0)
        self.bm25_idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        self.tfidf_idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        self.tf_mat = tf_mat

        tfidf_mat = tf_mat * self.tfidf_idf
        norms = np.linalg.norm(tfidf_mat, axis=1, keepdims=True)
        self.tfidf_unit = np.divide(tfidf_mat, np.maximum(norms, 1e-9))

    def _bm25_scores(self, q_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(len(self.docs), dtype=float)
        for tok in set(q_tokens):
            if tok not in self.vocab_index:
                continue
            col = self.vocab_index[tok]
            tf = self.tf_mat[:, col]
            denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens / self.avgdl))
            scores += self.bm25_idf[col] * (tf * (self.k1 + 1.0)) / np.maximum(denom, 1e-9)
        return scores

    def _tfidf_scores(self, q_tokens: Sequence[str]) -> np.ndarray:
        q_tf = np.zeros(len(self.vocab_index), dtype=float)
        for tok in q_tokens:
            if tok in self.vocab_index:
                q_tf[self.vocab_index[tok]] += 1.0
        q_vec = q_tf * self.tfidf_idf
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec /= q_norm
        return self.tfidf_unit @ q_vec

    def search(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        q_tokens = tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        vec = self._tfidf_scores(q_tokens)

        bm25_order = np.argsort(-bm25)
        vec_order = np.argsort(-vec)

        bm25_ranks = {int(doc_idx): rank + 1 for rank, doc_idx in enumerate(bm25_order)}
        vec_ranks = {int(doc_idx): rank + 1 for rank, doc_idx in enumerate(vec_order)}

        fused: List[Tuple[int, float]] = []
        for doc_idx in range(len(self.docs)):
            if bm25[doc_idx] <= 0.0 and vec[doc_idx] <= 0.0:
                rrf_score = 0.0
            else:
                rrf_score = (
                    1.0 / (self.rrf_k + bm25_ranks[doc_idx])
                    + 1.0 / (self.rrf_k + vec_ranks[doc_idx])
                )
            fused.append((doc_idx, rrf_score))

        fused.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievedChunk(
                doc=self.docs[doc_idx],
                score=round(score, 6),
                bm25_rank=bm25_ranks[doc_idx],
                vector_rank=vec_ranks[doc_idx],
            )
            for doc_idx, score in fused[:top_k]
            if score > 0.0
        ]
