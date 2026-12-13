"""Dense (semantic) retrieval: bi-encoder embeddings + exact or approximate vector index.

Bi-encoder: query and chunk are embedded independently by a sentence-transformer
(mean-pooled, L2-normalised); relevance = cosine similarity = inner product of unit
vectors. Chunks are embedded once at ingestion, so query cost is one forward pass plus
an index lookup.

Index options (experiment G compares them):
  * flat : exhaustive inner-product search, exact, O(N*d) per query.
  * hnsw : Hierarchical Navigable Small World graph (Malkov & Yashunin, 2018),
           approximate, ~O(log N) per query; recall controlled by efSearch, memory by M.
Both support `add` so new documents are indexed incrementally.

`lsa` embedder: TF-IDF + truncated SVD (Latent Semantic Analysis). Classic,
non-neural baseline for the embedding-model comparison; also used in unit tests
where no transformer model can be downloaded.
"""
from __future__ import annotations

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str, batch_size: int = 32):
        self.name, self.batch_size = model_name, batch_size
        self._m = None
        self._lsa = None

    @property
    def dim(self) -> int:
        return len(self.encode(["dimension probe"])[0])

    def _model(self):
        if self._m is None:
            from sentence_transformers import SentenceTransformer

            self._m = SentenceTransformer(self.name, device="cpu")
        return self._m

    def fit_lsa(self, texts: list[str], dim: int = 256):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=1)
        X = vec.fit_transform(texts)
        svd = TruncatedSVD(n_components=min(dim, X.shape[1] - 1, X.shape[0] - 1), random_state=0).fit(X)
        self._lsa = (vec, svd)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if self.name == "lsa":
            if self._lsa is None:
                raise RuntimeError("LSA embedder must be fitted (fit_lsa) before encoding")
            vec, svd = self._lsa
            E = svd.transform(vec.transform(texts))
        else:
            if is_query and "bge" in self.name.lower():
                texts = [BGE_QUERY_PREFIX + t for t in texts]
            E = self._model().encode(texts, batch_size=self.batch_size, show_progress_bar=len(texts) > 500,
                                     convert_to_numpy=True, normalize_embeddings=False)
        E = np.asarray(E, dtype=np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
        return E


class VectorIndex:
    def __init__(self, dim: int, kind: str = "hnsw", m: int = 32, ef_search: int = 64):
        self.dim, self.kind = dim, kind
        self.vectors = np.zeros((0, dim), dtype=np.float32)  # kept for exact re-scoring / persistence
        try:
            import faiss

            if kind == "hnsw":
                self.index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
                self.index.hnsw.efConstruction = 200
                self.index.hnsw.efSearch = ef_search
            else:
                self.index = faiss.IndexFlatIP(dim)
        except ImportError:  # numpy fallback (exact)
            self.index = None
            self.kind = "flat-numpy"

    def add(self, X: np.ndarray):
        X = np.ascontiguousarray(X, dtype=np.float32)
        self.vectors = np.vstack([self.vectors, X])
        if self.index is not None:
            self.index.add(X)

    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        if len(self.vectors) == 0:
            return []
        k = min(k, len(self.vectors))
        if self.index is None:
            s = self.vectors @ q.ravel()
            top = np.argsort(-s)[:k]
            return [(int(i), float(s[i])) for i in top]
        D, I = self.index.search(np.ascontiguousarray(q.reshape(1, -1), dtype=np.float32), k)
        return [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0]

    def search_subset(self, q: np.ndarray, allowed: list[int], k: int) -> list[tuple[int, float]]:
        """Exact search restricted to a candidate subset (used for metadata-filtered queries)."""
        if not allowed:
            return []
        idx = np.asarray(allowed)
        s = self.vectors[idx] @ q.ravel()
        top = np.argsort(-s)[:k]
        return [(int(idx[i]), float(s[i])) for i in top]

    @classmethod
    def from_vectors(cls, X: np.ndarray, kind: str, m: int = 32, ef_search: int = 64) -> "VectorIndex":
        vi = cls(X.shape[1], kind, m, ef_search)
        if len(X):
            vi.add(X)
        return vi
