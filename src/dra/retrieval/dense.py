"""Dense encoders.

* `sentence-transformers` (default): e.g. BAAI/bge-small-en-v1.5; GPU if available.
* `lsa`: TF-IDF + truncated SVD. No downloads; used for offline tests and as a cheap
  fallback when Hugging Face is unreachable. Not a substitute in the reported results.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32)


def resolve_device(device: str | None = "auto") -> str:
    """'auto' means CUDA when there is one, else CPU. Apple's MPS is only used when asked for,
    because the encoder failed on it on a teammate's Mac."""
    if device and device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class STEncoder:
    def __init__(self, model_name: str, query_prefix: str = "", batch_size: int = 128, device: str = "auto"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=resolve_device(device))
        self.query_prefix = query_prefix or ""
        self.batch_size = batch_size

    def fit(self, texts: list[str]) -> None:  # nothing to fit
        pass

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=True, convert_to_numpy=True).astype(np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([self.query_prefix + t for t in texts], batch_size=self.batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    def save(self, path: Path) -> None:
        pass

    @classmethod
    def load(cls, path: Path, cfg: dict) -> "STEncoder":
        return cls(cfg["dense_model"], cfg.get("dense_query_prefix", ""), cfg.get("dense_batch_size", 128),
                   cfg.get("device", "auto"))


class LSAEncoder:
    def __init__(self, dim: int = 256):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", max_features=200_000,
                                   ngram_range=(1, 2), min_df=1)
        self.svd = TruncatedSVD(n_components=dim, random_state=0)
        self.dim = dim

    def fit(self, texts: list[str]) -> None:
        x = self.vec.fit_transform(texts)
        self.svd.n_components = max(2, min(self.dim, x.shape[1] - 1, x.shape[0] - 1))
        self.svd.fit(x)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return _l2norm(self.svd.transform(self.vec.transform(texts)))

    encode_queries = encode_docs

    def save(self, path: Path) -> None:
        with open(path / "lsa.pkl", "wb") as f:
            pickle.dump((self.vec, self.svd), f)

    @classmethod
    def load(cls, path: Path, cfg: dict) -> "LSAEncoder":
        obj = cls.__new__(cls)
        with open(path / "lsa.pkl", "rb") as f:
            obj.vec, obj.svd = pickle.load(f)
        return obj


def make_encoder(cfg: dict):
    backend = cfg.get("dense_backend", "sentence-transformers")
    if backend == "lsa":
        return LSAEncoder()
    return STEncoder(cfg["dense_model"], cfg.get("dense_query_prefix", ""), cfg.get("dense_batch_size", 128),
                     cfg.get("device", "auto"))


def load_encoder(path: Path, cfg: dict):
    backend = cfg.get("dense_backend", "sentence-transformers")
    return LSAEncoder.load(path, cfg) if backend == "lsa" else STEncoder.load(path, cfg)
