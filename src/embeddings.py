"""
TRACE - Stage B: embeddings.

Pluggable embedding backends behind one function so the rest of the pipeline
never cares which one produced the vectors.

Backends
--------
- "sbert"  (DEFAULT, recommended): sentence-transformers all-MiniLM-L6-v2.
           Free, no API key, strong sentence semantics. Downloads the model
           (~90 MB) the first time. This is what you should use for real runs.
- "openai": text-embedding-3-small via the OpenAI API (needs OPENAI_API_KEY).
- "glove":  averaged GloVe word vectors via gensim. Offline once cached; a
            reasonable stand-in when you can't download a transformer.
- "tfidf":  pure scikit-learn, fully offline, zero downloads. Lexical, not
            truly semantic - a last-resort fallback / smoke test.

Vectors are L2-normalized so cosine similarity == dot product. Results are
cached to data/processed/embeddings_<backend>.pkl keyed by a hash of the input
text, so re-runs are instant and don't regenerate.
"""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

CACHE_DIR = Path("data/processed")
DEFAULT_BACKEND = "sbert"


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _hash_texts(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


# --- individual backends -------------------------------------------------

def _embed_sbert(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vecs = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return vecs.astype(np.float32)


def _embed_openai(texts: list[str]) -> np.ndarray:
    import os
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    out = []
    # Batch to stay well within request limits.
    for i in range(0, len(texts), 100):
        chunk = texts[i:i + 100]
        resp = client.embeddings.create(model="text-embedding-3-small", input=chunk)
        out.extend([d.embedding for d in resp.data])
    return np.array(out, dtype=np.float32)


def _embed_glove(texts: list[str]) -> np.ndarray:
    import logging
    logging.getLogger("gensim").setLevel(logging.ERROR)
    import gensim.downloader as api
    kv = api.load("glove-wiki-gigaword-200")  # cached after first download
    dim = kv.vector_size
    import re
    vecs = []
    for t in texts:
        tokens = re.findall(r"[a-z0-9]+", t.lower())
        word_vecs = [kv[w] for w in tokens if w in kv]
        vecs.append(np.mean(word_vecs, axis=0) if word_vecs else np.zeros(dim))
    return np.array(vecs, dtype=np.float32)


def _embed_tfidf(texts: list[str]) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    X = tfidf.fit_transform(texts)
    # Reduce to a dense, comparable space (LSA) so downstream code is uniform.
    n_comp = min(100, X.shape[1] - 1, max(2, len(texts) - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    return svd.fit_transform(X).astype(np.float32)


_BACKENDS = {
    "sbert": _embed_sbert,
    "openai": _embed_openai,
    "glove": _embed_glove,
    "tfidf": _embed_tfidf,
}


def get_embeddings(texts: list[str], backend: str = DEFAULT_BACKEND,
                   use_cache: bool = True) -> np.ndarray:
    """Return L2-normalized embeddings for `texts` using `backend`."""
    if backend not in _BACKENDS:
        raise ValueError(f"Unknown backend '{backend}'. Options: {list(_BACKENDS)}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"embeddings_{backend}.pkl"

    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if cached.get("hash") == _hash_texts(texts):
            return cached["vectors"]

    vectors = _l2_normalize(_BACKENDS[backend](texts))

    with open(cache_path, "wb") as f:
        pickle.dump({"hash": _hash_texts(texts), "vectors": vectors,
                     "backend": backend}, f)
    return vectors


if __name__ == "__main__":
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description="Generate TRACE embeddings.")
    parser.add_argument("--backend", default=DEFAULT_BACKEND,
                        choices=list(_BACKENDS))
    parser.add_argument("--input", default="data/processed/events_clean.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    vecs = get_embeddings(df["text"].tolist(), backend=args.backend)
    print(f"backend:      {args.backend}")
    print(f"events:       {len(df)}")
    print(f"vector shape: {vecs.shape}")
    print(f"any NaNs:     {bool(np.isnan(vecs).any())}")
    print(f"cached ->     data/processed/embeddings_{args.backend}.pkl")
