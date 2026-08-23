"""
TRACE - Stages C/D/E: similarity, clustering, and turning-point detection.

Everything here consumes L2-normalized embeddings (so cosine == dot product)
and the chronologically sorted events dataframe.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# --- Stage C: semantic shift -------------------------------------------------

def rolling_shift(vectors: np.ndarray, window: int = 5) -> np.ndarray:
    """Shift score per event = 1 - cosine(prev window mean, next window mean).

    For event i, compare the mean vector of the `window` events ending at i-1
    with the mean of the `window` events starting at i. High score = the
    narrative on either side of i is dissimilar, i.e. a candidate boundary.
    Events without a full window on both sides get NaN.
    """
    n = len(vectors)
    scores = np.full(n, np.nan)
    for i in range(window, n - window + 1):
        prev_mean = vectors[i - window:i].mean(axis=0)
        next_mean = vectors[i:i + window].mean(axis=0)
        prev_mean /= (np.linalg.norm(prev_mean) or 1.0)
        next_mean /= (np.linalg.norm(next_mean) or 1.0)
        scores[i] = 1.0 - float(np.dot(prev_mean, next_mean))
    return scores


def consecutive_novelty(vectors: np.ndarray) -> np.ndarray:
    """Per-event novelty = 1 - max cosine similarity to any earlier event."""
    n = len(vectors)
    nov = np.full(n, np.nan)
    for i in range(1, n):
        sims = vectors[:i] @ vectors[i]
        nov[i] = 1.0 - float(sims.max())
    return nov


# --- Stage D: clustering -----------------------------------------------------

def best_kmeans(vectors: np.ndarray, k_range=range(3, 7), seed: int = 42):
    """Fit KMeans for each k; return (best_k, labels, table of silhouettes).

    We surface the whole table rather than blindly taking the top score, since
    the goal is interpretable themes, not the mathematically optimal k.
    """
    results = []
    fitted = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(vectors)
        sil = silhouette_score(vectors, labels)
        results.append({"k": k, "silhouette": round(float(sil), 4)})
        fitted[k] = labels
    table = pd.DataFrame(results)
    best_k = int(table.loc[table["silhouette"].idxmax(), "k"])
    return best_k, fitted[best_k], table


def cluster_transition(labels: np.ndarray, window: int = 5) -> np.ndarray:
    """Per-event cluster-distribution shift via Jensen-Shannon divergence.

    Compares the *proportion* of each cluster in the previous window against
    the next window, not just which labels are present. This catches a
    dominance flip (e.g. 80% cluster 0 -> 80% cluster 1) that a simple set
    comparison would miss, since both windows might contain the same two
    labels throughout. JS divergence is symmetric and bounded in [0, ln(2)]
    for base-e logs; we normalize it to [0, 1] for consistency with the
    other components.
    """
    n = len(labels)
    trans = np.full(n, np.nan)
    all_clusters = np.unique(labels)
    k = len(all_clusters)
    cluster_index = {c: i for i, c in enumerate(all_clusters)}

    def _dist(window_labels: np.ndarray) -> np.ndarray:
        counts = np.zeros(k)
        for lbl in window_labels:
            counts[cluster_index[lbl]] += 1
        return counts / counts.sum()

    def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
        # add a small epsilon to avoid log(0)
        eps = 1e-12
        p, q = p + eps, q + eps
        m = 0.5 * (p + q)
        kl_pm = np.sum(p * np.log(p / m))
        kl_qm = np.sum(q * np.log(q / m))
        js = 0.5 * kl_pm + 0.5 * kl_qm
        return js / np.log(2)  # normalize to [0, 1]

    for i in range(window, n - window + 1):
        prev_dist = _dist(labels[i - window:i])
        next_dist = _dist(labels[i:i + window])
        trans[i] = _js_divergence(prev_dist, next_dist)
    return trans


# --- Stage E: combined evolution shift score --------------------------------

def _minmax(a: np.ndarray) -> np.ndarray:
    a = a.copy()
    mask = ~np.isnan(a)
    if mask.sum() == 0:
        return a
    lo, hi = a[mask].min(), a[mask].max()
    if hi - lo < 1e-12:
        a[mask] = 0.0
        return a
    a[mask] = (a[mask] - lo) / (hi - lo)
    return a


def evolution_score(vectors: np.ndarray, labels: np.ndarray,
                    window: int = 5,
                    weights=(0.5, 0.3, 0.2)) -> pd.DataFrame:
    """Combine semantic shift, cluster transition and novelty.

    NOTE: weights are an undocumented-in-theory HEURISTIC for V1, not a
    validated metric. Each component is min-max normalized to [0, 1] before
    combining so no single raw scale dominates.
    """
    w_shift, w_trans, w_nov = weights
    shift = rolling_shift(vectors, window)
    trans = cluster_transition(labels, window)
    nov = consecutive_novelty(vectors)

    combined = (w_shift * _minmax(shift)
                + w_trans * _minmax(trans)
                + w_nov * _minmax(nov))

    return pd.DataFrame({
        "semantic_shift": shift,
        "cluster_transition": trans,
        "novelty": nov,
        "evolution_score": combined,
    })


def top_turning_points(df: pd.DataFrame, scores: pd.DataFrame,
                       n: int = 5, min_gap: int = 3) -> pd.DataFrame:
    """Pick the highest-scoring events, enforcing a minimum index gap so we
    don't return five adjacent events describing the same shift."""
    order = scores["evolution_score"].sort_values(ascending=False).index
    chosen: list[int] = []
    for idx in order:
        if np.isnan(scores.loc[idx, "evolution_score"]):
            continue
        if all(abs(idx - c) >= min_gap for c in chosen):
            chosen.append(idx)
        if len(chosen) == n:
            break
    out = df.loc[chosen, ["date", "title", "source_type"]].copy()
    out["evolution_score"] = scores.loc[chosen, "evolution_score"].round(3).values
    out["semantic_shift"] = scores.loc[chosen, "semantic_shift"].round(3).values
    return out.sort_values("date").reset_index(drop=True)
