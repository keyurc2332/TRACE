"""
TRACE - Stage F: phase segmentation + (semi-automatic) labeling.

Takes the turning points already detected in Stage E and uses them as cut
points to segment the timeline into phases. For each phase we extract:
  - start / end date, event count
  - dominant cluster (from Stage D)
  - top TF-IDF keywords (computed *within* the phase's own text, so the
    keywords describe what makes this phase distinctive relative to itself,
    not the whole corpus)
  - representative events (closest to the phase's mean embedding)
  - the most central event (single closest to the mean)

Labeling is intentionally semi-automatic: this module produces the *evidence*
(keywords + representative events) for each phase. A human (or, in V2, an
LLM given only this evidence) assigns the actual phase name.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def segment_phases(df: pd.DataFrame, turning_points: pd.DataFrame) -> pd.DataFrame:
    """Assign a phase_id to each event based on turning point dates.

    Events before the first turning point are phase 0; each turning point
    date starts a new phase for events on/after it.
    """
    df = df.sort_values("date").reset_index(drop=True)
    cut_dates = sorted(turning_points["date"].tolist())
    phase_id = np.zeros(len(df), dtype=int)
    for cut in cut_dates:
        phase_id += (df["date"] >= cut).astype(int)
    df = df.copy()
    df["phase_id"] = phase_id
    return df


# The embedding text template is "Title: ...\nDescription: ...\nCategory: ...".
# These structural tokens carry zero semantic content and would otherwise
# dominate every phase's keyword list, so they're always excluded.
# "openai" is also excluded: it appears in the vast majority of event
# descriptions (it's the org being tracked) so it never discriminates
# between phases - it just crowds out the words that actually do.
_TEMPLATE_STOPWORDS = {
    "title", "description", "category",
    "openai", "announces", "announced", "announcement",
    # These are literally the `Category: X` value injected into every
    # event's embedding text (see src/preprocess.py). When a phase is
    # dominated by one source_type, that word trivially becomes a top
    # "keyword" - but it's redundant with the dominant_source_type column
    # already shown alongside it, and tells you nothing new about the phase.
    "research", "product", "company", "safety", "infrastructure",
}


def _strip_template(text: str) -> str:
    """Remove the literal 'Title:'/'Description:'/'Category:' field labels
    while keeping their values, so TF-IDF sees content words only."""
    text = text.replace("Title:", " ").replace("Description:", " ")
    text = text.replace("Category:", " ")
    return text


def _top_keywords(texts: list[str], top_n: int = 5) -> list[str]:
    cleaned = [_strip_template(t) for t in texts]

    if len(cleaned) < 2:
        # TF-IDF needs more than one document to be meaningful; fall back
        # to naive word frequency for tiny phases.
        words = " ".join(cleaned).lower().split()
        stop = {"the", "a", "an", "of", "to", "and", "in", "for", "with", "on"}
        words = [w.strip(".,:;") for w in words
                 if w.strip(".,:;") not in stop and w.strip(".,:;") not in _TEMPLATE_STOPWORDS]
        return list(dict.fromkeys(words))[:top_n]

    vec = TfidfVectorizer(stop_words=list(TfidfVectorizer(stop_words="english").get_stop_words()) + list(_TEMPLATE_STOPWORDS),
                          ngram_range=(1, 2), max_features=200)
    X = vec.fit_transform(cleaned)
    scores = np.asarray(X.sum(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())
    order = scores.argsort()[::-1]
    return terms[order][:top_n].tolist()


def summarize_phases(df: pd.DataFrame, vectors: np.ndarray) -> pd.DataFrame:
    """Build the per-phase evidence table used for labeling."""
    rows = []
    for pid, group in df.groupby("phase_id"):
        idx = group.index.to_numpy()
        phase_vecs = vectors[idx]
        mean_vec = phase_vecs.mean(axis=0)
        mean_vec /= (np.linalg.norm(mean_vec) or 1.0)

        sims_to_mean = phase_vecs @ mean_vec
        order = np.argsort(sims_to_mean)[::-1]
        rep_local = order[:3]
        rep_titles = group.iloc[rep_local]["title"].tolist()
        central_title = group.iloc[order[0]]["title"]

        dominant_cluster = None
        if "cluster" in group.columns:
            dominant_cluster = int(group["cluster"].mode()[0])

        keywords = _top_keywords(group["text"].tolist(), top_n=6)

        rows.append({
            "phase_id": pid,
            "start_date": group["date"].min(),
            "end_date": group["date"].max(),
            "n_events": len(group),
            "dominant_cluster": dominant_cluster,
            "dominant_source_type": group["source_type"].mode()[0],
            "top_keywords": ", ".join(keywords),
            "representative_events": "; ".join(rep_titles),
            "most_central_event": central_title,
        })
    return pd.DataFrame(rows).sort_values("phase_id").reset_index(drop=True)


def investigate_largest_phase(df: pd.DataFrame, phase_table: pd.DataFrame) -> None:
    """Print evidence for/against the two competing explanations of an
    unusually large phase: (A) it's a genuinely stable, undifferentiated
    era, or (B) the method is failing to separate real sub-shifts inside it
    because repeated, similarly-worded events (e.g. successive model
    releases) cluster too tightly in embedding space.

    Evidence used: how many of the k global clusters appear inside the
    phase, and how evenly events are split across them. If the phase pulls
    from many clusters in a balanced way, that's evidence for (B) - real
    internal structure exists but fell below the turning-point threshold.
    If it's dominated by one or two clusters, that favors (A).
    """
    sizes = phase_table["n_events"]
    biggest = phase_table.loc[sizes.idxmax()]
    if biggest["n_events"] < 0.3 * len(df):
        return  # not unusually large, nothing to investigate

    phase_events = df[df["phase_id"] == biggest["phase_id"]]
    cluster_counts = phase_events["cluster"].value_counts()
    n_clusters_present = len(cluster_counts)
    total_clusters = df["cluster"].nunique()
    # normalized entropy of the cluster distribution inside this phase:
    # 0 = every event in one cluster, 1 = perfectly spread across all clusters
    props = cluster_counts / cluster_counts.sum()
    entropy = -(props * np.log(props)).sum()
    max_entropy = np.log(len(props)) if len(props) > 1 else 1
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    print(f"\n=== Investigating Phase {biggest['phase_id']} "
          f"({biggest['n_events']}/{len(df)} events, "
          f"{biggest['n_events']/len(df):.0%} of the dataset) ===")
    print(f"Clusters present inside this phase: {n_clusters_present} of {total_clusters} total")
    print("Cluster breakdown within the phase:")
    for c, n in cluster_counts.items():
        print(f"   cluster {c}: {n} events ({n/len(phase_events):.0%})")
    print(f"Normalized cluster entropy: {normalized_entropy:.2f} (0=one cluster, 1=evenly spread)")

    if normalized_entropy > 0.6 and n_clusters_present >= max(2, total_clusters - 1):
        print(
            "\nReading: HIGH internal diversity. The phase pulls from most of the "
            "discovered clusters in a fairly balanced way. This favors Interpretation B "
            "(methodological limitation) - real sub-structure likely exists inside this "
            "phase, but the turning-point detector's threshold didn't flag it as a "
            "boundary. Consider lowering `min_gap` or the score threshold, or increasing "
            "`top_n` turning points, to see if a real sub-shift emerges."
        )
    else:
        print(
            "\nReading: LOW internal diversity. Most events in this phase fall into the "
            "same one or two clusters. This favors Interpretation A (genuine finding) - "
            "the public narrative in this window really does read as one continuous, "
            "internally similar era, rather than the method failing to separate it."
        )


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from embeddings import get_embeddings
    from analysis import best_kmeans, evolution_score, top_turning_points

    backend = sys.argv[1] if len(sys.argv) > 1 else "glove"

    events = pd.read_csv("data/processed/events_clean.csv", parse_dates=["date"])
    vecs = get_embeddings(events["text"].tolist(), backend=backend)
    _, labels, _ = best_kmeans(vecs)
    events["cluster"] = labels

    scores = evolution_score(vecs, labels)
    tps = top_turning_points(events, scores, n=5)

    segmented = segment_phases(events, tps)
    phase_table = summarize_phases(segmented, vecs)

    print(f"Turning points used as cuts ({len(tps)}):")
    print(tps[["date", "title"]].to_string(index=False))
    print(f"\nDiscovered {phase_table['phase_id'].nunique()} phases:\n")
    for _, row in phase_table.iterrows():
        print(f"--- Phase {row.phase_id} "
              f"({row.start_date.date()} -> {row.end_date.date()}, "
              f"{row.n_events} events) ---")
        print(f"  dominant source_type: {row.dominant_source_type}  "
              f"(cluster {row.dominant_cluster})")
        print(f"  top keywords:         {row.top_keywords}")
        print(f"  representative:       {row.representative_events}")
        print(f"  most central event:   {row.most_central_event}\n")

    segmented.to_csv(f"outputs/reports/events_with_phases_{backend}.csv", index=False)
    phase_table.to_csv(f"outputs/reports/phase_summary_{backend}.csv", index=False)
    print(f"saved -> outputs/reports/events_with_phases_{backend}.csv")
    print(f"saved -> outputs/reports/phase_summary_{backend}.csv")

    investigate_largest_phase(segmented, phase_table)