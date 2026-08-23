import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.decomposition import PCA

sys.path.insert(0, "src")
from embeddings import get_embeddings
from analysis import best_kmeans, evolution_score, top_turning_points

BACKEND = sys.argv[1] if len(sys.argv) > 1 else "glove"
WINDOW = 5
FIG = Path("outputs/figures")
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("data/processed/events_clean.csv", parse_dates=["date"])
vecs = get_embeddings(df["text"].tolist(), backend=BACKEND)
print(f"[{BACKEND}] embeddings: {vecs.shape}")

# --- clustering ---
best_k, labels, sil_table = best_kmeans(vecs)
df["cluster"] = labels
print("\nsilhouette by k:")
print(sil_table.to_string(index=False))
print(f"chosen k = {best_k}")

# name clusters by top TF-IDF keyword, not dominant source_type
# (source_type is dominated by "Product" - 31/66 events - so naming clusters
#  by it makes most legends say "Product-leaning" and tells you nothing)
from sklearn.feature_extraction.text import TfidfVectorizer

def _cluster_keyword(texts):
    cleaned = [t.replace("Title:", " ").replace("Description:", " ").replace("Category:", " ") for t in texts]
    if len(cleaned) < 2:
        return cleaned[0].split()[0] if cleaned else "?"
    # "openai" appears in nearly every event's text, so it never discriminates
    # between clusters - exclude it explicitly alongside standard stopwords.
    # "openai" appears in nearly every event's text, so it never discriminates
    # between clusters - exclude it explicitly alongside standard stopwords.
    # Also exclude the Category: X values themselves (research/product/etc)
    # since they're redundant with the (source_type) already shown in the
    # legend label - a cluster called "C1: 'product' (Product)" tells you
    # nothing a real keyword wouldn't.
    generic = ["openai", "announces", "announced", "announcement",
              "research", "product", "company", "safety", "infrastructure"]
    vec = TfidfVectorizer(stop_words=list(TfidfVectorizer(stop_words="english").get_stop_words()) + generic,
                          ngram_range=(1, 2), max_features=50)
    X = vec.fit_transform(cleaned)
    scores = np.asarray(X.sum(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())
    return terms[scores.argmax()]

cluster_theme = {}
for c in sorted(df["cluster"].unique()):
    kw = _cluster_keyword(df.loc[df.cluster == c, "text"].tolist())
    top_type = df.loc[df.cluster == c, "source_type"].mode()[0]
    cluster_theme[c] = f"C{c}: '{kw}' ({top_type})"

# --- scores + turning points ---
scores = evolution_score(vecs, labels, window=WINDOW)
tps = top_turning_points(df, scores, n=5)
print("\nTOP DETECTED TURNING POINTS:")
print(tps.to_string(index=False))

# ============ FIG 1: semantic map (PCA 2D) ============
pca = PCA(n_components=2, random_state=42)
xy = pca.fit_transform(vecs)
fig, ax = plt.subplots(figsize=(11, 8))
cmap = plt.get_cmap("tab10")
for c in sorted(df["cluster"].unique()):
    m = df["cluster"] == c
    ax.scatter(xy[m, 0], xy[m, 1], s=90, color=cmap(c),
               label=cluster_theme[c], alpha=0.85, edgecolors="white", linewidths=0.8)
# chronological path
order = np.argsort(df["date"].values)
ax.plot(xy[order, 0], xy[order, 1], color="gray", alpha=0.25, lw=1, zorder=0)
# annotate a few landmark events
for title in ["GPT-2", "GPT-3", "ChatGPT", "GPT-4", "GPT-5", "For-profit recapitalization"]:
    row = df.index[df["title"] == title]
    if len(row):
        i = row[0]
        ax.annotate(title, (xy[i, 0], xy[i, 1]), fontsize=8,
                    xytext=(5, 5), textcoords="offset points")
ax.set_title(f"TRACE - Semantic Evolution Map (PCA, {BACKEND} embeddings)", fontsize=13)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.legend(fontsize=8, loc="best")
plt.tight_layout(); plt.savefig(FIG / f"semantic_map_{BACKEND}.png", dpi=130); plt.close()

# ============ FIG 2: shift score over time ============
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df["date"], scores["evolution_score"], color="#2c3e50", lw=1.8, marker="o", ms=3)
ax.fill_between(df["date"], 0, scores["evolution_score"], alpha=0.12, color="#2c3e50")
for _, tp in tps.iterrows():
    ax.axvline(tp["date"], color="#e74c3c", ls="--", alpha=0.7)
    ax.annotate(tp["title"], (tp["date"], tp["evolution_score"]),
                rotation=90, fontsize=8, color="#e74c3c",
                xytext=(3, 5), textcoords="offset points", va="bottom")
ax.set_title("TRACE - Evolution Shift Score over Time (higher = bigger narrative change)", fontsize=13)
ax.set_ylabel("evolution score (0-1, heuristic)")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout(); plt.savefig(FIG / f"shift_score_{BACKEND}.png", dpi=130); plt.close()

# ============ FIG 3: cluster composition over time ============
fig, ax = plt.subplots(figsize=(12, 4))
df["year"] = df["date"].dt.year
comp = df.groupby(["year", "cluster"]).size().unstack(fill_value=0)
comp = comp.div(comp.sum(axis=1), axis=0)
bottom = np.zeros(len(comp))
for c in sorted(df["cluster"].unique()):
    if c in comp.columns:
        ax.bar(comp.index, comp[c], bottom=bottom, color=cmap(c),
               label=cluster_theme[c], width=0.8)
        bottom += comp[c].values
ax.set_title("TRACE - Cluster Composition by Year (share of events per discovered cluster)", fontsize=13)
ax.set_ylabel("share of events"); ax.set_xlabel("year")
ax.legend(fontsize=8, ncol=2)
plt.tight_layout(); plt.savefig(FIG / f"cluster_composition_{BACKEND}.png", dpi=130); plt.close()

# save scores for reuse
out = df.copy()
out = pd.concat([out.reset_index(drop=True), scores.reset_index(drop=True)], axis=1)
out.to_csv(f"outputs/reports/events_scored_{BACKEND}.csv", index=False)
print(f"\nsaved figures -> outputs/figures/*_{BACKEND}.png")
print(f"saved scores  -> outputs/reports/events_scored_{BACKEND}.csv")