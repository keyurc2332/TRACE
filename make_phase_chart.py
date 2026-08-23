import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
from embeddings import get_embeddings
from analysis import best_kmeans, evolution_score, top_turning_points
from phases import segment_phases, summarize_phases

BACKEND = sys.argv[1] if len(sys.argv) > 1 else "glove"
FIG = Path("outputs/figures"); FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("data/processed/events_clean.csv", parse_dates=["date"])
vecs = get_embeddings(df["text"].tolist(), backend=BACKEND)
_, labels, _ = best_kmeans(vecs)
df["cluster"] = labels
scores = evolution_score(vecs, labels)
tps = top_turning_points(df, scores, n=5)
segmented = segment_phases(df, tps)
phase_table = summarize_phases(segmented, vecs)

fig, ax = plt.subplots(figsize=(13, 2.4 + 0.5 * len(phase_table)))
cmap = plt.get_cmap("tab10")
for i, row in phase_table.iterrows():
    ax.barh(i, (row.end_date - row.start_date).days, left=row.start_date,
            height=0.6, color=cmap(row.dominant_cluster if row.dominant_cluster is not None else i),
            edgecolor="white")
    label = f"Phase {row.phase_id}  |  {row.top_keywords.split(',')[0]}, {row.top_keywords.split(',')[1] if ',' in row.top_keywords else ''}"
    ax.text(row.start_date, i - 0.42, label, va="bottom", fontsize=9, fontweight="bold")
    ax.text(row.end_date, i, f"n={row.n_events}  ", va="center", ha="right", fontsize=8, color="white")

ax.set_yticks([])
ax.margins(y=0.15)
ax.set_title("TRACE - Detected Evolution Phases (cut at algorithm-found turning points)", fontsize=13)
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(FIG / f"phase_timeline_{BACKEND}.png", dpi=130)
plt.close()
print(f"saved -> outputs/figures/phase_timeline_{BACKEND}.png")
