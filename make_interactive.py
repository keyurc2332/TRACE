import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.decomposition import PCA

sys.path.insert(0, "src")
from embeddings import get_embeddings
from analysis import best_kmeans, evolution_score, top_turning_points

BACKEND = sys.argv[1] if len(sys.argv) > 1 else "glove"
FIG = Path("outputs/figures"); FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("data/processed/events_clean.csv", parse_dates=["date"])
vecs = get_embeddings(df["text"].tolist(), backend=BACKEND)
best_k, labels, _ = best_kmeans(vecs)
df["cluster"] = labels.astype(str)
scores = evolution_score(vecs, labels)
tps = top_turning_points(df, scores, n=5)

# --- interactive semantic map ---
xy = PCA(n_components=2, random_state=42).fit_transform(vecs)
df["x"], df["y"] = xy[:, 0], xy[:, 1]
fig = px.scatter(df, x="x", y="y", color="cluster",
                 hover_data={"title": True, "date": True, "source_type": True,
                             "x": False, "y": False, "cluster": True},
                 title=f"TRACE - Semantic Evolution Map ({BACKEND})")
fig.update_traces(marker=dict(size=12, line=dict(width=1, color="white")))
fig.write_html(FIG / f"semantic_map_{BACKEND}.html", include_plotlyjs="cdn")

# --- interactive shift score ---
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=df["date"], y=scores["evolution_score"],
                          mode="lines+markers", name="evolution score",
                          hovertext=df["title"], line=dict(color="#2c3e50")))
for _, tp in tps.iterrows():
    fig2.add_vline(x=tp["date"], line=dict(color="#e74c3c", dash="dash"))
fig2.update_layout(title="TRACE - Evolution Shift Score over Time",
                   yaxis_title="evolution score (0-1, heuristic)")
fig2.write_html(FIG / f"shift_score_{BACKEND}.html", include_plotlyjs="cdn")
print(f"wrote interactive HTML -> outputs/figures/semantic_map_{BACKEND}.html, shift_score_{BACKEND}.html")
