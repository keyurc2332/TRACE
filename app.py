"""
TRACE - Stage G: Streamlit application.

Runs the full pipeline (embeddings -> clustering -> shift scores -> phases)
live and renders it as the interactive dashboard described in the original
project spec: header, entity summary, evolution timeline, semantic map,
shift analysis, and phase cards.

Run with:
    streamlit run app.py -- sbert
    streamlit run app.py -- glove      (offline, no model download)

Note the `--` before the backend name: that's how Streamlit separates its
own CLI flags from arguments meant for the script.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).parent / "src"))
from embeddings import get_embeddings
from analysis import best_kmeans, evolution_score, top_turning_points
from phases import segment_phases, summarize_phases

st.set_page_config(page_title="TRACE", layout="wide")

# ---------------------------------------------------------------- sidebar --
st.sidebar.title("TRACE")
st.sidebar.caption("Tracing Organizational Evolution Through Public Digital Footprints")

backend = st.sidebar.selectbox(
    "Embedding backend",
    ["sbert", "glove", "tfidf", "openai"],
    index=0,
    help="sbert = recommended (downloads MiniLM, ~90MB, first run only). "
         "glove/tfidf run fully offline. openai needs OPENAI_API_KEY in .env.",
)
window = st.sidebar.slider("Rolling window size", min_value=3, max_value=10, value=5,
                           help="Number of events averaged on each side when computing "
                                "the semantic shift score.")
top_n = st.sidebar.slider("Number of turning points to detect", min_value=3, max_value=10, value=5)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Scientific limitation:** TRACE detects shifts in the *public narrative* "
    "of an organization, not its actual internal strategy. See the README for "
    "the full limitation statement before drawing conclusions from this dashboard."
)


# ------------------------------------------------------------ cached data --
@st.cache_data(show_spinner=False)
def load_events():
    return pd.read_csv("data/processed/events_clean.csv", parse_dates=["date"])


@st.cache_data(show_spinner="Generating embeddings (first run may download a model)...")
def compute_embeddings(_texts: tuple, backend: str):
    return get_embeddings(list(_texts), backend=backend)


@st.cache_data(show_spinner="Clustering...")
def compute_clusters(_vecs_hash, vecs):
    return best_kmeans(vecs)


def cluster_keyword(texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    cleaned = [t.replace("Title:", " ").replace("Description:", " ").replace("Category:", " ") for t in texts]
    if len(cleaned) < 2:
        return cleaned[0].split()[0] if cleaned else "?"
    generic = ["openai", "announces", "announced", "announcement"]
    stopwords = list(TfidfVectorizer(stop_words="english").get_stop_words()) + generic
    vec = TfidfVectorizer(stop_words=stopwords, ngram_range=(1, 2), max_features=50)
    X = vec.fit_transform(cleaned)
    scores = np.asarray(X.sum(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())
    return terms[scores.argmax()]


events = load_events()

try:
    vecs = compute_embeddings(tuple(events["text"].tolist()), backend)
except ModuleNotFoundError as e:
    st.error(
        f"Backend '{backend}' needs a package that isn't installed: {e}. "
        f"Try `pip install sentence-transformers` for sbert, or switch to "
        f"'glove' / 'tfidf' in the sidebar to run fully offline."
    )
    st.stop()
except Exception as e:
    st.error(f"Could not generate embeddings with backend '{backend}': {e}")
    st.stop()

best_k, labels, sil_table = best_kmeans(vecs)
events = events.copy()
events["cluster"] = labels

cluster_theme = {}
for c in sorted(events["cluster"].unique()):
    kw = cluster_keyword(events.loc[events.cluster == c, "text"].tolist())
    cluster_theme[c] = f"C{c}: '{kw}'"
events["cluster_label"] = events["cluster"].map(cluster_theme)

scores = evolution_score(vecs, labels, window=window)
turning_points = top_turning_points(events, scores, n=top_n)
segmented = segment_phases(events, turning_points)
phase_table = summarize_phases(segmented, vecs)


# --------------------------------------------------------------- header ---
st.title("TRACE")
st.caption("Tracing Organizational Evolution Through Public Digital Footprints")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Organization", "OpenAI")
col2.metric("Events analyzed", len(events))
col3.metric("Timeline", f"{events['year'].min()}\u2013{events['year'].max()}")
col4.metric("Embedding backend", backend)

st.markdown("---")

# --------------------------------------------------- Section 1: summary ---
st.subheader("Evolution Summary")
s1, s2, s3 = st.columns(3)
s1.metric("Detected phases", phase_table["phase_id"].nunique())
s2.metric("Turning points", len(turning_points))
top_tp = turning_points.loc[turning_points["evolution_score"].idxmax()]
s3.metric("Largest semantic shift", f"{top_tp['date'].date()}", top_tp["title"])

st.caption(
    "TRACE does not prove OpenAI's actual internal strategy or intent - it detects "
    "changes in the semantic patterns of publicly available information. A turning "
    "point means the public narrative changed significantly according to this data "
    "and method, not that a strategy shift was officially declared on that date."
)

st.markdown("---")

# ----------------------------------------------- Section 2: timeline ------
st.subheader("Evolution Timeline")
timeline_fig = px.scatter(
    events, x="date", y=[0] * len(events), color="cluster_label",
    hover_data={"title": True, "source_type": True, "date": True, "cluster_label": False},
    height=220,
)
timeline_fig.update_traces(marker=dict(size=14, line=dict(width=1, color="white")))
timeline_fig.update_yaxes(visible=False, showticklabels=False)
timeline_fig.update_layout(showlegend=True, legend_title_text="Cluster")
for _, tp in turning_points.iterrows():
    timeline_fig.add_vline(x=tp["date"], line=dict(color="#e74c3c", dash="dash"))
st.plotly_chart(timeline_fig, width='stretch')

st.markdown("---")

# ------------------------------------------------ Section 3: semantic map -
st.subheader("Semantic Map")
xy = PCA(n_components=2, random_state=42).fit_transform(vecs)
events["x"], events["y"] = xy[:, 0], xy[:, 1]
map_fig = px.scatter(
    events, x="x", y="y", color="cluster_label",
    hover_data={"title": True, "date": True, "source_type": True, "x": False, "y": False},
    height=550,
)
map_fig.update_traces(marker=dict(size=12, line=dict(width=1, color="white")))
st.plotly_chart(map_fig, width='stretch')
st.caption(
    "Each point is one event, projected from high-dimensional embedding space into "
    "2D with PCA. Color = discovered cluster (labeled by its top TF-IDF keyword, "
    "not assigned in advance). Nearby points are semantically similar."
)

st.markdown("---")

# ------------------------------------------------- Section 4: shift chart -
st.subheader("Shift Analysis")
shift_fig = go.Figure()
shift_fig.add_trace(go.Scatter(
    x=events["date"], y=scores["evolution_score"], mode="lines+markers",
    name="evolution score", hovertext=events["title"], line=dict(color="#2c3e50"),
))
for _, tp in turning_points.iterrows():
    shift_fig.add_vline(x=tp["date"], line=dict(color="#e74c3c", dash="dash"))
shift_fig.update_layout(
    yaxis_title="evolution score (0-1, heuristic)", height=400,
    title="When did the public narrative change the most?",
)
st.plotly_chart(shift_fig, width='stretch')

with st.expander("Turning points - evidence"):
    st.dataframe(turning_points, width='stretch', hide_index=True)

st.markdown("---")

# ------------------------------------------------ Section 5: phase cards --
st.subheader("Detected Phases")
st.caption("Phase boundaries come from the turning points above - not hand-picked.")

n_phases = phase_table["phase_id"].nunique()
cols = st.columns(min(n_phases, 3))
for i, (_, row) in enumerate(phase_table.iterrows()):
    with cols[i % len(cols)]:
        st.markdown(f"**Phase {row.phase_id}**")
        st.markdown(f"{row.start_date.date()} \u2192 {row.end_date.date()}")
        st.markdown(f"*{row.n_events} events, dominant type: {row.dominant_source_type}*")
        st.markdown(f"**Keywords:** {row.top_keywords}")
        st.markdown(f"**Representative:** {row.representative_events}")
        st.markdown("")

st.markdown("---")
st.caption(
    "TRACE V1 - weakend build. Evolution score weights (0.5 semantic shift + "
    "0.3 cluster transition + 0.2 novelty) are a documented heuristic, not a "
    "validated metric. See README.md for full methodology and known limitations."
)
