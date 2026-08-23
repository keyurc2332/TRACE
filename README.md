# TRACE — Tracing Organizational Evolution Through Public Digital Footprints

**Research question:** Can semantic embeddings and temporal analysis automatically discover how an organization evolved over time, using only its publicly available events — *without* us hand-defining the phases first?

**First case study:** OpenAI (2015–2026).

**Framing, up front:** this project does not claim "AI discovered OpenAI's history." It tests whether embeddings and temporal analysis can detect meaningful shifts in an organization's *public narrative* - without manually defining its phases first. Those are different claims, and only the second one is what TRACE actually does.

TRACE takes a chronological set of public events (research releases, product launches, company/structure changes, safety work, infrastructure), embeds them, and looks for *where the public narrative shifts most*. It does not decide the phases in advance — it detects candidate shifts, and we interpret and label them afterward.

## What TRACE is / is not

It **is** a small data/ML experiment combining embeddings, semantic similarity, clustering, temporal window analysis, change detection, and visualization.

It is **not** a chatbot, a RAG app, an LLM wrapper that "summarizes history," or a manually categorized timeline. The intelligence comes from the analysis pipeline; an LLM may *optionally* be used later only to help label discovered phases.

## At a glance

Example output from the offline GloVe run (fully reproducible below, no model download needed). Run with `sbert` for the recommended embeddings; filenames will read `*_sbert.png` instead of `*_glove.png`.

**Evolution shift score over time** - where did the public narrative change the most?
![Evolution shift score](outputs/figures/shift_score_glove.png)

**Detected phases** - cut automatically at the turning points above, not hand-picked:
![Detected phases](outputs/figures/phase_timeline_glove.png)

**Semantic evolution map** - each point is one event, projected into 2D; color = discovered cluster:
![Semantic map](outputs/figures/semantic_map_glove.png)

## Key Findings

Three findings held up independently across two structurally different embedding methods (GloVe static vectors, SBERT transformer embeddings) — that cross-validation is the strongest evidence TRACE has produced:

1. **November 2023 is the strongest boundary detected in TRACE's analyzed event corpus.** GloVe flags the Sam Altman firing (Nov 17); SBERT independently flags DevDay eight days earlier (Nov 6). Different anchor events, same eleven-day window - providing evidence that this period is not an artifact of a single embedding representation.
2. **Governance/structural events form their own semantically distinct cluster.** In both PCA projections, Company-type events (funding, restructuring, leadership) sit visibly apart from research and product events, regardless of embedding method.
3. **The 2024-2026 "mega-phase" is evidence of a methodological limit, not a real flat era - confirmed by both backends.** Investigated directly (see below): GloVe's version of the phase pulls from all 4 discovered clusters at 0.84 normalized entropy; SBERT's version - on the corrected, final dataset - pulls from 4 of 5 clusters at **0.91** normalized entropy (41/26/26/7% split). Both are high internal diversity, not a homogeneous blob, and SBERT's number is the stronger of the two. The likely explanation is that detecting only the top 5 turning points across 2015-2026 let the strongest 5 shifts (which all land before mid-2024) crowd out smaller real shifts inside the tail, not that OpenAI's public narrative genuinely stopped changing.

## Pipeline

```
events CSV -> preprocess -> embeddings -> [similarity | clustering | 2D reduction]
           -> temporal window analysis -> turning-point detection
           -> phase segmentation -> visualization
```

## Status

| Stage | Description | State |
|-------|-------------|-------|
| A | Data prep: clean, sort, build embedding text | done |
| B | Generate embeddings (pluggable: sbert/openai/glove/tfidf) | done |
| C | Similarity + 2D semantic map + shift chart | done |
| D | K-Means clustering (k = 3-6, silhouette-selected) | done |
| E | Turning-point detection (evolution shift score) | done |
| F | Phase segmentation + TF-IDF keyword labeling | done |
| G | Streamlit app | done |

## Quickstart

```bash
pip install -r requirements.txt
python data/raw/build_dataset.py      # regenerates data/raw/openai_events.csv (already built)
python src/preprocess.py              # -> data/processed/events_clean.csv
python src/embeddings.py --backend sbert   # default, best free semantics (downloads MiniLM, ~90MB)
python run_analysis.py sbert          # Stages B-E: 3 static PNGs + outputs/reports/events_scored.csv
python make_interactive.py sbert      # same analysis, interactive Plotly HTML
python src/phases.py sbert            # Stage F: phase segmentation + keyword evidence -> console + 2 CSVs
python make_phase_chart.py sbert      # Stage F visual: phase timeline PNG
streamlit run app.py -- sbert         # Stage G: interactive dashboard (note the -- before the backend name)
```

Swap `sbert` for `glove` or `tfidf` anywhere above to run fully offline with no model download. `openai` is also available if you have an API key (see `.env.example`).

## Repo map

Kept in sync with the actual files in this zip.

```
data/raw/build_dataset.py    generates data/raw/openai_events.csv (66-event curated OpenAI dataset)
data/raw/openai_events.csv   the dataset itself
data/processed/events_clean.csv  Stage A output (created by src/preprocess.py)
src/preprocess.py            Stage A: clean, sort, build embedding text
src/embeddings.py            Stage B: pluggable backends (sbert/openai/glove/tfidf) + disk caching
src/analysis.py              Stages C-E: rolling shift, novelty, K-Means, evolution score, turning points
src/phases.py                Stage F: cut timeline at turning points, TF-IDF keywords per phase,
                              plus an automated investigation of unusually large phases (checks
                              whether the phase is internally diverse - a sign of undetected
                              sub-shifts - or genuinely homogeneous)
run_analysis.py              driver: runs B-E, saves 3 static PNGs + outputs/reports/events_scored.csv
make_interactive.py          driver: same analysis, saves interactive Plotly HTML
make_phase_chart.py          driver: runs Stage F, saves the phase timeline PNG
app.py                       Stage G: Streamlit dashboard running the full pipeline live
outputs/figures/             all PNG + HTML visuals land here
outputs/reports/             scored events + phase summary CSVs land here.
                              Filenames carry a _glove or _sbert suffix so you
                              can tell which embedding backend produced them;
                              a fresh run overwrites the matching suffix, not
                              the other one.
requirements.txt, .gitignore, .env.example
```

## Dataset

`data/raw/openai_events.csv` - 66 hand-curated events, 2015-2026, spanning Research / Product / Company / Safety / Infrastructure.

**Sourcing.** Every event carries its own `source` URL rather than a generic newsroom link. 60 of 66 point directly to the relevant `openai.com/index/...` post. The remaining 7 are labeled `secondary source` in the `notes` column, with a reason each time - events with no OpenAI blog post to link to (funding rounds, legal/personnel matters, a livestreamed-only announcement, the Oct 2025 recapitalization) use a reputable news source instead. This is expected, not a gap: OpenAI doesn't blog about its own cap-table changes or livestream Q&As verbatim. **No event in the dataset is unverified or approximate as of this pass** - every entry has either a primary or a clearly-justified secondary source.

**2025-2026 events are real, not speculative.** An earlier pass of this dataset flagged several 2025-2026 GPT releases as unverified/approximate. They've since been checked against OpenAI's own blog and cross-referenced against independent reporting (TechCrunch, CNBC, Axios, Wikipedia) - GPT-5.1 through GPT-5.6 all have confirmed dates and primary sources, including GPT-5.3-Codex, which was the last holdout (its primary source is `openai.com/index/introducing-gpt-5-3-codex/`).

## Evolution shift score

A documented **heuristic** for V1, not a validated metric:

```
evolution_score = 0.5 * semantic_shift + 0.3 * cluster_transition + 0.2 * novelty
```

Weights are a starting guess and should be treated as such. `cluster_transition` compares the **distribution** of cluster labels between the previous and next windows using Jensen-Shannon divergence, not just which labels are present. This matters because a window can keep the same *set* of clusters present while its *composition* flips entirely (e.g. 80% research / 20% product becoming 20% research / 80% product) - a set-based comparison would miss that shift entirely. An earlier version of this metric used simple set overlap and missed exactly this kind of case.

## What Stage F found — cross-checked across two embedding methods

TRACE was run twice: once with GloVe (offline, static word vectors) and once with the real recommended backend, SBERT (`all-MiniLM-L6-v2`, transformer sentence embeddings). Comparing the two is more informative than either run alone, because it shows which turning points are a real signal in the data versus an artifact of one embedding choice.

**Turning points, side by side (final dataset, both backends):**

| # | GloVe | SBERT (recommended) |
|---|---|---|
| 1 | GPT-1 (2018-06) | GPT-3 paper (2020-05) |
| 2 | OpenAI API (2020-06) | DALL-E and CLIP (2021-01) |
| 3 | Voice and vision in ChatGPT (2023-09) | Whisper (2022-09) |
| 4 | Sam Altman removed as CEO (2023-11-17) | DevDay: GPT-4 Turbo and GPTs (2023-11-06) |
| 5 | o1-preview (2024-09) | o1-preview (2024-09) |

Rows 1-3 land on different specific events, but often within months of each other, so treat them as "something changed in this general window" rather than exact-date claims. Row 4 is the one worth trusting most: both methods independently flagged **the same eleven-day window in November 2023** (DevDay on the 6th, the board firing Altman on the 17th) as one of the strongest shifts detected in this analyzed event corpus. Row 5 is a bonus: both backends now agree exactly, down to the event, on o1-preview (Sep 2024) as the fifth turning point. Two out of five turning points landing on the identical event, and a third pair landing eleven days apart, is stronger cross-backend agreement than either run alone would suggest.

**Phase segmentation agrees too.** Both runs independently isolate a short, distinct "leadership crisis" phase bounded by that same November 2023 window:
- GloVe: Phase 4, 2023-11-17 to 2024-07-18, 5 events, keywords `gpt, altman, sam, sam altman, gpt 4o, 4o`
- SBERT: Phase 4, 2023-11-06 to 2024-07-18, 6 events, keywords `gpt, altman, sam, sam altman, gpt 4o, 4o`

**Silhouette scores.** SBERT's best silhouette (k=5, 0.084) is close to GloVe's best (k=4, 0.090) - neither backend produces dramatically tighter clusters by this measure on the final dataset. Where SBERT clearly wins is separation magnitude in the shift score itself: `semantic_shift` values at SBERT turning points run 0.40-0.45, versus 0.04-0.07 for the same metric under GloVe. In plain terms, SBERT draws a much sharper line between "before" and "after" a turning point, even though its overall cluster structure isn't measurably tighter. Both observations are worth reporting rather than assuming the more sophisticated embedding model automatically wins on every axis.

**A limitation worth stating plainly.** Some detected phases are short (GloVe's Phase 1 is only 4 months / 3 events) because two turning points happened to land close together in time. A short phase isn't wrong, but it shouldn't be read as an "era" with the same weight as a 15-event, multi-year phase - it's a narrower claim about a brief cluster of related events.

**SBERT's full phase table** (66 total events, k=5 clusters, final dataset):

| Phase | Span | n | Top keywords | Representative events |
|---|---|---|---|---|
| 0 | 2015-12 to 2020-04 | 15 | gpt, release, ai, dota, profit, training | OpenAI Five; OpenAI beats Dota 2 pros; OpenAI founded |
| 1 | 2020-05 to 2020-09 | 3 | gpt, api, license, microsoft, exclusive, shot | Microsoft exclusive GPT-3 license; OpenAI API; GPT-3 paper |
| 2 | 2021-01 to 2022-04 | 5 | dall, codex, images, images text, text, api | Codex powers GitHub Copilot; DALL-E and CLIP; DALL-E 2 |
| 3 | 2022-09 to 2023-10 | 10 | chatgpt, whisper, gpt, api, image, dall | ChatGPT & Whisper APIs; Voice and vision in ChatGPT; ChatGPT plugins |
| 4 | 2023-11 to 2024-07 | 6 | gpt, altman, sam, sam altman, gpt 4o, 4o | GPT-4o; GPT-4o mini; DevDay: GPT-4 Turbo and GPTs |
| 5 | 2024-09 to 2026-07 | 27 | gpt, chatgpt, o3, model, release, pro | GPT-5.2; GPT-5.3-Codex; GPT-5.4 (Thinking and Pro) |

**The 2024-2026 mega-phase, investigated rather than left as an open question.** With ~41% of the dataset landing in one final phase, the obvious question is whether that's a real finding or the method failing to separate real sub-shifts. `src/phases.py` now checks this directly: it looks at how many of the globally-discovered clusters appear *inside* that one phase, and how evenly events are spread across them (normalized entropy). Both backends were run and both point the same direction:

| Backend | Phase 5 size | Clusters present | Normalized entropy |
|---|---|---|---|
| GloVe | 27/66 (41%) | 4 of 4 | 0.84 |
| SBERT | 27/66 (41%) | 4 of 5 | **0.91** |

0 = one cluster, 1 = perfectly even split. Both runs show high internal diversity, not a single homogeneous blob - SBERT's version, on the exact events breakdown 41/26/26/7% across four different clusters, is the stronger of the two. **That result favors the methodological-limitation explanation, not the "genuinely flat era" one:** real sub-structure likely exists inside 2024-2026, but detecting only the top 5 turning points across the whole 2015-2026 timeline meant the strongest 5 shifts all happened to fall before mid-2024, crowding out whatever smaller shifts exist inside the tail. Increasing `top_n` (see the Streamlit sidebar, or the `top_n` parameter in `src/analysis.py`) would very likely resolve at least one more phase boundary inside this window - that's a concrete, falsifiable next step rather than a shrug.

**A third cross-backend agreement, visible in the semantic maps.** In both the GloVe and SBERT 2D projections (`outputs/figures/semantic_map_glove.png` / `semantic_map_sbert.png`), the Company/governance cluster sits visibly apart from the rest of the plot rather than blending in - it's the most spatially distinct group in both runs, independent of which corner of the plot it lands in (PCA orientation is arbitrary; separation isn't). Company/structural events (funding, restructuring, leadership changes) read as genuinely different in embedding space from research and product events, and that holds regardless of embedding method.

**Cluster and phase keywords are TF-IDF-based, with corpus-wide terms excluded.** An earlier version labeled each cluster by its dominant `source_type` (Research/Product/Company/etc), which made most cluster legends read "Product-leaning" and told you nothing, since 31 of 66 events are tagged Product. Both `run_analysis.py` (cluster labels) and `src/phases.py` (phase keywords) now extract the single or top-N highest-scoring TF-IDF keyword(s) instead, with two families of term excluded: "openai" (appears in nearly every event, never discriminates) and the `Category: X` values themselves - research/product/company/safety/infrastructure - since those are literally injected into every event's embedding text and are redundant with the `dominant_source_type` column shown right next to them. Fixing the second exclusion changed real output: Phase 0's keywords went from a generic `ai, gym, charter` to the much more specific `reinforcement, learning, reinforcement learning` - an actually accurate description of OpenAI's earliest public era.

## Reproducibility

```
data (66 events, 2015-2026) -> embeddings -> clustering -> turning points -> phases
```

| Parameter | Value | Where set |
|---|---|---|
| Dataset size | 66 events, all with a resolved source (primary or labeled secondary) | `data/raw/openai_events.csv` |
| Time period | 2015-12-11 to 2026-07-09 | same |
| Embedding models tested | GloVe (static, offline), SBERT `all-MiniLM-L6-v2` (recommended), TF-IDF (offline baseline) | `--backend` flag on every script |
| Rolling window size | 5 events on each side (default) | `window` param in `src/analysis.py` |
| Number of clusters (k) | Selected by highest silhouette score over k=3..6, not fixed in advance | `best_kmeans()` in `src/analysis.py` |
| Evolution score formula | `0.5 * semantic_shift + 0.3 * cluster_transition (JS divergence) + 0.2 * novelty` | documented heuristic, see below |

Re-running any script end to end (`python src/preprocess.py && python run_analysis.py sbert && python src/phases.py sbert`) regenerates every number and figure in this README from the raw CSV - nothing here is hand-edited output.

## Important scientific limitation

TRACE does **not** prove an organization's actual internal strategy or intent. It only analyzes changes in the *semantic patterns of publicly available information*. A detected turning point means the public narrative or event distribution changed significantly **according to the chosen data and method** - not that "the organization officially changed strategy on this date." Results are sensitive to which events are included and how they're described.

## Tech stack

Python, pandas, NumPy, scikit-learn, SciPy, sentence-transformers (default) / OpenAI embeddings / GloVe / TF-IDF, PCA, Plotly, matplotlib