"""
app.py - Streamlit interface for the Movie Recommendation System
(HMM, DBN and Kalman Filtering).

Run:   streamlit run app.py
"""
import contextlib
import io
import os

import pandas as pd
import streamlit as st

# make relative paths (dataset/, results.csv) work from any launch directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from data_utils import DATA_PATH, N_TRAIN, load_data, user_sequences  # noqa: E402
from main import build_models, ensure_dataset, evaluate                # noqa: E402

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

GENRE_FREE = ("HMM", "Baseline: global mean", "Baseline: user mean")


# --------------------------------------------------------------------------
# Cached loading / training
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading dataset...")
def get_data():
    ensure_dataset()
    data = load_data()
    seqs = user_sequences(data)
    catalog = (data.drop_duplicates("movie_id")[["movie_id", "movie_title", "genre"]]
               .sort_values("movie_title").reset_index(drop=True))
    avg = data.groupby("movie_id").rating.mean().rename("avg_rating")
    catalog = catalog.merge(avg, on="movie_id")
    return data, seqs, catalog


@st.cache_resource(show_spinner="Training models (HMM Baum-Welch takes a little while the first time)...")
def get_models():
    data, seqs, _ = get_data()
    train_seqs = {u: s[:N_TRAIN] for u, s in seqs.items()}
    return {m.name: m for m in build_models(train_seqs)}


def recommend(model, history, rated_ids, catalog, top_n, genre_filter):
    """Score every unseen movie. Kalman/DBN score by genre, so ties inside a
    genre are broken by the movie's average rating across all users."""
    cand = catalog[~catalog.movie_id.isin(rated_ids)].copy()
    if genre_filter:
        cand = cand[cand.genre.isin(genre_filter)]
    genre_score = {g: model.predict(history, g) for g in cand.genre.unique()}
    cand["predicted_rating"] = cand.genre.map(genre_score).round(2)
    cand = cand.sort_values(["predicted_rating", "avg_rating"], ascending=False)
    cand["avg_rating"] = cand.avg_rating.round(2)
    return cand.head(top_n).reset_index(drop=True)


def show_recs(cand, model_name):
    out = cand.rename(columns={"movie_title": "Movie", "genre": "Genre",
                               "predicted_rating": "Predicted rating",
                               "avg_rating": "Avg rating (all users)"})
    out.index = out.index + 1
    st.dataframe(out[["Movie", "Genre", "Predicted rating", "Avg rating (all users)"]],
                 use_container_width=True)
    if model_name in GENRE_FREE:
        st.warning(f"**{model_name}** ignores genre, so every movie gets the same predicted "
                   "rating (order is just by popularity). Use **Kalman** or **DBN** for "
                   "genre-aware recommendations.")


data, seqs, catalog = get_data()
models = get_models()
all_genres = sorted(catalog.genre.unique())

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("🎬 Movie Recommendation System")
st.caption("Probabilistic sequential models: Hidden Markov Model · Dynamic Bayesian Network · "
           "Kalman Filter  |  synthetic dataset: 1000 users × 200 movies × 10 genres")

tab_rec, tab_pred, tab_cmp, tab_about = st.tabs(
    ["🎯 Recommend", "🔮 Predict a rating", "📊 Model comparison", "ℹ️ About"])

# --------------------------------------------------------------------------
# Tab 1: Recommend
# --------------------------------------------------------------------------
with tab_rec:
    c1, c2, c3 = st.columns([2, 2, 1])
    source = c1.radio("Who are we recommending for?",
                      ["Existing user", "New user (rate movies yourself)"], horizontal=True)
    model_name = c2.selectbox("Model", list(models), index=list(models).index("Kalman"))
    top_n = c3.slider("Top N", 3, 20, 5)
    genre_filter = st.multiselect("Limit to genres (optional)", all_genres)
    model = models[model_name]

    if source == "Existing user":
        uid = st.number_input("User ID", min_value=int(min(seqs)), max_value=int(max(seqs)),
                              value=5, step=1)
        history = seqs[int(uid)]
        rated = set(data[data.user_id == uid].movie_id)

        st.subheader(f"Top {top_n} recommendations for user {int(uid)} ({model_name})")
        cand = recommend(model, history, rated, catalog, top_n, genre_filter)
        show_recs(cand, model_name)

        with st.expander("This user's rating history", expanded=False):
            h = pd.DataFrame(history, columns=["Genre", "Rating"])
            h.index = h.index + 1
            a, b = st.columns(2)
            a.markdown("**Average rating per genre**")
            a.bar_chart(h.groupby("Genre").Rating.mean())
            b.markdown("**Rating over time (mood drift)**")
            b.line_chart(h.Rating)
    else:
        if "new_hist" not in st.session_state:
            st.session_state.new_hist = []

        st.markdown("**Add movies you have watched and rate them**")
        a, b, c, d = st.columns([1.3, 2.5, 1.5, 1])
        g = a.selectbox("Genre", all_genres, key="ng")
        titles = catalog[catalog.genre == g]
        mt = b.selectbox("Movie", titles.movie_title, key="nm")
        rt = c.select_slider("Rating", options=[x / 2 for x in range(1, 11)], value=4.0, key="nr")
        d.write("")
        d.write("")
        if d.button("➕ Add", use_container_width=True):
            row = titles[titles.movie_title == mt].iloc[0]
            if row.movie_id not in [x["movie_id"] for x in st.session_state.new_hist]:
                st.session_state.new_hist.append(
                    {"movie_id": int(row.movie_id), "Movie": mt, "Genre": g, "Rating": rt})
            st.rerun()

        hist = st.session_state.new_hist
        if not hist:
            st.info("Add at least one rating to get recommendations. The order you add "
                    "them in matters - later ratings count as more recent.")
        else:
            st.dataframe(pd.DataFrame(hist)[["Movie", "Genre", "Rating"]],
                         use_container_width=True, hide_index=True)
            if st.button("🗑️ Clear my ratings"):
                st.session_state.new_hist = []
                st.rerun()
            history = [(x["Genre"], x["Rating"]) for x in hist]
            rated = {x["movie_id"] for x in hist}
            st.subheader(f"Top {top_n} recommendations ({model_name})")
            show_recs(recommend(model, history, rated, catalog, top_n, genre_filter), model_name)

# --------------------------------------------------------------------------
# Tab 2: Predict a rating
# --------------------------------------------------------------------------
with tab_pred:
    st.markdown("Compare what each model predicts for a specific user and movie, "
                "using all of that user's ratings so far.")
    a, b = st.columns(2)
    u2 = a.number_input("User ID", min_value=int(min(seqs)), max_value=int(max(seqs)),
                        value=1, step=1, key="u2")
    movie2 = b.selectbox("Movie", catalog.movie_title, key="m2")
    row = catalog[catalog.movie_title == movie2].iloc[0]
    hist2 = seqs[int(u2)]
    actual = data[(data.user_id == u2) & (data.movie_id == row.movie_id)].rating
    res = pd.DataFrame({"Model": list(models),
                        "Predicted rating": [round(m.predict(hist2, row.genre), 2)
                                             for m in models.values()]})
    st.write(f"**{movie2}** ({row.genre})")
    st.dataframe(res, hide_index=True, use_container_width=True)
    if len(actual):
        st.success(f"User {int(u2)} actually rated this movie **{actual.iloc[0]}**.")
    else:
        st.caption("This user has not rated this movie.")

# --------------------------------------------------------------------------
# Tab 3: Model comparison
# --------------------------------------------------------------------------
with tab_cmp:
    st.markdown(f"Time-based split: first **{N_TRAIN}** ratings per user train the models, "
                "the rest are test ratings, predicted walk-forward. Lower error is better.")
    if os.path.exists("results.csv"):
        res = pd.read_csv("results.csv")
        a, b = st.columns([1, 2])
        a.dataframe(res, hide_index=True, use_container_width=True)
        b.bar_chart(res.set_index("Model")[["MAE", "RMSE"]])
        best = res.loc[res.MAE.idxmin(), "Model"]
        st.caption(f"Best MAE: **{best}**")
    if st.button("🔄 Re-run evaluation (takes a minute)"):
        with st.spinner("Evaluating all models..."):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                evaluate()
        st.code(buf.getvalue())
        st.info("results.csv and results.png updated. Refresh the page to see the new chart.")
    if os.path.exists("results.png"):
        st.image("results.png", caption="Saved evaluation chart (results.png)")
    st.markdown("**HMM hidden mood states learned from the data**")
    st.code(models["HMM"].describe())

# --------------------------------------------------------------------------
# Tab 4: About
# --------------------------------------------------------------------------
with tab_about:
    st.markdown("""
| Model | Idea | Uses genre? |
|---|---|---|
| **HMM** | 3 hidden mood states (low / medium / high), Baum-Welch implemented from scratch | No |
| **DBN** | previous rating bucket + genre affinity → current rating bucket, CPT learned by counting | Yes |
| **Kalman** | user-level rating filter, then a per-genre filter started from that level | Yes |

**Note:** the dataset is simulated (hidden preferred genre, personal bias, drifting mood), not
collected from real viewers. Within one genre, Kalman and DBN give the same score, so the
interface orders those movies by their average rating.
""")
