
import ast
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="MovieIQ", layout="wide")
st.title("MovieIQ — Film Success Analytics & Predictor")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "movies_clean.csv"
ASSETS_DIR = BASE_DIR / "assets"
ARTIFACT_PATH = BASE_DIR / "model_artifacts.joblib"


def extract_genre_names(val) -> list[str]:
    if isinstance(val, list):
        items = val
    elif pd.isna(val):
        return []
    else:
        text = str(val).strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
            items = parsed if isinstance(parsed, list) else [parsed]
        except (ValueError, SyntaxError):
            sep = "|" if "|" in text else ","
            items = [g.strip() for g in text.split(sep)]

    names = []
    for item in items:
        if isinstance(item, dict) and "name" in item:
            names.append(str(item["name"]).strip())
        else:
            s = str(item).strip()
            if s:
                names.append(s)
    return names


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["genre_names"] = df["genres"].apply(extract_genre_names)
    return df


if not DATA_PATH.exists():
    st.error(f"Could not find {DATA_PATH}. Run the data pipeline first.")
    st.stop()

df = load_data(DATA_PATH)
all_genres = sorted({g for row in df["genre_names"] for g in row})

# --- Sidebar Filters ---
st.sidebar.header("Filters")
selected_genres = st.sidebar.multiselect("Genres", all_genres, default=all_genres)
min_vote = st.sidebar.slider("Minimum Vote Average", 0.0, 10.0, 3.0, 0.1)

filtered = df[df["vote_average"] >= min_vote]
if selected_genres:
    filtered = filtered[
        filtered["genre_names"].apply(lambda gs: any(g in selected_genres for g in gs))
    ]

# --- KPI Row ---
c1, c2, c3 = st.columns(3)
c1.metric("Movies (Filtered)", len(filtered))
c2.metric("Success Rate", f"{filtered['success'].mean():.1%}" if len(filtered) else "N/A")
c3.metric("Median Budget", f"${filtered['budget'].median():,.0f}" if len(filtered) else "N/A")

# --- Filtered EDA Charts ---
st.subheader("Exploratory Data Analysis")
col_a, col_b = st.columns(2)
with col_a:
    fig, ax = plt.subplots(figsize=(6, 4))
    if len(filtered):
        sns.scatterplot(
            data=filtered,
            x="budget",
            y="revenue",
            hue="success",
            alpha=0.5,
            palette={0: "#d95f02", 1: "#1b9e77"},
            ax=ax,
        )
        max_val = max(filtered["budget"].max(), filtered["revenue"].max())
        ax.plot([0, max_val], [0, max_val], "--", color="gray", label="Break-even")
        ax.legend()
    ax.set_title("Budget vs. Revenue (Filtered)")
    st.pyplot(fig)
    plt.close(fig)

with col_b:
    if (ASSETS_DIR / "stage2_correlation_heatmap.png").exists():
        st.image(
            str(ASSETS_DIR / "stage2_correlation_heatmap.png"),
            caption="Full-Dataset Correlation Heatmap",
        )

# --- Statistical Tests ---
st.subheader("Statistical Testing Summary")
s1, s2, s3 = st.columns(3)
s1.metric("T-Test (Popularity)", "p = 0.0397", "Significant (α = 0.05)")
s2.metric("T-Test (Vote Avg)", "p = 0.2938", "Not Significant")
s3.metric("Chi-Square (Genre)", "p = 0.9881", "Not Significant")

# --- Model Evaluation Artifacts ---
st.subheader("Random Forest Model Evaluation")
m_col1, m_col2 = st.columns(2)
with m_col1:
    if (ASSETS_DIR / "stage4_confusion_matrix.png").exists():
        st.image(str(ASSETS_DIR / "stage4_confusion_matrix.png"), caption="Confusion Matrix")
with m_col2:
    if (ASSETS_DIR / "stage4_feature_importance.png").exists():
        st.image(str(ASSETS_DIR / "stage4_feature_importance.png"), caption="Feature Importance")

# --- Live Prediction Form ---
st.subheader("Predict Movie Success")
if not ARTIFACT_PATH.exists():
    st.warning("Run the model training script first to create model_artifacts.joblib.")
else:
    artifacts = joblib.load(ARTIFACT_PATH)
    model = artifacts["model"]
    genre_classes = artifacts["genre_classes"]
    feature_columns = artifacts["feature_columns"]

    with st.form("predict_form"):
        budget = st.number_input("Budget ($)", min_value=100_000, value=100_000_000, step=1_000_000)
        popularity = st.number_input("Popularity", min_value=0.0, value=50.0, step=1.0)
        runtime = st.number_input("Runtime (minutes)", min_value=60, value=130, step=1)
        vote_average = st.slider("Vote Average", 0.0, 10.0, 6.0, 0.1)
        chosen_genres = st.multiselect("Genres", genre_classes)
        submitted = st.form_submit_button("Predict Success")

    if submitted:
        row = {col: 0.0 for col in feature_columns}
        row["budget"] = float(budget)
        row["popularity"] = float(popularity)
        row["runtime"] = float(runtime)
        row["vote_average"] = float(vote_average)
        for g in chosen_genres:
            col_name = f"genre_{g}"
            if col_name in row:
                row[col_name] = 1.0

        X_new = pd.DataFrame([row])[feature_columns]
        pred = int(model.predict(X_new)[0])
        prob = float(model.predict_proba(X_new)[0][1])

        if pred == 1:
            st.success(f"Predicted: **Success (1)** — Estimated Probability: **{prob:.1%}**")
        else:
            st.error(f"Predicted: **Not Successful (0)** — Estimated Probability: **{prob:.1%}**")

