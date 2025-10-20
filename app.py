import streamlit as st
import pandas as pd
import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Config ----------
THRESHOLD = 0.9
MODEL_NAME = "multi-qa-MiniLM-L6-cos-v1"

# Load model once
@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)

model = load_model()

# Helpers
def summarize_values(series, sample_size=10):
    values = series.dropna().astype(str).unique()[:sample_size]
    if pd.api.types.is_numeric_dtype(series):
        return f"numeric; mean={series.mean():.2f}; min={series.min():.2f}; max={series.max():.2f}"
    return ", ".join(values)

def embed_text(text):
    return model.encode(text)

def combine_scores(sim_name, sim_val):
    if sim_val >= 0.9:
        w_name, w_val = 0.1, 0.9
    elif sim_val <= 0.5:
        w_name, w_val = 0.6, 0.4
    else:
        w_name, w_val = 0.4, 0.6
    return w_name * sim_name + w_val * sim_val

# ---------- Streamlit UI ----------
st.set_page_config(
    page_title="AI CSV Column Matcher",
    layout="wide"
)

st.title("🔗 AI CSV Column Matcher")

st.write("Upload two CSV files. The tool will detect similar columns, show confidence scores, and let you download merged results.")

file1 = st.file_uploader("Upload File 1 (CSV)", type=["csv"])
file2 = st.file_uploader("Upload File 2 (CSV)", type=["csv"])

if file1 and file2:
    df1 = pd.read_csv(file1)
    df2 = pd.read_csv(file2)

    matches = []
    used_cols1, used_cols2 = set(), set()

    # Compare all column pairs
    for c1 in df1.columns:
        for c2 in df2.columns:
            name_vec1 = embed_text(c1)
            name_vec2 = embed_text(c2)
            sim_name = cosine_similarity([name_vec1], [name_vec2])[0][0]

            val_vec1 = embed_text(summarize_values(df1[c1]))
            val_vec2 = embed_text(summarize_values(df2[c2]))
            sim_val = cosine_similarity([val_vec1], [val_vec2])[0][0]

            final_score = combine_scores(sim_name, sim_val)

            matches.append({
                "File1_Column": c1,
                "File2_Column": c2,
                "Name_Sim": round(float(sim_name), 3),
                "Value_Sim": round(float(sim_val), 3),
                "Confidence": round(float(final_score), 3)
            })

    # Convert to DataFrame for display
    matches_df = pd.DataFrame(matches).sort_values("Confidence", ascending=False)
    st.subheader("📊 Column Matches")
    st.dataframe(matches_df, use_container_width=True)

    # Select strong matches
    strong_matches = matches_df[matches_df["Confidence"] >= THRESHOLD]
    schema = {"matches": [], "unmatched": []}

    for _, row in strong_matches.iterrows():
        schema["matches"].append({
            "final_name": row["File1_Column"],
            "file1": row["File1_Column"],
            "file2": row["File2_Column"],
            "confidence": row["Confidence"]
        })

    # Merge
    if schema["matches"]:
        # Collect all file1 ↔ file2 match pairs
        left_keys  = [m["file1"] for m in schema["matches"]]
        right_keys = [m["file2"] for m in schema["matches"]]

        merged = pd.merge(
            df1,
            df2,
            left_on=left_keys,
            right_on=right_keys,
            how="outer",
            suffixes=("", "_drop")
        )

        # Remove duplicate columns from df2 side (those that end with _drop)
        merged = merged[[c for c in merged.columns if not c.endswith("_drop")]]

        # Also drop the extra join-key columns from df2 (keep file1 names only)
        for f2, f1 in zip(right_keys, left_keys):
            if f2 != f1 and f2 in merged.columns:
                merged.drop(columns=[f2], inplace=True)

    else:
        merged = pd.concat([df1, df2], axis=1)


    # Download buttons
    st.subheader("⬇️ Download Results")
    st.download_button("Download Merged CSV", data=merged.to_csv(index=False), file_name="merged.csv", mime="text/csv")
    st.download_button("Download Schema JSON", data=json.dumps(schema, indent=2), file_name="schema.json", mime="application/json")
