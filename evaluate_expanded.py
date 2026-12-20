
import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "data/processed/evaluation_pool_expanded_judged.csv"
OUTPUT_DIR = Path("data/processed")

K = 5
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

METHODS = {
    "TF-IDF": "tfidf_rank",
    "BM25": "bm25_rank",
    "Semantic": "semantic_rank",
    "MMR (0.3)": "lambda_0.3_rank",
    "MMR (0.5)": "lambda_0.5_rank",
    "MMR (0.7)": "lambda_0.7_rank",
    "MMR (0.9)": "lambda_0.9_rank",
}


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def precision_at_k(relevances, k=5):
    return sum(r > 0 for r in relevances[:k]) / k


def recall_at_k(relevances, total_relevant, k=5):
    if total_relevant == 0:
        return np.nan
    return sum(r > 0 for r in relevances[:k]) / total_relevant


def ndcg_at_k(relevances, k=5):
    relevances = np.asarray(relevances[:k], dtype=float)

    if len(relevances) < k:
        relevances = np.pad(relevances, (0, k - len(relevances)))

    gains = (2 ** relevances) - 1
    discounts = np.log2(np.arange(2, k + 2))

    dcg = np.sum(gains / discounts)

    ideal = np.sort(relevances)[::-1]
    ideal_gains = (2 ** ideal) - 1
    idcg = np.sum(ideal_gains / discounts)

    return dcg / idcg if idcg > 0 else 0.0


def intra_list_similarity(indices, embeddings):
    if len(indices) < 2:
        return np.nan

    vectors = embeddings[indices]
    similarities = vectors @ vectors.T

    upper = similarities[np.triu_indices(len(indices), k=1)]
    return float(np.mean(upper))


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

print("Loading judged evaluation pool...")

df = pd.read_csv(INPUT_FILE)

if df["relevance"].isna().any():
    raise ValueError("Some relevance judgments are missing.")

if not df["relevance"].isin([0, 1, 2]).all():
    raise ValueError("Relevance must contain only 0, 1, or 2.")

for method, rank_col in METHODS.items():
    if rank_col not in df.columns:
        raise ValueError(f"Missing ranking column: {rank_col}")

print("Loaded:", len(df), "query-paper pairs")
print("Queries:", df["query"].nunique())


# --------------------------------------------------
# BUILD DOCUMENT TEXT AND EMBEDDINGS
# --------------------------------------------------

print("\nLoading semantic model...")

model = SentenceTransformer(MODEL_NAME)

def build_text(row):
    parts = []

    for column in ["title", "abstract", "primary_topic"]:
        value = row.get(column)

        if pd.notna(value) and str(value).strip():
            parts.append(str(value).strip())

    return " ".join(parts)


df["document_text"] = df.apply(build_text, axis=1)

# Each paper is encoded once.
unique_docs = df[["id", "document_text"]].drop_duplicates("id")
doc_ids = unique_docs["id"].tolist()

print("Encoding", len(unique_docs), "unique papers...")

doc_embeddings = model.encode(
    unique_docs["document_text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

embedding_index = {
    paper_id: i
    for i, paper_id in enumerate(doc_ids)
}


# --------------------------------------------------
# EVALUATE EACH METHOD
# --------------------------------------------------

print("\nStarting evaluation...")

per_query_results = []

for query in df["query"].unique():

    query_df = df[df["query"] == query]

    total_relevant = int((query_df["relevance"] > 0).sum())

    for method, rank_col in METHODS.items():

        retrieved = (
            query_df[query_df[rank_col].notna()]
            .sort_values(rank_col)
            .head(K)
        )

        relevances = retrieved["relevance"].astype(int).tolist()

        paper_indices = [
            embedding_index[paper_id]
            for paper_id in retrieved["id"]
        ]

        topics = retrieved["primary_topic"].dropna()
        fields = retrieved["primary_field"].dropna()
        domains = retrieved["primary_domain"].dropna()

        result = {
            "query": query,
            "method": method,
            "retrieved_count": len(retrieved),
            "relevant_in_pool": total_relevant,
            "Precision@5": precision_at_k(relevances, K),
            "Recall@5": recall_at_k(
                relevances, total_relevant, K
            ),
            "nDCG@5": ndcg_at_k(relevances, K),
            "ILS": intra_list_similarity(
                paper_indices, doc_embeddings
            ),
            "distinct_topics": topics.nunique(),
            "topic_diversity": (
                topics.nunique() / len(retrieved)
                if len(retrieved) else np.nan
            ),
            "distinct_fields": fields.nunique(),
            "distinct_domains": domains.nunique(),
        }

        per_query_results.append(result)


# --------------------------------------------------
# AGGREGATE RESULTS
# --------------------------------------------------

results = pd.DataFrame(per_query_results)

summary = (
    results.groupby("method", sort=False)
    .agg({
        "Precision@5": "mean",
        "Recall@5": "mean",
        "nDCG@5": "mean",
        "ILS": "mean",
        "distinct_topics": "mean",
        "topic_diversity": "mean",
        "distinct_fields": "mean",
        "distinct_domains": "mean",
    })
    .reset_index()
)

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

per_query_path = OUTPUT_DIR / "expanded_per_query_results.csv"
summary_path = OUTPUT_DIR / "expanded_evaluation_summary.csv"

results.to_csv(per_query_path, index=False)
summary.to_csv(summary_path, index=False)

print("\n========== EXPANDED EVALUATION ==========")

print("\nAVERAGE RESULTS:")
print(summary.round(4).to_string(index=False))

print("\nSaved:")
print(per_query_path)
print(summary_path)

print("\nEvaluation completed successfully.")

