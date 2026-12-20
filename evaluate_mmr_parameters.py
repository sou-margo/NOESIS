
import json
import itertools
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

with open("data/processed/noesis_processed.json", "r", encoding="utf-8") as file:
    papers = json.load(file)

df = pd.read_csv("data/processed/mmr_parameter_pool_judged.csv")

lambdas = [0.3, 0.5, 0.7, 0.9]
queries = df["query"].dropna().unique()

print(f"Loaded {len(papers)} papers.")
print(f"Loaded {len(df)} query-paper pairs.")
print(f"Queries: {len(queries)}")


# --------------------------------------------------
# 2. Validate relevance judgments
# --------------------------------------------------

df["relevance"] = pd.to_numeric(df["relevance"], errors="coerce")

if df["relevance"].isna().any():
    missing = df[df["relevance"].isna()]
    print(f"\nERROR: {len(missing)} relevance judgments are missing.")
    print("Complete all relevance labels before continuing.")
    raise SystemExit

if not df["relevance"].isin([0, 1, 2]).all():
    raise ValueError("Relevance labels must be 0, 1, or 2.")


# --------------------------------------------------
# 3. Prepare paper metadata
# --------------------------------------------------

paper_lookup = {
    str(paper["id"]): paper
    for paper in papers
}

# Get unique document texts for embedding
texts = []
text_to_id = {}

for paper in papers:
    paper_id = str(paper["id"])
    text = paper["document_text"]

    texts.append(text)
    text_to_id[paper_id] = text


# --------------------------------------------------
# 4. Generate document embeddings
# --------------------------------------------------

print("\nLoading semantic model...")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embeddings = model.encode(
    texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

embedding_lookup = {
    str(papers[i]["id"]): embeddings[i]
    for i in range(len(papers))
}

print("Embeddings generated.")


# --------------------------------------------------
# 5. Evaluation functions
# --------------------------------------------------

def precision_at_k(relevances, k=5):
    top = relevances[:k]
    return sum(r > 0 for r in top) / k


def recall_at_k(relevances, total_relevant, k=5):
    if total_relevant == 0:
        return 0.0

    top = relevances[:k]
    retrieved_relevant = sum(r > 0 for r in top)

    return retrieved_relevant / total_relevant


def ndcg_at_k(relevances, k=5):
    gains = [
        (2 ** relevance - 1) / np.log2(position + 2)
        for position, relevance in enumerate(relevances[:k])
    ]

    dcg = sum(gains)

    ideal = sorted(relevances, reverse=True)[:k]

    ideal_gains = [
        (2 ** relevance - 1) / np.log2(position + 2)
        for position, relevance in enumerate(ideal)
    ]

    idcg = sum(ideal_gains)

    return dcg / idcg if idcg > 0 else 0.0


def intra_list_similarity(paper_ids):
    vectors = [
        embedding_lookup[paper_id]
        for paper_id in paper_ids
        if paper_id in embedding_lookup
    ]

    if len(vectors) < 2:
        return 0.0

    similarities = []

    for a, b in itertools.combinations(vectors, 2):
        similarities.append(float(np.dot(a, b)))

    return float(np.mean(similarities))


def topic_metrics(paper_ids):
    topics = []

    for paper_id in paper_ids:
        paper = paper_lookup.get(paper_id)

        if paper:
            topic = paper.get("primary_topic")

            if isinstance(topic, str) and topic.strip():
                topics.append(topic.strip())

    distinct = len(set(topics))
    known = len(topics)

    diversity = distinct / known if known else 0.0

    return distinct, diversity


# --------------------------------------------------
# 6. Evaluate each lambda and query
# --------------------------------------------------

results = []

for query in queries:

    query_df = df[df["query"] == query].copy()

    # Relevant papers in the complete judged pool for this query
    total_relevant = int((query_df["relevance"] > 0).sum())

    print(f"\nEvaluating: {query}")

    for lam in lambdas:

        rank_column = f"lambda_{lam}_rank"

        if rank_column not in query_df.columns:
            raise ValueError(f"Missing column: {rank_column}")

        retrieved = query_df.dropna(subset=[rank_column])
        retrieved = retrieved.sort_values(rank_column).head(5)

        paper_ids = retrieved["id"].astype(str).tolist()
        relevances = retrieved["relevance"].astype(int).tolist()

        p5 = precision_at_k(relevances)
        r5 = recall_at_k(relevances, total_relevant)
        ndcg = ndcg_at_k(relevances)

        ils = intra_list_similarity(paper_ids)

        distinct_topics, topic_diversity = topic_metrics(paper_ids)

        results.append({
            "query": query,
            "lambda": lam,
            "Precision@5": p5,
            "Recall@5": r5,
            "nDCG@5": ndcg,
            "ILS": ils,
            "distinct_topics": distinct_topics,
            "topic_diversity": topic_diversity
        })

        print(
            f"  λ={lam}: "
            f"P@5={p5:.3f}, "
            f"R@5={r5:.3f}, "
            f"nDCG@5={ndcg:.3f}, "
            f"ILS={ils:.3f}, "
            f"Topics={distinct_topics}"
        )


# --------------------------------------------------
# 7. Save query-level results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/processed/mmr_parameter_results.csv",
    index=False
)


# --------------------------------------------------
# 8. Calculate macro averages
# --------------------------------------------------

average_df = (
    results_df
    .groupby("lambda")
    .mean(numeric_only=True)
    .reset_index()
)

average_df.to_csv(
    "data/processed/mmr_parameter_averages.csv",
    index=False
)

print("\n========== AVERAGE RESULTS ==========")
print(average_df.round(4).to_string(index=False))

print("\nResults saved:")
print("data/processed/mmr_parameter_results.csv")
print("data/processed/mmr_parameter_averages.csv")
