
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. LOAD DATA
# ==========================================

with open("data/processed/noesis_processed.json", "r", encoding="utf-8") as file:
    papers = json.load(file)

evaluation = pd.read_csv("data/processed/evaluation_pool.csv")

print(f"Loaded {len(papers)} papers.")
print(f"Loaded {len(evaluation)} evaluation pairs.")

# Create lookup dictionaries using OpenAlex IDs
document_by_id = {
    paper["id"]: paper["document_text"]
    for paper in papers
}

def extract_topic(topic):
    """Extract a readable topic name from OpenAlex metadata."""
    if isinstance(topic, dict):
        return topic.get("display_name") or topic.get("name") or "Unknown"

    if isinstance(topic, list):
        if not topic:
            return "Unknown"
        return extract_topic(topic[0])

    if isinstance(topic, str) and topic.strip():
        return topic.strip()

    return "Unknown"


topic_by_id = {
    paper["id"]: extract_topic(paper.get("primary_topic"))
    for paper in papers
}

# ==========================================
# 2. SELECT TOP 5 RESULTS
# ==========================================

methods = {
    "Semantic": "semantic_rank",
    "Semantic + MMR": "mmr_rank"
}

result_lists = {}

for query in evaluation["query"].dropna().unique():

    for method, rank_column in methods.items():

        selected = evaluation[
            (evaluation["query"] == query)
            & (evaluation[rank_column].notna())
        ].sort_values(rank_column).head(5)

        paper_ids = selected["id"].tolist()

        result_lists[(query, method)] = paper_ids

# ==========================================
# 3. GENERATE DOCUMENT EMBEDDINGS
# ==========================================

all_ids = list(dict.fromkeys(
    paper_id
    for ids in result_lists.values()
    for paper_id in ids
))

documents = [document_by_id[paper_id] for paper_id in all_ids]

print("\nLoading semantic model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True
)

embedding_by_id = {
    paper_id: embedding
    for paper_id, embedding in zip(all_ids, embeddings)
}

print("Embeddings generated.")

# ==========================================
# 4. CALCULATE DIVERSITY
# ==========================================

results = []

for (query, method), paper_ids in result_lists.items():

    vectors = np.array([
        embedding_by_id[paper_id]
        for paper_id in paper_ids
    ])

    # Pairwise cosine similarity
    similarity_matrix = vectors @ vectors.T

    # Extract only unique pairs, excluding diagonal
    upper_triangle = similarity_matrix[
        np.triu_indices(len(paper_ids), k=1)
    ]

    ils = float(np.mean(upper_triangle))

    # Topic diversity
    topics = [
        topic_by_id.get(paper_id, "Unknown")
        for paper_id in paper_ids
    ]

    known_topics = [
        topic for topic in topics
        if topic != "Unknown"
    ]

    unique_topics = set(known_topics)

    topic_count = len(unique_topics)

    topic_diversity = (
        topic_count / len(known_topics)
        if known_topics else np.nan
    )

    results.append({
        "query": query,
        "method": method,
        "documents": len(paper_ids),
        "ILS": ils,
        "distinct_topics": topic_count,
        "topic_diversity": topic_diversity,
        "topics": "; ".join(sorted(unique_topics))
    })

# ==========================================
# 5. DISPLAY AND SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== DIVERSITY EVALUATION ==========")

print(
    results_df[
        [
            "query",
            "method",
            "ILS",
            "distinct_topics",
            "topic_diversity"
        ]
    ].to_string(index=False)
)

print("\n========== AVERAGE RESULTS ==========")

summary = results_df.groupby("method")[
    ["ILS", "distinct_topics", "topic_diversity"]
].mean()

print(summary.round(4))

output_path = "data/processed/diversity_results.csv"

results_df.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")
