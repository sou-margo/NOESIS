
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. LOAD DATA
# ==========================================

with open("data/processed/noesis_processed.json", "r", encoding="utf-8") as file:
    papers = json.load(file)

old_judgments = pd.read_csv(
    "data/processed/evaluation_pool.csv"
)

queries = [
    "human memory and artificial intelligence",
    "neural mechanisms of memory",
    "how do humans learn and forget information"
]

lambdas = [0.3, 0.5, 0.7, 0.9]

documents = [paper["document_text"] for paper in papers]

print(f"Loaded {len(papers)} papers.")

# ==========================================
# 2. LOAD SEMANTIC MODEL
# ==========================================

print("Loading semantic model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

document_embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Document embeddings ready.")

# ==========================================
# 3. HELPER: RUN MMR
# ==========================================

def run_mmr(candidate_indices, query_scores, lambda_param):

    selected = []
    remaining = list(candidate_indices)
    selected_scores = {}

    while len(selected) < 5 and remaining:

        best_index = None
        best_score = float("-inf")

        for index in remaining:

            if selected:
                redundancy = max(
                    float(
                        document_embeddings[index]
                        @ document_embeddings[chosen]
                    )
                    for chosen in selected
                )
            else:
                redundancy = 0.0

            relevance = float(query_scores[index])

            mmr_score = (
                lambda_param * relevance
                - (1 - lambda_param) * redundancy
            )

            if mmr_score > best_score:
                best_score = mmr_score
                best_index = index

        selected.append(best_index)
        remaining.remove(best_index)

        selected_scores[best_index] = best_score

    return selected, selected_scores


# ==========================================
# 4. GENERATE PARAMETER RESULTS
# ==========================================

pooled_results = {}

for query in queries:

    print(f"\nProcessing: {query}")

    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_scores = document_embeddings @ query_embedding

    # Same top-20 semantic candidate strategy
    candidate_indices = np.argsort(query_scores)[::-1][:20]

    # Remove identical searchable text
    unique_candidates = []
    seen_texts = set()

    for index in candidate_indices:

        text = documents[index].strip().lower()

        if text not in seen_texts:
            unique_candidates.append(index)
            seen_texts.add(text)

    candidate_indices = unique_candidates

    for lambda_param in lambdas:

        selected, mmr_scores = run_mmr(
            candidate_indices,
            query_scores,
            lambda_param
        )

        for rank, index in enumerate(selected, start=1):

            paper = papers[index]
            paper_id = paper["id"]

            key = (query, paper_id)

            if key not in pooled_results:

                pooled_results[key] = {
                    "query": query,
                    "id": paper_id,
                    "title": paper.get("title", ""),
                    "abstract": paper.get("abstract", ""),
                    "publication_year": paper.get("publication_year"),
                    "publication_type": paper.get("publication_type"),
                    "publication_source": paper.get("publication_source"),
                    "content_completeness": paper.get("content_completeness"),
                    "semantic_score": float(query_scores[index])
                }

            pooled_results[key][f"lambda_{lambda_param}_rank"] = rank
            pooled_results[key][f"lambda_{lambda_param}_score"] = mmr_scores[index]


# ==========================================
# 5. PRESERVE EXISTING JUDGMENTS
# ==========================================

judgment_fields = [
    "relevance",
    "judge_confidence",
    "judgement_notes"
]

judgment_lookup = {}

for _, row in old_judgments.iterrows():

    key = (row["query"], row["id"])

    judgment_lookup[key] = {
        field: row.get(field, np.nan)
        for field in judgment_fields
    }

for key, result in pooled_results.items():

    previous = judgment_lookup.get(key, {})

    for field in judgment_fields:
        result[field] = previous.get(field, np.nan)


# ==========================================
# 6. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(pooled_results.values())

results_df = results_df.sort_values(
    ["query", "title"]
)

output_path = "data/processed/mmr_parameter_pool.csv"

results_df.to_csv(output_path, index=False)

print("\n===================================")
print("MMR PARAMETER POOL CREATED")
print("===================================")

print(f"Unique query-paper pairs: {len(results_df)}")

for value in lambdas:
    column = f"lambda_{value}_rank"
    print(f"Lambda {value}: {(results_df[column].notna()).sum()} appearances")

print(f"\nSaved to: {output_path}")
print("\nExisting judgments were preserved.")
