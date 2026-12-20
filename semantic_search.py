

import json
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load the processed research papers
with open("data/processed/noesis_processed.json", "r", encoding="utf-8") as file:
    papers = json.load(file)

documents = [paper["document_text"] for paper in papers]

# 2. Load the embedding model
print("Loading semantic model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 3. Convert all papers into embeddings
print("Encoding research papers...")
document_embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Semantic index created!")
print(f"Documents indexed: {len(documents)}")


# 4. Search function using MMR
def search(query):

    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Original relevance scores
    query_scores = document_embeddings @ query_embedding

    # Keep the 20 most relevant candidates
    candidate_indices = np.argsort(query_scores)[::-1][:20]

    # Remove candidates with identical searchable text
    unique_candidates = []
    seen_texts = set()

    for index in candidate_indices:
        text = documents[index].strip().lower()

        if text not in seen_texts:
            unique_candidates.append(index)
            seen_texts.add(text)

    candidate_indices = unique_candidates

    # MMR configuration
    lambda_param = 0.7
    selected_indices = []
    remaining_indices = list(candidate_indices)

    # Iteratively select relevant and diverse papers
    while len(selected_indices) < 5 and remaining_indices:

        best_index = None
        best_mmr_score = float("-inf")

        for index in remaining_indices:

            # Measure redundancy with already selected papers
            if selected_indices:
                redundancy = max(
                    float(document_embeddings[index] @ document_embeddings[selected])
                    for selected in selected_indices
                )
            else:
                redundancy = 0.0

            relevance = float(query_scores[index])

            # Calculate MMR score
            mmr_score = (
                lambda_param * relevance
                - (1 - lambda_param) * redundancy
            )

            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_index = index

        selected_indices.append(best_index)
        remaining_indices.remove(best_index)

    # 5. Display results with metadata
    print("\n========== NOESIS SEMANTIC SEARCH + MMR ==========")
    print(f"Query: {query}")
    print(f"Lambda: {lambda_param}")
    print(f"Results: {len(selected_indices)}")

    for rank, index in enumerate(selected_indices, start=1):

        paper = papers[index]

        completeness = paper.get(
            "content_completeness", "Unknown"
        )

        if completeness == "full_abstract":
            completeness_label = "Full abstract available"
        elif completeness == "title_only":
            completeness_label = "Title and topic only"
        else:
            completeness_label = "Unknown"

        print(f"\n{rank}. {paper.get('title', 'Untitled')}")
        print(f"Year: {paper.get('publication_year', 'Unknown')}")
        print(f"Type: {paper.get('publication_type', 'Unknown')}")
        print(f"Source: {paper.get('publication_source', 'Unknown')}")
        print(f"Relevance: {query_scores[index]:.4f}")
        print(f"Content: {completeness_label}")


# 6. Interactive search loop
while True:

    query = input("\nEnter a research question (or 'exit'): ")

    if query.lower().strip() == "exit":
        break

    if not query.strip():
        print("Please enter a research question.")
        continue

    search(query)
