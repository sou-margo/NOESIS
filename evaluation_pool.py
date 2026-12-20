
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_PATH = Path("data/processed/noesis_processed.json")
OUTPUT_PATH = Path("data/processed/evaluation_pool.csv")

QUERIES = [
    "human memory and artificial intelligence",
    "neural mechanisms of memory",
    "how do humans learn and forget information",
]

TOP_K = 5
MMR_CANDIDATE_POOL = 20
MMR_LAMBDA = 0.7


# --------------------------------------------------
# 2. Load the processed dataset
# --------------------------------------------------

with open(DATA_PATH, "r", encoding="utf-8") as file:
    papers = json.load(file)

documents = [paper["document_text"] for paper in papers]

print(f"Loaded {len(papers)} papers.")


# --------------------------------------------------
# 3. Prepare the retrieval models
# --------------------------------------------------

# TF-IDF
tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_matrix = tfidf_vectorizer.fit_transform(documents)


# BM25
def tokenize(text):
    words = re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())
    return [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]


tokenized_documents = [tokenize(doc) for doc in documents]
bm25 = BM25Okapi(tokenized_documents)


# Semantic search
print("Loading the semantic model...")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

document_embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("All retrieval models are ready.")


# --------------------------------------------------
# 4. Retrieval functions
# --------------------------------------------------

def get_top_indices(scores, top_k=TOP_K):
    """Return the highest-scoring documents with positive scores."""

    ranked_indices = np.argsort(scores)[::-1]

    return [
        int(index)
        for index in ranked_indices
        if scores[index] > 0
    ][:top_k]


def retrieve_tfidf(query):
    query_vector = tfidf_vectorizer.transform([query])
    scores = (tfidf_matrix @ query_vector.T).toarray().flatten()

    indices = get_top_indices(scores)

    return [
        (index, float(scores[index]))
        for index in indices
    ]


def retrieve_bm25(query):
    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    indices = get_top_indices(scores)

    return [
        (index, float(scores[index]))
        for index in indices
    ]


def retrieve_semantic(query):
    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores = document_embeddings @ query_embedding
    indices = get_top_indices(scores)

    return [
        (index, float(scores[index]))
        for index in indices
    ]


def retrieve_mmr(query):
    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    relevance_scores = document_embeddings @ query_embedding

    # First, retrieve a larger semantic candidate pool.
    candidate_indices = np.argsort(relevance_scores)[::-1][
        :MMR_CANDIDATE_POOL
    ]

    # Remove identical searchable text, not distinct publications.
    unique_candidates = []
    seen_texts = set()

    for index in candidate_indices:
        text = documents[index].strip().lower()

        if text not in seen_texts:
            unique_candidates.append(int(index))
            seen_texts.add(text)

    remaining_indices = list(unique_candidates)
    selected_indices = []
    selected_scores = []

    # Select documents using Maximal Marginal Relevance.
    while len(selected_indices) < TOP_K and remaining_indices:

        best_index = None
        best_mmr_score = float("-inf")

        for index in remaining_indices:

            if selected_indices:
                redundancy = max(
                    float(
                        document_embeddings[index]
                        @ document_embeddings[selected]
                    )
                    for selected in selected_indices
                )
            else:
                redundancy = 0.0

            relevance = float(relevance_scores[index])

            mmr_score = (
                MMR_LAMBDA * relevance
                - (1 - MMR_LAMBDA) * redundancy
            )

            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_index = index

        selected_indices.append(best_index)
        selected_scores.append(best_mmr_score)
        remaining_indices.remove(best_index)

    return list(zip(selected_indices, selected_scores))


# --------------------------------------------------
# 5. Build the evaluation pool
# --------------------------------------------------

retrieval_methods = {
    "tfidf": retrieve_tfidf,
    "bm25": retrieve_bm25,
    "semantic": retrieve_semantic,
    "mmr": retrieve_mmr,
}

pool = {}

for query in QUERIES:

    print(f"\nProcessing query: {query}")

    for method_name, retrieval_function in retrieval_methods.items():

        results = retrieval_function(query)

        print(f"  {method_name}: {len(results)} results")

        for rank, (paper_index, score) in enumerate(results, start=1):

            paper = papers[paper_index]
            paper_id = paper["id"]

            # One entry per query and OpenAlex paper ID.
            key = (query, paper_id)

            if key not in pool:
                pool[key] = {
                    "query": query,
                    "id": paper_id,
                    "title": paper.get("title", ""),
                    "abstract": paper.get("abstract", ""),
                    "publication_year": paper.get("publication_year", ""),
                    "publication_type": paper.get("publication_type", ""),
                    "publication_source": paper.get("publication_source", ""),
                    "content_completeness": paper.get(
                        "content_completeness", ""
                    ),
                    "retrieved_by": [],
                    "relevance": "",
                    "judge_confidence": "",
                    "judgement_notes": "",
                }

            entry = pool[key]

            entry["retrieved_by"].append(method_name)
            entry[f"{method_name}_rank"] = rank
            entry[f"{method_name}_score"] = score


# --------------------------------------------------
# 6. Export the CSV
# --------------------------------------------------

rows = list(pool.values())

for row in rows:
    row["retrieved_by"] = ", ".join(row["retrieved_by"])

df = pd.DataFrame(rows)

# Keep columns in a predictable order.
columns = [
    "query",
    "id",
    "title",
    "abstract",
    "publication_year",
    "publication_type",
    "publication_source",
    "content_completeness",
    "retrieved_by",
    "tfidf_rank",
    "tfidf_score",
    "bm25_rank",
    "bm25_score",
    "semantic_rank",
    "semantic_score",
    "mmr_rank",
    "mmr_score",
    "relevance",
    "judge_confidence",
    "judgement_notes",
]

df = df.reindex(columns=columns)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

print("\n===================================")
print("EVALUATION POOL CREATED")
print("===================================")
print(f"Unique query-paper pairs: {len(df)}")
print(f"Queries: {len(QUERIES)}")
print(f"Output: {OUTPUT_PATH}")
print("\nNext: manually judge the relevance of each pair.")
