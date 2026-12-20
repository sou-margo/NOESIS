
import json
import re
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_PATH = "data/processed/noesis_expanded.json"
OUTPUT_PATH = "data/processed/evaluation_pool_expanded.csv"

TOP_K = 5
CANDIDATE_K = 20

LAMBDAS = [0.3, 0.5, 0.7, 0.9]

QUERIES = [
    "How can artificial intelligence systems reason and make reliable decisions?",
    "How can autonomous language model agents plan and use external tools?",
    "How can we explain the decisions made by machine learning models?",
    "How does the human brain predict and process incoming information?",
    "How do humans learn, remember and forget information?",
    "How do cognitive biases influence human decision making?",
    "How can computational models explain language acquisition?",
    "What factors influence trust and cooperation between humans and robots?",
    "How can machine learning combine information from different modalities?",
    "How can knowledge graphs support scientific discovery?",
    "How can biological processes inspire optimization algorithms?",
    "How can machine learning improve climate prediction?",
    "How can artificial intelligence detect cybersecurity threats and anomalies?"
]


# --------------------------------------------------
# 2. Load corpus
# --------------------------------------------------

with open(DATA_PATH, "r", encoding="utf-8") as file:
    papers = json.load(file)

documents = [paper["document_text"] for paper in papers]
paper_ids = [str(paper["id"]) for paper in papers]

print(f"Loaded {len(papers)} papers.")
print(f"Evaluation queries: {len(QUERIES)}")


# --------------------------------------------------
# 3. Initialize retrieval models
# --------------------------------------------------

print("\nBuilding TF-IDF index...")

tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_matrix = tfidf_vectorizer.fit_transform(documents)


def tokenize(text):
    words = re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())
    return [word for word in words if word not in ENGLISH_STOP_WORDS]


print("Building BM25 index...")

tokenized_documents = [tokenize(doc) for doc in documents]
bm25 = BM25Okapi(tokenized_documents)


print("\nLoading semantic model...")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

document_embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("All retrieval models are ready.")


# --------------------------------------------------
# 4. Helper functions
# --------------------------------------------------

def top_indices(scores, k=TOP_K):
    scores = np.asarray(scores)
    indices = np.argsort(scores)[::-1]

    return [
        int(i) for i in indices
        if scores[i] > 0
    ][:k]


def remove_exact_duplicates(indices):
    selected = []
    seen = set()

    for index in indices:
        normalized = documents[index].strip().lower()

        if normalized not in seen:
            selected.append(index)
            seen.add(normalized)

    return selected


def run_mmr(candidate_indices, query_scores, lambda_param):

    selected = []
    remaining = list(candidate_indices)
    selected_scores = {}

    while len(selected) < TOP_K and remaining:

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


# --------------------------------------------------
# 5. Create shared evaluation pool
# --------------------------------------------------

pooled_results = {}

for query_number, query in enumerate(QUERIES, start=1):

    print(f"\n[{query_number}/{len(QUERIES)}] {query}")

    query_key = query

    # TF-IDF
    query_vector = tfidf_vectorizer.transform([query])
    tfidf_scores = (tfidf_matrix @ query_vector.T).toarray().flatten()

    tfidf_indices = top_indices(tfidf_scores)

    # BM25
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_indices = top_indices(bm25_scores)

    # Semantic retrieval
    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    semantic_scores = document_embeddings @ query_embedding

    semantic_candidates = np.argsort(semantic_scores)[::-1][
        :CANDIDATE_K
    ].tolist()

    semantic_candidates = remove_exact_duplicates(
        semantic_candidates
    )

    semantic_indices = semantic_candidates[:TOP_K]

    # Store results in one shared pool
    query_results = {}

    def add_result(index, method, rank, score):

        paper_id = paper_ids[index]

        if paper_id not in query_results:

            paper = papers[index]

            query_results[paper_id] = {
                "query": query_key,
                "id": paper_id,
                "title": paper["title"],
                "abstract": paper["abstract"],
                "publication_year": paper["publication_year"],
                "publication_type": paper["publication_type"],
                "publication_source": paper["publication_source"],
                "primary_topic": paper["primary_topic"],
                "primary_field": paper["primary_field"],
                "primary_domain": paper["primary_domain"],
                "content_completeness": paper["content_completeness"]
            }

        query_results[paper_id][f"{method}_rank"] = rank
        query_results[paper_id][f"{method}_score"] = score

    # TF-IDF results
    for rank, index in enumerate(tfidf_indices, start=1):
        add_result(
            index, "tfidf", rank, float(tfidf_scores[index])
        )

    # BM25 results
    for rank, index in enumerate(bm25_indices, start=1):
        add_result(
            index, "bm25", rank, float(bm25_scores[index])
        )

    # Semantic results
    for rank, index in enumerate(semantic_indices, start=1):
        add_result(
            index, "semantic", rank, float(semantic_scores[index])
        )

    # MMR parameter experiments
    for lam in LAMBDAS:

        selected, selected_scores = run_mmr(
            semantic_candidates,
            semantic_scores,
            lam
        )

        method = f"lambda_{lam}"

        for rank, index in enumerate(selected, start=1):

            add_result(
                index,
                method,
                rank,
                selected_scores[index]
            )

    pooled_results.update({
        (query_key, paper_id): result
        for paper_id, result in query_results.items()
    })

    print(f"Unique papers for this query: {len(query_results)}")


# --------------------------------------------------
# 6. Convert to DataFrame
# --------------------------------------------------

pool_df = pd.DataFrame(list(pooled_results.values()))

pool_df = pool_df.sort_values(
    ["query", "title"]
).reset_index(drop=True)


# --------------------------------------------------
# 7. Add judgment columns
# --------------------------------------------------

pool_df["relevance"] = ""
pool_df["judge_confidence"] = ""
pool_df["judgement_notes"] = ""


# --------------------------------------------------
# 8. Save evaluation pool
# --------------------------------------------------

Path("data/processed").mkdir(parents=True, exist_ok=True)

pool_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n========== EXPANDED EVALUATION POOL ==========")
print(f"Queries: {len(QUERIES)}")
print(f"Unique query-paper pairs: {len(pool_df)}")

print("\nCandidate appearances:")

for method in ["tfidf", "bm25", "semantic"] + [
    f"lambda_{lam}" for lam in LAMBDAS
]:
    column = f"{method}_rank"

    print(f"{method}: {pool_df[column].notna().sum()}")

print(f"\nSaved to: {OUTPUT_PATH}")
print("\nRelevance judgments are ready to be completed.")
