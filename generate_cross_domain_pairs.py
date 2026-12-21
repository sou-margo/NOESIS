
import pandas as pd
import numpy as np
import networkx as nx

from itertools import combinations
from collections import defaultdict
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_FILE = "data/processed/noesis_expanded.csv"
GRAPH_FILE = "data/processed/noesis_knowledge_graph.graphml"

OUTPUT_ALL = "data/processed/cross_domain_pair_candidates.csv"
OUTPUT_RANKED = "data/processed/cross_domain_discovery_ranked.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Provisional heuristic weights
W_SPECIFICITY = 0.40
W_MULTIPLE_TOPICS = 0.25
W_SEMANTIC = 0.35

# ==========================================
# 2. LOAD EXISTING DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

G = nx.read_graphml(GRAPH_FILE)

print("=" * 60)
print("NOESIS: CORPUS-WIDE CROSS-DOMAIN DISCOVERY")
print("=" * 60)

print(f"\nPapers loaded: {len(df)}")
print(f"Graph nodes: {G.number_of_nodes()}")
print(f"Graph edges: {G.number_of_edges()}")

# ==========================================
# 3. PREPARE TOPICS
# ==========================================

topic_to_papers = defaultdict(set)
paper_topics = {}

for idx, row in df.iterrows():

    raw_topics = row["topics"]

    if pd.isna(raw_topics):
        topics = []
    else:
        topics = [
            t.strip()
            for t in str(raw_topics).split(";")
            if t.strip()
        ]

    primary = row["primary_topic"]

    if pd.notna(primary) and str(primary).strip():
        topics.append(str(primary).strip())

    # Normalize duplicate topic labels
    normalized = {}

    for topic in topics:
        normalized[topic.casefold()] = topic

    topics = list(normalized.values())

    paper_topics[idx] = topics

    for topic in topics:
        topic_to_papers[topic.casefold()].add(idx)

print(f"Unique topics: {len(topic_to_papers)}")

# ==========================================
# 4. CALCULATE TOPIC SPECIFICITY
# ==========================================

N = len(df)

topic_idf = {}

for topic, paper_indices in topic_to_papers.items():

    document_frequency = len(paper_indices)

    idf = np.log(
        (N + 1) / (document_frequency + 1)
    )

    topic_idf[topic] = idf

max_idf = max(topic_idf.values())

normalized_idf = {
    topic: score / max_idf
    for topic, score in topic_idf.items()
}

# ==========================================
# 5. GENERATE CANDIDATE PAPER PAIRS
# ==========================================

pair_shared_topics = defaultdict(set)

for topic, paper_indices in topic_to_papers.items():

    for paper_a, paper_b in combinations(
        sorted(paper_indices), 2
    ):

        domain_a = df.iloc[paper_a]["primary_domain"]
        domain_b = df.iloc[paper_b]["primary_domain"]

        # Only cross-domain pairs
        if (
            pd.isna(domain_a)
            or pd.isna(domain_b)
            or domain_a == domain_b
        ):
            continue

        pair = (paper_a, paper_b)

        pair_shared_topics[pair].add(topic)

print(
    f"\nCross-domain candidate pairs: "
    f"{len(pair_shared_topics)}"
)

# ==========================================
# 6. GENERATE SEMANTIC EMBEDDINGS
# ==========================================

print("\nLoading semantic model...")

model = SentenceTransformer(MODEL_NAME)

documents = (
    df["document_text"]
    .fillna(df["title"])
    .fillna("")
    .astype(str)
    .tolist()
)

print("Encoding research papers...")

embeddings = model.encode(
    documents,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

print("Embeddings generated.")

# ==========================================
# 7. SCORE PAPER PAIRS
# ==========================================

results = []

for (idx_a, idx_b), shared_topics in pair_shared_topics.items():

    paper_a = df.iloc[idx_a]
    paper_b = df.iloc[idx_b]

    shared_topics = sorted(shared_topics)

    # --------------------------------------
    # A. Topic specificity
    # --------------------------------------

    specificity = np.mean([
        normalized_idf[t]
        for t in shared_topics
    ])

    # --------------------------------------
    # B. Multiple shared topics
    # --------------------------------------

    topic_count = len(shared_topics)

    multiple_topics = min(topic_count / 3, 1.0)

    # --------------------------------------
    # C. Semantic similarity
    # --------------------------------------

    semantic_similarity = float(
        np.dot(
            embeddings[idx_a],
            embeddings[idx_b]
        )
    )

    # Keep the similarity within [0, 1]
    semantic_similarity = max(
        0.0,
        min(semantic_similarity, 1.0)
    )

    # --------------------------------------
    # D. Combined discovery score
    # --------------------------------------

    discovery_score = (
        W_SPECIFICITY * specificity
        + W_MULTIPLE_TOPICS * multiple_topics
        + W_SEMANTIC * semantic_similarity
    )

    results.append({

        "paper_a_id": paper_a["id"],
        "paper_a_title": paper_a["title"],
        "paper_a_domain": paper_a["primary_domain"],
        "paper_a_field": paper_a["primary_field"],

        "paper_b_id": paper_b["id"],
        "paper_b_title": paper_b["title"],
        "paper_b_domain": paper_b["primary_domain"],
        "paper_b_field": paper_b["primary_field"],

        "shared_topics": "; ".join(shared_topics),
        "shared_topic_count": topic_count,

        "topic_specificity": specificity,
        "multiple_topic_score": multiple_topics,
        "semantic_similarity": semantic_similarity,

        "discovery_score": discovery_score

    })

# ==========================================
# 8. RANK AND EXPORT
# ==========================================

results_df = pd.DataFrame(results)

if not results_df.empty:

    results_df = results_df.sort_values(
        "discovery_score",
        ascending=False
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "rank",
        range(1, len(results_df) + 1)
    )

results_df.to_csv(OUTPUT_ALL, index=False)

results_df.head(100).to_csv(
    OUTPUT_RANKED,
    index=False
)

# ==========================================
# 9. SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("DISCOVERY RESULTS")
print("=" * 60)

print(f"Candidate pairs: {len(results_df)}")

if not results_df.empty:

    print("\nTOP 15 CROSS-DOMAIN CONNECTIONS:\n")

    for _, row in results_df.head(15).iterrows():

        print(f"\nRank: {row['rank']}")
        print(f"Score: {row['discovery_score']:.4f}")

        print(
            f"A: {row['paper_a_title']}"
        )

        print(
            f"   {row['paper_a_field']} "
            f"({row['paper_a_domain']})"
        )

        print(
            f"B: {row['paper_b_title']}"
        )

        print(
            f"   {row['paper_b_field']} "
            f"({row['paper_b_domain']})"
        )

        print(
            f"Shared topics: {row['shared_topics']}"
        )

        print(
            f"Semantic similarity: "
            f"{row['semantic_similarity']:.4f}"
        )

        print("-" * 50)

print("\nSaved:")
print(OUTPUT_ALL)
print(OUTPUT_RANKED)

print("\nNOESIS discovery candidate generation complete.")
