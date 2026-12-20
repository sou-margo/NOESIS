
import pandas as pd

FILE = "data/processed/evaluation_pool_expanded_judged.csv"
OUTPUT = "data/processed/discovery_candidates.csv"

df = pd.read_csv(FILE)

queries = [
    "How can machine learning improve climate prediction?",
    "How can knowledge graphs support scientific discovery?",
    "How do humans learn, remember and forget information?"
]

rank_columns = {
    "MMR 0.3": "lambda_0.3_rank",
    "MMR 0.5": "lambda_0.5_rank",
    "MMR 0.7": "lambda_0.7_rank"
}

candidates = []

for query in queries:

    subset = df[df["query"] == query]

    semantic_ids = set(
        subset.loc[
            subset["semantic_rank"].notna() &
            (subset["semantic_rank"] <= 5),
            "id"
        ]
    )

    for method, rank_column in rank_columns.items():

        retrieved = subset[
            subset[rank_column].notna() &
            (subset[rank_column] <= 5)
        ]

        for _, row in retrieved.iterrows():

            if row["id"] in semantic_ids:
                continue

            candidates.append({
                "query": query,
                "method": method,
                "rank": int(row[rank_column]),
                "id": row["id"],
                "title": row["title"],
                "abstract": row["abstract"],
                "primary_field": row["primary_field"],
                "primary_domain": row["primary_domain"],
                "primary_topic": row["primary_topic"],
                "relevance": row["relevance"],
                "connection_type": "",
                "connection_strength": "",
                "connection_explanation": ""
            })

result = pd.DataFrame(candidates)

result = result.drop_duplicates(
    subset=["query", "id"]
)

result.to_csv(OUTPUT, index=False)

print("Unique new discovery candidates:", len(result))
print("Saved:", OUTPUT)

print("\nCandidates per query:")
print(result.groupby("query").size())
