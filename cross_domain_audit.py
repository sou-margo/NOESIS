
import pandas as pd

FILE = "data/processed/evaluation_pool_expanded_judged.csv"

df = pd.read_csv(FILE)

experiments = [
    {
        "query": "How can machine learning improve climate prediction?",
        "methods": {
            "Semantic": "semantic_rank",
            "MMR 0.3": "lambda_0.3_rank",
            "MMR 0.7": "lambda_0.7_rank"
        }
    },
    {
        "query": "How can knowledge graphs support scientific discovery?",
        "methods": {
            "Semantic": "semantic_rank",
            "MMR 0.3": "lambda_0.3_rank"
        }
    },
    {
        "query": "How do humans learn, remember and forget information?",
        "methods": {
            "Semantic": "semantic_rank",
            "MMR 0.3": "lambda_0.3_rank",
            "MMR 0.7": "lambda_0.7_rank"
        }
    }
]

for experiment in experiments:

    query = experiment["query"]

    print("\n" + "=" * 90)
    print("QUERY:", query)
    print("=" * 90)

    subset = df[df["query"] == query]

    for method, rank_column in experiment["methods"].items():

        retrieved = (
            subset[subset[rank_column].notna()]
            .sort_values(rank_column)
            .head(5)
        )

        print(f"\n--- {method} ---")

        for _, row in retrieved.iterrows():

            abstract = str(row["abstract"])
            abstract = abstract[:350] if abstract != "nan" else "No abstract available"

            print(f"\nRank: {int(row[rank_column])}")
            print("Title:", row["title"])
            print("Field:", row["primary_field"])
            print("Domain:", row["primary_domain"])
            print("Topic:", row["primary_topic"])
            print("Relevance:", row["relevance"])
            print("Abstract:", abstract)
            print("-" * 60)
