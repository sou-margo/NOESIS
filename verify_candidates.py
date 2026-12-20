import pandas as pd

df = pd.read_csv("data/processed/discovery_candidates.csv")

selected = [1, 2, 5, 11, 17]

for number in selected:
    row = df.iloc[number - 1]

    print("\n" + "=" * 70)
    print("Candidate:", number)
    print("Title:", row["title"])
    print("OpenAlex ID:", row["id"])

    # Find the original record in the processed corpus
    corpus = pd.read_csv("data/processed/noesis_expanded.csv")
    match = corpus[corpus["id"] == row["id"]]

    if not match.empty:
        for col in ["doi", "publication_year", "publication_type",
                    "publication_source", "authors"]:
            print(f"{col}:", match.iloc[0].get(col))