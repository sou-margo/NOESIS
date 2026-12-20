
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# 1. Load processed corpus
DATA_PATH = (
    Path.home()
    / "NOESIS"
    / "data"
    / "processed"
    / "noesis_processed.json"
)

with open(DATA_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)


# 2. Tokenization
def tokenize(text):

    words = re.findall(r"\b[a-zA-Z]{2,}\b", text.lower())

    return [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]


# 3. Prepare documents
tokenized_documents = [
    tokenize(record["document_text"])
    for record in records
]

# 4. Build BM25 index
bm25 = BM25Okapi(tokenized_documents)

print("BM25 index created!")
print("Documents indexed:", len(tokenized_documents))


# 5. Search function
def search(query, top_k=5):

    query_tokens = tokenize(query)

    if not query_tokens:
        print("Please enter a meaningful search query.")
        return

    scores = bm25.get_scores(query_tokens)

    ranked_indices = scores.argsort()[::-1]

    print("\n========== BM25 SEARCH RESULTS ==========")
    print("Query:", query)

    results_found = 0

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        record = records[index]

        print("\nTitle:", record["title"])
        print("Year:", record["publication_year"])
        print("Topic:", record["primary_topic"])
        print("BM25 score:", round(float(scores[index]), 4))

        results_found += 1

        if results_found >= top_k:
            break

    if results_found == 0:
        print("No matching documents found.")

    print("\n=========================================")


# 6. Interactive search
while True:

    query = input("\nEnter a research question (or 'exit'): ")

    if query.lower() == "exit":
        break

    if not query.strip():
        print("Please enter a research question.")
        continue

    search(query)
