
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load processed research corpus
DATA_PATH = (
    Path.home()
    / "NOESIS"
    / "data"
    / "processed"
    / "noesis_processed.json"
)

with open(DATA_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)

# 2. Extract searchable text
documents = [
    record["document_text"]
    for record in records
]

# 3. Build TF-IDF representation
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_matrix = vectorizer.fit_transform(documents)

print("TF-IDF index created!")
print("Documents indexed:", tfidf_matrix.shape[0])
print("Vocabulary size:", tfidf_matrix.shape[1])


# 4. Search function
def search(query, top_k=5):

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    ranked_indices = scores.argsort()[::-1]

    print("\n========== SEARCH RESULTS ==========")
    print("Query:", query)

    results_found = 0

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        record = records[index]

        print("\nTitle:", record["title"])
        print("Year:", record["publication_year"])
        print("Topic:", record["primary_topic"])
        print("Similarity score:", round(scores[index], 4))

        results_found += 1

        if results_found == top_k:
            break

    if results_found == 0:
        print("No matching documents found.")

    print("\n====================================")


# 5. Interactive search
while True:

    query = input("\nEnter a research question (or 'exit'): ")

    if query.lower() == "exit":
        break

    search(query)
