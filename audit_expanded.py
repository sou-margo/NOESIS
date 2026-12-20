
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Load expanded corpus
# --------------------------------------------------

path = Path("data/raw/openalex_expanded.json")

with open(path, "r", encoding="utf-8") as file:
    records = json.load(file)

print("========== CORPUS OVERVIEW ==========")
print(f"Total records: {len(records)}")
print(f"Unique OpenAlex IDs: {len(set(r['id'] for r in records))}")


# --------------------------------------------------
# 2. Extract metadata
# --------------------------------------------------

rows = []

for record in records:

    work = record.get("work", {})
    primary = work.get("primary_topic") or {}

    abstract_index = work.get("abstract_inverted_index") or {}

    has_abstract = bool(abstract_index)

    abstract_words = sum(
        len(positions)
        for positions in abstract_index.values()
    )

    matched_queries = record.get("matched_queries", [])

    topics = work.get("topics") or []

    rows.append({
        "id": record.get("id"),
        "title": work.get("title"),
        "year": work.get("publication_year"),
        "type": work.get("type"),
        "doi": work.get("doi"),
        "cited_by_count": work.get("cited_by_count"),
        "abstract_available": has_abstract,
        "abstract_word_count": abstract_words,
        "primary_topic": primary.get("display_name"),
        "primary_field": (primary.get("field") or {}).get("display_name"),
        "primary_domain": (primary.get("domain") or {}).get("display_name"),
        "matched_queries": matched_queries,
        "matched_query_count": len(matched_queries),
        "topic_count": len(topics)
    })


df = pd.DataFrame(rows)


# --------------------------------------------------
# 3. Abstract coverage
# --------------------------------------------------

print("\n========== ABSTRACT COVERAGE ==========")

abstract_count = int(df["abstract_available"].sum())
missing_count = len(df) - abstract_count

print(f"Abstracts available: {abstract_count}")
print(f"Abstracts missing: {missing_count}")
print(f"Coverage: {abstract_count / len(df) * 100:.1f}%")


# --------------------------------------------------
# 4. Publication types
# --------------------------------------------------

print("\n========== PUBLICATION TYPES ==========")

print(
    df["type"]
    .fillna("Unknown")
    .value_counts()
    .to_string()
)


# --------------------------------------------------
# 5. Publication years
# --------------------------------------------------

print("\n========== PUBLICATION YEARS ==========")

print(f"Earliest year: {df['year'].min()}")
print(f"Latest year: {df['year'].max()}")
print(f"Missing years: {df['year'].isna().sum()}")


# --------------------------------------------------
# 6. OpenAlex domains and fields
# --------------------------------------------------

print("\n========== PRIMARY DOMAINS ==========")

print(
    df["primary_domain"]
    .fillna("Unknown")
    .value_counts()
    .to_string()
)

print("\n========== PRIMARY FIELDS ==========")

print(
    df["primary_field"]
    .fillna("Unknown")
    .value_counts()
    .head(20)
    .to_string()
)


# --------------------------------------------------
# 7. Search query distribution
# --------------------------------------------------

print("\n========== SEARCH QUERY DISTRIBUTION ==========")

query_counts = Counter()

for queries in df["matched_queries"]:
    for query in queries:
        query_counts[query] += 1

for query, count in query_counts.most_common():
    print(f"{count:3} | {query}")


# --------------------------------------------------
# 8. Missing and repeated titles
# --------------------------------------------------

print("\n========== TITLE QUALITY ==========")

missing_titles = df["title"].isna().sum()

normalized_titles = (
    df["title"]
    .fillna("")
    .str.lower()
    .str.strip()
)

duplicate_titles = normalized_titles[
    normalized_titles.duplicated(keep=False)
]

print(f"Missing titles: {missing_titles}")
print(f"Records involved in repeated titles: {len(duplicate_titles)}")


# --------------------------------------------------
# 9. Repeated searchable text
# --------------------------------------------------

def reconstruct_abstract(index):

    if not index:
        return ""

    words = {}

    for word, positions in index.items():
        for position in positions:
            words[position] = word

    return " ".join(words[position] for position in sorted(words))


texts = []

for record in records:

    work = record.get("work", {})

    title = work.get("title") or ""
    abstract = reconstruct_abstract(
        work.get("abstract_inverted_index") or {}
    )

    primary = work.get("primary_topic") or {}
    topic = primary.get("display_name") or ""

    searchable_text = " ".join([title, abstract, topic])
    searchable_text = re.sub(r"\s+", " ", searchable_text).strip().lower()

    texts.append(searchable_text)

text_counts = Counter(texts)

repeated_groups = {
    text: count
    for text, count in text_counts.items()
    if text and count > 1
}

print("\n========== SEARCHABLE TEXT AUDIT ==========")
print(f"Unique searchable texts: {len(set(texts))}")
print(f"Repeated text groups: {len(repeated_groups)}")


# --------------------------------------------------
# 10. Save audit files
# --------------------------------------------------

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

df.drop(columns=["matched_queries"]).to_csv(
    output_dir / "expanded_corpus_audit.csv",
    index=False
)

query_df = pd.DataFrame(
    query_counts.items(),
    columns=["query", "paper_count"]
)

query_df.to_csv(
    output_dir / "expanded_query_distribution.csv",
    index=False
)

print("\n========== AUDIT SAVED ==========")
print("data/processed/expanded_corpus_audit.csv")
print("data/processed/expanded_query_distribution.csv")
