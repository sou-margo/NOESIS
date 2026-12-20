
import json
from pathlib import Path
from collections import Counter

# Load original dataset
DATA_PATH = Path("data/raw/openalex_pilot.json")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)

# Reconstruct OpenAlex abstract inverted index
def reconstruct_abstract(inverted_index):

    if not inverted_index:
        return None

    words = {}

    for word, positions in inverted_index.items():
        for position in positions:
            words[position] = word

    return " ".join(
        words[position] for position in sorted(words)
    )


# Dataset statistics
total = len(records)
abstract_count = 0
missing_year = 0

years = Counter()
topics = Counter()
abstract_lengths = []

print("\n========== NOESIS DATA EXPLORATION ==========")

for record in records:

    work = record["work"]

    abstract = reconstruct_abstract(
        work.get("abstract_inverted_index")
    )

    if abstract:
        abstract_count += 1
        abstract_lengths.append(len(abstract.split()))

    year = work.get("publication_year")

    if year:
        years[year] += 1
    else:
        missing_year += 1

    topic = work.get("primary_topic") or {}
    topic_name = topic.get("display_name")

    if topic_name:
        topics[topic_name] += 1

print("\nTotal records:", total)
print("Records with abstracts:", abstract_count)
print("Records without abstracts:", total - abstract_count)
print("Missing publication years:", missing_year)

if abstract_lengths:
    average_length = sum(abstract_lengths) / len(abstract_lengths)
    print("Average abstract length:", round(average_length, 2), "words")

print("\nTOP 10 TOPICS")

for topic, count in topics.most_common(10):
    print(f"{topic}: {count}")

print("\nPUBLICATION YEARS")

for year, count in sorted(years.items()):
    print(f"{year}: {count}")

# Show one real example
print("\nSAMPLE RESEARCH RECORD")

for record in records:

    work = record["work"]

    abstract = reconstruct_abstract(
        work.get("abstract_inverted_index")
    )

    if abstract:
        print("\nTitle:", work.get("title"))
        print("Year:", work.get("publication_year"))
        print("Abstract:", abstract[:1000])
        break

print("\n=============================================")
