
import json
from collections import Counter

with open("data/processed/noesis_processed.json", "r", encoding="utf-8") as file:
    papers = json.load(file)

types = Counter(
    paper.get("publication_type") or "Unknown"
    for paper in papers
)

sources = Counter(
    paper.get("publication_source") or "Unknown"
    for paper in papers
)

print("\n========== PUBLICATION TYPES ==========")

for publication_type, count in types.most_common():
    print(f"{publication_type}: {count}")

print("\n========== TOP PUBLICATION SOURCES ==========")

for source, count in sources.most_common(15):
    print(f"{source}: {count}")

print("\nTotal records:", len(papers))
