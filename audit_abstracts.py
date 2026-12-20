
import json
from collections import Counter, defaultdict

with open("data/processed/noesis_processed.json", "r", encoding="utf-8") as file:
    papers = json.load(file)

stats = defaultdict(Counter)

for paper in papers:
    publication_type = paper.get("publication_type") or "Unknown"

    if paper.get("abstract_available"):
        stats[publication_type]["with_abstract"] += 1
    else:
        stats[publication_type]["without_abstract"] += 1

print("\n========== ABSTRACT AVAILABILITY BY TYPE ==========")

for publication_type, counts in sorted(stats.items()):
    with_abstract = counts["with_abstract"]
    without_abstract = counts["without_abstract"]
    total = with_abstract + without_abstract

    print(f"\n{publication_type}")
    print(f"  With abstract: {with_abstract}")
    print(f"  Without abstract: {without_abstract}")
    print(f"  Total: {total}")

print("\nTotal records:", len(papers))
