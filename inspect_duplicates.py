

import json

with open("data/processed/noesis_processed.json", "r", encoding="utf-8") as file:
    papers = json.load(file)

for paper in papers:
    if "learning and memory" in paper.get("title", "").lower():
        print("\nTitle:", paper.get("title"))
        print("Type:", paper.get("publication_type"))
        print("Source:", paper.get("publication_source"))
        print("DOI:", paper.get("doi"))
        print("Authors:", paper.get("authors"))
        print("-" * 60)
