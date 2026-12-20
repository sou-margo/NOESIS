
import urllib.request
import urllib.parse
import json
import csv
import time
from pathlib import Path
from getpass import getpass

# 1. Project configuration
BASE_URL = "https://api.openalex.org/works"

OUTPUT_DIR = Path.home() / "NOESIS" / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Research queries
queries = [
    "memory artificial intelligence",
    "memory neuroscience",
    "memory psychology",
    "memory cognitive science"
]

# 3. Secure API key input
api_key = getpass("Enter your OpenAlex API key: ")

# Store records by OpenAlex ID to avoid duplicates
collected = {}

# 4. Retrieve research records
for query in queries:

    print(f"\nSearching: {query}")

    params = urllib.parse.urlencode({
        "search": query,
        "per_page": 20,
        "api_key": api_key
    })

    url = BASE_URL + "?" + params

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "NOESIS/0.1"}
    )

    with urllib.request.urlopen(request) as response:
        data = json.loads(response.read())

    for work in data["results"]:

        work_id = work["id"]

        if work_id not in collected:
            collected[work_id] = {
                "matched_queries": [],
                "work": work
            }

        collected[work_id]["matched_queries"].append(query)

    print("Retrieved:", len(data["results"]), "records")

    time.sleep(0.2)

# 5. Save original research records
records = list(collected.values())

json_path = OUTPUT_DIR / "openalex_pilot.json"

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(records, file, ensure_ascii=False, indent=2)

# 6. Create a readable CSV
csv_path = OUTPUT_DIR / "openalex_pilot.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(file, fieldnames=[
        "id",
        "title",
        "publication_year",
        "doi",
        "cited_by_count",
        "primary_topic",
        "matched_queries"
    ])

    writer.writeheader()

    for record in records:

        work = record["work"]
        topic = work.get("primary_topic") or {}

        writer.writerow({
            "id": work.get("id"),
            "title": work.get("title"),
            "publication_year": work.get("publication_year"),
            "doi": work.get("doi"),
            "cited_by_count": work.get("cited_by_count"),
            "primary_topic": topic.get("display_name"),
            "matched_queries": "; ".join(record["matched_queries"])
        })

# 7. Report
print("\n========== NOESIS COLLECTION REPORT ==========")
print("Unique research records:", len(records))
print("JSON saved:", json_path)
print("CSV saved:", csv_path)
print("==============================================")
