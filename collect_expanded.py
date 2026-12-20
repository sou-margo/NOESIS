
import json
import csv
import time
import urllib.request
import urllib.parse
from getpass import getpass
from pathlib import Path


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

API_URL = "https://api.openalex.org/works"
PER_QUERY = 30

QUERIES = [
    "reasoning and decision making in artificial intelligence",
    "large language model agents planning and tool use",
    "explainable artificial intelligence and human decision making",
    "predictive processing and neural mechanisms of cognition",
    "human learning memory and cognitive processes",
    "cognitive biases and human decision making",
    "computational linguistics and language acquisition",
    "human robot interaction and trust",
    "multimodal machine learning",
    "knowledge graphs and scientific discovery",
    "swarm intelligence and bio-inspired optimization",
    "machine learning for climate prediction",
    "artificial intelligence for cybersecurity and anomaly detection"
]


# --------------------------------------------------
# 2. API request
# --------------------------------------------------

def collect_works(query, api_key):

    params = urllib.parse.urlencode({
        "search": query,
        "per_page": PER_QUERY,
        "api_key": api_key
    })

    url = f"{API_URL}?{params}"

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "NOESIS/1.0"}
    )

    with urllib.request.urlopen(request, timeout=40) as response:
        data = json.loads(response.read().decode("utf-8"))

    return data["results"]


# --------------------------------------------------
# 3. Collect and deduplicate
# --------------------------------------------------

def main():

    api_key = getpass("Enter your OpenAlex API key: ")

    if not api_key.strip():
        print("No API key entered.")
        return

    collected = {}

    for number, query in enumerate(QUERIES, start=1):

        print(f"\n[{number}/{len(QUERIES)}] Searching: {query}")

        try:
            works = collect_works(query, api_key)

            for work in works:

                work_id = work.get("id")

                if not work_id:
                    continue

                if work_id not in collected:
                    collected[work_id] = {
                        "id": work_id,
                        "matched_queries": [],
                        "work": work
                    }

                if query not in collected[work_id]["matched_queries"]:
                    collected[work_id]["matched_queries"].append(query)

            print(f"Retrieved: {len(works)}")
            print(f"Unique papers so far: {len(collected)}")

        except Exception as error:
            print(f"Error for query: {error}")

        time.sleep(0.3)


    # --------------------------------------------------
    # 4. Save raw JSON
    # --------------------------------------------------

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "openalex_expanded.json"

    records = list(collected.values())

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)


    # --------------------------------------------------
    # 5. Save CSV
    # --------------------------------------------------

    csv_path = output_dir / "openalex_expanded.csv"

    rows = []

    for record in records:

        work = record["work"]

        primary_topic = work.get("primary_topic") or {}

        rows.append({
            "id": record["id"],
            "title": work.get("title"),
            "publication_year": work.get("publication_year"),
            "type": work.get("type"),
            "doi": work.get("doi"),
            "cited_by_count": work.get("cited_by_count"),
            "primary_topic": primary_topic.get("display_name"),
            "matched_queries": "; ".join(record["matched_queries"])
        })

    with open(csv_path, "w", encoding="utf-8", newline="") as file:

        if rows:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


    # --------------------------------------------------
    # 6. Summary
    # --------------------------------------------------

    print("\n========== COLLECTION COMPLETE ==========")
    print(f"Queries: {len(QUERIES)}")
    print(f"Maximum possible retrievals: {len(QUERIES) * PER_QUERY}")
    print(f"Unique papers: {len(records)}")
    print(f"JSON saved: {json_path}")
    print(f"CSV saved: {csv_path}")


if __name__ == "__main__":
    main()
