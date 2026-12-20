
import json
import re
import csv
from pathlib import Path

# File locations
BASE_DIR = Path.home() / "NOESIS"
RAW_FILE = BASE_DIR / "data/raw/openalex_pilot.json"
OUTPUT_DIR = BASE_DIR / "data/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Reconstruct OpenAlex abstract
def reconstruct_abstract(inverted_index):

    if not inverted_index:
        return ""

    words = {}

    for word, positions in inverted_index.items():
        for position in positions:
            words[position] = word

    return " ".join(
        words[position]
        for position in sorted(words)
    )


# Basic text cleaning
def clean_text(text):

    if not text:
        return ""

    text = re.sub(r"\s+", " ", str(text))
    return text.strip()


# Load raw records
with open(RAW_FILE, "r", encoding="utf-8") as file:
    raw_records = json.load(file)


processed_records = []

for record in raw_records:

    work = record["work"]

    title = clean_text(work.get("title") or "")

    abstract = reconstruct_abstract(
        work.get("abstract_inverted_index")
    )

    abstract = clean_text(abstract)

    # Determine content completeness
    content_completeness = (
        "full_abstract" if abstract else "title_only"
    )

    topic = work.get("primary_topic") or {}

    # Extract authors
    authors = [
        clean_text(
            authorship.get("author", {}).get("display_name", "")
        )
        for authorship in work.get("authorships", [])
    ]

    authors = [author for author in authors if author]

    # Extract publication source
    location = work.get("primary_location") or {}
    source = location.get("source") or {}

    publication_source = source.get("display_name")

    # Extract bibliography
    bibliography = work.get("biblio") or {}

    first_page = bibliography.get("first_page")
    last_page = bibliography.get("last_page")

    # Build searchable document
    document_text = " ".join(filter(None, [
        title,
        abstract,
        topic.get("display_name", "")
    ]))

    processed_records.append({

        "id": work.get("id"),
        "title": title,
        "abstract": abstract,
        "abstract_available": bool(abstract),
        "content_completeness": content_completeness,

        "publication_year": work.get("publication_year"),
        "doi": work.get("doi"),
        "cited_by_count": work.get("cited_by_count"),

        "authors": authors,
        "publication_type": work.get("type"),
        "publication_source": publication_source,

        "first_page": first_page,
        "last_page": last_page,

        "primary_topic": topic.get("display_name"),
        "matched_queries": record.get("matched_queries", []),

        "document_text": document_text

    })


# Save processed JSON
json_output = OUTPUT_DIR / "noesis_processed.json"

with open(json_output, "w", encoding="utf-8") as file:
    json.dump(
        processed_records,
        file,
        ensure_ascii=False,
        indent=2
    )


# Save processed CSV
csv_output = OUTPUT_DIR / "noesis_processed.csv"

with open(csv_output, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=processed_records[0].keys()
    )

    writer.writeheader()

    for record in processed_records:
        row = record.copy()

        row["matched_queries"] = "; ".join(
            row["matched_queries"]
        )

        row["authors"] = "; ".join(row["authors"])

        writer.writerow(row)


# Report
abstracts = sum(
    record["abstract_available"]
    for record in processed_records
)

completeness_counts = {
    "full_abstract": sum(
        record["content_completeness"] == "full_abstract"
        for record in processed_records
    ),
    "title_only": sum(
        record["content_completeness"] == "title_only"
        for record in processed_records
    )
}

print("\n========== NOESIS PREPROCESSING REPORT ==========")
print("Total processed records:", len(processed_records))
print("Abstracts available:", abstracts)
print("Abstracts missing:", len(processed_records) - abstracts)
print("Content completeness:", completeness_counts)
print("Metadata fields:", len(processed_records[0]))
print("JSON:", json_output)
print("CSV:", csv_output)
print("=================================================")
