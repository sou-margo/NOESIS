
import json
import csv
import re
from pathlib import Path


# --------------------------------------------------
# 1. Load raw expanded corpus
# --------------------------------------------------

input_path = Path("data/raw/openalex_expanded.json")

with open(input_path, "r", encoding="utf-8") as file:
    records = json.load(file)


# --------------------------------------------------
# 2. Reconstruct OpenAlex abstracts
# --------------------------------------------------

def reconstruct_abstract(index):

    if not index:
        return ""

    words = {}

    for word, positions in index.items():
        for position in positions:
            words[position] = word

    return " ".join(
        words[position]
        for position in sorted(words)
    )


# --------------------------------------------------
# 3. Process records
# --------------------------------------------------

processed = []

for record in records:

    work = record.get("work", {})

    title = work.get("title") or ""

    abstract = reconstruct_abstract(
        work.get("abstract_inverted_index") or {}
    )

    primary = work.get("primary_topic") or {}

    topic_name = primary.get("display_name") or ""

    field = primary.get("field") or {}
    domain = primary.get("domain") or {}

    primary_field = field.get("display_name")
    primary_domain = domain.get("display_name")

    authors = []

    for authorship in work.get("authorships") or []:
        author = authorship.get("author") or {}
        name = author.get("display_name")

        if name:
            authors.append(name)

    primary_location = work.get("primary_location") or {}
    source = primary_location.get("source") or {}

    publication_source = source.get("display_name")

    biblio = work.get("biblio") or {}

    topics = []

    for topic in work.get("topics") or []:
        name = topic.get("display_name")

        if name:
            topics.append(name)

    # Searchable content
    document_text = " ".join([
        title,
        abstract,
        topic_name
    ])

    document_text = re.sub(
        r"\s+",
        " ",
        document_text
    ).strip()

    completeness = (
        "full_abstract"
        if abstract
        else "title_only"
    )

    processed.append({

        "id": record.get("id"),

        "title": title,
        "abstract": abstract,
        "abstract_available": bool(abstract),

        "publication_year": work.get("publication_year"),
        "doi": work.get("doi"),
        "cited_by_count": work.get("cited_by_count"),

        "authors": authors,
        "publication_type": work.get("type"),
        "publication_source": publication_source,

        "first_page": biblio.get("first_page"),
        "last_page": biblio.get("last_page"),

        "primary_topic": topic_name,
        "primary_field": primary_field,
        "primary_domain": primary_domain,

        "topics": topics,
        "matched_queries": record.get("matched_queries", []),

        "document_text": document_text,
        "content_completeness": completeness
    })


# --------------------------------------------------
# 4. Save processed JSON
# --------------------------------------------------

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

json_path = output_dir / "noesis_expanded.json"

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(processed, file, ensure_ascii=False, indent=2)


# --------------------------------------------------
# 5. Save processed CSV
# --------------------------------------------------

csv_path = output_dir / "noesis_expanded.csv"

csv_fields = [
    "id",
    "title",
    "abstract",
    "abstract_available",
    "publication_year",
    "doi",
    "cited_by_count",
    "authors",
    "publication_type",
    "publication_source",
    "first_page",
    "last_page",
    "primary_topic",
    "primary_field",
    "primary_domain",
    "topics",
    "matched_queries",
    "document_text",
    "content_completeness"
]

with open(csv_path, "w", encoding="utf-8", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=csv_fields
    )

    writer.writeheader()

    for paper in processed:

        row = paper.copy()

        row["authors"] = "; ".join(row["authors"])
        row["topics"] = "; ".join(row["topics"])
        row["matched_queries"] = "; ".join(
            row["matched_queries"]
        )

        writer.writerow(row)


# --------------------------------------------------
# 6. Summary
# --------------------------------------------------

abstract_count = sum(
    paper["abstract_available"]
    for paper in processed
)

print("\n========== EXPANDED PREPROCESSING ==========")

print(f"Total processed papers: {len(processed)}")
print(f"Abstracts available: {abstract_count}")
print(f"Abstracts missing: {len(processed) - abstract_count}")

print("\nPrimary domains:")

from collections import Counter

domain_counts = Counter(
    paper["primary_domain"] or "Unknown"
    for paper in processed
)

for domain, count in domain_counts.most_common():
    print(f"{domain}: {count}")

print("\nSaved files:")
print(json_path)
print(csv_path)
