
import pandas as pd
from collections import Counter

INPUT = "data/processed/noesis_expanded.csv"
OUTPUT = "data/processed/metadata_quality_audit.csv"
REVIEW_OUTPUT = "data/processed/metadata_external_verification.csv"

df = pd.read_csv(INPUT)

required_fields = [
    "title",
    "abstract",
    "authors",
    "doi",
    "publication_year",
    "publication_source"
]

audit = df[["id"] + required_fields].copy()

# Normalize values for checking
for col in required_fields:
    audit[col] = audit[col].fillna("").astype(str).str.strip()

# Completeness indicators
for col in required_fields:
    audit[f"has_{col}"] = audit[col].ne("")

# Abstract availability is a completeness indicator,
# not proof of source reliability.
audit["abstract_status"] = audit["abstract"].apply(
    lambda x: "available" if x else "missing"
)

# Collect transparent metadata flags
def identify_flags(row):
    flags = []

    if not row["title"]:
        flags.append("missing_title")

    if not row["abstract"]:
        flags.append("missing_abstract")

    if not row["authors"]:
        flags.append("missing_authors")

    if not row["doi"]:
        flags.append("missing_doi")

    if not row["publication_source"]:
        flags.append("missing_publication_source")

    if not row["publication_year"]:
        flags.append("missing_publication_year")
    else:
        try:
            year = int(float(row["publication_year"]))
            if year < 1400 or year > 2026:
                flags.append("unusual_publication_year")
        except ValueError:
            flags.append("invalid_publication_year")

    return ";".join(flags) if flags else "none"

audit["metadata_flags"] = audit.apply(identify_flags, axis=1)

# Identify duplicate DOI values
doi_counts = (
    audit[audit["doi"] != ""]
    .groupby("doi")["id"]
    .count()
)

duplicate_dois = set(doi_counts[doi_counts > 1].index)

audit["duplicate_doi"] = audit["doi"].isin(duplicate_dois)

# Save the general metadata audit
audit.to_csv(OUTPUT, index=False)

# External verification cases already identified manually
external_cases = [
    {
        "id": "https://openalex.org/W7136136261",
        "openalex_doi": "10.5281/zenodo.19057636",
        "zenodo_record_id": "19057635",
        "zenodo_doi": "10.5281/zenodo.19057636",
        "claimed_publication_year": 2014,
        "zenodo_created": "2026-03-16",
        "verification_status": "needs_review",
        "notes": "Recent deposit with historical publication date; investigate DOI and publication history."
    },
    {
        "id": "https://openalex.org/W7133232212",
        "openalex_doi": "10.5281/zenodo.18831239",
        "zenodo_record_id": "18831239",
        "zenodo_doi": "10.5281/zenodo.18831240",
        "claimed_publication_year": 2006,
        "zenodo_created": "2026-03-02",
        "verification_status": "needs_review",
        "notes": "Recent deposit with historical publication date; OpenAlex and Zenodo DOI values differ."
    }
]

pd.DataFrame(external_cases).to_csv(REVIEW_OUTPUT, index=False)

# Summary
print("\n========== NOESIS METADATA AUDIT ==========")
print("Total papers:", len(audit))

for col in required_fields:
    missing = (audit[col] == "").sum()
    print(f"Missing {col}: {missing}")

print("Records with duplicate DOIs:", audit["duplicate_doi"].sum())
print(
    "Records with metadata flags:",
    (audit["metadata_flags"] != "none").sum()
)

print("\nSaved:", OUTPUT)
print("Saved:", REVIEW_OUTPUT)
