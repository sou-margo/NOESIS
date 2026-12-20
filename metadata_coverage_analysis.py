
import pandas as pd

AUDIT = "data/processed/metadata_quality_audit.csv"
CORPUS = "data/processed/noesis_expanded.csv"

audit = pd.read_csv(AUDIT)
corpus = pd.read_csv(CORPUS)

df = audit.merge(
    corpus[[
        "id",
        "publication_type",
        "primary_field",
        "primary_domain"
    ]],
    on="id",
    how="left"
)

def report_missingness(column, label):
    print(f"\n========== {label} ==========")

    summary = (
        df.groupby(column, dropna=False)
        .agg(
            total=("id", "count"),
            missing_abstract=("abstract", lambda x: x.isna().sum()),
            missing_doi=("doi", lambda x: x.isna().sum())
        )
        .sort_values("total", ascending=False)
    )

    summary["abstract_missing_pct"] = (
        summary["missing_abstract"] / summary["total"] * 100
    ).round(1)

    print(summary.to_string())

report_missingness("publication_type", "PUBLICATION TYPE")
report_missingness("primary_field", "RESEARCH FIELD")
report_missingness("primary_domain", "RESEARCH DOMAIN")

# Save the merged analysis dataset
df.to_csv(
    "data/processed/metadata_coverage_analysis.csv",
    index=False
)

print("\nSaved: data/processed/metadata_coverage_analysis.csv")
