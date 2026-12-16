from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"

statements = pd.read_csv(DATA_DIR / "statements.csv")
labels = pd.read_csv(DATA_DIR / "labels_sample.csv")

# Match labelled transactions to their original statement records.
labelled = statements.merge(
    labels,
    on="receipt_no",
    how="inner",
    validate="one_to_one"
)

review_columns = [
    "applicant_id",
    "receipt_no",
    "completion_time",
    "details",
    "transaction_status",
    "paid_in",
    "withdrawn",
    "balance",
    "category",
]

labelled[review_columns].sort_values(
    ["category", "applicant_id"]
).to_csv(
    REPORT_DIR / "labelled_transaction_review.csv",
    index=False
)

# Examine recurring descriptions across all transactions.
patterns = (
    statements.groupby(
        ["details", "transaction_status"],
        dropna=False
    )
    .agg(
        transaction_count=("receipt_no", "count"),
        applicants=("applicant_id", "nunique"),
        total_inflows=("paid_in", "sum"),
        total_outflows=("withdrawn", "sum"),
    )
    .reset_index()
    .sort_values("transaction_count", ascending=False)
)

patterns.to_csv(
    REPORT_DIR / "transaction_pattern_review.csv",
    index=False
)

# Show label coverage.
print("\nLABELLED TRANSACTIONS")
print("=" * 70)
print(f"Matched labels: {len(labelled)} of {len(labels)}")

print("\nCATEGORY COUNTS")
print(labelled["category"].value_counts().to_string())

print("\nLABELLED EXAMPLES")
print(
    labelled[
        ["applicant_id", "details", "paid_in", "withdrawn", "category"]
    ].sort_values("category").to_string(index=False)
)

print("\nMOST FREQUENT TRANSACTION DESCRIPTIONS")
print("=" * 70)
print(patterns.head(40).to_string(index=False))

print("\nFILES SAVED")
print(REPORT_DIR / "labelled_transaction_review.csv")
print(REPORT_DIR / "transaction_pattern_review.csv")
