import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 1. LOAD SOURCE DATA
# --------------------------------------------------

statements = pd.read_csv(DATA_DIR / "statements.csv")
labels = pd.read_csv(DATA_DIR / "labels_sample.csv")

with open(DATA_DIR / "applicants.json", encoding="utf-8") as file:
    applicants = json.load(file)

with open(DATA_DIR / "calendar.json", encoding="utf-8") as file:
    calendar = json.load(file)

required_columns = [
    "applicant_id",
    "receipt_no",
    "completion_time",
    "details",
    "transaction_status",
    "paid_in",
    "withdrawn",
    "balance",
]

missing_columns = set(required_columns) - set(statements.columns)

if missing_columns:
    raise ValueError(f"Missing statement columns: {missing_columns}")

df = statements.copy()

# --------------------------------------------------
# 2. INSPECT MISSINGNESS BEFORE IMPUTATION
# --------------------------------------------------

amount_columns = ["paid_in", "withdrawn", "balance"]

# Record original missingness before conversion.
original_missing = df[amount_columns].isna()

# Convert amounts to numeric, preserving conversion failures
# as NaN so they can be investigated.
for column in amount_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

conversion_failures = {}

for column in amount_columns:
    conversion_failures[column] = int(
        (
            ~original_missing[column]
            & df[column].isna()
        ).sum()
    )

# Examine the relationship between missing inflows and outflows.
paid_missing = df["paid_in"].isna()
withdrawn_missing = df["withdrawn"].isna()

both_missing = paid_missing & withdrawn_missing
paid_only_missing = paid_missing & ~withdrawn_missing
withdrawn_only_missing = ~paid_missing & withdrawn_missing
neither_missing = ~paid_missing & ~withdrawn_missing

missingness_patterns = {
    "both_paid_in_and_withdrawn_missing": int(both_missing.sum()),
    "paid_in_missing_with_withdrawn_present": int(
        paid_only_missing.sum()
    ),
    "withdrawn_missing_with_paid_in_present": int(
        withdrawn_only_missing.sum()
    ),
    "neither_amount_missing": int(neither_missing.sum()),
}

# --------------------------------------------------
# 3. APPLY CONDITIONAL MISSING-VALUE TREATMENT
# --------------------------------------------------

# Work on a separate copy. Original missingness remains
# available in df for reporting and auditing.
analysis_df = df.copy()

# A missing side can be treated as a structural zero only
# when the opposite amount is actually recorded.
analysis_df.loc[
    paid_only_missing, "paid_in"
] = 0

analysis_df.loc[
    withdrawn_only_missing, "withdrawn"
] = 0

# Rows with both amounts missing remain unresolved.
# They will not be included in financial totals.
analysis_df["amount_data_status"] = "complete"

analysis_df.loc[
    paid_only_missing | withdrawn_only_missing,
    "amount_data_status"
] = "structural_zero_inferred"

analysis_df.loc[
    both_missing,
    "amount_data_status"
] = "unresolved_both_missing"

# --------------------------------------------------
# 4. VALIDATE DATES AND TRANSACTION STATUS
# --------------------------------------------------

analysis_df["completion_time"] = pd.to_datetime(
    analysis_df["completion_time"],
    errors="coerce"
)

df["completion_time"] = pd.to_datetime(
    df["completion_time"],
    errors="coerce"
)

# Only completed transactions with usable financial amounts
# are eligible for financial aggregation.
completed = analysis_df[
    analysis_df["transaction_status"]
    .astype(str)
    .str.strip()
    .str.lower()
    .eq("completed")
].copy()

financial_records = completed[
    completed["amount_data_status"] != "unresolved_both_missing"
].copy()

financial_records["month"] = (
    financial_records["completion_time"]
    .dt.to_period("M")
    .astype(str)
)

# --------------------------------------------------
# 5. MONTHLY CASH FLOW
# --------------------------------------------------

monthly = (
    financial_records.groupby(["applicant_id", "month"])
    .agg(
        transaction_count=("receipt_no", "count"),
        gross_inflows=("paid_in", "sum"),
        gross_outflows=("withdrawn", "sum"),
        average_balance=("balance", "mean"),
        minimum_balance=("balance", "min"),
    )
    .reset_index()
)

monthly["net_cash_flow"] = (
    monthly["gross_inflows"] - monthly["gross_outflows"]
)

monthly.to_csv(
    REPORT_DIR / "monthly_cash_flow.csv",
    index=False
)

# --------------------------------------------------
# 6. APPLICANT-LEVEL CASH FLOW
# --------------------------------------------------

applicant_summary = (
    financial_records.groupby("applicant_id")
    .agg(
        transaction_count=("receipt_no", "count"),
        gross_inflows=("paid_in", "sum"),
        gross_outflows=("withdrawn", "sum"),
        average_balance=("balance", "mean"),
        minimum_balance=("balance", "min"),
    )
    .reset_index()
)

applicant_summary["net_cash_flow"] = (
    applicant_summary["gross_inflows"]
    - applicant_summary["gross_outflows"]
)

applicant_summary.to_csv(
    REPORT_DIR / "applicant_cash_flow.csv",
    index=False
)

# --------------------------------------------------
# 7. DATA QUALITY REPORT
# --------------------------------------------------

quality = {
    "total_rows": len(df),
    "total_columns": len(df.columns),
    "duplicate_receipts": int(
        df["receipt_no"].duplicated().sum()
    ),
    "invalid_dates": int(
        df["completion_time"].isna().sum()
    ),
    "date_start": str(df["completion_time"].min()),
    "date_end": str(df["completion_time"].max()),
    "applicant_transaction_counts": (
        df["applicant_id"].value_counts().to_dict()
    ),
    "transaction_status_counts": (
        df["transaction_status"]
        .value_counts(dropna=False)
        .to_dict()
    ),
}

label_distribution = labels["category"].value_counts().to_dict()

# --------------------------------------------------
# 8. GENERATE REPORT
# --------------------------------------------------

lines = [
    "LOAN OFFICER ASSISTANT - EXPLORATORY DATA ANALYSIS",
    "=" * 60,
    "",
    "1. DATASET OVERVIEW",
    f"Total transactions: {quality['total_rows']}",
    f"Columns: {list(df.columns)}",
    f"Date range: {quality['date_start']} to {quality['date_end']}",
    f"Applicants: {df['applicant_id'].nunique()}",
    "",
    "2. ORIGINAL MISSING VALUES",
    "Missing values before any treatment:",
]

for column in amount_columns:
    lines.append(
        f"  {column}: {int(original_missing[column].sum())}"
    )

lines += [
    "",
    "3. NUMERIC CONVERSION FAILURES",
]

for column, count in conversion_failures.items():
    lines.append(f"  {column}: {count}")

lines += [
    "",
    "4. PAID_IN / WITHDRAWN MISSINGNESS PATTERNS",
    "These patterns help assess whether missing values are structural.",
]

for pattern, count in missingness_patterns.items():
    lines.append(f"  {pattern}: {count}")

lines += [
    "",
    "5. MISSINGNESS TREATMENT",
    f"Rows with both amounts missing: {int(both_missing.sum())}",
    f"Rows with inferred zero paid_in: {int(paid_only_missing.sum())}",
    f"Rows with inferred zero withdrawn: {int(withdrawn_only_missing.sum())}",
    "Only the missing side is set to zero when the opposite amount exists.",
    "Rows with both amounts missing remain unresolved.",
    "Unresolved rows are excluded from financial totals.",
    "Missing balances are not imputed.",
    "",
    "6. OTHER DATA QUALITY CHECKS",
    f"Duplicate receipt numbers: {quality['duplicate_receipts']}",
    f"Invalid dates: {quality['invalid_dates']}",
    "Transaction statuses:",
]

for status, count in quality["transaction_status_counts"].items():
    lines.append(f"  {status}: {count}")

lines += [
    "",
    "7. TRANSACTIONS BY APPLICANT",
]

for applicant, count in quality["applicant_transaction_counts"].items():
    lines.append(f"  {applicant}: {count}")

lines += [
    "",
    "8. LABEL SAMPLE DISTRIBUTION",
]

for category, count in label_distribution.items():
    lines.append(f"  {category}: {count}")

lines += [
    "",
    "9. APPLICANT CASH FLOW",
    applicant_summary.to_string(index=False),
    "",
    "10. MONTHLY CASH FLOW",
    monthly.to_string(index=False),
    "",
    "11. APPLICANT PROFILES",
    json.dumps(applicants, indent=2),
    "",
    "12. CALENDAR DATA",
    json.dumps(calendar, indent=2),
    "",
    "IMPORTANT LIMITATIONS",
    "A missing amount is not automatically evidence of zero.",
    "A missing side is treated as a structural zero only when",
    "the opposite transaction amount is recorded.",
    "Rows with both amounts missing are excluded from totals.",
    "Gross inflows are not verified business income.",
    "Classification is required before lending analysis.",
    "Failed transactions are excluded from financial totals.",
]

report = "\n".join(lines)

report_path = REPORT_DIR / "eda_report.txt"
report_path.write_text(report, encoding="utf-8")

print(report)

print("\nEDA reports saved:")
print(f"- {report_path}")
print(f"- {REPORT_DIR / 'monthly_cash_flow.csv'}")
print(f"- {REPORT_DIR / 'applicant_cash_flow.csv'}")
