from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "statements.csv"
APPLICANT_OUTPUT = PROJECT_ROOT / "reports" / "applicant_transfer_patterns.csv"
MONTHLY_OUTPUT = PROJECT_ROOT / "reports" / "monthly_transfer_patterns.csv"

REQUIRED_COLUMNS = {
    "applicant_id",
    "receipt_no",
    "completion_time",
    "details",
    "transaction_status",
    "paid_in",
}


def load_transfers():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["amount"] = pd.to_numeric(df["paid_in"], errors="coerce")
    df["completion_time"] = pd.to_datetime(
        df["completion_time"], errors="coerce"
    )

    details = df["details"].fillna("").astype(str)

    df = df[
        df["transaction_status"].astype(str).str.strip().str.lower().eq("completed")
        & details.str.contains("FUNDS RECEIVED FROM", case=False, na=False)
        & df["amount"].gt(0)
        & df["completion_time"].notna()
    ].copy()

    df["month"] = df["completion_time"].dt.to_period("M").astype(str)

    # Extract sender identifiers for counting only.
    # Sender identifiers are never written to the output reports.
    df["sender_key"] = (
        df["details"]
        .astype(str)
        .str.extract(
            r"FUNDS RECEIVED FROM\s+([^\s-]+)",
            expand=False,
            flags=2,
        )
        .str.strip()
    )

    return df


def build_reports():
    df = load_transfers()

    if df.empty:
        raise ValueError("No completed incoming person-to-person transfers found.")

    monthly = (
        df.groupby(["applicant_id", "month"])
        .agg(
            transactions=("amount", "count"),
            total_received=("amount", "sum"),
            average_amount=("amount", "mean"),
            median_amount=("amount", "median"),
        )
        .reset_index()
    )

    monthly[["total_received", "average_amount", "median_amount"]] = (
        monthly[["total_received", "average_amount", "median_amount"]].round(2)
    )

    df["amount_band"] = pd.cut(
        df["amount"],
        bins=[-1, 500, 1000, 2000, 5000, float("inf")],
        labels=[
            "0-500",
            "501-1000",
            "1001-2000",
            "2001-5000",
            "Above 5000",
        ],
    )

    size_distribution = (
        df.pivot_table(
            index="applicant_id",
            columns="amount_band",
            values="amount",
            aggfunc="count",
            fill_value=0,
            observed=False,
        )
        .reset_index()
    )

    expected_bands = [
        "0-500",
        "501-1000",
        "1001-2000",
        "2001-5000",
        "Above 5000",
    ]

    for band in expected_bands:
        if band not in size_distribution.columns:
            size_distribution[band] = 0

    sender_stats = (
        df.groupby("applicant_id")
        .agg(
            incoming_transfer_count=("amount", "count"),
            total_received=("amount", "sum"),
            average_amount=("amount", "mean"),
            median_amount=("amount", "median"),
            minimum_amount=("amount", "min"),
            maximum_amount=("amount", "max"),
            distinct_sender_count=("sender_key", "nunique"),
            parsed_sender_count=("sender_key", "count"),
        )
        .reset_index()
    )

    monthly_stats = (
        monthly.groupby("applicant_id")
        .agg(
            active_months=("month", "nunique"),
            average_monthly_transfers=("transactions", "mean"),
            minimum_monthly_transfers=("transactions", "min"),
            maximum_monthly_transfers=("transactions", "max"),
            average_monthly_receipts=("total_received", "mean"),
        )
        .reset_index()
    )

    monthly_stats["monthly_transfer_count_cv"] = (
        monthly.groupby("applicant_id")["transactions"]
        .agg(lambda values: (
            values.std(ddof=0) / values.mean()
            if values.mean() else 0
        ))
        .values
    )

    result = (
        sender_stats
        .merge(monthly_stats, on="applicant_id", how="left")
        .merge(
            size_distribution[["applicant_id"] + expected_bands],
            on="applicant_id",
            how="left",
        )
    )

    result["sender_parse_rate"] = (
        result["parsed_sender_count"] / result["incoming_transfer_count"]
    )

    result["average_amount"] = result["average_amount"].round(2)
    result["median_amount"] = result["median_amount"].round(2)
    result["average_monthly_transfers"] = (
        result["average_monthly_transfers"].round(2)
    )
    result["average_monthly_receipts"] = (
        result["average_monthly_receipts"].round(2)
    )
    result["monthly_transfer_count_cv"] = (
        result["monthly_transfer_count_cv"].round(3)
    )
    result["sender_parse_rate"] = result["sender_parse_rate"].round(3)

    # These are descriptions of observed activity, not income classifications.
    result["income_verification_status"] = "unverified"
    result["affordability_treatment"] = "exclude_until_verified"

    result["pattern_evidence"] = result.apply(
        lambda row: (
            f"{int(row['incoming_transfer_count'])} incoming transfers; "
            f"{int(row['distinct_sender_count'])} distinct sender identifiers; "
            f"{int(row['active_months'])} active months; "
            f"median transfer KES {row['median_amount']:.2f}. "
            "Transfer purpose has not been independently verified."
        ),
        axis=1,
    )

    result = result.drop(columns=["parsed_sender_count"])

    APPLICANT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(APPLICANT_OUTPUT, index=False)
    monthly.to_csv(MONTHLY_OUTPUT, index=False)

    print("\nAPPLICANT TRANSFER-PATTERN ANALYSIS")
    print("=" * 65)

    display_columns = [
        "applicant_id",
        "incoming_transfer_count",
        "distinct_sender_count",
        "active_months",
        "average_monthly_transfers",
        "average_amount",
        "median_amount",
        "monthly_transfer_count_cv",
        "income_verification_status",
        "affordability_treatment",
    ]

    print(result[display_columns].to_string(index=False))

    print("\nMONTHLY TRANSFER ACTIVITY")
    print("=" * 65)
    print(monthly.to_string(index=False))

    print("\nReports saved:")
    print(f"  {APPLICANT_OUTPUT}")
    print(f"  {MONTHLY_OUTPUT}")
    print("\nPrivacy: sender identifiers and transaction descriptions are not exported.")


def main():
    build_reports()


if __name__ == "__main__":
    main()
