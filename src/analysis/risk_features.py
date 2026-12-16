
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "data" / "classified_transactions.csv"
OUTPUT_FILE = ROOT / "reports" / "applicant_risk_features.csv"

LOW_BALANCE_THRESHOLD = 500.0


def main():
    df = pd.read_csv(INPUT_FILE)

    required = {
        "applicant_id",
        "completion_time",
        "transaction_status",
        "paid_in",
        "withdrawn",
        "balance",
        "predicted_category",
        "review_required",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["completion_time"] = pd.to_datetime(
        df["completion_time"], errors="coerce"
    )

    for column in ["paid_in", "withdrawn", "balance"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["paid_in"] = df["paid_in"].fillna(0)
    df["withdrawn"] = df["withdrawn"].fillna(0)

    df = df[
        (df["transaction_status"] == "Completed")
        & df["completion_time"].notna()
    ].copy()

    df["month"] = df["completion_time"].dt.to_period("M").astype(str)

    df["review_required"] = (
        df["review_required"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    if "suspicious_text" in df.columns:
        df["suspicious_text"] = (
            df["suspicious_text"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["true", "1", "yes"])
        )
    else:
        df["suspicious_text"] = False

    results = []

    for applicant_id, group in df.groupby("applicant_id"):
        business = group[
            group["predicted_category"] == "business_income"
        ]

        reviewed_business = business[business["review_required"]]
        unreviewed_business = business[~business["review_required"]]

        betting = group[group["predicted_category"] == "betting"]
        repayments = group[
            group["predicted_category"] == "loan_repayment"
        ]

        monthly_income = business.groupby("month")["paid_in"].sum()

        all_months = sorted(group["month"].unique())
        monthly_income = monthly_income.reindex(
            all_months, fill_value=0
        )

        income_mean = monthly_income.mean()
        income_std = monthly_income.std(ddof=0)

        income_cv = (
            income_std / income_mean
            if income_mean > 0
            else np.nan
        )

        business_income = business["paid_in"].sum()
        reviewed_income = reviewed_business["paid_in"].sum()
        unreviewed_income = unreviewed_business["paid_in"].sum()

        has_identified_income = business_income > 0

        # Classification does not independently verify the purpose of income.
        # No income is accepted as verified until human verification exists.
        has_verified_income = False
        verified_income = 0.0

        if has_identified_income:
            income_data_status = "income_requires_verification"
        else:
            income_data_status = "no_identified_income"

        positive_income_months = int((monthly_income > 0).sum())

        valid_balances = group["balance"].dropna()
        low_balance_count = int(
            (valid_balances < LOW_BALANCE_THRESHOLD).sum()
        )

        transaction_count = len(group)

        low_balance_ratio = (
            low_balance_count / len(valid_balances)
            if len(valid_balances) > 0
            else np.nan
        )

        total_inflows = group["paid_in"].sum()
        total_outflows = group["withdrawn"].sum()
        betting_outflows = betting["withdrawn"].sum()
        loan_repayments = repayments["withdrawn"].sum()

        monthly_net = (
            group.groupby("month")["paid_in"].sum()
            - group.groupby("month")["withdrawn"].sum()
        )

        repayment_to_income = (
            loan_repayments / business_income
            if business_income > 0
            else np.nan
        )

        betting_to_outflows = (
            betting_outflows / total_outflows
            if total_outflows > 0
            else np.nan
        )

        results.append({
            "applicant_id": applicant_id,
            "months_observed": len(all_months),
            "completed_transactions": transaction_count,

            "has_identified_business_income": has_identified_income,
            "has_verified_business_income": has_verified_income,
            "income_data_status": income_data_status,

            "identified_business_income": round(
                business_income, 2
            ),
            "review_required_business_income": round(
                reviewed_income, 2
            ),
            "unreviewed_business_income": round(
                unreviewed_income, 2
            ),
            "verified_business_income": round(
                verified_income, 2
            ),

            "average_monthly_business_income": round(
                income_mean, 2
            ),
            "business_income_std": round(income_std, 2),
            "business_income_cv": (
                round(income_cv, 3)
                if pd.notna(income_cv)
                else np.nan
            ),
            "months_with_business_income": positive_income_months,

            "total_inflows": round(total_inflows, 2),
            "total_outflows": round(total_outflows, 2),
            "net_cash_flow": round(
                total_inflows - total_outflows, 2
            ),
            "positive_net_cash_flow_months": int(
                (monthly_net > 0).sum()
            ),
            "negative_net_cash_flow_months": int(
                (monthly_net < 0).sum()
            ),

            "betting_outflows": round(betting_outflows, 2),
            "betting_share_of_outflows": (
                round(betting_to_outflows, 3)
                if pd.notna(betting_to_outflows)
                else np.nan
            ),

            "loan_repayments": round(loan_repayments, 2),
            "loan_repayments_to_business_income": np.nan,

            "low_balance_threshold_kes": LOW_BALANCE_THRESHOLD,
            "low_balance_transactions": low_balance_count,
            "low_balance_share": (
                round(low_balance_ratio, 3)
                if pd.notna(low_balance_ratio)
                else np.nan
            ),
            "minimum_observed_balance": (
                round(valid_balances.min(), 2)
                if len(valid_balances) > 0
                else np.nan
            ),

            "transactions_requiring_review": int(
                group["review_required"].sum()
            ),
            "suspicious_instruction_count": int(
                group["suspicious_text"].sum()
            ),
        })

    output = pd.DataFrame(results).sort_values("applicant_id")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_FILE, index=False)

    print("\nAPPLICANT RISK FEATURES")
    print(output.to_string(index=False))
    print(f"\nSaved to: {OUTPUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
