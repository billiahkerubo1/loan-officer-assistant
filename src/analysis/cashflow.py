from pathlib import Path

import pandas as pd


def main():
    df = pd.read_csv("data/classified_transactions.csv")

    df["completion_time"] = pd.to_datetime(
        df["completion_time"], errors="coerce"
    )

    df["paid_in"] = pd.to_numeric(df["paid_in"], errors="coerce").fillna(0)
    df["withdrawn"] = pd.to_numeric(
        df["withdrawn"], errors="coerce"
    ).fillna(0)

    # Exclude failed transactions and records without valid dates.
    df = df[
        (df["transaction_status"].str.lower() == "completed")
        & df["completion_time"].notna()
    ].copy()

    df["month"] = df["completion_time"].dt.to_period("M").astype(str)

    # Create separate inflow and outflow amounts by transaction category.
    df["inflow"] = df["paid_in"]
    df["outflow"] = df["withdrawn"]

    monthly = (
        df.groupby(
            ["applicant_id", "month", "predicted_category"],
            as_index=False,
        )
        .agg(
            transactions=("receipt_no", "count"),
            inflows=("inflow", "sum"),
            outflows=("outflow", "sum"),
        )
    )

    monthly.to_csv(
        "reports/monthly_category_cashflow.csv",
        index=False,
    )

    # Build an applicant-month view with key categories separated.
    inflow_categories = [
        "business_income",
        "betting_winnings",
        "loan_disbursement",
        "personal_transfer_in",
        "ambiguous_transfer_in",
        "reversal",
    ]

    outflow_categories = [
        "supplier_payment",
        "farm_inputs",
        "loan_repayment",
        "betting",
        "personal_transfer_out",
        "cash_withdrawal",
        "airtime_data",
        "bills_utilities",
        "school_fees",
        "savings",
    ]

    monthly_wide = monthly.pivot_table(
        index=["applicant_id", "month"],
        columns="predicted_category",
        values=["transactions", "inflows", "outflows"],
        aggfunc="sum",
        fill_value=0,
    )

    monthly_wide.columns = [
        f"{metric}_{category}"
        for metric, category in monthly_wide.columns
    ]

    monthly_wide = monthly_wide.reset_index()

    for category in inflow_categories:
        column = f"inflows_{category}"
        if column not in monthly_wide:
            monthly_wide[column] = 0

    for category in outflow_categories:
        column = f"outflows_{category}"
        if column not in monthly_wide:
            monthly_wide[column] = 0

    monthly_wide["identified_business_income"] = (
        monthly_wide["inflows_business_income"]
    )

    monthly_wide["non_business_inflows"] = (
        monthly_wide["inflows_betting_winnings"]
        + monthly_wide["inflows_loan_disbursement"]
        + monthly_wide["inflows_personal_transfer_in"]
        + monthly_wide["inflows_ambiguous_transfer_in"]
        + monthly_wide["inflows_reversal"]
    )

    monthly_wide["total_inflows"] = monthly_wide[
        [c for c in monthly_wide.columns if c.startswith("inflows_")]
    ].sum(axis=1)

    monthly_wide["total_outflows"] = monthly_wide[
        [c for c in monthly_wide.columns if c.startswith("outflows_")]
    ].sum(axis=1)

    monthly_wide["net_cash_flow"] = (
        monthly_wide["total_inflows"]
        - monthly_wide["total_outflows"]
    )

    monthly_wide.to_csv(
        "reports/monthly_applicant_cashflow.csv",
        index=False,
    )

    # Summarise the three-month observation period.
    summary = (
        monthly_wide.groupby("applicant_id")
        .agg(
            months_observed=("month", "nunique"),
            monthly_business_income_mean=(
                "identified_business_income", "mean"
            ),
            business_income_total=(
                "identified_business_income", "sum"
            ),
            total_inflows=("total_inflows", "sum"),
            total_outflows=("total_outflows", "sum"),
            net_cash_flow=("net_cash_flow", "sum"),
            betting_outflows=("outflows_betting", "sum"),
            loan_repayments=("outflows_loan_repayment", "sum"),
            supplier_payments=("outflows_supplier_payment", "sum"),
            farm_input_payments=("outflows_farm_inputs", "sum"),
        )
        .reset_index()
    )

    summary["business_income_monthly_average"] = (
        summary["business_income_total"]
        / summary["months_observed"]
    )

    summary.to_csv(
        "reports/applicant_cashflow_summary.csv",
        index=False,
    )

    print("\nMONTHLY APPLICANT CASH FLOW")
    print(
        monthly_wide[
            [
                "applicant_id",
                "month",
                "identified_business_income",
                "non_business_inflows",
                "total_outflows",
                "net_cash_flow",
                "outflows_betting",
                "outflows_loan_repayment",
            ]
        ].to_string(index=False)
    )

    print("\nAPPLICANT CASH FLOW SUMMARY")
    print(summary.round(2).to_string(index=False))

    print("\nREPORTS CREATED:")
    print("- reports/monthly_category_cashflow.csv")
    print("- reports/monthly_applicant_cashflow.csv")
    print("- reports/applicant_cashflow_summary.csv")


if __name__ == "__main__":
    main()
