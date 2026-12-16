
import json
import math
import re
from pathlib import Path

import pandas as pd

from src.scoring.config import (
    MAX_DEBT_TO_INCOME_RATIO,
    ANNUAL_INTEREST_RATE,
    LOAN_TERM_MONTHS,
)


ROOT = Path(__file__).resolve().parents[2]

FEATURES_FILE = ROOT / "reports" / "applicant_risk_features.csv"
SCORES_FILE = ROOT / "reports" / "applicant_credit_scores.csv"
APPLICANTS_FILE = ROOT / "data" / "applicants.json"
OUTPUT_FILE = ROOT / "reports" / "loan_recommendations.csv"

REQUEST_AMOUNT_KEYS = {
    "loan_requested_kes",
    "requested_amount",
    "requested_amount_kes",
    "requested_loan_amount",
    "requested_loan_amount_kes",
    "loan_amount_requested",
    "amount_requested",
}


def load_applicants():
    with open(APPLICANTS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def parse_amount(value):
    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        cleaned = re.sub(r"[^0-9.]", "", value)
        if cleaned:
            return float(cleaned)

    return None


def find_requested_amount(record):
    normalized_keys = {
        re.sub(r"[^a-z0-9]", "", key)
        for key in REQUEST_AMOUNT_KEYS
    }

    for key, value in record.items():
        normalized_key = re.sub(r"[^a-z0-9]", "", key.lower())

        if normalized_key in normalized_keys:
            return parse_amount(value)

    return None


def calculate_monthly_payment(principal):
    monthly_rate = ANNUAL_INTEREST_RATE / 12

    if principal <= 0:
        return 0.0

    if monthly_rate == 0:
        return principal / LOAN_TERM_MONTHS

    factor = (1 + monthly_rate) ** LOAN_TERM_MONTHS

    return principal * monthly_rate * factor / (factor - 1)


def calculate_loan_principal(monthly_payment):
    monthly_rate = ANNUAL_INTEREST_RATE / 12

    if monthly_payment <= 0:
        return 0.0

    if monthly_rate == 0:
        return monthly_payment * LOAN_TERM_MONTHS

    factor = (1 + monthly_rate) ** LOAN_TERM_MONTHS

    return monthly_payment * (factor - 1) / (
        monthly_rate * factor
    )


def round_down_to_nearest_thousand(amount):
    return math.floor(amount / 1000) * 1000


def main():
    for file_path in [
        FEATURES_FILE,
        SCORES_FILE,
        APPLICANTS_FILE,
    ]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    features = pd.read_csv(FEATURES_FILE)
    scores = pd.read_csv(SCORES_FILE)
    applicant_data = load_applicants()

    applicant_records = applicant_data.get("applicants", [])

    requested_amounts = {}

    for record in applicant_records:
        applicant_id = str(record["applicant_id"])
        amount = find_requested_amount(record)

        if amount is not None:
            requested_amounts[applicant_id] = amount

    data = features.merge(
        scores,
        on="applicant_id",
        how="left",
        validate="one_to_one",
    )

    results = []

    for _, row in data.iterrows():
        applicant_id = str(row["applicant_id"])
        requested_amount = requested_amounts.get(applicant_id)

        result = {
            "applicant_id": applicant_id,
            "requested_amount_kes": requested_amount,
            "identified_monthly_business_income_kes": 0.0,
            "existing_monthly_loan_repayments_kes": 0.0,
            "maximum_total_monthly_debt_payment_kes": 0.0,
            "available_monthly_repayment_capacity_kes": 0.0,
            "indicative_maximum_loan_kes": None,
            "recommended_loan_amount_kes": None,
            "estimated_monthly_installment_kes": None,
            "financial_risk_score": row.get(
                "financial_risk_score", None
            ),
            "risk_band": row.get("risk_band", None),
            "annual_interest_rate_assumption": ANNUAL_INTEREST_RATE,
            "loan_term_months_assumption": LOAN_TERM_MONTHS,
            "affordability_status": "",
            "human_review_required": True,
            "recommendation_reason": "",
        }

        if requested_amount is None:
            result["affordability_status"] = "missing_requested_amount"
            result["recommendation_reason"] = (
                "Requested loan amount was not found in applicants.json. "
                "No recommendation generated."
            )
            results.append(result)
            continue

        if (
            pd.isna(row["income_data_status"])
            or row["income_data_status"] != "income_verified"
        ):
            result["affordability_status"] = (
                "refer_for_income_verification"
            )
            result["recommendation_reason"] = (
                "Business income is not sufficiently established. "
                "Human verification is required before calculating "
                "repayment capacity."
            )
            results.append(result)
            continue

        months = row["months_observed"]
        identified_income = row["verified_business_income"]

        if (
            pd.isna(identified_income)
            or identified_income <= 0
            or pd.isna(months)
            or months <= 0
        ):
            result["affordability_status"] = (
                "insufficient_income_evidence"
            )
            result["recommendation_reason"] = (
                "A positive monthly business income figure is unavailable."
            )
            results.append(result)
            continue

        monthly_income = identified_income / months
        existing_monthly_repayments = row["loan_repayments"] / months

        maximum_total_debt_payment = (
            monthly_income * MAX_DEBT_TO_INCOME_RATIO
        )

        available_capacity = max(
            0,
            maximum_total_debt_payment - existing_monthly_repayments,
        )

        result["identified_monthly_business_income_kes"] = round(
            monthly_income, 2
        )
        result["existing_monthly_loan_repayments_kes"] = round(
            existing_monthly_repayments, 2
        )
        result["maximum_total_monthly_debt_payment_kes"] = round(
            maximum_total_debt_payment, 2
        )
        result["available_monthly_repayment_capacity_kes"] = round(
            available_capacity, 2
        )

        if available_capacity <= 0:
            result["affordability_status"] = (
                "no_remaining_repayment_capacity"
            )
            result["recommendation_reason"] = (
                "Existing identified repayments meet or exceed the "
                "configured maximum debt-payment limit."
            )
            results.append(result)
            continue

        maximum_principal = calculate_loan_principal(
            available_capacity
        )

        indicative_maximum = round_down_to_nearest_thousand(
            maximum_principal
        )

        recommended_amount = min(
            requested_amount,
            indicative_maximum,
        )

        monthly_installment = calculate_monthly_payment(
            recommended_amount
        )

        result["indicative_maximum_loan_kes"] = indicative_maximum
        result["recommended_loan_amount_kes"] = recommended_amount
        result["estimated_monthly_installment_kes"] = round(
            monthly_installment, 2
        )

        if recommended_amount <= 0:
            result["affordability_status"] = (
                "no_affordable_loan_amount"
            )
            result["recommendation_reason"] = (
                "Estimated repayment capacity does not support "
                "a positive loan amount under the configured parameters."
            )
        elif recommended_amount < requested_amount:
            result["affordability_status"] = (
                "reduced_amount_for_affordability"
            )
            result["recommendation_reason"] = (
                "Requested amount exceeds estimated repayment capacity. "
                "The indicative amount has been capped."
            )
        else:
            result["affordability_status"] = (
                "within_estimated_capacity"
            )
            result["recommendation_reason"] = (
                "Requested amount falls within estimated repayment "
                "capacity under the configured parameters."
            )

        result["human_review_required"] = True
        results.append(result)

    output = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_FILE, index=False)

    print("\nLOAN AFFORDABILITY RESULTS")
    print(output.to_string(index=False))
    print(f"\nSaved to: {OUTPUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
