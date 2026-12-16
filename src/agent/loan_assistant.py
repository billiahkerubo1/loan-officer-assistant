
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PIPELINE_MODULES = [
    "src.classification.classifier",
    "src.analysis.cashflow",
    "src.analysis.risk_features",
    "src.scoring.score_applicants",
    "src.scoring.affordability",
]

REPORT_FILES = {
    "cashflow": "reports/applicant_cashflow_summary.csv",
    "features": "reports/applicant_risk_features.csv",
    "scores": "reports/applicant_credit_scores.csv",
    "affordability": "reports/loan_recommendations.csv",
}


def run_pipeline():
    print("\nRUNNING LOAN ASSESSMENT PIPELINE")
    print("=" * 55)

    for module in PIPELINE_MODULES:
        print(f"\nRunning {module}...")

        subprocess.run(
            [sys.executable, "-m", module],
            cwd=PROJECT_ROOT,
            check=True,
        )

    print("\nPipeline completed successfully.")


def load_applicant(applicant_id):
    path = PROJECT_ROOT / "data" / "applicants.json"

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    applicants = data.get("applicants", [])

    for applicant in applicants:
        if applicant.get("applicant_id") == applicant_id:
            return applicant

    raise ValueError(f"Applicant {applicant_id} was not found.")


def load_report(report_name, applicant_id):
    path = PROJECT_ROOT / REPORT_FILES[report_name]

    if not path.exists():
        raise FileNotFoundError(f"Required report not found: {path}")

    df = pd.read_csv(path)

    if "applicant_id" not in df.columns:
        raise ValueError(f"Report has no applicant_id column: {path}")

    matches = df[df["applicant_id"].astype(str) == applicant_id]

    if matches.empty:
        raise ValueError(
            f"No assessment found for {applicant_id} in {path.name}"
        )

    return matches.iloc[0]


def get_value(row, column, default="Not available"):
    if column not in row.index:
        return default

    value = row[column]

    if pd.isna(value):
        return default

    return value


def format_money(value):
    if value == "Not available":
        return value

    try:
        return f"KES {float(value):,.2f}"
    except (ValueError, TypeError):
        return str(value)


def format_score(value):
    if value == "Not available":
        return value

    try:
        return f"{float(value):.1f}/100"
    except (ValueError, TypeError):
        return str(value)


def format_boolean(value):
    if value == "Not available":
        return value

    if isinstance(value, str):
        return value

    return "Yes" if bool(value) else "No"


def display_assessment(applicant_id):
    applicant = load_applicant(applicant_id)

    cashflow = load_report("cashflow", applicant_id)
    features = load_report("features", applicant_id)
    scores = load_report("scores", applicant_id)
    affordability = load_report("affordability", applicant_id)

    print("\n" + "=" * 65)
    print("LOAN OFFICER ASSISTANT")
    print("APPLICANT ASSESSMENT")
    print("=" * 65)

    print("\n1. APPLICANT PROFILE")
    print("-" * 65)
    print(f"Applicant ID:       {applicant_id}")
    print(f"Applicant:          {applicant.get('name', 'Not available')}")
    print(f"Business:           {applicant.get('business', 'Not available')}")
    print(f"Loan product:       {applicant.get('product', 'Not available')}")
    print(
        "Requested amount:  "
        + format_money(applicant.get("loan_requested_kes"))
    )

    print("\n2. CASH FLOW")
    print("-" * 65)
    print(
        "Classifier-identified income (unverified): "
        + format_money(
            get_value(
                cashflow,
                "identified_business_income",
            )
        )
    )
    print(
        "Total inflows:              "
        + format_money(get_value(cashflow, "total_inflows"))
    )
    print(
        "Total outflows:             "
        + format_money(get_value(cashflow, "total_outflows"))
    )
    print(
        "Net cash flow:              "
        + format_money(get_value(cashflow, "net_cash_flow"))
    )
    print(
        "Monthly average income:     "
        + format_money(
            get_value(cashflow, "average_monthly_business_income")
        )
    )

    print("\n3. FINANCIAL RISK INDICATORS")
    print("-" * 65)
    print(
        "Observed months:            "
        + str(get_value(features, "months_observed"))
    )
    print(
        "Completed transactions:     "
        + str(get_value(features, "completed_transactions"))
    )
    print(
        "Income data status:         "
        + str(get_value(features, "income_data_status"))
    )
    print(
        "Betting outflows:           "
        + format_money(get_value(features, "betting_outflows"))
    )
    print(
        "Betting share of outflows:  "
        + str(
            get_value(features, "betting_share_of_outflows")
        )
    )
    print(
        "Existing loan repayments:  "
        + format_money(get_value(features, "loan_repayments"))
    )
    print(
        "Low-balance transactions:   "
        + str(get_value(features, "low_balance_count"))
    )
    print(
        "Suspicious text detected:  "
        + format_boolean(
            get_value(features, "suspicious_instruction_count")
        )
    )

    print("\n4. RISK ASSESSMENT")
    print("-" * 65)
    score_is_provisional = (
        get_value(features, "income_data_status")
        != "income_verified"
    )

    print(
        "Financial risk score:      "
        + format_score(
            get_value(scores, "financial_risk_score")
        )
        + (" (PROVISIONAL)" if score_is_provisional else "")
    )
    if score_is_provisional:
        print(
            "Score limitation:          "
            "Income has not been independently verified. "
            "Do not interpret this as a final credit-risk score."
        )
    print(
        "Risk band:                  "
        + str(get_value(scores, "risk_band"))
    )
    print(
        "Evidence confidence:       "
        + format_score(
            get_value(scores, "evidence_confidence_score")
        )
    )
    print(
        "Evidence confidence band:  "
        + str(get_value(scores, "evidence_confidence_band"))
    )
    print(
        "Human review required:      "
        + format_boolean(
            get_value(scores, "human_review_required")
        )
    )

    print("\n5. LOAN AFFORDABILITY")
    print("-" * 65)
    print(
        "Requested amount:           "
        + format_money(
            get_value(affordability, "requested_amount_kes")
        )
    )
    print(
        "Available repayment capacity: "
        + format_money(
            get_value(
                affordability,
                "available_monthly_repayment_capacity_kes",
            )
        )
    )
    print(
        "Indicative maximum loan:    "
        + format_money(
            get_value(affordability, "indicative_maximum_loan_kes")
        )
    )
    print(
        "Recommended loan amount:    "
        + format_money(
            get_value(affordability, "recommended_loan_amount_kes")
        )
    )
    print(
        "Estimated monthly installment: "
        + format_money(
            get_value(
                affordability,
                "estimated_monthly_installment_kes",
            )
        )
    )
    print(
        "Affordability status:       "
        + str(get_value(affordability, "affordability_status"))
    )

    print("\n6. RECOMMENDATION")
    print("-" * 65)
    print(
        get_value(
            affordability,
            "recommendation_reason",
        )
    )
    print(
        "\nHuman review required: "
        + format_boolean(
            get_value(affordability, "human_review_required")
        )
    )

    print("\n" + "=" * 65)
    print("SCREENING OUTPUT ONLY. NOT A FINAL LENDING DECISION.")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(
        description="Local loan officer applicant assessment."
    )

    parser.add_argument(
        "--applicant",
        required=True,
        help="Applicant ID, for example A-102",
    )

    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Use existing reports without rerunning the pipeline.",
    )

    args = parser.parse_args()

    try:
        if not args.skip_pipeline:
            run_pipeline()

        display_assessment(args.applicant)

    except (
        FileNotFoundError,
        ValueError,
        subprocess.CalledProcessError,
        json.JSONDecodeError,
    ) as error:
        print(f"\nERROR: {error}")
        sys.exit(1)




import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PIPELINE_MODULES = [
    "src.classification.classifier",
    "src.analysis.cashflow",
    "src.analysis.risk_features",
    "src.scoring.score_applicants",
    "src.scoring.affordability",
]

REPORT_FILES = {
    "cashflow": "reports/applicant_cashflow_summary.csv",
    "features": "reports/applicant_risk_features.csv",
    "scores": "reports/applicant_credit_scores.csv",
    "affordability": "reports/loan_recommendations.csv",
}


def run_pipeline():
    print("\nRUNNING LOAN ASSESSMENT PIPELINE")
    print("=" * 65)

    for module in PIPELINE_MODULES:
        print(f"\nRunning {module}...")

        subprocess.run(
            [sys.executable, "-m", module],
            cwd=PROJECT_ROOT,
            check=True,
        )

    print("\nPipeline completed successfully.")


def load_applicant(applicant_id):
    path = PROJECT_ROOT / "data" / "applicants.json"

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    for applicant in data.get("applicants", []):
        if str(applicant.get("applicant_id")) == applicant_id:
            return applicant

    raise ValueError(f"Applicant {applicant_id} was not found.")


def load_report(report_name, applicant_id):
    path = PROJECT_ROOT / REPORT_FILES[report_name]

    if not path.exists():
        raise FileNotFoundError(f"Required report not found: {path}")

    df = pd.read_csv(path)

    if "applicant_id" not in df.columns:
        raise ValueError(f"Missing applicant_id column in {path.name}")

    matches = df[
        df["applicant_id"].astype(str) == applicant_id
    ]

    if matches.empty:
        raise ValueError(
            f"No record for {applicant_id} in {path.name}"
        )

    return matches.iloc[0]


def get_value(row, candidates, default=None):
    if isinstance(candidates, str):
        candidates = [candidates]

    for column in candidates:
        if column in row.index:
            value = row[column]

            if pd.notna(value):
                return value

    return default


def to_number(value, default=0.0):
    try:
        number = float(value)

        if pd.isna(number):
            return default

        return number
    except (ValueError, TypeError):
        return default


def format_money(value):
    if value is None:
        return "Not available"

    try:
        return f"KES {float(value):,.2f}"
    except (ValueError, TypeError):
        return "Not available"


def format_score(value):
    if value is None:
        return "Not available"

    try:
        return f"{float(value):.1f}/100"
    except (ValueError, TypeError):
        return "Not available"


def format_percentage(value):
    if value is None:
        return "Not available"

    try:
        return f"{float(value) * 100:.1f}%"
    except (ValueError, TypeError):
        return "Not available"


def format_boolean(value):
    if value is None:
        return "Not available"

    if isinstance(value, str):
        return "Yes" if value.strip().lower() in {
            "true", "yes", "1"
        } else "No"

    return "Yes" if bool(value) else "No"


def display_assessment(applicant_id):
    applicant = load_applicant(applicant_id)

    cashflow = load_report("cashflow", applicant_id)
    features = load_report("features", applicant_id)
    scores = load_report("scores", applicant_id)
    affordability = load_report("affordability", applicant_id)

    business_income = get_value(
        cashflow,
        [
            "identified_business_income",
            "business_income",
            "total_business_income",
        ],
    )

    if business_income is None:
        business_income = get_value(
            features,
            ["identified_business_income"],
        )

    average_income = get_value(
        cashflow,
        [
            "average_monthly_business_income",
            "monthly_average_business_income",
        ],
    )

    if average_income is None:
        average_income = get_value(
            features,
            ["average_monthly_business_income"],
        )

    low_balance_count = get_value(
        features,
        [
            "low_balance_count",
            "low_balance_transactions",
        ],
    )

    suspicious_count = get_value(
        features,
        [
            "suspicious_instruction_count",
            "suspicious_text_count",
        ],
        default=0,
    )

    betting_share = get_value(
        features,
        [
            "betting_share_of_outflows",
            "betting_outflow_share",
        ],
    )

    risk_review = get_value(
        scores,
        ["human_review_required"],
        default=False,
    )

    affordability_review = get_value(
        affordability,
        ["human_review_required"],
        default=False,
    )

    overall_review = (
        format_boolean(risk_review) == "Yes"
        or format_boolean(affordability_review) == "Yes"
    )

    affordability_status = get_value(
        affordability,
        ["affordability_status"],
        default="Not available",
    )

    recommendation_reason = get_value(
        affordability,
        ["recommendation_reason"],
        default="No recommendation reason available.",
    )

    print("\n" + "=" * 65)
    print("LOAN OFFICER ASSISTANT")
    print("APPLICANT ASSESSMENT")
    print("=" * 65)

    print("\n1. APPLICANT PROFILE")
    print("-" * 65)
    print(f"Applicant ID:       {applicant_id}")
    print(f"Applicant:          {applicant.get('name', 'Not available')}")
    print(f"Business:           {applicant.get('business', 'Not available')}")
    print(f"Loan product:       {applicant.get('product', 'Not available')}")
    print(
        "Requested amount:  "
        + format_money(applicant.get("loan_requested_kes"))
    )

    print("\n2. CASH FLOW")
    print("-" * 65)
    print(
        "Classifier-identified income (unverified): "
        + format_money(business_income)
    )
    print(
        "Average monthly classifier-identified income (unverified): "
        + format_money(average_income)
    )
    print(
        "Total inflows:              "
        + format_money(
            get_value(cashflow, ["total_inflows"])
        )
    )
    print(
        "Total outflows:             "
        + format_money(
            get_value(cashflow, ["total_outflows"])
        )
    )
    print(
        "Net cash flow:              "
        + format_money(
            get_value(cashflow, ["net_cash_flow"])
        )
    )

    print("\n3. FINANCIAL RISK INDICATORS")
    print("-" * 65)
    print(
        "Observed months:            "
        + str(get_value(features, ["months_observed"], "Not available"))
    )
    print(
        "Completed transactions:     "
        + str(
            get_value(
                features,
                ["completed_transactions"],
                "Not available",
            )
        )
    )
    print(
        "Income data status:         "
        + str(
            get_value(
                features,
                ["income_data_status"],
                "Not available",
            )
        )
    )
    print(
        "Betting outflows:           "
        + format_money(
            get_value(features, ["betting_outflows"])
        )
    )
    print(
        "Betting share of outflows:  "
        + format_percentage(betting_share)
    )
    print(
        "Existing loan repayments:  "
        + format_money(
            get_value(features, ["loan_repayments"])
        )
    )
    print(
        "Low-balance transactions:   "
        + str(
            low_balance_count
            if low_balance_count is not None
            else "Not available"
        )
    )
    print(
        "Suspicious text detected:  "
        + format_boolean(to_number(suspicious_count) > 0)
    )

    print("\n4. RISK ASSESSMENT")
    print("-" * 65)
    score_is_provisional = (
        get_value(
            features,
            ["income_data_status"],
            "Not available",
        )
        != "income_verified"
    )

    print(
        "Financial risk score:      "
        + format_score(
            get_value(scores, ["financial_risk_score"])
        )
        + (" (PROVISIONAL)" if score_is_provisional else "")
    )
    if score_is_provisional:
        print(
            "Score limitation:          "
            "Income has not been independently verified. "
            "This is not a final credit-risk assessment."
        )
    print(
        "Risk band:                  "
        + str(get_value(scores, ["risk_band"], "Not available"))
    )
    print(
        "Evidence confidence:       "
        + format_score(
            get_value(scores, ["evidence_confidence_score"])
        )
    )
    print(
        "Evidence confidence band:  "
        + str(
            get_value(
                scores,
                ["evidence_confidence_band"],
                "Not available",
            )
        )
    )
    print(
        "Risk review required:       "
        + format_boolean(risk_review)
    )
    print(
        "Affordability review:       "
        + format_boolean(affordability_review)
    )

    print("\n5. LOAN AFFORDABILITY")
    print("-" * 65)
    print(
        "Requested amount:           "
        + format_money(
            get_value(affordability, ["requested_amount_kes"])
        )
    )
    print(
        "Available repayment capacity: "
        + format_money(
            get_value(
                affordability,
                ["available_monthly_repayment_capacity_kes"],
            )
        )
    )
    print(
        "Indicative maximum loan:    "
        + format_money(
            get_value(
                affordability,
                ["indicative_maximum_loan_kes"],
            )
        )
    )
    print(
        "Recommended loan amount:    "
        + format_money(
            get_value(
                affordability,
                ["recommended_loan_amount_kes"],
            )
        )
    )
    print(
        "Estimated monthly installment: "
        + format_money(
            get_value(
                affordability,
                ["estimated_monthly_installment_kes"],
            )
        )
    )
    print(
        "Affordability status:       "
        + str(affordability_status)
    )

    print("\n6. FINAL SCREENING OUTCOME")
    print("-" * 65)
    print(f"Affordability finding: {recommendation_reason}")
    print(
        "Human review required: "
        + ("Yes" if overall_review else "No")
    )

    if overall_review:
        print(
            "Next action: Refer the assessment to a loan officer "
            "for review before any lending decision."
        )
    else:
        print(
            "Next action: Continue through the lender's "
            "independent approval process."
        )

    print("\n" + "=" * 65)
    print("SCREENING OUTPUT ONLY. NOT A FINAL LENDING DECISION.")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(
        description="Local loan officer applicant assessment."
    )

    parser.add_argument(
        "--applicant",
        required=True,
        help="Applicant ID, for example A-102",
    )

    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Use existing reports without rerunning the pipeline.",
    )

    args = parser.parse_args()

    try:
        if not args.skip_pipeline:
            run_pipeline()

        display_assessment(args.applicant)

    except (
        FileNotFoundError,
        ValueError,
        subprocess.CalledProcessError,
        json.JSONDecodeError,
    ) as error:
        print(f"\nERROR: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
