
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "reports" / "applicant_risk_features.csv"
OUTPUT_FILE = ROOT / "reports" / "applicant_credit_scores.csv"

WEIGHTS = {
    "income": 35,
    "cash_flow": 25,
    "debt": 20,
    "betting": 10,
    "liquidity": 10,
}


def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def score_income(row):
    return 0, [
        "Classifier-identified business income has not been independently verified.",
        "Income score withheld pending human verification."
    ]

def score_cash_flow(row):
    reasons = []
    positive = row["positive_net_cash_flow_months"]
    negative = row["negative_net_cash_flow_months"]
    net = row["net_cash_flow"]

    score = 10

    if positive >= 2:
        score += 8
        reasons.append("Net cash flow was positive in at least two months.")
    elif positive == 1:
        score += 4
        reasons.append("Net cash flow was positive in one month.")
    else:
        reasons.append("No observed month had positive net cash flow.")

    if net > 0:
        score += 7
        reasons.append("Overall observed net cash flow was positive.")
    else:
        reasons.append("Overall observed net cash flow was zero or negative.")

    if negative >= 2:
        score -= 3
        reasons.append("At least two months had negative net cash flow.")

    return clamp(score, 0, WEIGHTS["cash_flow"]), reasons


def score_debt(row):
    repayments = row["loan_repayments"]
    ratio = row["loan_repayments_to_business_income"]

    if repayments <= 0:
        return 12, [
            "No loan repayments were identified in the observed transactions; "
            "external debt remains unknown."
        ]

    if pd.isna(ratio):
        return 3, [
            "Existing repayments were identified, but verified business "
            "income is unavailable. Debt affordability requires review."
        ]

    if ratio <= 0.10:
        score = 18
    elif ratio <= 0.20:
        score = 14
    elif ratio <= 0.30:
        score = 10
    elif ratio <= 0.40:
        score = 6
    else:
        score = 2

    return score, [
        f"Observed loan repayments equal {ratio:.1%} of verified business income."
    ]

def score_betting(row):
    share = row["betting_share_of_outflows"]

    if pd.isna(share):
        return 5, ["Betting exposure could not be calculated."]

    if share <= 0.01:
        return 10, ["Betting represents at most 1% of observed outflows."]
    if share <= 0.05:
        return 8, ["Betting represents between 1% and 5% of observed outflows."]
    if share <= 0.15:
        return 6, ["Betting represents between 5% and 15% of observed outflows."]
    if share <= 0.30:
        return 3, ["Betting represents between 15% and 30% of observed outflows."]

    return 1, ["Betting represents more than 30% of observed outflows."]


def score_liquidity(row):
    share = row["low_balance_share"]
    minimum = row["minimum_observed_balance"]

    if pd.isna(share):
        return 5, ["Low-balance exposure could not be calculated."]

    if share <= 0.05:
        score = 10
        reason = "Few observed transactions had balances below KES 500."
    elif share <= 0.15:
        score = 7
        reason = "Some transactions had balances below KES 500."
    elif share <= 0.30:
        score = 4
        reason = "Frequent low balances indicate limited observed liquidity."
    else:
        score = 2
        reason = "A high share of transactions had balances below KES 500."

    if pd.notna(minimum) and minimum < 50:
        score = max(0, score - 2)
        reason += " Minimum observed balance was below KES 50."

    return score, [reason]


def assess_evidence(row):
    reasons = []
    confidence = 100

    status = row["income_data_status"]

    if status == "no_identified_income":
        confidence -= 40
        reasons.append("No identifiable business income was established.")
    else:
        confidence -= 40
        reasons.append(
            "Classifier-identified business income requires independent verification."
        )

    review_count = row["transactions_requiring_review"]

    if review_count > 100:
        confidence -= 15
        reasons.append("More than 100 transactions require review.")
    elif review_count > 30:
        confidence -= 10
        reasons.append("More than 30 transactions require review.")

    if row["suspicious_instruction_count"] > 0:
        confidence -= 15
        reasons.append("Instruction-like transaction text requires inspection.")

    if row["months_observed"] < 3:
        confidence -= 20
        reasons.append("Fewer than three months of transaction history.")

    confidence = clamp(confidence, 0, 100)

    if confidence >= 80:
        band = "High"
    elif confidence >= 50:
        band = "Medium"
    else:
        band = "Low"

    return confidence, band, reasons


def determine_risk_band(score):
    if score >= 80:
        return "Low"
    if score >= 65:
        return "Moderate"
    if score >= 50:
        return "Elevated"
    return "High"


def determine_review_status(row):
    reasons = []

    if row["income_data_status"] != "income_verified":
        reasons.append("Business income requires verification.")

    if row["suspicious_instruction_count"] > 0:
        reasons.append("Suspicious transaction text requires inspection.")

    if row["months_observed"] < 3:
        reasons.append("Insufficient transaction history.")

    if row["transactions_requiring_review"] > 100:
        reasons.append("High number of transactions require classification review.")

    return bool(reasons), reasons


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required = {
        "applicant_id",
        "months_observed",
        "months_with_business_income",
        "verified_business_income",
        "business_income_cv",
        "income_data_status",
        "net_cash_flow",
        "positive_net_cash_flow_months",
        "negative_net_cash_flow_months",
        "loan_repayments",
        "loan_repayments_to_business_income",
        "betting_share_of_outflows",
        "low_balance_share",
        "minimum_observed_balance",
        "transactions_requiring_review",
        "suspicious_instruction_count",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    results = []

    for _, row in df.iterrows():
        components = {
            "income": score_income(row),
            "cash_flow": score_cash_flow(row),
            "debt": score_debt(row),
            "betting": score_betting(row),
            "liquidity": score_liquidity(row),
        }

        total_score = sum(value[0] for value in components.values())

        confidence, confidence_band, confidence_reasons = assess_evidence(row)

        review_required, review_reasons = determine_review_status(row)

        component_scores = {
            f"{name}_score": value[0]
            for name, value in components.items()
        }

        explanations = []

        for name, (_, reasons) in components.items():
            explanations.extend(
                f"{name.replace('_', ' ').title()}: {reason}"
                for reason in reasons
            )

        results.append({
            "applicant_id": row["applicant_id"],
            **component_scores,
            "financial_risk_score": round(total_score, 1),
            "risk_band": determine_risk_band(total_score),
            "evidence_confidence_score": confidence,
            "evidence_confidence_band": confidence_band,
            "human_review_required": review_required,
            "human_review_reasons": " | ".join(review_reasons),
            "evidence_explanation": " | ".join(confidence_reasons),
            "score_explanation": " | ".join(explanations),
        })

    output = pd.DataFrame(results).sort_values("applicant_id")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_FILE, index=False)

    print("\nAPPLICANT CREDIT SCORES")
    print(output.to_string(index=False))
    print(f"\nSaved to: {OUTPUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
