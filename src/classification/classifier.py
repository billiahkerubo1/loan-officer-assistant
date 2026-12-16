import json
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "statements.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "classified_transactions.csv"
DEFAULT_RULES = PROJECT_ROOT / "config" / "classification_rules.json"

REQUIRED_COLUMNS = {
    "receipt_no", "applicant_id", "details",
    "transaction_status", "paid_in", "withdrawn"
}


def load_rules(config_path=DEFAULT_RULES):
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    with config_path.open("r", encoding="utf-8-sig") as file:
        config = json.load(file)

    categories = config.get("categories", [])
    if not categories or len(categories) != len(set(categories)):
        raise ValueError("Invalid or duplicate classification categories.")

    prepared_rules = []
    for rule in config.get("rules", []):
        required = {
            "id", "pattern", "direction", "category",
            "reason", "confidence", "review"
        }
        missing = required.difference(rule)
        if missing:
            raise ValueError(
                f"Rule {rule.get('id', 'unknown')} missing: {sorted(missing)}"
            )

        if rule["category"] not in categories:
            raise ValueError(f"Unsupported category in rule {rule['id']}.")

        if rule["direction"] not in {"inflow", "outflow"}:
            raise ValueError(f"Invalid direction in rule {rule['id']}.")

        confidence = float(rule["confidence"])
        if not 0 <= confidence <= 1:
            raise ValueError(f"Invalid confidence in rule {rule['id']}.")

        prepared_rules.append({
            **rule,
            "_pattern": re.compile(rule["pattern"], re.IGNORECASE)
        })

    suspicious_patterns = [
        re.compile(pattern, re.IGNORECASE)
        for pattern in config.get("suspicious_patterns", [])
    ]

    return {
        "categories": categories,
        "rules": prepared_rules,
        "suspicious_patterns": suspicious_patterns
    }


CATEGORIES = load_rules()['categories']

def safe_amount(value):
    amount = pd.to_numeric(value, errors="coerce")
    return 0.0 if pd.isna(amount) else float(amount)


def classify_row(row, config=None):
    if config is None:
        config = load_rules()

    raw_details = row.get("details", "")
    details = "" if pd.isna(raw_details) else str(raw_details)
    normalized = details.upper()

    raw_status = row.get("transaction_status", "")
    status = "" if pd.isna(raw_status) else str(raw_status).strip().lower()

    paid_in = safe_amount(row.get("paid_in"))
    withdrawn = safe_amount(row.get("withdrawn"))

    if paid_in > 0 and withdrawn == 0:
        direction = "inflow"
    elif withdrawn > 0 and paid_in == 0:
        direction = "outflow"
    else:
        direction = "undetermined"

    suspicious = any(
        pattern.search(details)
        for pattern in config["suspicious_patterns"]
    )

    def result(category, reason, confidence, review, rule_id, source="rule"):
        if suspicious:
            reason += (
                " Instruction-like text detected and ignored. "
                "Classification is based on transaction evidence."
            )
            review = True

        return {
            "predicted_category": category,
            "classification_reason": reason,
            "confidence": confidence,
            "review_required": bool(review),
            "suspicious_text": bool(suspicious),
            "classification_source": source,
            "classification_rule": rule_id,
            "classification_direction": direction
        }

    if status == "failed":
        return result(
            "failed_ignore", "Transaction status is Failed.",
            1.0, False, "system_failed_transaction"
        )

    if re.search(r"\bREVERSAL\b", normalized):
        return result(
            "reversal", "Description identifies a reversed transaction.",
            0.99, False, "system_reversal"
        )

    if direction in {"inflow", "outflow"}:
        for rule in config["rules"]:
            if rule["direction"] != direction:
                continue

            if rule["_pattern"].search(normalized):
                return result(
                    rule["category"],
                    rule["reason"],
                    float(rule["confidence"]),
                    rule["review"],
                    rule["id"]
                )

    if direction == "inflow":
        return result(
            "ambiguous_transfer_in",
            "Unrecognised incoming transaction; source and business purpose require human review.",
            0.30, True, "fallback_unrecognised_inflow", "fallback_rule"
        )

    if direction == "outflow":
        return result(
            "personal_transfer_out",
            "Unrecognised outgoing transaction; provisionally classified and flagged for review.",
            0.30, True, "fallback_unrecognised_outflow", "fallback_rule"
        )

    return result(
        "ambiguous_transfer_in",
        "Transaction direction could not be determined.",
        0.20, True, "fallback_undetermined_direction", "fallback_rule"
    )


def classify_transactions(input_path=DEFAULT_INPUT, rules_path=DEFAULT_RULES):
    input_path = Path(input_path)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    df = pd.read_csv(input_path)

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    config = load_rules(rules_path)

    results = df.apply(
        lambda row: pd.Series(classify_row(row, config)),
        axis=1
    )

    classified = pd.concat([df, results], axis=1)

    if not classified["predicted_category"].isin(config["categories"]).all():
        raise ValueError("Classifier produced an unsupported category.")

    if classified["receipt_no"].duplicated().any():
        raise ValueError("Duplicate receipt numbers found.")

    return classified


def main():
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    classified = classify_transactions()
    classified.to_csv(DEFAULT_OUTPUT, index=False)

    print(f"Transactions classified: {len(classified)}")
    print(f"Saved to: {DEFAULT_OUTPUT}")

    print("\nCategory distribution:")
    print(classified["predicted_category"].value_counts().sort_index().to_string())

    print("\nClassification sources:")
    print(classified["classification_source"].value_counts().to_string())

    print("\nTransactions requiring review:", int(classified["review_required"].sum()))
    print("Suspicious transactions:", int(classified["suspicious_text"].sum()))

    print("\nRules used:")
    print(classified["classification_rule"].value_counts().to_string())


if __name__ == "__main__":
    main()

