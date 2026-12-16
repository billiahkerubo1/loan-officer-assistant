from pathlib import Path

import pandas as pd

from src.classification.classifier import CATEGORIES, classify_transactions


def main():
    labels_path = Path("data/labels_sample.csv")
    metrics_path = Path("reports/classification_metrics.csv")
    confusion_path = Path("reports/classification_confusion_matrix.csv")
    mistakes_path = Path("reports/classification_mistakes.csv")
    report_path = Path("reports/classification_report.txt")

    Path("reports").mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(labels_path)

    required = {"receipt_no", "category"}
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"Missing label columns: {sorted(missing)}")

    if labels["receipt_no"].duplicated().any():
        raise ValueError("Duplicate receipt numbers found in labels.")

    classified = classify_transactions()
    classified.to_csv("data/classified_transactions.csv", index=False)

    # Match supplied labels to predictions using receipt number.
    evaluation = labels.merge(
        classified[["receipt_no", "predicted_category", "details", "applicant_id"]],
        on="receipt_no",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = evaluation[evaluation["_merge"] != "both"]
    if not unmatched.empty:
        raise ValueError(
            f"{len(unmatched)} labelled receipts were not found in statements."
        )

    evaluation = evaluation.drop(columns="_merge")

    unknown_labels = set(evaluation["category"]) - set(CATEGORIES)
    if unknown_labels:
        raise ValueError(f"Unexpected supplied categories: {unknown_labels}")

    rows = []

    for category in CATEGORIES:
        actual = evaluation["category"] == category
        predicted = evaluation["predicted_category"] == category

        tp = int((actual & predicted).sum())
        fp = int((~actual & predicted).sum())
        fn = int((actual & ~predicted).sum())

        support = int(actual.sum())
        predicted_count = int(predicted.sum())

        precision = tp / predicted_count if predicted_count else (
            0.0 if support else None
        )
        recall = tp / support if support else None

        if precision is not None and recall is not None:
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall > 0
                else 0.0
            )
        else:
            f1 = None

        rows.append({
            "category": category,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "support": support,
            "predicted_count": predicted_count,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        })

    metrics = pd.DataFrame(rows)
    metrics.to_csv(metrics_path, index=False)

    # Categories with no labelled examples are excluded from macro averages.
    supported = metrics[metrics["support"] > 0].copy()

    macro_precision = supported["precision"].mean()
    macro_recall = supported["recall"].mean()
    macro_f1 = supported["f1_score"].mean()

    total_support = supported["support"].sum()

    weighted_precision = (
        (supported["precision"] * supported["support"]).sum()
        / total_support
    )
    weighted_recall = (
        (supported["recall"] * supported["support"]).sum()
        / total_support
    )
    weighted_f1 = (
        (supported["f1_score"] * supported["support"]).sum()
        / total_support
    )

    accuracy = (
        evaluation["category"] == evaluation["predicted_category"]
    ).mean()

    confusion = pd.crosstab(
        evaluation["category"],
        evaluation["predicted_category"],
    ).reindex(
        index=CATEGORIES,
        columns=CATEGORIES,
        fill_value=0,
    )
    confusion.to_csv(confusion_path)

    mistakes = evaluation[
        evaluation["category"] != evaluation["predicted_category"]
    ].copy()

    mistakes.to_csv(mistakes_path, index=False)

    report_lines = [
        "TRANSACTION CLASSIFICATION EVALUATION",
        "=" * 55,
        "",
        f"Labelled transactions evaluated: {len(evaluation)}",
        f"Correct predictions: {len(evaluation) - len(mistakes)}",
        f"Incorrect predictions: {len(mistakes)}",
        f"Accuracy: {accuracy:.4f}",
        "",
        "MACRO AVERAGES (categories with labelled support)",
        f"Precision: {macro_precision:.4f}",
        f"Recall:    {macro_recall:.4f}",
        f"F1-score:  {macro_f1:.4f}",
        "",
        "WEIGHTED AVERAGES",
        f"Precision: {weighted_precision:.4f}",
        f"Recall:    {weighted_recall:.4f}",
        f"F1-score:  {weighted_f1:.4f}",
        "",
        "CATEGORY-LEVEL METRICS",
        metrics.to_string(index=False),
        "",
        "CATEGORIES WITHOUT LABELLED EXAMPLES",
        ", ".join(
            metrics.loc[metrics["support"] == 0, "category"].tolist()
        ) or "None",
        "",
        "MISCLASSIFIED EXAMPLES",
    ]

    if mistakes.empty:
        report_lines.append(
            "No misclassifications were found in the labelled sample."
        )
    else:
        for _, mistake in mistakes.iterrows():
            report_lines.extend([
                f"Receipt: {mistake['receipt_no']}",
                f"Applicant: {mistake['applicant_id']}",
                f"Description: {mistake['details']}",
                f"Actual category: {mistake['category']}",
                f"Predicted category: {mistake['predicted_category']}",
                "",
            ])

    report_lines.extend([
        "EVALUATION LIMITATIONS",
        "These are development-set metrics because the labelled examples "
        "were inspected during rule development.",
        "They should not be interpreted as independent production-test "
        "performance.",
        "Categories without labelled examples cannot be independently "
        "evaluated from this sample.",
        "Rule-based confidence values are heuristic indicators, not "
        "calibrated probabilities.",
    ])

    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\nEvaluation complete.")
    print(f"Labelled transactions: {len(evaluation)}")
    print(f"Correct: {len(evaluation) - len(mistakes)}")
    print(f"Incorrect: {len(mistakes)}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Macro precision: {macro_precision:.2%}")
    print(f"Macro recall: {macro_recall:.2%}")
    print(f"Macro F1: {macro_f1:.2%}")

    print("\nCategory metrics:")
    print(
        metrics[
            ["category", "support", "precision", "recall", "f1_score"]
        ].to_string(index=False)
    )

    print("\nGenerated reports:")
    print(f"- {metrics_path}")
    print(f"- {confusion_path}")
    print(f"- {mistakes_path}")
    print(f"- {report_path}")


if __name__ == "__main__":
    main()
