# Loan Officer Assistant: Decision Note

## Main design decisions

- Used configurable rules to classify 455 transactions into 17 categories. Unclear incoming transfers remain ambiguous rather than being assumed to be business income.
- Separated classifier-identified income from verified income. Affordability recommendations are withheld when income evidence is insufficient.
- Kept risk scores provisional and retained human responsibility for all lending decisions.
- Added PII masking and prompt-injection detection. Transaction descriptions are treated as untrusted input.
- Used a local JSON calendar and approval-controlled email drafts. No emails are sent.

## Evaluation

The classifier correctly classified 41 of 60 labelled transactions (68.33% accuracy). Macro precision was 78.93%, macro recall 85.71%, and macro F1 79.25%. The main errors were 16 business-income and 3 personal-transfer-in transactions classified as ambiguous incoming transfers.

The labelled sample was used during rule development, so these are development-set results, not independent test results.

## Limitations

Transaction descriptions cannot reliably establish the source of every incoming transfer. Risk scores have not been calibrated against actual repayment outcomes. Prompt-injection pattern detection is not a complete security guarantee. Local calendar operations have not been tested for concurrent updates.

## What I would improve with another week

1. Collect independently labelled transactions and repeat evaluation.
2. Improve business-income verification using supporting evidence.
3. Validate risk scores against repayment outcomes and test fairness across different business cash-flow patterns.
4. Expand automated tests for classification, privacy, scheduling and approval workflows.
5. Test with loan officers and document deployment, monitoring and operational requirements.

**Conclusion:** The prototype prioritises explainability, evidence quality and human oversight over unsupported lending recommendations.
