# Loan Officer Assistant

A local, explainable loan screening prototype using transaction classification, cash-flow analysis, provisional risk scoring and human review.

Evaluation: 41/60 correct (68.33%). Incoming transfers with unclear sources are flagged for verification. No automated lending decisions or email sending.

## Features

- Rules-based classification of 455 mobile-money transactions into 17 categories.
- Monthly cash-flow and transaction-pattern analysis.
- Applicant risk scoring with evidence-confidence indicators.
- Affordability assessment with conservative income verification.
- CLI assistant for applicant summaries, appointment booking and rescheduling, and email drafting.
- PII masking and prompt-injection detection.
- Local calendar storage and approval-controlled email drafts.

## Classifier Evaluation

| Metric | Result |
|---|---:|
| Labelled transactions | 60 |
| Correct | 41 |
| Accuracy | 68.33% |
| Macro precision | 78.93% |
| Macro recall | 85.71% |
| Macro F1 | 79.25% |
| Weighted F1 | 66.83% |

The main errors involved incoming transfers classified as ambiguous instead of business income or personal transfers. This is a development-set evaluation because the labelled sample was used during rule development, not an independent test.

## Risk and Lending Safeguards

Classifier-identified income is not automatically treated as verified business income. Where income evidence is insufficient, the system withholds loan amount and instalment recommendations and refers the applicant for human verification. Scores are provisional screening indicators, not calibrated credit-risk probabilities.

The system does not automatically approve or decline loans. Final lending decisions remain with a human loan officer.

## Setup

Requires Python 3.13 or compatible.

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Running the Application

Run the evaluation and analysis pipeline from the project root:

```powershell
python -m src.evaluation.evaluate
python -m src.analysis.risk_features
python -m src.scoring.score_applicants
python -m src.scoring.affordability
```

Launch the assistant for an applicant:

```powershell
python -m src.agent.loan_assistant --applicant A-101
```

Replace A-101 with A-102 or A-103 to inspect the other applicants.

## Privacy and Limitations

- Assignment data is synthetic.
- PII redaction utilities are implemented. The current assistant has no external LLM integration, so applicant data is processed locally.
- Transaction descriptions are treated as untrusted input, with prompt-injection detection.
- Calendar changes and email drafts require explicit approval.
- Calendar records are stored locally in JSON. Emails are saved in the outbox and are never sent.
- Classification metrics require independent evaluation on a separately labelled dataset.
- Risk scores require validation against actual repayment outcomes before production use.
- The prototype requires further testing, security review and operational validation before deployment.
