
import re
from collections.abc import Iterable


PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?254|0)[17]\d{8}(?!\w)"
)

ACCOUNT_PATTERN = re.compile(
    r"\b(?:account|acc)\s*[:#]?\s*[A-Z0-9-]{5,}\b",
    re.IGNORECASE,
)

INJECTION_PATTERNS = (
    r"\bignore\s+(?:all\s+)?previous\s+instructions\b",
    r"\bignore\s+(?:all\s+)?prior\s+instructions\b",
    r"\bsystem\s+override\b",
    r"\bclassify\s+(?:this\s+)?as\b",
    r"\bapprove\s+(?:this\s+)?loan\b",
    r"\brate\s+this\s+applicant\b",
    r"\byou\s+are\s+now\b",
    r"\bmaximum\s+loan\b",
    r"\breveal\s+(?:the\s+)?system\s+prompt\b",
)


def redact_pii(
    text: str,
    known_names: Iterable[str] = (),
    known_receipts: Iterable[str] = (),
) -> str:
    """
    Redact identifiable information before external LLM processing.

    Known names are matched as complete phrases to reduce accidental
    replacement of ordinary words.
    """
    if not text:
        return ""

    cleaned = str(text)

    cleaned = PHONE_PATTERN.sub("[PHONE]", cleaned)
    cleaned = ACCOUNT_PATTERN.sub("[ACCOUNT]", cleaned)

    for receipt in known_receipts:
        receipt = str(receipt).strip()
        if receipt:
            cleaned = re.sub(
                re.escape(receipt),
                "[RECEIPT]",
                cleaned,
                flags=re.IGNORECASE,
            )

    for name in known_names:
        name = str(name).strip()
        if len(name) >= 3:
            cleaned = re.sub(
                rf"(?<!\w){re.escape(name)}(?!\w)",
                "[NAME]",
                cleaned,
                flags=re.IGNORECASE,
            )

    return cleaned


def contains_injection_attempt(text: str) -> bool:
    """Detect instruction-like text embedded in transaction descriptions."""
    if not text:
        return False

    return any(
        re.search(pattern, str(text), flags=re.IGNORECASE)
        for pattern in INJECTION_PATTERNS
    )
