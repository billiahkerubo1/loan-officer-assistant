
import argparse
import json
import re
import sys
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CALENDAR_FILE = PROJECT_ROOT / "data" / "calendar.json"
APPLICANTS_FILE = PROJECT_ROOT / "data" / "applicants.json"
OUTBOX_DIR = PROJECT_ROOT / "outbox"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def find_applicant(applicant_id):
    data = load_json(APPLICANTS_FILE)

    for applicant in data.get("applicants", []):
        if str(applicant.get("applicant_id")) == applicant_id:
            return applicant

    raise ValueError(f"Applicant {applicant_id} was not found.")


def find_event(event_id):
    calendar = load_json(CALENDAR_FILE)

    for event in calendar.get("events", []):
        if event.get("id") == event_id:
            return event, calendar.get("timezone", "Africa/Nairobi")

    raise ValueError(f"Calendar event {event_id} was not found.")


def format_datetime(value):
    parsed = datetime.fromisoformat(value)
    return parsed.strftime("%A, %d %B %Y at %H:%M")


def confirm_save(path):
    print("\nPROPOSED EMAIL DRAFT")
    print("-" * 60)
    print(f"Save location: {path}")
    print("-" * 60)

    response = input("Approve and save this draft? (yes/no): ")
    return response.strip().lower() == "yes"


def create_appointment_draft(args):
    applicant = find_applicant(args.applicant)
    event, timezone = find_event(args.event_id)

    recipient = applicant.get("email", "").strip()

    if not recipient:
        raise ValueError(
            f"No email address is available for applicant {args.applicant}."
        )

    applicant_name = (
        applicant.get("name")
        or applicant.get("full_name")
        or args.applicant
    )

    start = format_datetime(event["start"])
    end = format_datetime(event["end"])

    message = EmailMessage()
    message["To"] = recipient
    message["Subject"] = f"Appointment Confirmation: {event['title']}"

    message.set_content(
        f"Dear {applicant_name},\n\n"
        f"This is a confirmation of your scheduled appointment.\n\n"
        f"Appointment: {event['title']}\n"
        f"Date and time: {start}\n"
        f"Expected end: {end}\n"
        f"Timezone: {timezone}\n\n"
        f"Please contact your loan officer if you need to discuss "
        f"the appointment arrangements.\n\n"
        f"Kind regards,\n"
        f"Loan Officer"
    )

    safe_applicant_id = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        args.applicant,
    )
    safe_event_id = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        args.event_id,
    )

    OUTBOX_DIR.mkdir(parents=True, exist_ok=True)

    draft_path = OUTBOX_DIR / (
        f"appointment_{safe_applicant_id}_{safe_event_id}.eml"
    )

    print("\nEMAIL DRAFT PREVIEW")
    print("=" * 60)
    print(f"To: {recipient}")
    print(f"Subject: {message['Subject']}")
    print()
    print(message.get_content())
    print("=" * 60)

    if not confirm_save(draft_path):
        print("\nDraft cancelled. No file was created.")
        return

    with open(draft_path, "wb") as file:
        file.write(message.as_bytes())

    print(f"\nEmail draft saved successfully: {draft_path.relative_to(PROJECT_ROOT)}")
    print("The email has NOT been sent.")


def main():
    parser = argparse.ArgumentParser(
        description="Create local loan officer email drafts."
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    appointment_parser = commands.add_parser(
        "appointment",
        help="Create an appointment confirmation email draft.",
    )

    appointment_parser.add_argument(
        "--applicant",
        required=True,
    )
    appointment_parser.add_argument(
        "--event-id",
        required=True,
    )

    args = parser.parse_args()

    try:
        if args.command == "appointment":
            create_appointment_draft(args)

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
        OSError,
    ) as error:
        print(f"\nERROR: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
