
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CALENDAR_FILE = PROJECT_ROOT / "data" / "calendar.json"
APPLICANTS_FILE = PROJECT_ROOT / "data" / "applicants.json"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_calendar(calendar):
    temporary_file = CALENDAR_FILE.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(calendar, file, indent=2, ensure_ascii=False)
        file.write("\n")

    os.replace(temporary_file, CALENDAR_FILE)


def get_timezone(calendar):
    try:
        return ZoneInfo(calendar["timezone"])
    except (KeyError, ZoneInfoNotFoundError) as error:
        raise ValueError("Calendar contains an invalid timezone.") from error


def parse_datetime(value, timezone):
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(
            f"Invalid date/time: {value}. Use YYYY-MM-DDTHH:MM."
        ) from error

    if parsed.tzinfo is not None:
        raise ValueError(
            "Enter local calendar times without a UTC offset."
        )

    return parsed.replace(tzinfo=timezone)


def validate_interval(start, end):
    if end <= start:
        raise ValueError("Appointment end must be after its start.")


def find_conflicts(events, start, end, exclude_event_id=None):
    conflicts = []

    for event in events:
        if event["id"] == exclude_event_id:
            continue

        existing_start = datetime.fromisoformat(event["start"])
        existing_end = datetime.fromisoformat(event["end"])

        # Existing JSON events are stored without timezone information.
        # Interpret them using the calendar's configured timezone.
        if existing_start.tzinfo is None:
            existing_start = existing_start.replace(tzinfo=start.tzinfo)
        else:
            existing_start = existing_start.astimezone(start.tzinfo)

        if existing_end.tzinfo is None:
            existing_end = existing_end.replace(tzinfo=start.tzinfo)
        else:
            existing_end = existing_end.astimezone(start.tzinfo)

        if start < existing_end and end > existing_start:
            conflicts.append(event)

    return conflicts


def show_events(events):
    if not events:
        print("\nNo appointments found.")
        return

    print("\nLOAN OFFICER CALENDAR")
    print("=" * 75)

    sorted_events = sorted(
        events,
        key=lambda event: event["start"],
    )

    for event in sorted_events:
        start = datetime.fromisoformat(event["start"])
        end = datetime.fromisoformat(event["end"])

        print(f"\nEvent ID: {event['id']}")
        print(f"Title:    {event['title']}")
        print(f"Date:     {start:%d %b %Y}")
        print(f"Time:     {start:%H:%M} - {end:%H:%M}")

    print("\n" + "=" * 75)


def load_applicant_email(applicant_id):
    data = load_json(APPLICANTS_FILE)

    for applicant in data.get("applicants", []):
        if str(applicant.get("applicant_id")) == applicant_id:
            return applicant.get("email", "")

    raise ValueError(f"Applicant {applicant_id} was not found.")


def get_next_event_id(events):
    numbers = []

    for event in events:
        event_id = str(event.get("id", ""))

        if event_id.startswith("e") and event_id[1:].isdigit():
            numbers.append(int(event_id[1:]))

    return f"e{max(numbers, default=0) + 1}"


def confirm_change(description):
    print("\nPROPOSED CALENDAR CHANGE")
    print("-" * 60)
    print(description)
    print("-" * 60)

    response = input("Approve and save this change? (yes/no): ")
    return response.strip().lower() == "yes"


def check_slot(calendar, start_text, end_text, exclude_event_id=None):
    timezone = get_timezone(calendar)

    start = parse_datetime(start_text, timezone)
    end = parse_datetime(end_text, timezone)

    validate_interval(start, end)

    conflicts = find_conflicts(
        calendar.get("events", []),
        start,
        end,
        exclude_event_id,
    )

    if conflicts:
        print("\nSLOT UNAVAILABLE")
        print("The proposed time overlaps with:")

        for event in conflicts:
            print(
                f"- {event['id']}: {event['title']} "
                f"({event['start']} to {event['end']})"
            )

        return False

    print("\nSLOT AVAILABLE")
    print(f"Date: {start:%d %B %Y}")
    print(f"Time: {start:%H:%M} - {end:%H:%M}")
    print(f"Timezone: {calendar['timezone']}")

    return True


def book_appointment(args):
    calendar = load_json(CALENDAR_FILE)
    events = calendar.setdefault("events", [])

    if not check_slot(calendar, args.start, args.end):
        return

    email = load_applicant_email(args.applicant)

    event_id = get_next_event_id(events)
    title = args.title or f"Applicant meeting: {args.applicant}"

    event = {
        "id": event_id,
        "title": title,
        "start": args.start,
        "end": args.end,
        "attendees": [email] if email else [],
    }

    description = (
        f"Action: Book appointment\n"
        f"Event ID: {event_id}\n"
        f"Applicant: {args.applicant}\n"
        f"Title: {title}\n"
        f"Start: {args.start}\n"
        f"End: {args.end}\n"
        f"Timezone: {calendar['timezone']}"
    )

    if not confirm_change(description):
        print("\nBooking cancelled. Calendar was not changed.")
        return

    events.append(event)
    save_calendar(calendar)

    print(f"\nAppointment successfully saved. Event ID: {event_id}")


def reschedule_appointment(args):
    calendar = load_json(CALENDAR_FILE)
    events = calendar.get("events", [])

    event = next(
        (
            item for item in events
            if item.get("id") == args.event_id
        ),
        None,
    )

    if event is None:
        raise ValueError(f"Event {args.event_id} was not found.")

    if not check_slot(
        calendar,
        args.start,
        args.end,
        exclude_event_id=args.event_id,
    ):
        return

    description = (
        f"Action: Reschedule appointment\n"
        f"Event ID: {event['id']}\n"
        f"Title: {event['title']}\n"
        f"Previous start: {event['start']}\n"
        f"Previous end: {event['end']}\n"
        f"New start: {args.start}\n"
        f"New end: {args.end}\n"
        f"Timezone: {calendar['timezone']}"
    )

    if not confirm_change(description):
        print("\nRescheduling cancelled. Calendar was not changed.")
        return

    event["start"] = args.start
    event["end"] = args.end

    save_calendar(calendar)

    print(f"\nAppointment {args.event_id} successfully rescheduled.")


def main():
    parser = argparse.ArgumentParser(
        description="Local loan officer calendar manager."
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    commands.add_parser(
        "list",
        help="View all existing appointments.",
    )

    check_parser = commands.add_parser(
        "check",
        help="Check whether a proposed time slot is available.",
    )
    check_parser.add_argument("--start", required=True)
    check_parser.add_argument("--end", required=True)

    book_parser = commands.add_parser(
        "book",
        help="Book an applicant appointment.",
    )
    book_parser.add_argument("--applicant", required=True)
    book_parser.add_argument("--start", required=True)
    book_parser.add_argument("--end", required=True)
    book_parser.add_argument("--title")

    reschedule_parser = commands.add_parser(
        "reschedule",
        help="Reschedule an existing appointment.",
    )
    reschedule_parser.add_argument("--event-id", required=True)
    reschedule_parser.add_argument("--start", required=True)
    reschedule_parser.add_argument("--end", required=True)

    args = parser.parse_args()

    try:
        if args.command == "list":
            calendar = load_json(CALENDAR_FILE)
            get_timezone(calendar)
            show_events(calendar.get("events", []))

        elif args.command == "check":
            calendar = load_json(CALENDAR_FILE)
            check_slot(calendar, args.start, args.end)

        elif args.command == "book":
            book_appointment(args)

        elif args.command == "reschedule":
            reschedule_appointment(args)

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
