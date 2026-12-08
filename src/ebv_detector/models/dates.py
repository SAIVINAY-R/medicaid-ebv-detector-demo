"""One way to read dates everywhere.

Dates arrive as text in several formats. Comparing them as text only works for YYYY-MM-DD, so
"11/01/2026" would sort before "2025-01-01" and an active exclusion could look like it had not
started. Every date is converted to YYYY-MM-DD when a record is created. A value that cannot be
read is kept as it was, so the screening rules can flag it instead of guessing.
"""

from datetime import date, datetime
import re
from typing import Optional

_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%m/%d/%Y", "%m-%d-%Y")


def parse_date(value: Optional[str]) -> Optional[date]:
    """Return the date in value, or None when it is blank or cannot be read.

    Accepts YYYY-MM-DD (with or without a time part), YYYY/MM/DD, YYYYMMDD, MM/DD/YYYY and
    MM-DD-YYYY. Slash dates are read month first, as US forms write them.
    """
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value or "").strip()
    if not text:
        return None
    # Drop a time part: "2026-02-01T10:30:00Z" or "2026-02-01 10:30"
    text = re.split(r"[T ]", text, maxsplit=1)[0]
    for fmt in _FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def normalize_date(value: Optional[str]) -> Optional[str]:
    """Return value as YYYY-MM-DD when it can be read, otherwise return it unchanged."""
    parsed = parse_date(value)
    if parsed is not None:
        return parsed.isoformat()
    return value


def is_unreadable_date(value: Optional[str]) -> bool:
    """True when value is filled in but is not a date that can be read."""
    return bool(str(value or "").strip()) and parse_date(value) is None


def years_before(day: date, years: int) -> date:
    """The same calendar day `years` earlier (28 February when the day is 29 February)."""
    try:
        return day.replace(year=day.year - years)
    except ValueError:
        return day.replace(year=day.year - years, day=28)


def period_covers(start: Optional[str], end: Optional[str], on: Optional[str]) -> bool:
    """True when a period from start to end (either may be open) covers the date `on`.

    Fails closed: an unreadable or missing `on`, an unreadable start, or an unreadable end all count
    as covered, so a bad date can never hide a sanction.
    """
    on_day = parse_date(on)
    if on_day is None:
        return True
    start_day = parse_date(start)
    if start_day is not None and start_day > on_day:
        return False
    end_day = parse_date(end)
    if end_day is not None and end_day < on_day:
        return False
    return True
