"""One way to read service categories everywhere.

The tier rules, the facility address rule, and the billing peer groups must agree that
"Adult Day Care", "adult-day care" and "ADULT_DAY_CARE" are the same category.
"""

import re
from typing import Iterable, Optional


def canonical_service_category(value: Optional[str]) -> str:
    """Uppercase and join words with underscores: 'Non-Emergency Transportation' -> 'NON_EMERGENCY_TRANSPORTATION'."""
    return re.sub(r"[^A-Z0-9]+", "_", (value or "").upper()).strip("_")


def category_has_any(category: Optional[str], terms: Iterable[str]) -> bool:
    """True when any term appears as whole words in the category ('ADULT_DAY' is in 'ADULT_DAY_CARE')."""
    padded = f"_{canonical_service_category(category)}_"
    return any(f"_{canonical_service_category(t)}_" in padded for t in terms if canonical_service_category(t))
