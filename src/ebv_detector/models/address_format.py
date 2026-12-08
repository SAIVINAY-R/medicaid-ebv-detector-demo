"""Canonical address keys, so the same suite typed six different ways compares equal.

Follows USPS Publication 28 abbreviations for the common cases. This is text clean-up only: it does
not confirm that an address exists or guess a missing suite. Address verification does that upstream.
"""

import re

_TOKEN_MAP = {
    # Street suffixes
    "STREET": "ST", "STR": "ST", "ROAD": "RD", "AVENUE": "AVE", "AV": "AVE", "BOULEVARD": "BLVD",
    "DRIVE": "DR", "LANE": "LN", "COURT": "CT", "PARKWAY": "PKWY", "HIGHWAY": "HWY", "PLACE": "PL",
    "CIRCLE": "CIR", "PLAZA": "PLZ", "TERRACE": "TER", "TRAIL": "TRL", "SQUARE": "SQ",
    "TURNPIKE": "TPKE", "EXPRESSWAY": "EXPY", "CENTER": "CTR", "CENTRE": "CTR",
    # Directionals
    "NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W",
    "NORTHEAST": "NE", "NORTHWEST": "NW", "SOUTHEAST": "SE", "SOUTHWEST": "SW",
    # Unit designators: "Suite 200", "Unit 200" and "#200" are the same door
    "SUITE": "STE", "UNIT": "STE", "ROOM": "STE", "RM": "STE", "APARTMENT": "STE", "APT": "STE",
    # Place names
    "SAINT": "ST", "FORT": "FT", "MOUNT": "MT",
}

_STATE_CODES = {
    "ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR", "CALIFORNIA": "CA",
    "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE", "DISTRICT OF COLUMBIA": "DC",
    "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI", "IDAHO": "ID", "ILLINOIS": "IL",
    "INDIANA": "IN", "IOWA": "IA", "KANSAS": "KS", "KENTUCKY": "KY", "LOUISIANA": "LA",
    "MAINE": "ME", "MARYLAND": "MD", "MASSACHUSETTS": "MA", "MICHIGAN": "MI", "MINNESOTA": "MN",
    "MISSISSIPPI": "MS", "MISSOURI": "MO", "MONTANA": "MT", "NEBRASKA": "NE", "NEVADA": "NV",
    "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ", "NEW MEXICO": "NM", "NEW YORK": "NY",
    "NORTH CAROLINA": "NC", "NORTH DAKOTA": "ND", "OHIO": "OH", "OKLAHOMA": "OK", "OREGON": "OR",
    "PENNSYLVANIA": "PA", "RHODE ISLAND": "RI", "SOUTH CAROLINA": "SC", "SOUTH DAKOTA": "SD",
    "TENNESSEE": "TN", "TEXAS": "TX", "UTAH": "UT", "VERMONT": "VT", "VIRGINIA": "VA",
    "WASHINGTON": "WA", "WEST VIRGINIA": "WV", "WISCONSIN": "WI", "WYOMING": "WY",
}
_STATE_BEFORE_ZIP = re.compile(
    r"\b(" + "|".join(sorted(_STATE_CODES, key=len, reverse=True)) + r")(?= \d{5}$)"
)


def canonical_address(raw: str) -> str:
    """Return one canonical key for a full address line, for example '100 MAIN ST STE 200 RIVERTON OH 00101'."""
    text = (raw or "").upper().replace("#", " STE ")
    text = re.sub(r"[.']", "", text)             # "N.Y." -> "NY", "ST." -> "ST"
    text = re.sub(r"[^A-Z0-9]+", " ", text).strip()
    text = re.sub(r"\b(\d{5}) ?\d{4}$", r"\1", text)  # ZIP+4 -> ZIP5
    text = _STATE_BEFORE_ZIP.sub(lambda m: _STATE_CODES[m.group(1)], text)
    text = re.sub(r"\b(SUITE|STE|UNIT|APT)(\d)", r"\1 \2", text)  # "STE200" -> "STE 200"

    tokens = []
    for tok in text.split():
        tok = _TOKEN_MAP.get(tok, tok)
        # "SUITE #200" and "PMB #402" already carry a designator
        if tok == "STE" and tokens and tokens[-1] in ("STE", "PMB", "BOX"):
            continue
        tokens.append(tok)
    return " ".join(tokens)
