# tools.py
"""All MCP tools for the CPQ server — address validation, service
availability, contact capture, product selection, and order submission.
Every tool returns a Pydantic *Result model serialized as JSON; the custom
tool node in graph.py parses those results and maps typed fields into
CPQState.
"""

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastmcp import FastMCP

from schemas import (
    AddressInput,
    AddressResult,
    ContactInput,
    ContactResult,
    OrderInput,
    OrderResult,
    ProductOffer,
    SelectionInput,
    SelectionResult,
    ServiceInput,
    ServiceResult,
)

# FastMCP server — tools below register themselves via @mcp.tool.
mcp = FastMCP("cpq-server")


# =============================================================================
# validate_address — regex cleanup + Smarty (USPS-backed) validation
# =============================================================================

SMARTY_URL = "https://us-street.api.smarty.com/street-address"


# Matches apt/unit/suite/floor/bldg designators anywhere in the string, with
# an optional leading comma. Handles "Apt 5203", "# 12", "Unit B", "Ste 400",
# "Bldg 2", "Floor 3", "Apartment 4B", etc.
_APT_RE = re.compile(
    r"""
    \s*(?:,\s*)?
    (?:
        \#\s*\w+
      | (?:apt|apartment|unit|ste|suite|bldg|building|fl|floor)
        \.?\s*\#?\s*\w+
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


# Full state name -> USPS 2-letter abbreviation. Applied inside _clean_address
# so users can type "Texas" / "california" / "new york" and still pass the
# Layer 1 pre-flight regex, which is anchored on a 2-letter state token. Keys
# are lowercased and multi-word names use a single space; the replacement
# regex below is (?i) and accepts any run of whitespace between the words.
_STATE_NAME_TO_ABBREV = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
    "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
    "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI",
    "south carolina": "SC", "south dakota": "SD", "tennessee": "TN",
    "texas": "TX", "utah": "UT", "vermont": "VT", "virginia": "VA",
    "washington": "WA", "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
    "district of columbia": "DC",
}
# Longest-first ordering so "new hampshire" beats "new" / "hampshire" and
# "north carolina" beats "north" alone. Inner whitespace is \s+ so "new\tyork"
# and "New  York" both normalize. Only runs when immediately followed by
# whitespace/comma/period + a 5-digit ZIP — that anchor keeps bare words
# like "georgia" in casual chat from being rewritten to "GA".
_STATE_NAME_ALTERNATION = "|".join(
    re.escape(name).replace(r"\ ", r"\s+")
    for name in sorted(_STATE_NAME_TO_ABBREV.keys(), key=len, reverse=True)
)
_STATE_NAME_RE = re.compile(
    rf"\b({_STATE_NAME_ALTERNATION})\b(?=[,\s.]+\d{{5}}\b)",
    re.IGNORECASE,
)


def _substitute_state_names(text: str) -> str:
    """Rewrite full state names to 2-letter USPS abbreviations in-place.

    "Dallas texas 75202" -> "Dallas TX 75202". Only substitutes when the
    state name sits immediately before a 5-digit ZIP (the same anchor
    Layer 1 uses for extraction), so casual mentions of "georgia" or
    "washington" in non-address prose are left alone.
    """
    def _repl(m: re.Match) -> str:
        key = re.sub(r"\s+", " ", m.group(1).lower())
        return _STATE_NAME_TO_ABBREV.get(key, m.group(1))
    return _STATE_NAME_RE.sub(_repl, text)


def _clean_address(raw: str) -> str:
    """Strip apt/unit/suite designators; collapse incidental whitespace;
    rewrite full state names to 2-letter USPS abbreviations.

    Deterministic — never invents, reorders, or substitutes any field
    other than full-state-name -> abbreviation (a lossless rewrite).
    """
    if not raw:
        return raw
    cleaned = _APT_RE.sub("", raw)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r",\s*,", ",", cleaned)
    cleaned = re.sub(r",\s*$", "", cleaned)
    cleaned = _substitute_state_names(cleaned)
    return cleaned.strip()


# Pre-flight parsers: pull the three canonical fields we verify against
# Smarty's structured response. House number lives at the start of the
# cleaned string; state is the 2-letter token immediately before the last
# 5-digit ZIP; ZIP is the last 5-digit token. We anchor on the last ZIP
# (rather than the first) so incidental 5-digit suffixes like a trailing
# phone fragment can't knock the state/ZIP pair off the tail of the input.
_USER_HOUSE_RE = re.compile(r"^\s*(\d+)\b")
_USER_ZIP_RE = re.compile(r"\b(\d{5})\b")
# State must be a 2-letter word immediately followed by commas/whitespace/
# periods and then a 5-digit ZIP. The lookahead keeps us from matching
# street-suffix tokens ("Ct", "Rd", "NW") that aren't followed by a ZIP.
_USER_STATE_RE = re.compile(r"\b([A-Za-z]{2})\b(?=[,\s.]+\d{5}\b)")


def _extract_user_parts(
    cleaned: str,
) -> tuple[str | None, str | None, str | None]:
    """Pull (house_number, zip, state) from the cleaned user-supplied address."""
    house_match = _USER_HOUSE_RE.search(cleaned or "")
    zip_matches = _USER_ZIP_RE.findall(cleaned or "")
    state_matches = _USER_STATE_RE.findall(cleaned or "")
    house = house_match.group(1) if house_match else None
    zipcode = zip_matches[-1] if zip_matches else None
    state = state_matches[-1] if state_matches else None
    return house, zipcode, state


def _smarty_lookup(address: str) -> list[dict]:
    """Call the Smarty US Street API (match=strict) with a freeform address.

    Returns the parsed candidates list — an empty list means Smarty could
    not find a USPS-deliverable address matching the input. Raises
    httpx.HTTPError on network failures or non-2xx responses; callers map
    that to error_code='network'. The SMARTY_EMBEDDED_KEY env var is
    loaded from .env at server startup (server.py calls load_dotenv()
    before importing tools), so this is a plain os.environ read.
    """
    key = os.environ.get("SMARTY_EMBEDDED_KEY")
    if not key:
        raise RuntimeError(
            "SMARTY_EMBEDDED_KEY is missing from environment. Add it to .env."
        )
    resp = httpx.get(
        SMARTY_URL,
        params={
            "key": key,
            "street": address,
            "candidates": 1,
            "match": "strict",
        },
        # Smarty's embedded-key auth requires a Referer header to match
        # the host whitelist configured in the Smarty dashboard.
        headers={"Referer": "http://localhost"},
        timeout=10.0,
    )
    resp.raise_for_status()
    return resp.json()


@mcp.tool
def validate_address(payload: AddressInput) -> str:
    """Validate a raw US address against USPS delivery-point data (via Smarty).

    Call this tool to move `raw_address` and `validated_address` off None
    and set `address_is_valid=True` in CPQState. The user must supply a
    complete US address (house number, street, city, 2-letter state,
    5-digit ZIP). Apartment / unit / suite / floor designators are
    stripped before lookup — USPS validates buildings, not units — so a
    clean street-address match is a complete success.

    How to react to the result:
    - ok=True: state now holds the canonical USPS form in
      `validated_address`. Pass that value verbatim to
      `check_service_availability` next.
    - error_code='incomplete_input': the user's address is missing one
      or more of house number, 2-letter state, or 5-digit ZIP. The
      `message` field names which are missing — ask the user for
      exactly those pieces and re-call the tool.
    - error_code='no_match': USPS has no such address. Ask the user to
      double-check house number, street, city, state, and ZIP and
      re-send the full address. Do NOT retry with the same values.
    - error_code='mismatch': one or more of house number, ZIP, or state
      disagree with USPS's record for that street. The `message` names
      which field(s) conflict — ask the user to re-confirm those
      specific fields. Do NOT retry with the same values.
    - error_code='network': transient failure. Safe to retry once.

    GUARDRAIL — READ CAREFULLY:
    This tool MUST be called FIRST whenever the user provides an address.
    You MUST NOT call `check_service_availability` until this tool has
    returned a successful validation containing a standardized address.
    If this tool returns a clarification message (incomplete_input,
    no_match, or mismatch), STOP and ask the user to provide a more
    specific or corrected address — do not proceed to service
    qualification, and do not retry with the same values.

    The user must supply a complete address: house number, street, city,
    state (2-letter), and 5-digit ZIP. This tool refuses to accept
    addresses where Smarty's primary_number, zipcode, or state_abbreviation
    differs from the user's input, so silent "closest match"
    substitutions (which Smarty performs for ZIP and state when the
    input still resolves to a deliverable address) cannot slip through.
    """
    cleaned = _clean_address(payload.address)

    # Layer 1 — pre-flight: require house number, 2-letter state, AND ZIP.
    user_house, user_zip, user_state = _extract_user_parts(cleaned)
    missing = []
    if user_house is None:
        missing.append("house number")
    if user_state is None:
        missing.append("state (2-letter code)")
    if user_zip is None:
        missing.append("5-digit ZIP code")
    if missing:
        return AddressResult(
            ok=False,
            cleaned_input=cleaned,
            message=(
                f"The address is missing: {', '.join(missing)}. Please "
                "provide the FULL address including house number, street, "
                "city, state (2-letter code), and 5-digit ZIP code."
            ),
            error_code="incomplete_input",
        ).model_dump_json()

    # Layer 2 — USPS-backed validation via Smarty (match=strict).
    try:
        candidates = _smarty_lookup(cleaned)
    except httpx.HTTPError as exc:
        return AddressResult(
            ok=False,
            cleaned_input=cleaned,
            message=(
                f"Address validation failed due to a network error: {exc}. "
                "Please retry shortly."
            ),
            error_code="network",
        ).model_dump_json()

    if not candidates:
        return AddressResult(
            ok=False,
            cleaned_input=cleaned,
            message=(
                f"No deliverable USPS address was found for the provided "
                f"input (normalized to '{cleaned}'). Please verify the "
                "house number, street, city, state, and ZIP and re-send "
                "the full address."
            ),
            error_code="no_match",
        ).model_dump_json()

    top = candidates[0]
    comps = top.get("components") or {}
    smarty_house = comps.get("primary_number")
    smarty_zip = comps.get("zipcode")
    smarty_state = comps.get("state_abbreviation")
    # Build the display string as "{delivery_line_1}, {last_line}" —
    # that's already the human-typed layout the downstream PII masker's
    # regexes expect ("105 Decker Ct, Irving TX 75062-2767"), so no
    # rebuild from raw components is needed.
    display_name = ", ".join(
        part
        for part in (
            (top.get("delivery_line_1") or "").strip(),
            (top.get("last_line") or "").strip(),
        )
        if part
    )

    # Layer 3 — refuse silent substitutions. Smarty silently "corrects"
    # the ZIP and the state when the input still resolves to a deliverable
    # address (e.g. wrong ZIP for the right street; wrong state for the
    # right city+ZIP). Layer 3 catches that by comparing Smarty's canonical
    # primary_number / zipcode / state_abbreviation against the user's
    # input. Mismatch messages name the FIELD but never echo the raw
    # digits the user or Smarty returned — bare 5-digit ZIP or 2-letter
    # state tokens can otherwise slip through the PII masker.
    mismatch_fields = []
    if smarty_house != user_house:
        mismatch_fields.append("house number")
    if smarty_zip != user_zip:
        mismatch_fields.append("ZIP code")
    if (smarty_state or "").upper() != user_state.upper():
        mismatch_fields.append("state")
    if mismatch_fields:
        return AddressResult(
            ok=False,
            cleaned_input=cleaned,
            message=(
                "The address you provided could not be verified exactly. "
                f"Mismatch in: {', '.join(mismatch_fields)}. Please "
                "double-check your house number, state, and ZIP code and "
                "resend the full address."
            ),
            error_code="mismatch",
        ).model_dump_json()

    normalization_note = (
        f" (input normalized to '{cleaned}' before geocoding)"
        if cleaned != payload.address
        else ""
    )
    return AddressResult(
        ok=True,
        validated_address=display_name,
        cleaned_input=cleaned,
        message=(
            "Address successfully validated"
            f"{normalization_note}. Standardized address: {display_name}"
        ),
    ).model_dump_json()


# =============================================================================
# check_service_availability — SQE lookup against sqe_mock.json
# =============================================================================

SQE_PATH = Path(__file__).parent / "sqe_mock.json"
with SQE_PATH.open("r", encoding="utf-8") as _f:
    SQE_MOCK: dict = json.load(_f)


_HOUSE_RE = re.compile(r"^\s*(\d+)")
_ZIP_RE = re.compile(r"\b(\d{5})\b")


def _canonical_key(address: str) -> str | None:
    """Derive a stable (house_number, ZIP) key from a US address string.

    Works on both Nominatim display_names ("7423, Culebra Road, ..., 78251,
    United States") and compact mock keys ("7423 Culebra Rd, San Antonio,
    TX 78251") because both put the house number first and the ZIP as the
    last 5-digit token. Returns None if either component is missing (e.g.
    PO boxes, international addresses) — callers treat that as a miss.
    """
    if not address:
        return None
    house = _HOUSE_RE.search(address)
    zips = _ZIP_RE.findall(address)
    if not house or not zips:
        return None
    return f"{house.group(1)}|{zips[-1]}"


# Build a canonical-key index once at module load. Entries whose raw key
# can't be parsed are skipped rather than poisoning the index.
SQE_INDEX: dict[str, dict] = {}
for _raw_key, _record in SQE_MOCK.items():
    _key = _canonical_key(_raw_key)
    if _key is not None:
        SQE_INDEX[_key] = _record


def _lookup_record(validated_address: str) -> dict | None:
    key = _canonical_key(validated_address)
    if key is None:
        return None
    return SQE_INDEX.get(key)


def _record_products(record: dict) -> list[ProductOffer]:
    offers: list[ProductOffer] = []
    for p in record.get("products", []):
        tech = (p.get("tech") or "").lower()
        speed = p.get("speed")
        if tech in {"fiber", "copper"} and isinstance(speed, int):
            offers.append(ProductOffer(tech=tech, speed_mbps=speed))
    return offers


@mcp.tool
def check_service_availability(payload: ServiceInput) -> str:
    """Check which access technologies (fiber / copper) are sold at a validated address.

    Call this tool after `validate_address` succeeds, to populate
    `available_products` in CPQState and flip `sqe_is_checked=True`.
    This is the step that tells the agent what the user is allowed to
    choose from.

    When to use each mode:
    - Omit `technology_preference` when the user has NOT said fiber or
      copper yet. The result's products list becomes the menu of offers
      to show the user.
    - Pass `technology_preference='fiber'` or `'copper'` only when the
      user has explicitly stated that preference. The result confirms
      the single tech/speed or tells you it isn't sold here.

    How to react to the result:
    - ok=True with a `products` list: state now holds every offer at
      this address. Present the list to the user, ask them to pick one,
      then call `select_product` with their choice.
    - ok=True with a single `technology` + `available_speed_mbps`: the
      preferred tech is sold here at that speed. Confirm with the user,
      then call `select_product`.
    - error_code='no_record': the address is outside the serviceable
      footprint — no product can be sold here. Tell the user honestly;
      do NOT proceed to `select_product` or `submit_order`.
    - error_code='not_available': the requested tech is not offered at
      this address, but others may be. The `message` lists which
      technologies ARE available — offer those to the user and re-call
      (either without `technology_preference` or with the user's new
      choice).
    - error_code='unsupported_tech': `technology_preference` was neither
      'fiber' nor 'copper'. Ask the user to pick one of those two.

    GUARDRAIL — READ CAREFULLY:
    This tool MUST NEVER be called unless the address has ALREADY been
    successfully validated by the `validate_address` tool in the SAME
    conversation. The `validated_address` argument MUST be the
    standardized `display_name` string returned by `validate_address` —
    never a raw user-supplied address. If you have not yet validated the
    address, call `validate_address` first and wait for its result.

    Pass `technology_preference` to check a specific tech ('fiber' or
    'copper'), or omit it to receive every product available at the
    address.
    """
    record = _lookup_record(payload.validated_address)
    if record is None:
        return ServiceResult(
            ok=False,
            message=(
                f"No service record was found for "
                f"'{payload.validated_address}'."
            ),
            error_code="no_record",
        ).model_dump_json()

    # Multi-tech path: no specific tech requested -> return every product.
    if payload.technology_preference is None:
        offers = _record_products(record)
        if not offers:
            return ServiceResult(
                ok=False,
                message=(
                    f"No supported products found at "
                    f"'{payload.validated_address}'."
                ),
                error_code="no_record",
            ).model_dump_json()
        summary = ", ".join(
            f"{o.tech.upper()} {o.speed_mbps}Mbps" for o in offers
        )
        return ServiceResult(
            ok=True,
            products=offers,
            message=(
                f"Service at '{payload.validated_address}' is AVAILABLE "
                f"with: {summary}."
            ),
        ).model_dump_json()

    # Single-tech path.
    tech_input = payload.technology_preference.strip().lower()
    if tech_input not in {"fiber", "copper"}:
        return ServiceResult(
            ok=False,
            message=(
                f"Unsupported technology '{payload.technology_preference}'. "
                "Supported values are 'fiber' or 'copper'."
            ),
            error_code="unsupported_tech",
        ).model_dump_json()

    for product in record.get("products", []):
        if (product.get("tech") or "").lower() == tech_input:
            speed = product.get("speed")
            return ServiceResult(
                ok=True,
                technology=tech_input,
                available_speed_mbps=speed,
                message=(
                    f"{tech_input.upper()} is AVAILABLE at "
                    f"'{payload.validated_address}' with supported speed "
                    f"{speed}Mbps."
                ),
            ).model_dump_json()

    available_techs = ", ".join(
        p.get("tech", "") for p in record.get("products", [])
    ) or "none"
    return ServiceResult(
        ok=False,
        message=(
            f"{tech_input.upper()} is NOT available at "
            f"'{payload.validated_address}'. Available technologies at this "
            f"address: {available_techs}."
        ),
        error_code="not_available",
    ).model_dump_json()


# =============================================================================
# capture_contact — echo verified contact info; tool node writes to state
# =============================================================================

# Loose email shape — something, @, something, dot, something. Does not
# attempt full RFC 5322 compliance; it just rejects obvious typos like
# "foo", "foo@bar", "@bar.com" so the LLM is forced to re-ask the user.
_EMAIL_RE = re.compile(r"^\S+@\S+\.\S+$")


@mcp.tool
def capture_contact(payload: ContactInput) -> str:
    """Record the customer's name, email, and phone into CPQ state.

    Call this tool once the user has provided ALL THREE fields. A
    successful call is the only way `contact_name`, `contact_email`,
    and `contact_phone` move off None in CPQState — no tool writes
    them partially, so collect all three in conversation before
    calling.

    Accepted input shapes:
    - contact_name: any non-empty string (accepted verbatim).
    - contact_phone: any US phone in any common format —
      "(555) 123-4567", "555-123-4567", "555.123.4567", or
      "5551234567". Must contain exactly 10 digits after punctuation
      is stripped.
    - contact_email: must contain an '@' and a dot in the domain.

    How to react to the result:
    - ok=True: all three fields are now in state. The only remaining
      step is to present the order summary, get the user's explicit
      confirmation, and call `submit_order`.
    - error_code='invalid_format': either the phone or the email
      failed validation. The `message` names which. Ask the user to
      re-provide that specific field, then re-call the tool with all
      three fields (including the two that were already fine).

    GUARDRAIL — READ CAREFULLY:
    Call this tool ONCE you have collected all three fields (name, email,
    phone) from the user in conversation. Do NOT call with placeholders,
    partial values, or guessed fields. The tool node will map these fields
    into CPQState so subsequent steps can see them.
    """
    # Phone: strip every non-digit so "(555) 123-4567", "555-123-4567",
    # "555.123.4567" and "5551234567" all pass the same 10-digit check.
    phone_digits = re.sub(r"\D", "", payload.contact_phone or "")
    if len(phone_digits) != 10:
        return ContactResult(
            ok=False,
            message=(
                "The phone number must contain exactly 10 digits. "
                "Please ask the user to re-send a valid US phone number."
            ),
            error_code="invalid_format",
        ).model_dump_json()

    if not _EMAIL_RE.match((payload.contact_email or "").strip()):
        return ContactResult(
            ok=False,
            message=(
                "The email address doesn't look valid (needs an '@' and a "
                "domain with a dot). Please ask the user to re-send it."
            ),
            error_code="invalid_format",
        ).model_dump_json()

    return ContactResult(
        ok=True,
        contact_name=payload.contact_name,
        contact_email=payload.contact_email,
        contact_phone=payload.contact_phone,
        message=(
            f"Contact recorded: {payload.contact_name}, "
            f"{payload.contact_email}, {payload.contact_phone}."
        ),
    ).model_dump_json()


# =============================================================================
# select_product — record the user's chosen (tech, speed) from offered products
# =============================================================================

@mcp.tool
def select_product(payload: SelectionInput) -> str:
    """Record the user's chosen (technology, speed) pair into CPQ state.

    Call this tool once the user has explicitly picked a tech + speed
    from the `available_products` in CPQState. A successful call
    populates `selected_technology` and `selected_speed_mbps`, which
    are required preconditions for `submit_order`.

    The (technology, speed_mbps) pair you pass MUST exactly match one
    of the entries in `available_products` — the tool node checks this
    before dispatch and will BLOCK the call with "not among the
    available_products offered" if the pair is anything other than
    what was offered. If the user asks for a speed or tech that isn't
    on offer, do NOT call this tool; instead show them the real offers
    and let them pick again.

    How to react to the result:
    - ok=True: state now holds the chosen tech and speed. Move on to
      `capture_contact` if contact fields are still None; otherwise
      present the full order summary for user confirmation and then
      call `submit_order`.
    - error_code='unsupported_tech': `technology` was neither 'fiber'
      nor 'copper'. Re-confirm the user's choice against
      `available_products` and re-call.
    - error_code='invalid_speed': `speed_mbps` was missing, non-
      integer, or non-positive. Re-confirm the user's chosen speed
      and re-call as a plain integer (no "Mbps" suffix).

    This tool only records the choice; re-calling it overwrites the
    prior selection, which is fine if the user changes their mind
    before order submission.

    GUARDRAIL — READ CAREFULLY:
    Call this tool ONCE `check_service_availability` has returned offers
    AND the user has explicitly picked a technology and speed from those
    offers (or confirmed the single offer shown). Do NOT invent a choice
    or pick on the user's behalf. The tool node maps these fields into
    CPQState (selected_technology, selected_speed_mbps) so subsequent
    steps can see them.
    """
    tech = (payload.technology or "").strip().lower()
    if tech not in {"fiber", "copper"}:
        return SelectionResult(
            ok=False,
            message=(
                f"Unsupported technology '{payload.technology}'. "
                "Supported values are 'fiber' or 'copper'."
            ),
            error_code="unsupported_tech",
        ).model_dump_json()
    if not isinstance(payload.speed_mbps, int) or payload.speed_mbps <= 0:
        return SelectionResult(
            ok=False,
            message=(
                f"Invalid speed '{payload.speed_mbps}'. Speed must be a "
                "positive integer (Mbps)."
            ),
            error_code="invalid_speed",
        ).model_dump_json()
    return SelectionResult(
        ok=True,
        technology=tech,
        speed_mbps=payload.speed_mbps,
        message=(
            f"Selection recorded: {tech.upper()} at {payload.speed_mbps}Mbps."
        ),
    ).model_dump_json()


# =============================================================================
# submit_order — persist finalized orders to orders_mock.json
# =============================================================================

ORDERS_PATH = Path(__file__).parent / "orders_mock.json"


@mcp.tool
def submit_order(payload: OrderInput) -> str:
    """Finalize and persist the customer's CPQ order.

    Call this tool as the LAST step of the flow, AFTER every CPQState
    field (validated_address, selected_technology, selected_speed_mbps,
    contact_name, contact_email, contact_phone) is populated AND the
    user has explicitly confirmed (e.g. "yes", "confirm", "submit") a
    summary you presented to them. A successful call mints a new
    order_id and commits the order.

    Every argument you pass MUST echo the corresponding CPQState value
    character-for-character:
    - `validated_address` == state's `validated_address`
    - `technology` == state's `selected_technology`
    - `speed_mbps` == state's `selected_speed_mbps`
    - `contact_name` / `contact_email` / `contact_phone` == state's
      matching fields
    The tool node rejects mismatches before dispatch — do NOT invent,
    paraphrase, or reformat any field.

    How to react to the result:
    - ok=True: the result includes a new `order_id` and
      `submitted_at` timestamp. Give the user ONE short thank-you
      message that includes the order_id, then stop asking questions
      — the flow is complete.
    - error_code='persist_failed': the order could not be saved on
      the server side. Apologize to the user, report that submission
      failed, and wait for their direction — do NOT silently retry.

    GUARDRAIL — READ CAREFULLY:
    This tool MUST NEVER be called until ALL of the following are true:
      1. validate_address has returned a successful validation.
      2. check_service_availability has confirmed offers at that address.
      3. select_product has recorded the chosen technology and speed.
      4. capture_contact has recorded name, email, AND phone.
      5. You have shown the user a summary of all order details AND the
         user has EXPLICITLY confirmed (e.g. "yes", "confirm", "submit").
    The `technology` and `speed_mbps` arguments MUST equal the values
    recorded by `select_product` (selected_technology / selected_speed_mbps
    in state). Do NOT invent any field. If anything is missing, ask first.
    """
    order_id = "ord_" + uuid.uuid4().hex[:8]
    submitted_at = (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )
    record = {
        "order_id": order_id,
        "submitted_at": submitted_at,
        "contact": {
            "name": payload.contact_name,
            "email": payload.contact_email,
            "phone": payload.contact_phone,
        },
        "address": payload.validated_address,
        "technology": payload.technology.strip().upper(),
        "speed_mbps": payload.speed_mbps,
    }

    try:
        if ORDERS_PATH.exists():
            with ORDERS_PATH.open("r", encoding="utf-8") as f:
                orders = json.load(f)
        else:
            orders = []
        orders.append(record)
        with ORDERS_PATH.open("w", encoding="utf-8") as f:
            json.dump(orders, f, indent=2)
    except Exception as exc:
        return OrderResult(
            ok=False,
            message=f"Failed to persist order: {exc}",
            error_code="persist_failed",
        ).model_dump_json()

    return OrderResult(
        ok=True,
        order_id=order_id,
        submitted_at=submitted_at,
        message=(
            f"Order {order_id} submitted successfully. Customer: "
            f"{payload.contact_name}. Technology: {record['technology']} at "
            f"{payload.speed_mbps}Mbps. Address: {payload.validated_address}."
        ),
    ).model_dump_json()
