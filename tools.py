"""All MCP tools for the CPQ server — address validation, service
availability, contact capture, and order submission. Every tool returns a
Pydantic *Result model serialized as JSON; the custom tool node in graph.py
parses those results and maps typed fields into CPQState.
"""

import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import anthropic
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
# validate_address — LLM cleanup + Nominatim geocoding
# =============================================================================

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "CPQ-Agent-Dev/1.0"
CLEANER_MODEL = os.environ.get("CPQ_CLEANER_MODEL", "claude-haiku-4-5")
_anthropic_client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

CLEANER_SYSTEM_PROMPT = (
    "You normalize messy US addresses so they can be geocoded by Nominatim. "
    "Rules:\n"
    "- Strip apartment / unit / suite / floor / building suffixes "
    "(e.g. 'Apt 5203', '#12', 'Unit B', 'Ste 400', 'Bldg 2').\n"
    "- Keep street number + street name + city + state + ZIP when present.\n"
    "- Expand common abbreviations only if confident (Pkwy -> Parkway is fine).\n"
    "- DO NOT invent street numbers, cities, states, or ZIPs.\n"
    "- Return ONLY the cleaned address on a single line. No explanation, "
    "no quotes, no prefixes, no trailing punctuation."
)


def _clean_address_with_llm(raw: str) -> str:
    """Normalize a messy address via an LLM before sending to Nominatim.

    Falls back to the raw string on any failure so the happy path is never
    blocked by the cleaner.
    """
    try:
        resp = _anthropic_client.messages.create(
            model=CLEANER_MODEL,
            max_tokens=120,
            temperature=0,
            system=CLEANER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": raw}],
        )
        cleaned = ""
        for block in resp.content:
            if getattr(block, "type", None) == "text":
                cleaned = block.text.strip()
                break
        return cleaned or raw
    except Exception as exc:
        print(
            f"[cpq-server] address cleaner failed ({exc}); using raw input",
            file=sys.stderr,
        )
        return raw


# Pre-flight parsers: pull the two canonical fields we verify against
# whatever Nominatim returns. House number lives at the start of the
# cleaned string, ZIP is the last 5-digit token.
_USER_HOUSE_RE = re.compile(r"^\s*(\d+)\b")
_USER_ZIP_RE = re.compile(r"\b(\d{5})\b")


def _extract_user_parts(cleaned: str) -> tuple[str | None, str | None]:
    """Pull (house_number, zip) from the cleaned user-supplied address."""
    house_match = _USER_HOUSE_RE.search(cleaned or "")
    zip_matches = _USER_ZIP_RE.findall(cleaned or "")
    house = house_match.group(1) if house_match else None
    zipcode = zip_matches[-1] if zip_matches else None
    return house, zipcode


@mcp.tool
def validate_address(payload: AddressInput) -> str:
    """Validate and geocode a raw address via the Nominatim OpenStreetMap API.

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
    addresses where Nominatim's house_number or postcode differ from the
    user's input, so silent "closest match" substitutions cannot slip
    through.
    """
    cleaned = _clean_address_with_llm(payload.address)

    # Layer 1 — pre-flight: require house number AND ZIP in the cleaned input.
    user_house, user_zip = _extract_user_parts(cleaned)
    missing = []
    if user_house is None:
        missing.append("house number")
    if user_zip is None:
        missing.append("5-digit ZIP code")
    if missing:
        return AddressResult(
            ok=False,
            cleaned_input=cleaned,
            message=(
                f"The address is missing: {', '.join(missing)}. Please "
                "provide the FULL address including house number, street, "
                "city, state (2-letter), and 5-digit ZIP code."
            ),
            error_code="incomplete_input",
        ).model_dump_json()

    # Layer 2 — geocode with structured-detail response so we can verify.
    try:
        resp = httpx.get(
            NOMINATIM_URL,
            params={
                "q": cleaned,
                "format": "json",
                "limit": 1,
                "addressdetails": 1,
                "countrycodes": "us",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=10.0,
        )
        resp.raise_for_status()
        results = resp.json()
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

    if not results:
        return AddressResult(
            ok=False,
            cleaned_input=cleaned,
            message=(
                f"No results were found for the provided address (normalized to "
                f"'{cleaned}'). Please verify and provide a complete, exact "
                "address (house number, street, city, state, ZIP)."
            ),
            error_code="no_match",
        ).model_dump_json()

    top = results[0]
    display_name = top.get("display_name", "").strip()
    address_parts = top.get("address") or {}
    nom_house = address_parts.get("house_number")
    nom_zip = address_parts.get("postcode")

    # Layer 3 — refuse silent substitutions: Nominatim's house_number and
    # postcode MUST match the values the user supplied.
    mismatches = []
    if nom_house != user_house:
        mismatches.append(
            f"house number (you provided '{user_house}', "
            f"we could only verify '{nom_house or 'no exact match'}')"
        )
    if nom_zip != user_zip:
        mismatches.append(
            f"ZIP code (you provided '{user_zip}', "
            f"we could only verify '{nom_zip or 'no exact match'}')"
        )
    if mismatches:
        return AddressResult(
            ok=False,
            cleaned_input=cleaned,
            message=(
                "The address you provided could not be verified exactly. "
                f"Mismatch in: {'; '.join(mismatches)}. Please double-check "
                "your house number and ZIP code and resend the full address."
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
    """Check whether a given access technology is available at a validated address.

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

@mcp.tool
def capture_contact(payload: ContactInput) -> str:
    """Record the customer's contact info (name, email, phone) into CPQ state.

    GUARDRAIL — READ CAREFULLY:
    Call this tool ONCE you have collected all three fields (name, email,
    phone) from the user in conversation. Do NOT call with placeholders,
    partial values, or guessed fields. The tool node will map these fields
    into CPQState so subsequent steps can see them.
    """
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
    """Record the user's chosen technology + speed from the available offers.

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
    """Persist a finalized CPQ order to the local orders_mock.json file.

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
