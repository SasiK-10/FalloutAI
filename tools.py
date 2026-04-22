"""All MCP tools for the CPQ server — address validation, service
availability, and order submission — plus their Pydantic input schemas
and helpers. One file so the whole tool surface is readable in a single
scroll.
"""

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import httpx
from fastmcp import FastMCP
from pydantic import BaseModel, Field

# FastMCP server — tools below register themselves via @mcp.tool.
mcp = FastMCP("cpq-server")


# =============================================================================
# Input schemas
# =============================================================================

class AddressInput(BaseModel):
    address: str = Field(
        ...,
        description=(
            "The raw, user-provided address string to validate and geocode. "
            "Example: '105 Decker Ct, Irving TX 75062'."
        ),
    )


class ServiceInput(BaseModel):
    validated_address: str = Field(
        ...,
        description=(
            "The standardized address (display_name) returned by the "
            "validate_address tool. Do NOT pass a raw user-supplied address."
        ),
    )
    technology_preference: str = Field(
        ...,
        description=(
            "The access technology the customer is asking about. "
            "Accepted values (case-insensitive): 'fiber' or 'copper'."
        ),
    )


class OrderInput(BaseModel):
    contact_name: str = Field(..., description="Customer's full name.")
    contact_email: str = Field(..., description="Customer's email address.")
    contact_phone: str = Field(
        ...,
        description="Customer's phone number (digits, any format).",
    )
    validated_address: str = Field(
        ...,
        description=(
            "The standardized address (display_name) returned by validate_address. "
            "Do NOT pass a raw user-supplied address."
        ),
    )
    technology: str = Field(
        ...,
        description="Chosen technology: 'fiber' or 'copper' (case-insensitive).",
    )
    speed_mbps: int = Field(
        ...,
        description=(
            "Chosen speed in Mbps as an integer, e.g. 100, 500, 1000. "
            "Strip any 'Mbps' suffix from the service-availability result."
        ),
    )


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

    Falls back to the raw string on any failure (missing API key, network,
    model error) so the happy path is never blocked by the cleaner.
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
        # stderr only — stdout is reserved for the MCP protocol.
        print(
            f"[cpq-server] address cleaner failed ({exc}); using raw input",
            file=sys.stderr,
        )
        return raw


@mcp.tool
def validate_address(payload: AddressInput) -> str:
    """Validate and geocode a raw address via the Nominatim OpenStreetMap API.

    GUARDRAIL — READ CAREFULLY:
    This tool MUST be called FIRST whenever the user provides an address.
    You MUST NOT call `check_service_availability` until this tool has
    returned a successful validation containing a standardized address.
    If this tool returns a clarification message, STOP and ask the user
    for a more specific address — do not proceed to service qualification.
    """
    cleaned = _clean_address_with_llm(payload.address)

    try:
        resp = httpx.get(
            NOMINATIM_URL,
            params={"q": cleaned, "format": "json", "limit": 1},
            headers={"User-Agent": USER_AGENT},
            timeout=10.0,
        )
        resp.raise_for_status()
        results = resp.json()
    except httpx.HTTPError as exc:
        return (
            f"Address validation failed due to a network error: {exc}. "
            "Please retry shortly."
        )

    if not results:
        return (
            f"No results were found for the provided address (normalized to "
            f"'{cleaned}'). Please ask the user to clarify — request a more "
            "specific street address including city, state, and ZIP code."
        )

    display_name = results[0].get("display_name", "").strip()
    normalization_note = (
        f" (input normalized to '{cleaned}' before geocoding)"
        if cleaned != payload.address
        else ""
    )
    return (
        "Address successfully validated"
        f"{normalization_note}. Standardized address: {display_name}"
    )


# =============================================================================
# check_service_availability — SQE lookup against sqe_mock.json
# =============================================================================

SQE_PATH = Path(__file__).parent / "sqe_mock.json"
with SQE_PATH.open("r", encoding="utf-8") as _f:
    SQE_MOCK: dict = json.load(_f)
SQE_INDEX = {addr.lower(): record for addr, record in SQE_MOCK.items()}


def _normalize_for_match(s: str) -> str:
    # Lowercase + strip punctuation + collapse whitespace so "105 Decker Court"
    # and "105, Decker Court" compare equal.
    return " ".join(s.lower().replace(",", " ").replace(".", " ").split())


def _lookup_record(validated_address: str) -> dict | None:
    key = validated_address.lower()
    if key in SQE_INDEX:
        return SQE_INDEX[key]
    # Nominatim's display_name differs from our mock keys in punctuation
    # ("105, Decker Court" vs "105 Decker Court") and often has ", United
    # States" appended. Compare punctuation-stripped forms both ways.
    norm_validated = _normalize_for_match(validated_address)
    for mock_key, record in SQE_INDEX.items():
        norm_mock = _normalize_for_match(mock_key)
        if norm_mock in norm_validated or norm_validated in norm_mock:
            return record
    return None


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
    """
    tech_input = payload.technology_preference.strip().lower()
    if tech_input not in {"fiber", "copper"}:
        return (
            f"Unsupported technology '{payload.technology_preference}'. "
            "Supported values are 'fiber' or 'copper'."
        )

    record = _lookup_record(payload.validated_address)
    if record is None:
        return (
            f"{tech_input.upper()} is NOT available at "
            f"'{payload.validated_address}'. No service record was found "
            "for this address."
        )

    for product in record.get("products", []):
        if product.get("tech", "").lower() == tech_input:
            speed = product.get("speed")
            return (
                f"{tech_input.upper()} is AVAILABLE at "
                f"'{payload.validated_address}' with supported speed "
                f"{speed}Mbps."
            )

    available_techs = ", ".join(
        p.get("tech", "") for p in record.get("products", [])
    ) or "none"
    return (
        f"{tech_input.upper()} is NOT available at "
        f"'{payload.validated_address}'. Available technologies at this "
        f"address: {available_techs}."
    )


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
      2. check_service_availability has confirmed the chosen technology is
         available at that address and returned the supported speed.
      3. The user has provided name, email, AND phone number.
      4. You have shown the user a summary of all order details AND the
         user has EXPLICITLY confirmed (e.g. "yes", "confirm", "submit").
    Do NOT invent any field. If anything is missing, ask the user first.
    """
    order_id = "ord_" + uuid.uuid4().hex[:8]
    record = {
        "order_id": order_id,
        "submitted_at": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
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
        return f"Failed to persist order: {exc}"

    return (
        f"Order {order_id} submitted successfully and stored in "
        f"orders_mock.json. Customer: {payload.contact_name}. "
        f"Technology: {record['technology']} at {payload.speed_mbps}Mbps. "
        f"Address: {payload.validated_address}."
    )
