# schemas.py
"""Shared Pydantic I/O schemas for the CPQ MCP tools.

Input models (*Input) define what the LLM must pass to each tool.
Result models (*Result) define what every tool returns. Server-side in
tools.py each tool builds a *Result and serializes with model_dump_json();
client-side the custom tool node parses the JSON back into the same model
and maps the typed fields into CPQState.

The `message` field on every *Result is LLM-facing prose (shown in the
green tool-result panel in the UI). The other fields are machine-facing
and drive deterministic state transitions.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


# =============================================================================
# Input schemas (LLM -> tool)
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
    technology_preference: Optional[str] = Field(
        None,
        description=(
            "Optional. The access technology the customer is asking about. "
            "Accepted values (case-insensitive): 'fiber' or 'copper'. If "
            "omitted, the tool returns every product available at the "
            "address so the user can choose."
        ),
    )


class ProductOffer(BaseModel):
    tech: Literal["fiber", "copper"]
    speed_mbps: int


class ContactInput(BaseModel):
    contact_name: str = Field(..., description="Customer's full name.")
    contact_email: str = Field(..., description="Customer's email address.")
    contact_phone: str = Field(
        ...,
        description="Customer's phone number (digits, any format).",
    )


class SelectionInput(BaseModel):
    technology: str = Field(
        ...,
        description="Chosen technology: 'fiber' or 'copper' (case-insensitive).",
    )
    speed_mbps: int = Field(
        ...,
        description=(
            "Chosen speed in Mbps as an integer, e.g. 100, 500, 1000. "
            "Strip any 'Mbps' suffix before passing."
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
            "Chosen speed in Mbps as an integer, e.g. 100, 500, 1000."
        ),
    )


# =============================================================================
# Result schemas (tool -> LLM + state reducer)
# =============================================================================

AddressErrorCode = Literal[
    "network",
    "no_match",
    "incomplete_input",
    "mismatch",
    "schema_mismatch",
    "dispatch_failed",
]


class AddressResult(BaseModel):
    ok: bool
    validated_address: Optional[str] = None
    cleaned_input: Optional[str] = None
    message: str
    error_code: Optional[AddressErrorCode] = None


ServiceErrorCode = Literal[
    "not_available",
    "unsupported_tech",
    "no_record",
    "schema_mismatch",
    "dispatch_failed",
]


class ServiceResult(BaseModel):
    ok: bool
    technology: Optional[Literal["fiber", "copper"]] = None
    available_speed_mbps: Optional[int] = None
    products: Optional[list[ProductOffer]] = None
    message: str
    error_code: Optional[ServiceErrorCode] = None


ContactErrorCode = Literal[
    "missing_field",
    "invalid_format",
    "schema_mismatch",
    "dispatch_failed",
]


class ContactResult(BaseModel):
    ok: bool
    contact_name: Optional[str] = None
    contact_email: Optional[str] = None
    contact_phone: Optional[str] = None
    message: str
    error_code: Optional[ContactErrorCode] = None


SelectionErrorCode = Literal[
    "invalid_speed",
    "unsupported_tech",
    "schema_mismatch",
    "dispatch_failed",
]


class SelectionResult(BaseModel):
    ok: bool
    technology: Optional[Literal["fiber", "copper"]] = None
    speed_mbps: Optional[int] = None
    message: str
    error_code: Optional[SelectionErrorCode] = None


OrderErrorCode = Literal[
    "persist_failed",
    "validation_failed",
    "schema_mismatch",
    "dispatch_failed",
]


class OrderResult(BaseModel):
    ok: bool
    order_id: Optional[str] = None
    submitted_at: Optional[str] = None
    message: str
    error_code: Optional[OrderErrorCode] = None
