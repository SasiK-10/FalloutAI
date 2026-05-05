# state.py
"""LangGraph state schema for the CPQ orchestrator.

Defines `CPQState`, a TypedDict that tracks the running conversation plus
every field the CPQ flow must collect before a quote can be produced.

The graph nodes read and (partially) write this state on each step.
Fields are declared `total=False` so the initial state can be constructed
without supplying every key — LangGraph merges partial updates via each
field's reducer (or simple replacement, if no reducer is declared).
"""

from typing import Annotated, Optional, TypedDict

# AnyMessage is the base union of all LangChain message types
# (HumanMessage, AIMessage, ToolMessage, SystemMessage, etc.). We store the
# conversation as a list of these so the LLM can consume it directly.
from langchain_core.messages import AnyMessage

# `add_messages` is the reducer LangGraph uses to *append* to the message
# list rather than overwriting it. Without this, each node that returns
# {"messages": [...]} would clobber the history.
from langgraph.graph.message import add_messages


class CPQState(TypedDict, total=False):
    """Mutable state carried between graph nodes.

    `total=False` means every field is optional at initialization —
    callers can start with just `{"messages": [HumanMessage(...)]}`.
    """

    # --- Conversation ---------------------------------------------------
    messages: Annotated[list[AnyMessage], add_messages]

    # --- Contact info (collected from the user) -------------------------
    contact_name: Optional[str]
    contact_email: Optional[str]
    contact_phone: Optional[str]

    # --- Address (raw user input → validated display_name) --------------
    # Both raw_address and validated_address hold the PII-MASKED form of
    # their respective values (tokens like [STREET_ADDRESS_xxxx]). They are
    # LLM-facing — they appear in the rendered state block and are copied
    # verbatim into tool calls, where the dispatcher unmasks before the
    # backend tool runs. Do not log or export these fields expecting the
    # literal user-typed string; the real values live only in the PII vault.
    raw_address: Optional[str]
    validated_address: Optional[str]
    address_is_valid: bool

    # --- Service qualification (SQE) ------------------------------------
    technology_preference: Optional[str]  # e.g. "fiber" or "copper"
    sqe_is_checked: bool
    # Each entry is {"tech": "fiber"|"copper", "speed_mbps": int}.
    available_products: Optional[list[dict]]
    selected_technology: Optional[str]
    selected_speed_mbps: Optional[int]
