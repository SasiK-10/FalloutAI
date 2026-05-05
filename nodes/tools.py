# nodes/tools.py
"""Tool dispatcher node.

The node reads the last AIMessage's ``tool_calls``, enforces ordering
preconditions in code (not just in the system prompt), dispatches each
MCP tool via its LangChain wrapper, parses the JSON result into the
matching *Result Pydantic model, writes typed fields into CPQState, and
returns one ToolMessage per call containing only the human-prose
``message`` field (never the raw JSON).
"""

from typing import Callable

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig

from pii_vault import mask_pii, unmask_pii
from schemas import (
    AddressResult,
    ContactResult,
    OrderResult,
    SelectionResult,
    ServiceResult,
)
from state import CPQState


def _blocked(tool_name: str, tool_call_id: str, reason: str) -> ToolMessage:
    return ToolMessage(
        content=f"BLOCKED: {reason}. Cannot dispatch {tool_name}.",
        tool_call_id=tool_call_id,
        name=tool_name,
    )


def _coerce_int(value) -> int | None:
    """Best-effort int coercion for precondition comparisons.

    The LLM is supposed to emit integers per the tool schema, but in
    practice it occasionally emits strings like ``"1000"``. Coerce so a
    string mismatch doesn't block an otherwise-valid selection.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _inputs(tool_args: dict) -> dict:
    """Unwrap the ``payload`` wrapper FastMCP adds for Pydantic-model params.

    FastMCP exposes ``def f(payload: Model)`` as a JSON schema with
    ``payload`` required at the top and the model's fields nested inside,
    so the LLM generates ``{"payload": {...}}``. We dispatch those args
    as-is, but precondition checks and state-mapping want the inner dict.
    """
    if (
        isinstance(tool_args, dict)
        and "payload" in tool_args
        and isinstance(tool_args["payload"], dict)
    ):
        return tool_args["payload"]
    return tool_args or {}


def _extract_text(tool_result) -> str:
    """Reduce the LangChain/MCP adapter response down to its JSON text.

    ``tool.ainvoke`` can return a plain string, a list of content blocks
    (``[{"type": "text", "text": "..."}, ...]``), or a ``(content, artifact)``
    tuple depending on the adapter version and response_format.
    """
    if isinstance(tool_result, str):
        return tool_result
    if isinstance(tool_result, tuple) and tool_result:
        return _extract_text(tool_result[0])
    if isinstance(tool_result, list):
        for block in tool_result:
            if isinstance(block, dict) and block.get("type") == "text":
                return block.get("text") or ""
            text = getattr(block, "text", None)
            if isinstance(text, str):
                return text
    text = getattr(tool_result, "text", None)
    if isinstance(text, str):
        return text
    raise ValueError(f"cannot extract text from tool result: {tool_result!r}")


def _precondition_check(
    state: CPQState, tool_name: str, tool_args: dict
) -> tuple[bool, str, dict]:
    """Return ``(ok, reason_if_blocked, pre_dispatch_state_updates)``.

    ``pre_dispatch_state_updates`` captures fields we want to record in
    state even though they are derived from the tool's ARGS rather than its
    result (e.g., selected_technology at submit_order time).
    """
    inputs = _inputs(tool_args)

    if tool_name == "validate_address":
        # Commit raw_address BEFORE dispatch so retries after a Nominatim
        # exception or network error still leave a trace of what was tried.
        return True, "", {"raw_address": inputs.get("address")}

    if tool_name == "capture_contact":
        return True, "", {}

    if tool_name == "check_service_availability":
        if not state.get("address_is_valid"):
            return False, "address has not been validated yet", {}
        if state.get("validated_address") is None:
            return False, "no validated_address is stored in state", {}
        if inputs.get("validated_address") != state.get("validated_address"):
            return (
                False,
                "tool argument validated_address does not match state",
                {},
            )
        return True, "", {}

    if tool_name == "select_product":
        if not state.get("sqe_is_checked"):
            return False, "service availability has not been checked", {}
        products = state.get("available_products") or []
        if not products:
            return False, "no products are available to select from", {}
        tech_arg = (inputs.get("technology") or "").strip().lower()
        # Coerce speed_mbps to int in case the LLM emits "1000" (string)
        # despite the integer schema — Pydantic would accept either at the
        # tool boundary, but this precondition runs BEFORE Pydantic.
        speed_arg = _coerce_int(inputs.get("speed_mbps"))
        match = next(
            (
                p
                for p in products
                if (p.get("tech") or "").lower() == tech_arg
                and p.get("speed_mbps") == speed_arg
            ),
            None,
        )
        if match is None:
            return (
                False,
                (
                    f"({tech_arg!r}, {speed_arg}) is not among the "
                    f"available_products offered"
                ),
                {},
            )
        return True, "", {}

    if tool_name == "submit_order":
        if not state.get("address_is_valid"):
            return False, "address_is_valid is False", {}
        if not state.get("sqe_is_checked"):
            return False, "service availability has not been checked", {}
        if not state.get("selected_technology") or not state.get(
            "selected_speed_mbps"
        ):
            return False, "no product has been selected via select_product", {}
        for field in ("contact_name", "contact_email", "contact_phone"):
            if not state.get(field):
                return False, f"{field} is missing from state", {}
        if inputs.get("validated_address") != state.get("validated_address"):
            return (
                False,
                "tool argument validated_address does not match state",
                {},
            )
        tech_arg = (inputs.get("technology") or "").strip().lower()
        speed_arg = _coerce_int(inputs.get("speed_mbps"))
        if tech_arg != state.get("selected_technology"):
            return (
                False,
                (
                    f"technology {tech_arg!r} does not match "
                    f"selected_technology {state.get('selected_technology')!r}"
                ),
                {},
            )
        if speed_arg != state.get("selected_speed_mbps"):
            return (
                False,
                (
                    f"speed_mbps {speed_arg} does not match "
                    f"selected_speed_mbps {state.get('selected_speed_mbps')}"
                ),
                {},
            )
        return True, "", {}

    return True, "", {}


def _apply_result(
    tool_name: str, tool_args: dict, result_json: str, thread_id: str
) -> tuple[str, dict]:
    """Parse a tool's JSON result, mask PII per-field, return ``(prose, updates)``.

    Masking runs on each parsed string field standalone rather than on the
    whole JSON blob, because Presidio's spaCy NER fails to detect entities
    wrapped in JSON punctuation — quote/colon glue breaks tokenization and
    names like ``"Jimmy carter"`` inside ``"contact_name":"Jimmy carter"``
    are never tagged. Parsing first gives Presidio clean standalone values.
    """
    inputs = _inputs(tool_args)

    if tool_name == "validate_address":
        result = AddressResult.model_validate_json(result_json)
        if result.validated_address:
            result.validated_address = mask_pii(
                thread_id, result.validated_address
            )
        if result.cleaned_input:
            result.cleaned_input = mask_pii(thread_id, result.cleaned_input)
        result.message = mask_pii(thread_id, result.message)
        # raw_address is committed in _precondition_check's pre_updates so
        # it persists even if the tool dispatch raises.
        updates: dict = {}
        if result.ok:
            updates["validated_address"] = result.validated_address
            updates["address_is_valid"] = True
        else:
            # Clear any stale validated_address from a prior successful
            # attempt so the rendered state doesn't show
            # "address_is_valid=False" alongside a lingering valid address.
            updates["validated_address"] = None
            updates["address_is_valid"] = False
        return result.message, updates

    if tool_name == "check_service_availability":
        result = ServiceResult.model_validate_json(result_json)
        result.message = mask_pii(thread_id, result.message)
        updates = {"sqe_is_checked": True}
        if result.ok:
            if result.products is not None:
                updates["available_products"] = [
                    p.model_dump() for p in result.products
                ]
            elif result.technology is not None:
                updates["available_products"] = [
                    {
                        "tech": result.technology,
                        "speed_mbps": result.available_speed_mbps,
                    }
                ]
            if result.technology is not None:
                updates["technology_preference"] = result.technology
        else:
            updates["available_products"] = []
        return result.message, updates

    if tool_name == "select_product":
        result = SelectionResult.model_validate_json(result_json)
        result.message = mask_pii(thread_id, result.message)
        if result.ok:
            updates = {
                "selected_technology": result.technology,
                "selected_speed_mbps": result.speed_mbps,
            }
        else:
            # Clear any prior selection so a failed retry doesn't leave a
            # stale (tech, speed) pair visible to the agent.
            updates = {"selected_technology": None, "selected_speed_mbps": None}
        return result.message, updates

    if tool_name == "capture_contact":
        result = ContactResult.model_validate_json(result_json)
        if result.contact_name:
            result.contact_name = mask_pii(thread_id, result.contact_name)
        if result.contact_email:
            result.contact_email = mask_pii(thread_id, result.contact_email)
        if result.contact_phone:
            result.contact_phone = mask_pii(thread_id, result.contact_phone)
        result.message = mask_pii(thread_id, result.message)
        if result.ok:
            updates = {
                "contact_name": result.contact_name,
                "contact_email": result.contact_email,
                "contact_phone": result.contact_phone,
            }
        else:
            # Clear partial contact values on failure so a retry starts fresh.
            updates = {
                "contact_name": None,
                "contact_email": None,
                "contact_phone": None,
            }
        return result.message, updates

    if tool_name == "submit_order":
        result = OrderResult.model_validate_json(result_json)
        result.message = mask_pii(thread_id, result.message)
        return result.message, {}

    return f"(no handler for tool {tool_name})", {}


def make_tool_node(
    mcp_tools_list,
) -> Callable[[CPQState, RunnableConfig], dict]:
    """Build an async tool node bound to the given live MCP tool list."""
    tools_by_name = {t.name: t for t in mcp_tools_list}

    async def tool_node(state: CPQState, config: RunnableConfig) -> dict:
        # thread_id is the key into the PII vault. LangGraph always puts it
        # under configurable when a checkpointer is attached.
        thread_id = config["configurable"]["thread_id"]

        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []

        tool_messages: list = []
        state_updates: dict = {}

        for tc in tool_calls:
            tool_name = tc.get("name") or ""
            tool_args = tc.get("args") or {}
            tool_call_id = tc.get("id") or ""

            ok, reason, pre_updates = _precondition_check(
                state, tool_name, tool_args
            )
            if not ok:
                tool_messages.append(
                    _blocked(tool_name, tool_call_id, reason)
                )
                continue

            # Commit pre-dispatch updates (e.g. selected_* for submit_order)
            # so they land in state regardless of what the tool returns.
            state_updates.update(pre_updates)

            tool = tools_by_name.get(tool_name)
            if tool is None:
                tool_messages.append(
                    _blocked(
                        tool_name,
                        tool_call_id,
                        f"no tool named {tool_name!r} is loaded",
                    )
                )
                continue

            try:
                # Unmask tokens back to real PII before the backend tool
                # sees them. Do NOT mask the raw JSON blob here — masking
                # happens per-field inside _apply_result after parsing,
                # because Presidio's NER fails on JSON-wrapped values.
                raw_args = unmask_pii(thread_id, tool_args)
                raw_result = await tool.ainvoke(raw_args)
                result_json = _extract_text(raw_result)
            except Exception as exc:
                tool_messages.append(
                    ToolMessage(
                        content=(
                            f"Tool {tool_name} raised an error during "
                            f"dispatch: {exc}"
                        ),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                )
                continue

            prose, updates = _apply_result(
                tool_name, tool_args, result_json, thread_id
            )
            state_updates.update(updates)
            tool_messages.append(
                ToolMessage(
                    content=prose,
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            )

        return {"messages": tool_messages, **state_updates}

    return tool_node
