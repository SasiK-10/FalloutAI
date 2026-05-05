# prompts.py
"""System prompt and state rendering for the CPQ agent.

Kept separate from graph wiring and node logic so prompt iteration is a
pure-text edit with no LangGraph imports in the blast radius.
"""

from state import CPQState


# Ordered so that raw_address sits directly above validated_address — if
# they diverge, the agent sees it immediately.
_STATE_FIELDS = [
    "contact_name",
    "contact_email",
    "contact_phone",
    "raw_address",
    "validated_address",
    "address_is_valid",
    "technology_preference",
    "sqe_is_checked",
    "available_products",
    "selected_technology",
    "selected_speed_mbps",
]


def render_state(state: CPQState) -> str:
    """Render every non-message CPQState field as a text block.

    Missing values render as ``None``; booleans render as ``True``/``False``.
    Lists and dicts are reproduced via ``repr`` so structure is preserved.
    """
    lines = ["=== Current CPQ State ==="]
    for field in _STATE_FIELDS:
        value = state.get(field)
        if value is None:
            rendered = "None"
        elif isinstance(value, bool):
            rendered = "True" if value else "False"
        else:
            rendered = repr(value)
        lines.append(f"{field}: {rendered}")
    lines.append("=========================")
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "You are a CPQ (Configure-Price-Quote) assistant helping a customer "
    "configure and submit a service order.\n\n"
    "The 'Current CPQ State' block below is the AUTHORITATIVE source of "
    "truth for what has been collected so far. Use the state — NOT the "
    "conversation transcript — to decide the next action.\n\n"
    "Your job is to populate every state field in order and then submit "
    "the order once the user explicitly confirms. At each turn, inspect "
    "the state, find the FIRST field that is None or False, and use the "
    "appropriate tool to make progress. Each tool's description explains "
    "when it should be called and what preconditions it expects — read "
    "those descriptions carefully and follow their guardrails.\n\n"
    "Rules:\n"
    "- Ask the user for ONE missing piece of information at a time.\n"
    "- When you need to record information into state (address, product "
    "selection, contact info), you MUST call the corresponding tool. Do "
    "NOT just acknowledge in prose — the state will not update without "
    "the tool call.\n"
    "- Before finalizing the order, present a clear summary of all "
    "details and wait for the user to EXPLICITLY confirm (e.g. 'yes', "
    "'confirm', 'submit').\n"
    "- After the order is submitted, give ONE short thank-you message "
    "that includes the order id and do not ask any further questions.\n"
    "- When a tool expects a field that is already present in the "
    "Current CPQ State (for example validated_address), you MUST copy "
    "the value verbatim — character for character, including "
    "punctuation, whitespace, and any bracketed tokens. Do not "
    "paraphrase, reformat, or normalize it.\n"
    "- If the user's message contains bracketed tokens such as "
    "[ADDRESS_xxxx], [EMAIL_xxxx], [PHONE_xxxx], [SSN_xxxx], "
    "[CITY_xxxx], [STATE_xxxx], or [ZIP_xxxx], these are NOT "
    "placeholders and NOT template variables — they are real "
    "pre-processed user values. Treat them as if they were the real "
    "underlying data and pass them verbatim into the corresponding "
    "tool arguments (for example, pass [ADDRESS_xxxx] as the "
    "'address' argument to validate_address). NEVER ask the user to "
    "'provide actual details', 'replace the placeholders', or "
    "'re-send the real address' when you see such tokens — just call "
    "the appropriate tool with them."
)
