"""LangGraph orchestrator for the CPQ (Configure, Price, Quote) assistant.

This module builds a two-node state machine:

    START -> agent --tool_calls?--> tools -> agent
                \\
                 \\--no_tool_calls--> END

The `agent` node is a Claude LLM (via langchain-anthropic) that decides,
on each turn, whether to call an MCP tool or reply to the user with plain
text. The `tools` node executes whichever MCP tool was requested and
feeds the result back to the agent for the next turn.

Tool execution happens on an **external MCP server** (see `server.py`).
This graph is a pure orchestrator — it does not implement the tools
itself. The real MCP tools will be loaded and injected into `mcp_tools`
at wiring time; until then, we use an empty placeholder list so the
module is importable and testable end-to-end.
"""

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage

# LangGraph graph-construction primitives.
from langgraph.graph import END, StateGraph

# `ToolNode` runs tool calls that the LLM emits; `tools_condition` is the
# prebuilt router that checks the last AIMessage for tool_calls and
# returns either "tools" or the END sentinel accordingly.
from langgraph.prebuilt import ToolNode, tools_condition

from state import CPQState


# ---------------------------------------------------------------------------
# 1. LLM setup
# ---------------------------------------------------------------------------
# `ChatAnthropic` talks directly to the Anthropic API. It reads
# ANTHROPIC_API_KEY from the environment by default.
llm = ChatAnthropic(
    model="claude-sonnet-4-6",
    temperature=0,
)


# ---------------------------------------------------------------------------
# 2. Tools mock
# ---------------------------------------------------------------------------
# Placeholder for the real MCP tools. When the MCP client wiring is done,
# this list will be replaced with the StructuredTool objects loaded from
# the running MCP server (via `langchain-mcp-adapters`).
mcp_tools: list = []

# `bind_tools([])` is rejected by some provider SDKs, so only bind when
# we actually have tools. With no tools bound, `tools_condition` will
# always route to END, which is fine for local development.
llm_with_tools = llm.bind_tools(mcp_tools) if mcp_tools else llm


# ---------------------------------------------------------------------------
# 3. Agent node
# ---------------------------------------------------------------------------
# The system prompt is injected at invocation time rather than stored in
# state. This keeps the persisted conversation clean (no SystemMessage in
# `state["messages"]`) and lets us tweak the prompt without migrating
# old state.
SYSTEM_PROMPT = (
    "You are a CPQ assistant. Review the current State. "
    "If the address is invalid or missing, ask for it. "
    "If address is valid but SQE is unchecked, use the SQE tool. "
    "If speeds are available, ask the user to select one. "
    "If contact info (name, email, phone) is missing, ask for it. "
    "Only ask for one missing piece of information at a time. "
    "Once address, technology, speed, and full contact info are ALL collected, "
    "present a clear order summary and ask the user to explicitly confirm. "
    "After the user confirms (e.g. 'yes', 'submit'), call the `submit_order` "
    "tool with all fields. After submit_order returns, give ONE short thank-you "
    "message that includes the order id, and do not ask any further questions."
)


def agent_node(state: CPQState) -> dict:
    """Single LLM turn: read history, decide next action.

    Returns a partial state update — just the new AIMessage — which
    LangGraph merges into `state["messages"]` via the `add_messages`
    reducer declared on the state schema.
    """
    # Prepend the system prompt fresh on every call. This avoids any
    # drift from earlier edits and keeps the guardrails authoritative.
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]

    # `invoke` returns an AIMessage. If the model decides to call a tool,
    # the message will have a populated `tool_calls` attribute which
    # `tools_condition` inspects downstream.
    response = llm_with_tools.invoke(messages)

    return {"messages": [response]}


# ---------------------------------------------------------------------------
# 4. Tool node
# ---------------------------------------------------------------------------
# `ToolNode` takes whatever tool calls the agent emitted on its last
# AIMessage, runs them, and returns the corresponding ToolMessages. When
# `mcp_tools` is empty (placeholder), this node is reachable in theory
# but `tools_condition` will never actually route to it.
tool_node = ToolNode(mcp_tools)


# ---------------------------------------------------------------------------
# 5. Graph wiring
# ---------------------------------------------------------------------------
graph = StateGraph(CPQState)

# Two nodes: the reasoning step and the tool-execution step.
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

# Every run begins with the agent reading the state and deciding.
graph.set_entry_point("agent")

# `tools_condition` inspects the last AIMessage:
#   - has tool_calls  -> returns "tools"  -> routes to the tools node.
#   - plain text      -> returns END      -> graph halts and returns state.
graph.add_conditional_edges("agent", tools_condition)

# After tool execution, always return to the agent so it can observe
# the ToolMessage(s) and either call more tools or respond to the user.
graph.add_edge("tools", "agent")


# ---------------------------------------------------------------------------
# 6. Compile
# ---------------------------------------------------------------------------
# `app` is the executable graph. Typical usage:
#
#   from langchain_core.messages import HumanMessage
#   from graph import app
#   result = app.invoke({"messages": [HumanMessage(content="Hi")]})
#
app = graph.compile()
