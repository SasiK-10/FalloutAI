# graph.py
"""LangGraph orchestrator for the CPQ assistant.

Shape:

    START -> agent --tool_calls?--> tools -> agent
                \\
                 \\--no_tool_calls--> END

The `agent` node is a ChatAnthropic LLM that reads the running message
history plus a rendered snapshot of the typed CPQState and decides whether
to call an MCP tool or reply in prose. The `tools` node is a custom node
that enforces tool-ordering preconditions in code, dispatches the MCP
tool, parses each *Result JSON into typed CPQState fields, and emits a
ToolMessage carrying only the human-prose `message`.

Node implementations live in `nodes/`. This file is just the wiring.
"""

from langgraph.graph import StateGraph
from langgraph.prebuilt import tools_condition

from nodes import make_agent_node, make_tool_node
from state import CPQState


def build_graph(mcp_tools: list, checkpointer=None):
    """Compile the CPQ graph with the given live MCP tools.

    Pass a LangGraph checkpointer (e.g. ``MemorySaver()``) to persist
    conversation state across turns; omit it for a one-shot test harness.
    """
    g = StateGraph(CPQState)
    g.add_node("agent", make_agent_node(mcp_tools))
    g.add_node("tools", make_tool_node(mcp_tools))
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer)
