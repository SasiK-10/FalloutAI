# nodes/agent.py
"""Agent node: one LLM turn over state + history."""

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage

from prompts import SYSTEM_PROMPT, render_state
from state import CPQState


llm = ChatAnthropic(
    model="claude-sonnet-4-6",
    temperature=0,
)


def make_agent_node(mcp_tools: list):
    """Build an agent node bound to the given tool list.

    Passing tools in here (instead of via a module-level placeholder) lets
    callers compile the graph with real MCP tools without monkey-patching.
    """
    llm_with_tools = (
        llm.bind_tools(mcp_tools, parallel_tool_calls=False)
        if mcp_tools
        else llm
    )

    def agent_node(state: CPQState) -> dict:
        """Single LLM turn: read state + history, decide next action.

        The system prompt and rendered state are injected fresh each turn
        and never persisted in ``state['messages']``.
        """
        system_content = SYSTEM_PROMPT + "\n\n" + render_state(state)
        messages = [SystemMessage(content=system_content), *state["messages"]]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    return agent_node
