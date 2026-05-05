# nodes/__init__.py
"""CPQ graph nodes.

Two nodes make up the graph:
  - `agent_node` in `nodes.agent`: LLM turn that decides next action.
  - `make_tool_node` in `nodes.tools`: custom tool dispatcher that enforces
    preconditions and maps JSON results into typed CPQState fields.
"""

from nodes.agent import make_agent_node
from nodes.tools import make_tool_node

__all__ = ["make_agent_node", "make_tool_node"]
