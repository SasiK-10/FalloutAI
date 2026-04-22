"""FastMCP server entry point. Loads env, imports the tools module
(which registers every @mcp.tool with the server), and runs over stdio.
"""

from dotenv import load_dotenv
# Must run before importing tools — validate_address constructs an
# Anthropic client at import time, which reads ANTHROPIC_API_KEY.
load_dotenv()

from tools import mcp  # noqa: E402  (import after load_dotenv on purpose)


if __name__ == "__main__":
    mcp.run()
