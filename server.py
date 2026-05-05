# server.py
"""FastMCP server entry point. Loads env, imports the tools module
(which registers every @mcp.tool with the server), and runs over stdio.
"""

from dotenv import load_dotenv
# Load .env before importing tools so any env-driven config (e.g. a future
# API key for a geocoder or a paid validation backend) is available at
# tool-module import time.
load_dotenv()

from tools import mcp  # noqa: E402  (import after load_dotenv on purpose)


if __name__ == "__main__":
    mcp.run()
