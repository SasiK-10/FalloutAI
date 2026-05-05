"""Non-interactive smoke test for the CPQ chatbot end-to-end.

Spawns the MCP server, compiles the graph, and drives scripted dialogs.
Prints every tool call, tool result, and agent reply so we can see how
each scenario flows. No assertions — human-readable transcript.
"""

import asyncio
import sys
from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import MemorySaver
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from graph import build_graph


SCENARIOS = [
    {
        "name": "happy_path_copper",
        "thread_id": "e2e_happy_copper",
        "turns": [
            "hi, I'd like to check internet service",
            "Jane Smith, jane.smith@example.com, 214-555-0101",
            "105 Decker Ct, Irving TX 75062",
            "copper 100",
            "yes place the order",
        ],
    },
    {
        "name": "wrong_zip_layer3_catch",
        "thread_id": "e2e_wrong_zip",
        "turns": [
            "is service available at 4770 Teel Pkwy, Frisco TX 75036?",
        ],
    },
    {
        "name": "non_deliverable_culebra",
        "thread_id": "e2e_culebra",
        "turns": [
            "check 7423 Culebra Rd, San Antonio TX 78251",
        ],
    },
]


async def run_turn(live_app, thread_id, user_input):
    config = {"configurable": {"thread_id": thread_id}}
    state = {"messages": [HumanMessage(content=user_input)]}
    print(f"\n  USER: {user_input}")
    async for event in live_app.astream(state, config=config, stream_mode="updates"):
        for _, node_state in event.items():
            if "messages" not in node_state:
                continue
            msg = node_state["messages"][-1]
            mtype = getattr(msg, "type", None)
            if mtype == "ai" and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    print(f"    [CALL] {tc['name']}({tc['args']})")
            elif mtype == "tool":
                content = msg.content
                if len(content) > 300:
                    content = content[:300] + "..."
                print(f"    [TOOL->] {content}")
            elif mtype == "ai":
                content = msg.content
                if len(content) > 400:
                    content = content[:400] + "..."
                print(f"  AGENT: {content}")


async def main():
    # Explicitly use the same interpreter that runs this script, so the MCP
    # server subprocess picks up the venv (not the system python that may
    # have a broken fastmcp/mcp install).
    server_params = StdioServerParameters(command=sys.executable, args=["server.py"])
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = await load_mcp_tools(session)
            print(f"[setup] loaded tools: {[t.name for t in mcp_tools]}")
            live_app = build_graph(mcp_tools, checkpointer=MemorySaver())

            for s in SCENARIOS:
                print("\n" + "=" * 72)
                print(f"SCENARIO: {s['name']}")
                print("=" * 72)
                try:
                    for turn in s["turns"]:
                        await run_turn(live_app, s["thread_id"], turn)
                except Exception as e:
                    print(f"  [SCENARIO ERROR] {type(e).__name__}: {e}")

                snap = live_app.get_state(
                    {"configurable": {"thread_id": s["thread_id"]}}
                )
                vals = (snap.values or {}) if snap else {}
                print("\n  FINAL STATE (non-message fields):")
                for k, v in vals.items():
                    if k == "messages":
                        continue
                    print(f"    {k} = {v!r}")


if __name__ == "__main__":
    asyncio.run(main())
