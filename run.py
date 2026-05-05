# run.py
from dotenv import load_dotenv
load_dotenv()  # populate os.environ from .env before any LLM clients are built

import asyncio
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from graph import build_graph
from langgraph.checkpoint.memory import MemorySaver

async def run_cpq_test():
    server_params = StdioServerParameters(
        command="python",
        args=["server.py"],
    )

    print("🔌 Starting MCP Server and connecting LangGraph...")

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            live_mcp_tools = await load_mcp_tools(session)
            print(f"✅ Loaded {len(live_mcp_tools)} tools from MCP: {[t.name for t in live_mcp_tools]}")

            # Compile the graph with the live MCP tools and an in-memory
            # checkpointer so the conversation persists across turns in
            # this process.
            live_app = build_graph(live_mcp_tools, checkpointer=MemorySaver())

            print("\n🤖 Starting Conversation...")
            print("-" * 50)

            # Thread id keys the saved conversation in MemorySaver.
            config = {"configurable": {"thread_id": "cpq_cli_test"}}

            while True:
                user_input = input("\nUser: ")
                if user_input.strip().lower() in {"exit", "quit"}:
                    break

                state = {"messages": [HumanMessage(content=user_input)]}
                order_submitted = False

                async for event in live_app.astream(state, config=config, stream_mode="updates"):
                    for node_name, node_state in event.items():
                        if "messages" in node_state:
                            latest_message = node_state["messages"][-1]

                            if latest_message.type == "ai" and latest_message.tool_calls:
                                for tc in latest_message.tool_calls:
                                    if tc["name"] == "submit_order":
                                        order_submitted = True
                                    print(f"\n⚙️ [Agent] is calling tool: {tc['name']}")
                                    print(f"   Arguments: {tc['args']}")

                            elif latest_message.type == "tool":
                                print(f"🔧 [MCP Tool Result]: {latest_message.content}")

                            elif latest_message.type == "ai" and not latest_message.tool_calls:
                                print(f"\n🤖 Agent: {latest_message.content}")

                if order_submitted:
                    print("\n✅ Order complete. Ending session.")
                    snapshot = live_app.get_state(config)
                    print("\n📋 Final CPQState:")
                    if snapshot and snapshot.values:
                        for k, v in snapshot.values.items():
                            if k != "messages":
                                print(f"   {k}: {v!r}")
                    break

if __name__ == "__main__":
    asyncio.run(run_cpq_test())
