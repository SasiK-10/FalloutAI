from dotenv import load_dotenv
load_dotenv()  # populate os.environ from .env before any LLM clients are built

import asyncio
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Import the raw components from our graph file
import graph as graph_module
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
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

            # --- THE FIX: Rebuild the graph with the live tools ---
            # 1. Update the LLM bindings in the graph module memory
            graph_module.mcp_tools = live_mcp_tools
            graph_module.llm_with_tools = graph_module.llm.bind_tools(live_mcp_tools)

            # 2. Create a new ToolNode with the real MCP tools
            live_tool_node = ToolNode(live_mcp_tools)

            # 3. Re-compile the graph dynamically
            g = StateGraph(graph_module.CPQState)
            g.add_node("agent", graph_module.agent_node)
            g.add_node("tools", live_tool_node)
            g.set_entry_point("agent")
            g.add_conditional_edges("agent", tools_condition)
            g.add_edge("tools", "agent")

            # 4. Compile with an in-memory checkpointer so the conversation
            #    persists across turns in this process.
            memory = MemorySaver()
            live_app = g.compile(checkpointer=memory)
            # --------------------------------------------------------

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

                # Run our newly compiled live_app with the checkpoint config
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
                    break

if __name__ == "__main__":
    asyncio.run(run_cpq_test())
