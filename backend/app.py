"""FastAPI backend for the CPQ chat frontend.

Wraps the existing LangGraph app in a long-lived HTTP server:
  - On startup: spawn the MCP server subprocess, load tools, compile the
    graph once with a MemorySaver checkpointer, stash on `app.state`.
  - On shutdown: tear down the MCP session + subprocess cleanly.
  - POST /chat        run one turn on a given thread_id.
  - GET  /history/:id return the full message history for a thread_id.
  - GET  /             serve the static frontend.
"""

import sys
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

# Make the project root importable when running `python backend/app.py`.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()  # must happen before ChatAnthropic / anthropic client construction

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import graph as graph_module


FRONTEND_DIR = ROOT / "frontend"


def _serialize_message(msg) -> dict | None:
    """Convert a LangChain message into a JSON-safe dict for the frontend.

    Returns None for message types we don't want to render (system).
    """
    mtype = getattr(msg, "type", None)
    if mtype == "human":
        return {"role": "user", "content": msg.content or ""}
    if mtype == "ai":
        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            return {
                "role": "tool_call",
                "content": msg.content or "",
                "tool_calls": [
                    {"name": tc.get("name"), "args": tc.get("args", {})}
                    for tc in tool_calls
                ],
            }
        return {"role": "ai", "content": msg.content or ""}
    if mtype == "tool":
        return {
            "role": "tool_result",
            "tool_name": getattr(msg, "name", "") or "",
            "content": msg.content or "",
        }
    return None


def _history_for_thread(live_app, thread_id: str) -> list[dict]:
    """Pull saved messages out of MemorySaver for a thread and serialize them."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = live_app.get_state(config)
    messages = (snapshot.values or {}).get("messages", []) if snapshot else []
    return [m for m in (_serialize_message(msg) for msg in messages) if m]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Spawn the MCP server once and keep it alive for the process lifetime."""
    server_params = StdioServerParameters(command="python", args=["server.py"])

    async with AsyncExitStack() as stack:
        read, write = await stack.enter_async_context(stdio_client(server_params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()

        live_mcp_tools = await load_mcp_tools(session)
        print(
            f"[cpq-backend] loaded {len(live_mcp_tools)} MCP tools: "
            f"{[t.name for t in live_mcp_tools]}"
        )

        # Rebuild the graph with real tools (same pattern as run.py).
        graph_module.mcp_tools = live_mcp_tools
        graph_module.llm_with_tools = graph_module.llm.bind_tools(live_mcp_tools)

        g = StateGraph(graph_module.CPQState)
        g.add_node("agent", graph_module.agent_node)
        g.add_node("tools", ToolNode(live_mcp_tools))
        g.set_entry_point("agent")
        g.add_conditional_edges("agent", tools_condition)
        g.add_edge("tools", "agent")

        app.state.live_app = g.compile(checkpointer=MemorySaver())
        yield


app = FastAPI(lifespan=lifespan)

# Permissive CORS so you can also hit the API from a dev server if you swap
# the vanilla frontend for Vite/React later.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    thread_id: str
    message: str


@app.post("/chat")
async def chat(req: ChatRequest):
    live_app = app.state.live_app
    config = {"configurable": {"thread_id": req.thread_id}}
    state = {"messages": [HumanMessage(content=req.message)]}

    # Run the graph to completion for this turn. MemorySaver persists the
    # updated history keyed by thread_id.
    await live_app.ainvoke(state, config=config)

    return {"messages": _history_for_thread(live_app, req.thread_id)}


@app.get("/history/{thread_id}")
async def history(thread_id: str):
    return {"messages": _history_for_thread(app.state.live_app, thread_id)}


# Serve the frontend. `index.html` at /, everything else (app.js, styles.css)
# as static assets under /static/.
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html missing")
    return FileResponse(index_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
