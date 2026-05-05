# backend/app.py
"""FastAPI backend for the CPQ chat frontend.

Wraps the existing LangGraph app in a long-lived HTTP server:
  - On startup: spawn the MCP server subprocess, load tools, compile the
    graph once with an AsyncRedisSaver checkpointer, stash on `app.state`.
  - On shutdown: tear down the MCP session + subprocess cleanly.
  - POST /chat        run one turn on a given thread_id.
  - GET  /history/:id return the full message history for a thread_id.
  - GET  /             serve the static frontend.
"""

import os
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
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from graph import build_graph
from langfuse_setup import flush as flush_langfuse, with_tracing
from pii_vault import mask_pii, unmask_pii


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


async def _history_for_thread(live_app, thread_id: str) -> list[dict]:
    """Pull saved messages out of the Redis checkpointer for a thread and serialize."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await live_app.aget_state(config)
    messages = (snapshot.values or {}).get("messages", []) if snapshot else []
    serialized = [m for m in (_serialize_message(msg) for msg in messages) if m]
    # Egress boundary: the frontend/human sees real PII, never tokens.
    return unmask_pii(thread_id, serialized)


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

        # Redis-backed checkpointer so conversation state survives backend
        # restarts and can be shared across multiple backend instances behind
        # a load balancer. asetup() is idempotent — it creates the indices
        # on first run and is a no-op afterwards.
        checkpointer = await stack.enter_async_context(
            AsyncRedisSaver.from_conn_string(os.environ["REDIS_URL"])
        )
        await checkpointer.asetup()

        app.state.live_app = build_graph(
            live_mcp_tools, checkpointer=checkpointer
        )
        try:
            yield
        finally:
            # Ensure any buffered Langfuse spans reach the backend before
            # the process exits; otherwise in-flight traces are dropped.
            flush_langfuse()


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
    config = with_tracing(
        {"configurable": {"thread_id": req.thread_id}},
        thread_id=req.thread_id,
    )
    # Ingress boundary: mask PII before the message enters the graph so the
    # LLM and checkpointed state only ever see tokens.
    masked_message = mask_pii(req.thread_id, req.message)
    state = {"messages": [HumanMessage(content=masked_message)]}

    # Run the graph to completion for this turn. The Redis checkpointer
    # persists the updated history keyed by thread_id.
    await live_app.ainvoke(state, config=config)

    return {"messages": await _history_for_thread(live_app, req.thread_id)}


@app.get("/history/{thread_id}")
async def history(thread_id: str):
    return {"messages": await _history_for_thread(app.state.live_app, thread_id)}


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
