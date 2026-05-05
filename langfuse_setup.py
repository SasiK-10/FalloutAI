# langfuse_setup.py
"""Langfuse tracing wiring for the CPQ graph.

Captures every LLM call and every MCP tool dispatch via the official
LangChain CallbackHandler. Both the Langfuse client and the handler are
process-wide singletons created lazily on first use.

Env vars read by the Langfuse Python SDK (v4):
  - LANGFUSE_PUBLIC_KEY
  - LANGFUSE_SECRET_KEY
  - LANGFUSE_BASE_URL
"""

from langfuse import get_client
from langfuse.langchain import CallbackHandler


_client = None
_handler: CallbackHandler | None = None


def _init_if_needed() -> CallbackHandler:
    """Lazily build the Langfuse client + handler singletons."""
    global _client, _handler
    if _handler is None:
        _client = get_client()
        _handler = CallbackHandler()
    return _handler


def with_tracing(config: dict, *, thread_id: str) -> dict:
    """Return a copy of `config` with the Langfuse handler + session metadata attached.

    - Appends the handler to ``config["callbacks"]`` (preserving any existing).
    - Sets ``langfuse_session_id = thread_id`` so every turn of the same
      conversation groups into one Langfuse session.
    """
    handler = _init_if_needed()
    new_config = dict(config)

    callbacks = list(new_config.get("callbacks") or [])
    callbacks.append(handler)
    new_config["callbacks"] = callbacks

    metadata = dict(new_config.get("metadata") or {})
    metadata.setdefault("langfuse_session_id", thread_id)
    new_config["metadata"] = metadata

    return new_config


def flush() -> None:
    """Force-flush buffered events to Langfuse. Call on graceful shutdown."""
    if _client is not None:
        _client.flush()
