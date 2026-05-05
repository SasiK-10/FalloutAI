// frontend/app.js
const messagesEl = document.getElementById("messages");
const form = document.getElementById("composer");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send-btn");
const threadEl = document.getElementById("thread-id");
const resetBtn = document.getElementById("reset-btn");

function getThreadId() {
  let id = localStorage.getItem("cpq_thread_id");
  if (!id) {
    id = "cpq_" + Math.random().toString(36).slice(2, 10);
    localStorage.setItem("cpq_thread_id", id);
  }
  return id;
}

let threadId = getThreadId();
threadEl.textContent = threadId;

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function renderMessage(msg) {
  const wrap = document.createElement("div");
  wrap.className = "msg msg--" + msg.role;

  if (msg.role === "user") {
    wrap.innerHTML = `<div class="bubble"></div>`;
    wrap.querySelector(".bubble").textContent = msg.content;
  } else if (msg.role === "ai") {
    wrap.innerHTML = `<div class="bubble"></div>`;
    wrap.querySelector(".bubble").textContent = msg.content;
  } else if (msg.role === "tool_call") {
    const calls = (msg.tool_calls || [])
      .map(
        (tc) =>
          `<div class="tool-call-name">🔧 ${tc.name}</div>` +
          `<pre class="tool-call-args">${escapeHtml(
            JSON.stringify(tc.args, null, 2)
          )}</pre>`
      )
      .join("");
    wrap.innerHTML =
      `<div class="tool-header">Agent is calling a tool</div>` + calls;
  } else if (msg.role === "tool_result") {
    wrap.innerHTML = `
      <div class="tool-header">Tool result${
        msg.tool_name ? " · " + escapeHtml(msg.tool_name) : ""
      }</div>
      <pre class="tool-result-body"></pre>`;
    wrap.querySelector(".tool-result-body").textContent = msg.content;
  } else {
    return;
  }
  messagesEl.appendChild(wrap);
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderAll(messages) {
  messagesEl.innerHTML = "";
  messages.forEach(renderMessage);
  scrollToBottom();
}

function setBusy(busy) {
  sendBtn.disabled = busy;
  input.disabled = busy;
  sendBtn.textContent = busy ? "..." : "Send";
}

async function loadHistory() {
  try {
    const r = await fetch(`/history/${encodeURIComponent(threadId)}`);
    if (!r.ok) return;
    const data = await r.json();
    renderAll(data.messages || []);
  } catch (e) {
    console.error("history load failed", e);
  }
}

async function sendMessage(text) {
  // Optimistically render the user's message immediately.
  renderMessage({ role: "user", content: text });
  scrollToBottom();
  setBusy(true);

  try {
    const r = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thread_id: threadId, message: text }),
    });
    if (!r.ok) {
      const txt = await r.text();
      throw new Error(`HTTP ${r.status}: ${txt}`);
    }
    const data = await r.json();
    renderAll(data.messages || []);
  } catch (e) {
    console.error(e);
    renderMessage({
      role: "ai",
      content: "[Error] " + (e.message || String(e)),
    });
    scrollToBottom();
  } finally {
    setBusy(false);
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  sendMessage(text);
});

input.addEventListener("keydown", (e) => {
  // Enter sends, Shift+Enter inserts a newline.
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});

resetBtn.addEventListener("click", () => {
  // New thread id = fresh conversation on the backend too (the Redis
  // checkpointer keys by thread_id, so a new id means an empty history).
  localStorage.removeItem("cpq_thread_id");
  threadId = getThreadId();
  threadEl.textContent = threadId;
  messagesEl.innerHTML = "";
  input.focus();
});

loadHistory();
