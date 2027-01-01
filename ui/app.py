"""
Streamlit chat UI for the Multi-Agent RAG System.

Connects to the Manager REST API (default: http://localhost:8002) and uses its v1 routes.
Streams answers word-by-word via the /v1/chat SSE endpoint and shows source citations
and agent trace in expandable panels.

Each browser tab has its own conversation: the API returns a session ID with the first
answer, and this UI sends it back with every later question in that tab. "Clear
conversation" forgets it, so the next question starts a new conversation on the server.

Usage:
    streamlit run ui/app.py

Environment variables (optional):
    API_BASE_URL   Manager API base URL   (default: http://localhost:8002)
    API_KEY        X-API-Key header value (default: empty / auth disabled)

This file reads os.getenv on purpose: the UI deploys on its own (Task 16) and doesn't
install the rag_system package.
"""

import json
import os

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8002")
API_KEY: str = os.getenv("API_KEY", "")


def _headers(api_key: str, accept: str = "application/json") -> dict:
    h = {"Accept": accept}
    if api_key:
        h["X-API-Key"] = api_key
    return h


def _error_text(resp: requests.Response) -> str:
    """The API's error message and request ID, from {"error": {"message", "request_id"}}."""
    try:
        error = resp.json()["error"]
        return f"{error['message']} (request ID {error['request_id']})"
    except (ValueError, KeyError, TypeError):
        return f"{resp.status_code}: {resp.text[:200]}"


_STATUS_HINTS = {
    401: "❌ Unauthorized: check your API key.",
    429: "⏱️ Rate limit exceeded. Please wait a moment.",
    503: "🔴 API not ready: is `GEMINI_API_KEY` set on the server?",
}

# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Multi-Agent RAG",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Multi-Agent Document Analysis")
st.caption(
    "Ask questions about your documents. The system routes each query to the best "
    "specialist: document retrieval, SQL database, web search, or direct answer."
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    # None until the API hands out an ID with the first answer in this tab.
    st.session_state.session_id = None

# Sidebar — settings and upload
with st.sidebar:
    st.header("⚙️ Settings")
    base_url = st.text_input("API base URL", value=API_BASE_URL).rstrip("/")
    api_key_input = st.text_input("API key (optional)", value=API_KEY, type="password")

    st.divider()
    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader("Upload .txt, .pdf, or .docx", type=["txt", "pdf", "docx"])
    if uploaded_file and st.button("Index document"):
        with st.spinner("Indexing…"):
            try:
                resp = requests.post(
                    f"{base_url}/v1/upload",
                    files={"file": (uploaded_file.name, uploaded_file, uploaded_file.type)},
                    headers=_headers(api_key_input),
                    timeout=60,
                )
                if resp.ok:
                    data = resp.json()
                    st.success(
                        f"✅ Indexed **{data['filename']}** — "
                        f"{data['chunks_indexed']} chunks ({data['file_type'].upper()})"
                    )
                else:
                    st.error(f"Upload failed: {_error_text(resp)}")
            except requests.RequestException as exc:
                st.error(f"Connection error: {exc}")

    st.divider()
    if st.button("🗑️ Clear conversation", key="clear_conversation"):
        st.session_state.messages = []
        st.session_state.session_id = None
        st.rerun()

    st.divider()
    st.markdown(f"**API:** `{base_url}`\n\n**Agents:** Document · SQL · Web · Direct")
    if st.session_state.session_id:
        st.caption(f"Conversation: `{st.session_state.session_id}`")

# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------

# Display prior messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"📚 Sources ({len(msg['sources'])})"):
                for src in msg["sources"]:
                    fn = src.get("metadata", {}).get("filename", "unknown")
                    chunk = src.get("metadata", {}).get("chunk_index", "?")
                    score = src.get("similarity", 0)
                    st.markdown(f"- **{fn}** chunk {chunk} (score: {score:.3f})")
                    st.caption(src.get("content", "")[:200] + "…")
        if msg["role"] == "assistant" and msg.get("specialist_used"):
            st.caption(f"🔀 Agent: **{msg['specialist_used']}**")

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------

if prompt := st.chat_input("Ask a question…"):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Stream assistant response
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_text = ""
        sources: list = []
        specialist_used: str = "N/A"
        error_msg: str | None = None

        params = {"q": prompt}
        if st.session_state.session_id:
            params["session_id"] = st.session_state.session_id

        try:
            with requests.get(
                f"{base_url}/v1/chat",
                params=params,
                headers=_headers(api_key_input, accept="text/event-stream"),
                stream=True,
                timeout=120,
            ) as resp:
                if not resp.ok:
                    hint = _STATUS_HINTS.get(resp.status_code, "❌ Request failed.")
                    error_msg = f"{hint} {_error_text(resp)}"
                else:
                    # Keep the server's ID so the next question continues this conversation.
                    st.session_state.session_id = (
                        resp.headers.get("X-Session-ID") or st.session_state.session_id
                    )
                    for raw_line in resp.iter_lines():
                        if not raw_line:
                            continue
                        line = raw_line if isinstance(raw_line, str) else raw_line.decode()
                        if not line.startswith("data:"):
                            continue
                        payload_str = line[5:].strip()
                        try:
                            payload = json.loads(payload_str)
                        except json.JSONDecodeError:
                            continue

                        if payload.get("done"):
                            sources = payload.get("sources", [])
                            specialist_used = payload.get("specialist_used", "N/A")
                            st.session_state.session_id = (
                                payload.get("session_id") or st.session_state.session_id
                            )
                        else:
                            full_text += payload.get("token", "")
                            placeholder.markdown(full_text + "▌")

                    placeholder.markdown(full_text)

        except requests.ConnectionError:
            error_msg = f"❌ Cannot connect to `{base_url}`. Make sure the API server is running."
        except requests.Timeout:
            error_msg = "⏱️ Request timed out."

        if error_msg:
            st.error(error_msg)
            full_text = error_msg

        # Show sources and agent trace
        if sources:
            with st.expander(f"📚 Sources ({len(sources)})"):
                for src in sources:
                    fn = src.get("metadata", {}).get("filename", "unknown")
                    chunk = src.get("metadata", {}).get("chunk_index", "?")
                    score = src.get("similarity", 0)
                    st.markdown(f"- **{fn}** chunk {chunk} (score: {score:.3f})")
                    st.caption(src.get("content", "")[:200] + "…")
        if specialist_used and specialist_used != "N/A":
            st.caption(f"🔀 Agent: **{specialist_used}**")

    # Save to history
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_text,
            "sources": sources,
            "specialist_used": specialist_used,
        }
    )
