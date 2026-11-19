"""IT Helpdesk Assistant - Streamlit UI.

Run (after starting mcp_server.py in another terminal), any of:
    streamlit run streamlit.py
    python -m streamlit run streamlit.py
    python streamlit.py
"""

import json
import os
import sys

# ---------------------------------------------------------------------------
# This file is named streamlit.py (assessment requirement), which shadows the
# real `streamlit` package when launched with `python streamlit.py` or
# `python -m streamlit run streamlit.py`. In that case, drop this folder from
# the import path and hand over to the real Streamlit CLI.
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))


def _real_streamlit_running():
    mod = sys.modules.get("streamlit")
    mod_file = getattr(mod, "__file__", None) if mod else None
    return bool(mod_file) and os.path.dirname(os.path.abspath(mod_file)) != _HERE


if not _real_streamlit_running():
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
    sys.modules.pop("streamlit", None)
    try:
        from streamlit.web import cli as _streamlit_cli
    except ImportError:
        sys.exit("Streamlit is not installed for this Python. Run: "
                 f'"{sys.executable}" -m pip install -r requirements.txt')
    extra_args = [a for a in sys.argv[1:] if a != "run" and not a.endswith("streamlit.py")]
    sys.argv = ["streamlit", "run", os.path.abspath(__file__), *extra_args]
    sys.exit(_streamlit_cli.main())

import streamlit as st  # noqa: E402  (the real package from here on)

from app_implementation import ITSupportBot

st.set_page_config(page_title="IT Helpdesk Assistant", page_icon="🛠️", layout="wide")

SAMPLE_PROMPTS = {
    "RAG": [
        "How do I fix network connectivity issues?",
        "My computer is running slow. What should I do?",
        "How do I configure my email?",
        "How can I protect my laptop from malware?",
    ],
    "Web search": [
        "Search for the latest Windows 11 Wi-Fi troubleshooting steps.",
        "Find solutions for Outlook not syncing emails.",
    ],
    "MCP tickets": [
        "Create a ticket for my laptop running slowly.",
        "Check the status of ticket IT-101.",
    ],
    "Client tool": ["What is the current date and time?"],
}

TOOL_ICONS = {
    "search_it_knowledge_base": "📚",
    "web_search": "🌐",
    "get_current_datetime": "🕒",
    "create_support_ticket": "🎫",
    "check_ticket_status": "🔎",
}


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading IT knowledge base and connecting to MCP server...")
def get_bot():
    return ITSupportBot()


bot = get_bot()

if "api_messages" not in st.session_state:
    st.session_state.api_messages = []   # full history sent to Claude
if "chat_log" not in st.session_state:
    st.session_state.chat_log = []       # what the UI renders: {role, content, events}


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def _parse_json(text):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def render_ticket(ticket):
    if "error" in ticket:
        st.warning(ticket["error"])
        return
    status_color = {"Open": "orange", "In Progress": "blue", "Resolved": "green"}.get(
        ticket.get("status"), "gray")
    with st.container(border=True):
        st.markdown(f"**🎫 {ticket.get('ticket_id')}** — {ticket.get('issue')}")
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Employee**  \n{ticket.get('employee', '-')}")
        c2.markdown(f"**Priority**  \n{ticket.get('priority', '-')}")
        c3.markdown(f"**Status**  \n:{status_color}[{ticket.get('status', '-')}]")
        if ticket.get("description"):
            st.caption(ticket["description"])


def render_events(events):
    if not events:
        return
    # Ticket cards are shown inline - they're the "ticket information" users care about.
    for ev in events:
        if ev["tool"] in ("create_support_ticket", "check_ticket_status") and not ev.get("is_error"):
            ticket = _parse_json(ev["output"])
            if isinstance(ticket, dict):
                render_ticket(ticket)

    labels = ", ".join(f"{TOOL_ICONS.get(e['tool'], '🔧')} {e['tool']}" for e in events)
    with st.expander(f"Tools used: {labels}"):
        for ev in events:
            st.markdown(f"**{TOOL_ICONS.get(ev['tool'], '🔧')} {ev['tool']}** · _{ev['source']}_")
            st.json(ev["input"], expanded=False)
            if ev["tool"] == "search_it_knowledge_base":
                for hit in _parse_json(ev["output"]) or []:
                    st.caption(f"{hit['method']} score {hit['score']}")
                    st.markdown(f"> {hit['content'].splitlines()[0]}")
            elif ev["tool"] == "web_search":
                for src in ev.get("output") or []:
                    st.markdown(f"- [{src['title']}]({src['url']})")
            elif ev["output"] is not None:
                st.code(str(ev["output"]), language="json")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("🛠️ IT Helpdesk")
    employee = st.text_input("Your name", value="Rahul",
                             help="Used as the employee name on new tickets.")

    st.subheader("System status")
    kb = bot.kb
    if kb.mode == "vector":
        st.success(f"RAG: {len(kb.index)} FAQ sections · Voyage `voyage-4-lite`")
    else:
        st.warning(f"RAG: keyword fallback (Voyage unavailable)\n\n{kb.error or ''}")

    if bot.mcp_tools:
        st.success("MCP: " + ", ".join(t["name"] for t in bot.mcp_tools))
    else:
        st.error(f"MCP: offline — {bot.mcp_error}\n\nStart it with `python mcp_server.py`.")
    if st.button("Reconnect MCP server", use_container_width=True):
        bot.refresh_mcp_tools()
        st.rerun()

    st.subheader("Try a sample prompt")
    clicked_prompt = None
    for category, prompts in SAMPLE_PROMPTS.items():
        st.caption(category)
        for p in prompts:
            if st.button(p, key=p, use_container_width=True):
                clicked_prompt = p

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.api_messages = []
        st.session_state.chat_log = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main chat
# ---------------------------------------------------------------------------
st.title("AI-Powered IT Helpdesk Assistant")
st.caption("Answers from the IT FAQ (RAG) · web search for the latest fixes · "
           "support tickets through the IT Helpdesk MCP Server")

if not st.session_state.chat_log:
    with st.chat_message("assistant"):
        st.markdown(f"Hi {employee}! 👋 Ask me any IT question, or ask me to create or "
                    "check a support ticket.")

for entry in st.session_state.chat_log:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        render_events(entry.get("events"))

user_input = st.chat_input("Describe your IT issue...") or clicked_prompt

if user_input:
    st.session_state.chat_log.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    history = st.session_state.api_messages
    turn_start = len(history)
    history.append({"role": "user", "content": user_input})
    with st.chat_message("assistant"):
        with st.spinner("Working on it..."):
            try:
                answer, events = bot.chat(history, employee=employee)
            except Exception as e:
                # Drop this failed turn so the history stays valid for the next message.
                del history[turn_start:]
                answer, events = f"⚠️ Something went wrong: `{type(e).__name__}: {e}`", []
        st.markdown(answer)
        render_events(events)

    st.session_state.chat_log.append({"role": "assistant", "content": answer, "events": events})
