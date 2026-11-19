# AI-Powered IT Helpdesk Assistant

A Streamlit chatbot for employees' IT questions. It combines four parts:

| Requirement | How it is implemented |
|---|---|
| **RAG** | `it_sector.txt` is split by `##` section, embedded with Voyage AI (`voyage-4-lite`) and stored in an in-memory vector DB. Claude retrieves from it through the `search_it_knowledge_base` tool. |
| **Server tool** | `web_search` is Anthropic's built-in web search. Claude runs it on Anthropic's side. |
| **Client tool** | `get_current_datetime` runs locally in Python. |
| **MCP** | `mcp_server.py` is the **IT Helpdesk MCP Server**. It exposes `create_support_ticket` and `check_ticket_status` and stores tickets in an in-memory dict, seeded from `mcp_tool_data.json`. The app discovers these tools at runtime and forwards each call over MCP (Streamable HTTP). |
| **UI** | `streamlit.py` provides the chat, sample-prompt buttons, ticket cards, a "Tools used" panel and a system-status sidebar. |

## Files

- `requirements.txt`: dependencies
- `mcp_server.py`: IT Helpdesk MCP Server (FastAPI + MCP, port 8765)
- `app_implementation.py`: RAG, tools, MCP client and the Claude tool-use loop (`ITSupportBot`)
- `streamlit.py`: Streamlit chat UI
- `it_sector.txt`: IT FAQ knowledge base
- `mcp_tool_data.json`: seed tickets (IT-101 to IT-103)

## Setup

Put these keys in a `.env` file in this folder or any parent folder:

```
ANTHROPIC_API_KEY=...
VOYAGE_API_KEY=...
```

Then install the dependencies:

```
pip install -r requirements.txt
```

## Run (two terminals, both in this folder)

```
# Terminal 1: MCP server
python mcp_server.py

# Terminal 2: chatbot UI
streamlit run streamlit.py
```

> The UI can also be started with `python -m streamlit run streamlit.py` or `python streamlit.py`. Because the file is named `streamlit.py`, it detects these launches and hands over to the real Streamlit package. Install the requirements into the same Python you run it with. Then open **http://localhost:8501**. The MCP server's own URL (port 8765) shows only a status page, not the chat.

To use a different port, set `MCP_PORT` for the server and `MCP_SERVER_URL` for the app (default `http://localhost:8765/mcp`).

## Voyage rate limits

Voyage's free tier allows about 3 requests per minute. The app stays within it as follows:

- The FAQ is embedded in one batched call and cached in `.embeddings_cache.json`, so later runs make no document calls.
- Query embeddings are cached too.
- A rate-limit error is retried after a 21-second wait.
- If Voyage is still unavailable, search falls back to keyword matching, so the chatbot keeps answering.

## Sample prompts

| Category | Prompt | Expected tool |
|---|---|---|
| RAG | How do I fix network connectivity issues? | `search_it_knowledge_base` |
| RAG | My computer is running slow. What should I do? | `search_it_knowledge_base` |
| RAG | How can I protect my laptop from malware? | `search_it_knowledge_base` |
| Web search | Find solutions for Outlook not syncing emails. | `web_search` |
| MCP | Create a ticket for my laptop running slowly. | `create_support_ticket` |
| MCP | Check the status of ticket IT-101. | `check_ticket_status` |
| Client tool | What is the current date and time? | `get_current_datetime` |
