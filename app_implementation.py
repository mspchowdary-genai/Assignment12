"""IT Support Chatbot - core implementation (no UI code here).

Pieces, matching the assessment requirements:

1. RAG          - it_sector.txt is chunked by section, embedded with Voyage AI
                  (voyage-4-lite) and stored in a small in-memory vector DB.
                  Claude reaches it through the `search_it_knowledge_base` tool.
2. Tools        - server tool: `web_search` (Anthropic runs the search itself)
                  client tool: `get_current_datetime` (runs locally in Python)
3. MCP          - `create_support_ticket` / `check_ticket_status` are discovered
                  at runtime from the IT Helpdesk MCP Server (mcp_server.py) and
                  every call is forwarded to it over Streamable HTTP.
4. Agent loop   - ITSupportBot.chat() runs the standard tool-use loop until
                  Claude produces a final answer, and reports which tools ran
                  so the Streamlit UI can display them.

Voyage free tier (no payment method) allows ~3 requests/minute, so embeddings
are cached on disk (.embeddings_cache.json), the documents are embedded in one
batched call, and rate-limit errors are retried with a wait instead of failing.
If Voyage is still unavailable, search falls back to keyword matching so the
chatbot keeps working.
"""

import asyncio
import hashlib
import json
import math
import os
import re
import time
from datetime import datetime
from pathlib import Path

import voyageai
from anthropic import Anthropic
from dotenv import load_dotenv
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_FILE = BASE_DIR / "it_sector.txt"
EMBEDDING_CACHE_FILE = BASE_DIR / ".embeddings_cache.json"

MODEL = "claude-haiku-5-5"
EMBEDDING_MODEL = "voyage-4-lite"
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8765/mcp")
MAX_TOOL_ROUNDS = 8


def _load_env():
    """Load the nearest .env walking up from this folder (repo root holds the keys)."""
    for folder in [BASE_DIR, *BASE_DIR.parents]:
        env_file = folder / ".env"
        if env_file.exists():
            load_dotenv(env_file)
            return env_file
    load_dotenv()
    return None


_load_env()


# ===========================================================================
# 1. RAG: chunking, embeddings, vector DB
# ===========================================================================
def chunk_by_section(document_text):
    """Split on '## ' headings - it_sector.txt has one Q&A topic per section."""
    sections = re.split(r"\n(?=## )", document_text.strip())
    return [s.strip() for s in sections if s.strip()]


class VoyageEmbedder:
    """Voyage embeddings with a disk cache and rate-limit retries."""

    def __init__(self, model=EMBEDDING_MODEL, cache_file=EMBEDDING_CACHE_FILE,
                 max_retries=4, retry_wait=21):
        self.model = model
        self.client = voyageai.Client()
        self.cache_file = cache_file
        self.max_retries = max_retries
        self.retry_wait = retry_wait  # 60s / 3 requests per minute, plus margin
        self.cache = self._load_cache()

    def _load_cache(self):
        try:
            return json.loads(self.cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_cache(self):
        try:
            self.cache_file.write_text(json.dumps(self.cache), encoding="utf-8")
        except OSError:
            pass  # caching is an optimisation only

    def _key(self, text, input_type):
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{self.model}|{input_type}|{digest}"

    def _call_api(self, texts, input_type):
        for attempt in range(1, self.max_retries + 1):
            try:
                return self.client.embed(texts, model=self.model, input_type=input_type).embeddings
            except voyageai.error.RateLimitError:
                if attempt == self.max_retries:
                    raise
                print(f"[voyage] rate limited, waiting {self.retry_wait}s "
                      f"(attempt {attempt}/{self.max_retries})")
                time.sleep(self.retry_wait)

    def embed(self, texts, input_type="document"):
        """Embed a list of texts, only calling Voyage (once, batched) for uncached ones."""
        missing = [t for t in dict.fromkeys(texts) if self._key(t, input_type) not in self.cache]
        if missing:
            for text, vector in zip(missing, self._call_api(missing, input_type)):
                self.cache[self._key(text, input_type)] = vector
            self._save_cache()
        return [self.cache[self._key(t, input_type)] for t in texts]


class VectorIndex:
    """Minimal in-memory vector DB: parallel lists + brute-force cosine search."""

    def __init__(self):
        self.vectors = []
        self.documents = []

    def add_documents(self, documents, vectors):
        for doc, vec in zip(documents, vectors):
            self.documents.append(doc)
            self.vectors.append(list(vec))

    @staticmethod
    def _cosine_similarity(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        mag = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
        return dot / mag if mag else 0.0

    def search(self, query_vector, k=2):
        scored = [(self._cosine_similarity(query_vector, v), d)
                  for v, d in zip(self.vectors, self.documents)]
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:k]

    def __len__(self):
        return len(self.documents)


def _keyword_search(chunks, query, k=2):
    """Fallback retrieval when Voyage is unreachable: rank by shared words."""
    words = lambda s: set(re.findall(r"[a-z0-9]+", s.lower())) - {
        "the", "a", "an", "i", "my", "how", "do", "can", "to", "is", "what", "and", "of", "it"}
    q = words(query)
    scored = [(len(q & words(c)) / (len(q) or 1), c) for c in chunks]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:k]


class KnowledgeBase:
    """IT FAQ knowledge base built from it_sector.txt."""

    def __init__(self, path=KNOWLEDGE_FILE):
        self.chunks = chunk_by_section(path.read_text(encoding="utf-8"))
        self.embedder = VoyageEmbedder()
        self.index = VectorIndex()
        self.mode = "keyword"  # becomes "vector" once embeddings are loaded
        self.error = None
        try:
            vectors = self.embedder.embed(self.chunks, input_type="document")
            self.index.add_documents(self.chunks, vectors)
            self.mode = "vector"
        except Exception as e:  # keep the chatbot usable without Voyage
            self.error = f"{type(e).__name__}: {e}"

    def search(self, query, k=2):
        if self.mode == "vector":
            try:
                query_vector = self.embedder.embed([query], input_type="query")[0]
                hits = self.index.search(query_vector, k=k)
                return [{"score": round(s, 4), "content": c, "method": "vector"} for s, c in hits]
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
        hits = _keyword_search(self.chunks, query, k=k)
        return [{"score": round(s, 4), "content": c, "method": "keyword"} for s, c in hits]


# ===========================================================================
# 2. Local (client-side) tools + server-side web search
# ===========================================================================
def get_current_datetime(date_format="%Y-%m-%d %H:%M:%S"):
    if not date_format:
        raise ValueError("date_format cannot be empty")
    return datetime.now().strftime(date_format)


GET_CURRENT_DATETIME_SCHEMA = {
    "name": "get_current_datetime",
    "description": "Returns the current local date and time. Use when the user asks for "
                   "the current date/time or when a ticket/answer needs today's date.",
    "input_schema": {
        "type": "object",
        "properties": {
            "date_format": {
                "type": "string",
                "description": "Python strftime format, e.g. '%Y-%m-%d %H:%M:%S' (default) "
                               "or '%A, %d %B %Y %I:%M %p'.",
            }
        },
        "required": [],
    },
}

SEARCH_KB_SCHEMA = {
    "name": "search_it_knowledge_base",
    "description": "Search the company's internal IT Support FAQ (network connectivity, "
                   "software installation, slow computer / performance, data backup and "
                   "recovery, email configuration, security and viruses/malware, printer and "
                   "hardware issues, VPN setup, mobile devices). Returns the most relevant "
                   "FAQ sections. Always use this first for IT troubleshooting or how-to "
                   "questions.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The employee's IT question."},
            "k": {"type": "integer", "description": "Number of FAQ sections to return (1-3).",
                  "default": 2},
        },
        "required": ["query"],
    },
}

# Server tool: Anthropic executes the search; we never run it ourselves.
WEB_SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}

LOCAL_TOOL_NAMES = {"get_current_datetime", "search_it_knowledge_base"}


# ===========================================================================
# 3. MCP client helpers
# ===========================================================================
async def _mcp_call(fn, url=MCP_SERVER_URL):
    """Open a fresh MCP session, run fn(session), close it."""
    async with streamable_http_client(url) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            return await fn(session)


def list_mcp_tools(url=MCP_SERVER_URL):
    async def _list(session):
        return (await session.list_tools()).tools

    tools = asyncio.run(_mcp_call(_list, url))
    return [
        {"name": t.name, "description": t.description or t.name, "input_schema": t.input_schema}
        for t in tools
    ]


def call_mcp_tool(name, arguments, url=MCP_SERVER_URL):
    async def _call(session):
        return await session.call_tool(name, arguments)

    result = asyncio.run(_mcp_call(_call, url))
    return "\n".join(b.text for b in result.content if b.type == "text")


# ===========================================================================
# 4. Chatbot (agent loop)
# ===========================================================================
SYSTEM_PROMPT = """You are an IT Helpdesk Assistant for company employees.

How to answer:
- For IT troubleshooting / how-to questions, FIRST call `search_it_knowledge_base` and base your answer on the FAQ content it returns. Mention that the steps come from the IT FAQ.
- Use `web_search` when the user explicitly asks to search or find the latest information, when the question is about a specific product/version/error (e.g. Windows 11, Outlook sync), or when the FAQ does not cover the question. Cite the sources you used.
- Use `create_support_ticket` when the user asks to raise/log/create a ticket. Use the employee's name below unless they give another one. Infer a short issue title, a description and a sensible priority (Low/Medium/High/Critical) from the conversation; do not ask follow-up questions unless the problem itself is unclear.
- Use `check_ticket_status` when the user asks about a ticket ID (format IT-<number>). Ticket details are not private: share them whoever raised the ticket, without commenting on access.
- Use `get_current_datetime` for questions about the current date or time.
- If ticket tools are unavailable, say the ticketing system is offline.

Style: be concise and practical. Give troubleshooting steps as a numbered list. When you create or look up a ticket, summarise the ticket ID, issue, priority and status. Politely decline questions that are not IT related.

The employee you are chatting with is: {employee}."""


def _block_to_dict(block):
    return block.model_dump(exclude_none=True) if hasattr(block, "model_dump") else block


class ITSupportBot:
    def __init__(self, mcp_url=MCP_SERVER_URL, model=MODEL):
        self.client = Anthropic()
        self.model = model
        self.mcp_url = mcp_url
        self.kb = KnowledgeBase()
        self.mcp_tools = []
        self.mcp_error = None
        self.refresh_mcp_tools()

    # ---- MCP discovery -------------------------------------------------
    def refresh_mcp_tools(self):
        try:
            self.mcp_tools = list_mcp_tools(self.mcp_url)
            self.mcp_error = None
        except Exception as e:
            self.mcp_tools = []
            self.mcp_error = f"Could not reach MCP server at {self.mcp_url} ({type(e).__name__})"
        return self.mcp_tools

    @property
    def mcp_tool_names(self):
        return {t["name"] for t in self.mcp_tools}

    def tools(self):
        return [SEARCH_KB_SCHEMA, GET_CURRENT_DATETIME_SCHEMA, WEB_SEARCH_TOOL, *self.mcp_tools]

    # ---- tool execution -------------------------------------------------
    def run_tool(self, name, tool_input):
        if name == "search_it_knowledge_base":
            k = max(1, min(int(tool_input.get("k", 2) or 2), 3))
            return json.dumps(self.kb.search(tool_input["query"], k=k))
        if name == "get_current_datetime":
            return get_current_datetime(**tool_input)
        if name in self.mcp_tool_names:
            return call_mcp_tool(name, tool_input, self.mcp_url)
        raise ValueError(f"Unknown tool: {name}")

    def _source_of(self, name):
        if name in self.mcp_tool_names:
            return "MCP server"
        return "RAG" if name == "search_it_knowledge_base" else "client tool"

    # ---- main loop ------------------------------------------------------
    def chat(self, messages, employee="Employee"):
        """Run one user turn. `messages` must already end with the user message
        and is extended in place. Returns (answer_text, tool_events)."""
        if not self.mcp_tools:
            self.refresh_mcp_tools()  # server may have started since last turn

        system = SYSTEM_PROMPT.format(employee=employee or "Employee")
        events = []
        answer_parts = []

        for _ in range(MAX_TOOL_ROUNDS):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                system=system,
                messages=messages,
                tools=self.tools(),
            )
            messages.append({"role": "assistant",
                             "content": [_block_to_dict(b) for b in response.content]})

            text = "".join(b.text for b in response.content if b.type == "text").strip()
            if text:
                answer_parts.append(text)

            # Record server-side web searches for the UI.
            for b in response.content:
                if b.type == "server_tool_use":
                    events.append({"tool": b.name, "source": "server tool (Anthropic)",
                                   "input": b.input, "output": None})
                elif b.type == "web_search_tool_result" and isinstance(b.content, list):
                    sources = [{"title": r.title, "url": r.url}
                               for r in b.content if getattr(r, "url", None)]
                    if events and events[-1]["tool"] == "web_search":
                        events[-1]["output"] = sources

            if response.stop_reason == "pause_turn":
                continue  # long-running server tool: let Claude resume
            if response.stop_reason != "tool_use":
                break

            tool_results = []
            for b in response.content:
                if b.type != "tool_use":
                    continue
                try:
                    output = self.run_tool(b.name, b.input)
                    is_error = False
                except Exception as e:
                    output, is_error = f"Error: {e}", True
                events.append({"tool": b.name, "source": self._source_of(b.name),
                               "input": b.input, "output": output, "is_error": is_error})
                tool_results.append({"type": "tool_result", "tool_use_id": b.id,
                                     "content": str(output), "is_error": is_error})
            messages.append({"role": "user", "content": tool_results})

        answer = "\n\n".join(answer_parts) or "Sorry, I couldn't produce an answer."
        return answer, events
