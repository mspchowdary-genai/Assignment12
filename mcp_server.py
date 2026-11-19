"""IT Helpdesk MCP Server.

Exposes two tools over MCP (Streamable HTTP):
  - create_support_ticket: create a new IT support ticket
  - check_ticket_status:   look up an existing ticket by its ID

Tickets are stored in an in-memory Python dictionary, seeded from
mcp_tool_data.json (IT-101, IT-102, IT-103). New tickets are numbered from
there on (IT-104, IT-105, ...). Data resets every time the server restarts.

Run with:  python mcp_server.py
Endpoint:  http://localhost:8765/mcp   (override the port with the MCP_PORT env var)
"""

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI
from mcp.server import MCPServer

DATA_FILE = Path(__file__).parent / "mcp_tool_data.json"
PORT = int(os.getenv("MCP_PORT", "8765"))

# ---------------------------------------------------------------------------
# In-memory ticket store: { "IT-101": {...ticket...}, ... }
# ---------------------------------------------------------------------------
TICKETS: dict[str, dict] = {}

with open(DATA_FILE, "r", encoding="utf-8") as f:
    for ticket in json.load(f):
        TICKETS[ticket["ticket_id"]] = ticket

VALID_PRIORITIES = {"Low", "Medium", "High", "Critical"}


def _next_ticket_id() -> str:
    numbers = [int(tid.split("-")[1]) for tid in TICKETS if tid.startswith("IT-")]
    return f"IT-{max(numbers, default=100) + 1}"


# ---------------------------------------------------------------------------
# MCP server + tools
# ---------------------------------------------------------------------------
mcp_server = MCPServer(name="IT Helpdesk MCP Server", version="1.0.0")


@mcp_server.tool(
    name="create_support_ticket",
    description=(
        "Create a new IT support ticket for an employee. Use this when the user asks to "
        "raise / log / create / open a ticket for an IT problem. Returns the created ticket "
        "as JSON, including its new ticket_id."
    ),
)
def create_support_ticket(
    employee: str,
    issue: str,
    description: str = "",
    priority: str = "Medium",
) -> str:
    """
    employee: name of the employee reporting the issue
    issue: short one-line summary of the problem, e.g. "Laptop running slowly"
    description: longer details about the problem (optional)
    priority: one of Low, Medium, High, Critical (default Medium)
    """
    priority = priority.strip().capitalize() if priority else "Medium"
    if priority not in VALID_PRIORITIES:
        priority = "Medium"

    ticket = {
        "ticket_id": _next_ticket_id(),
        "employee": employee,
        "issue": issue,
        "description": description or issue,
        "priority": priority,
        "status": "Open",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    TICKETS[ticket["ticket_id"]] = ticket
    return json.dumps(ticket)


@mcp_server.tool(
    name="check_ticket_status",
    description=(
        "Check the status and details of an existing IT support ticket by its ID "
        "(format IT-<number>, e.g. IT-101). Returns the ticket as JSON, or an error "
        "message if no ticket with that ID exists."
    ),
)
def check_ticket_status(ticket_id: str) -> str:
    """ticket_id: the ticket identifier, e.g. IT-101"""
    ticket_id = ticket_id.strip().upper()
    if not ticket_id.startswith("IT-") and ticket_id.isdigit():
        ticket_id = f"IT-{ticket_id}"

    ticket = TICKETS.get(ticket_id)
    if ticket is None:
        return json.dumps(
            {
                "error": f"Ticket {ticket_id} not found.",
                "known_ticket_ids": sorted(TICKETS),
            }
        )
    return json.dumps(ticket)


# ---------------------------------------------------------------------------
# HTTP app (same pattern as 04_claude_anthropic/12_MCP/01_Server/server.py)
# ---------------------------------------------------------------------------
mcp_app = mcp_server.streamable_http_app()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # FastAPI doesn't run a mounted sub-app's lifespan, so start the MCP
    # session manager explicitly.
    async with mcp_app.router.lifespan_context(mcp_app):
        yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def status():
    """Friendly status page - the MCP endpoint itself (/mcp) is not browsable."""
    return {
        "server": "IT Helpdesk MCP Server",
        "status": "running",
        "mcp_endpoint": f"http://localhost:{PORT}/mcp",
        "tools": ["create_support_ticket", "check_ticket_status"],
        "tickets": sorted(TICKETS),
        "note": "This is an MCP server, not the chat UI. Open the Streamlit app "
                "(streamlit run streamlit.py -> http://localhost:8501).",
    }


app.mount("/", mcp_app)  # mounted last so the "/" status route above wins


if __name__ == "__main__":
    import asyncio
    import sys

    import uvicorn

    config = uvicorn.Config(app, host="127.0.0.1", port=PORT)
    server = uvicorn.Server(config)

    # SelectorEventLoop on Windows avoids noisy ConnectionResetError logs when
    # the short-lived client connections close.
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None

    print(f"IT Helpdesk MCP Server running at http://localhost:{PORT}/mcp")
    print(f"Loaded {len(TICKETS)} tickets: {', '.join(TICKETS)}")
    asyncio.run(server.serve(), loop_factory=loop_factory)
