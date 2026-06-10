"""
Customer Support Agent - Tool definitions.

Provides retrieval, ticket creation, and escalation tools,
plus a confidence scoring utility based on TF-IDF cosine similarity.
"""

import uuid
import threading
from datetime import datetime, timezone

from knowledge_base import get_vector_store


# ---------------------------------------------------------------------------
# In-memory ticket store (thread-safe)
# ---------------------------------------------------------------------------

_ticket_store = []
_ticket_lock = threading.Lock()
_ticket_id_counter = 1000


def _generate_ticket_id():
    """Generate a unique, human-friendly ticket ID."""
    global _ticket_id_counter
    with _ticket_lock:
        _ticket_id_counter += 1
        return f"TKT-{_ticket_id_counter:05d}"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def retrieval_tool(query: str, k: int = 5) -> dict:
    """
    Search the FAQ knowledge base for the given query.

    Args:
        query: The user's natural language question or search phrase.
        k: Number of top results to return (default 5).

    Returns:
        dict with keys:
          - success: bool
          - results: list of {question, answer, category, score}
          - total_found: int
    """
    try:
        store = get_vector_store()
        results = store.search(query, top_k=k)
        return {
            "success": True,
            "results": results,
            "total_found": len(results),
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "results": [],
            "total_found": 0,
        }


def create_ticket_tool(
    customer_email: str,
    category: str,
    priority: str,
    description: str,
) -> dict:
    """
    Create a support ticket in the in-memory store.

    Args:
        customer_email: The customer's email address.
        category: Issue category (billing, account, technical, etc.).
        priority: Priority level (low, medium, high, urgent).
        description: Detailed description of the issue.

    Returns:
        dict with keys:
          - success: bool
          - ticket_id: str (e.g. TKT-10001)
          - status: str ("open")
          - created_at: str (ISO-8601 timestamp)
    """
    ticket_id = _generate_ticket_id()
    ticket = {
        "ticket_id": ticket_id,
        "customer_email": customer_email,
        "category": category,
        "priority": priority,
        "description": description,
        "status": "open",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with _ticket_lock:
        _ticket_store.append(ticket)
    return {
        "success": True,
        "ticket_id": ticket_id,
        "status": "open",
        "created_at": ticket["created_at"],
    }


def escalate_tool(customer_email: str, reason: str, context: str) -> dict:
    """
    Escalate a customer issue to a human support agent.

    Args:
        customer_email: The customer's email address.
        reason: Brief summary of why escalation is needed.
        context: Full context of the conversation / issue.

    Returns:
        dict with keys:
          - success: bool
          - escalation_id: str
          - status: str ("escalated")
          - message: str
    """
    escalation_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
    escalation = {
        "escalation_id": escalation_id,
        "customer_email": customer_email,
        "reason": reason,
        "context": context,
        "status": "escalated",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    # Log the escalation (in real system this would go to a queue/db)
    with _ticket_lock:
        _ticket_store.append(escalation)
    return {
        "success": True,
        "escalation_id": escalation_id,
        "status": "escalated",
        "message": f"Issue escalated to human support. Escalation ID: {escalation_id}. A support agent will follow up within 24 hours.",
    }


def get_all_tickets() -> list:
    """Return all tickets (for debugging / evaluation)."""
    with _ticket_lock:
        return list(_ticket_store)


def reset_ticket_store():
    """Clear all tickets (useful between test runs)."""
    global _ticket_store, _ticket_id_counter
    with _ticket_lock:
        _ticket_store.clear()
        _ticket_id_counter = 1000


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------

CONFIDENCE_THRESHOLD = 0.30


def compute_confidence(retrieval_results: dict) -> float:
    """
    Compute confidence score based on the maximum cosine similarity
    from retrieval results.

    Args:
        retrieval_results: dict returned by retrieval_tool().

    Returns:
        Float between 0.0 and 1.0 representing confidence.
    """
    if not retrieval_results.get("success"):
        return 0.0

    results = retrieval_results.get("results", [])
    if not results:
        return 0.0

    # Max cosine similarity is the confidence score
    max_score = max(r["score"] for r in results)
    return max_score


# ---------------------------------------------------------------------------
# Tool registry for the agent
# ---------------------------------------------------------------------------

TOOL_REGISTRY = {
    "retrieval_tool": retrieval_tool,
    "create_ticket_tool": create_ticket_tool,
    "escalate_tool": escalate_tool,
}


# ---------------------------------------------------------------------------
# Anthropic tool schema definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "name": "retrieval_tool",
        "description": "Search the FAQ knowledge base to find answers to customer questions. Use this for any customer inquiry that might be answered by our FAQ database. Returns relevant FAQ entries with their similarity scores.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The customer's question or search phrase to look up in the FAQ database."
                },
                "k": {
                    "type": "integer",
                    "description": "Number of top results to return (default 5, max 10).",
                    "default": 5
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "create_ticket_tool",
        "description": "Create a support ticket for a customer issue that cannot be resolved through the FAQ or requires follow-up. Use when the customer needs human assistance, has a unique problem, or explicitly requests a ticket.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_email": {
                    "type": "string",
                    "description": "The customer's email address."
                },
                "category": {
                    "type": "string",
                    "description": "Issue category: billing, account, password, refund, shipping, products, technical, or other."
                },
                "priority": {
                    "type": "string",
                    "description": "Priority level: low, medium, high, or urgent."
                },
                "description": {
                    "type": "string",
                    "description": "Detailed description of the customer's issue."
                }
            },
            "required": ["customer_email", "category", "priority", "description"]
        }
    },
    {
        "name": "escalate_tool",
        "description": "Escalate a customer issue to a human support agent. Use when: the issue requires human judgment, the customer is dissatisfied with automated help, the issue involves security or sensitive data, or the confidence in the FAQ retrieval is below threshold.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_email": {
                    "type": "string",
                    "description": "The customer's email address."
                },
                "reason": {
                    "type": "string",
                    "description": "Brief summary of why escalation is needed."
                },
                "context": {
                    "type": "string",
                    "description": "Full context of the conversation and issue for the human agent."
                }
            },
            "required": ["customer_email", "reason", "context"]
        }
    },
]


# Quick self-test when run directly
if __name__ == "__main__":
    # Test retrieval
    result = retrieval_tool("reset my password", k=3)
    print("Retrieval test:", result["success"], "results:", result["total_found"])

    # Test ticket creation
    ticket = create_ticket_tool("test@example.com", "billing", "high", "Test ticket")
    print("Create ticket:", ticket["ticket_id"])

    # Test escalation
    esc = escalate_tool("test@example.com", "Test reason", "Test context")
    print("Escalation:", esc["escalation_id"])

    # Test confidence
    conf = compute_confidence(result)
    print("Confidence:", conf)

    # Test all tickets
    print("Total tickets in store:", len(get_all_tickets()))
    print("All tools working correctly.")