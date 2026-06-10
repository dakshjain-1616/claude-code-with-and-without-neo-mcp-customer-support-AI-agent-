"""
Customer Support Agent - Anthropic Claude tool-use agent.

Uses the Anthropic Messages API to run a conversational agent loop
that can search FAQs, create tickets, and escalate to human support.
"""

import os
import sys
import json
import logging
from typing import Optional

from anthropic import Anthropic

from tools import (
    TOOL_DEFINITIONS,
    TOOL_REGISTRY,
    retrieval_tool,
    compute_confidence,
    CONFIDENCE_THRESHOLD,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a helpful, professional customer support agent for a SaaS company. Your goal is to assist customers with their questions and issues efficiently and accurately.

Available Tools:
1. **retrieval_tool** — Search the FAQ knowledge base for answers to customer questions. Use this FIRST for any question that might be answered by our FAQs.
2. **create_ticket_tool** — Create a support ticket when a customer issue cannot be resolved through the FAQ or requires human follow-up (e.g., account-specific issues, billing disputes, technical problems needing investigation).
3. **escalate_tool** — Escalate an issue to a human support agent. Use this when: the FAQ confidence is low (below threshold), the customer is dissatisfied or frustrated, the issue involves security/sensitive data, or you cannot resolve the issue with the FAQ.

Protocol:
1. ALWAYS start by searching the FAQ for the customer's question using retrieval_tool.
2. If the FAQ results have high confidence (max similarity score >= 0.30), use that information to answer the customer directly.
3. If the FAQ results have low confidence (max similarity score < 0.30), explain to the customer that you don't have a definitive answer and offer to escalate or create a ticket.
4. If the customer needs follow-up (account-specific, billing dispute, complex technical issue), create a ticket using create_ticket_tool.
5. If the customer is frustrated, the issue is urgent/security-related, or the FAQ has no relevant results, use escalate_tool.
6. You can use multiple tools in sequence when appropriate (e.g., search FAQ first, then create a ticket if needed).

Conversation Guidelines:
- Be polite, empathetic, and professional.
- If the FAQ does not contain relevant information, say "I don't have information about that in our knowledge base" rather than making up an answer.
- NEVER fabricate policies, prices, or technical details that aren't in the FAQ.
- If a customer asks something outside your scope (e.g., creative writing, general knowledge), politely explain that you are a customer support agent and can only help with product-related questions.
- For security-sensitive requests (password resets, account changes), always direct the customer to use the proper self-service channels (Settings → Security) or create a ticket for verification.
- Always ask clarifying questions if the customer's issue is vague.

When you have a complete answer and no further tool calls are needed, respond directly to the customer with your final answer."""


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------

class CustomerSupportAgent:
    """
    Customer support agent that uses Claude with tool use.

    Attributes:
        client: Anthropic client instance.
        model: Model name string.
        max_tool_rounds: Maximum tool-use iterations before forcing a response.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-20250514",
        max_tool_rounds: int = 10,
    ):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is required. Set it as an environment variable "
                "or pass it directly."
            )
        self.client = Anthropic(api_key=self.api_key)
        self.model = model
        self.max_tool_rounds = max_tool_rounds
        self.tools_used = []  # Track which tools were called this session
        self.conversation_history = []  # Full message history

    def process_message(self, user_message: str) -> dict:
        """
        Process a user message through the agent loop.

        Args:
            user_message: The customer's message / question.

        Returns:
            dict with keys:
              - response: str (final agent response)
              - tools_used: list[str] (names of tools called)
              - confidence: float (max retrieval confidence)
              - conversation: list (full message history)
        """
        self.tools_used = []
        self.conversation_history = []

        # System prompt
        system = SYSTEM_PROMPT

        # Initial user message
        messages = [{"role": "user", "content": user_message}]
        self.conversation_history.append({"role": "user", "content": user_message})

        tool_rounds = 0
        final_response = None

        while tool_rounds < self.max_tool_rounds:
            try:
                response = self.client.messages.create(
                    model=self.model,
                    system=system,
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                    max_tokens=4096,
                )
            except Exception as e:
                logger.error(f"Anthropic API call failed: {e}")
                error_msg = f"I apologize, but I encountered an error processing your request. Please try again or contact our support team directly. Error: {str(e)}"
                return {
                    "response": error_msg,
                    "tools_used": self.tools_used,
                    "confidence": 0.0,
                    "conversation": self.conversation_history,
                    "error": str(e),
                }

            # Process response content blocks
            assistant_content = []
            tool_calls_this_round = []

            for block in response.content:
                if block.type == "text":
                    assistant_content.append({"type": "text", "text": block.text})
                elif block.type == "tool_use":
                    tool_calls_this_round.append(block)
                    assistant_content.append({
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    })

            if not tool_calls_this_round:
                # No tool calls → final response
                text_parts = [
                    b.text for b in response.content if b.type == "text"
                ]
                final_response = " ".join(text_parts)
                messages.append({"role": "assistant", "content": assistant_content})
                self.conversation_history.append({
                    "role": "assistant",
                    "content": assistant_content,
                })
                break

            # Append assistant message with tool calls
            messages.append({"role": "assistant", "content": assistant_content})
            self.conversation_history.append({
                "role": "assistant",
                "content": assistant_content,
            })

            # Execute each tool call
            tool_results = []
            for tc in tool_calls_this_round:
                tool_name = tc.name
                tool_input = tc.input
                self.tools_used.append(tool_name)

                if tool_name in TOOL_REGISTRY:
                    try:
                        result = TOOL_REGISTRY[tool_name](**tool_input)
                        result_content = json.dumps(result, default=str)
                    except Exception as e:
                        logger.error(f"Tool {tool_name} execution failed: {e}")
                        result_content = json.dumps({
                            "success": False,
                            "error": str(e),
                        })
                else:
                    result_content = json.dumps({
                        "success": False,
                        "error": f"Unknown tool: {tool_name}",
                    })

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tc.id,
                    "content": result_content,
                })

            # Append tool results
            messages.append({"role": "user", "content": tool_results})
            self.conversation_history.append({
                "role": "user",
                "content": tool_results,
            })
            tool_rounds += 1

        if final_response is None:
            final_response = "I apologize, but I was unable to complete the processing of your request. Please try rephrasing your question or contact our support team directly."

        # Compute confidence from the last retrieval_tool usage
        confidence = 0.0
        for tc in self.conversation_history:
            if isinstance(tc, dict) and tc.get("role") == "user":
                content = tc.get("content", [])
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "tool_result":
                            try:
                                data = json.loads(item.get("content", "{}"))
                                if data.get("success") and "results" in data:
                                    conf = compute_confidence(data)
                                    if conf > confidence:
                                        confidence = conf
                            except (json.JSONDecodeError, TypeError):
                                pass

        return {
            "response": final_response,
            "tools_used": self.tools_used,
            "confidence": confidence,
            "conversation": self.conversation_history,
        }


# ---------------------------------------------------------------------------
# Simple interactive loop for testing
# ---------------------------------------------------------------------------

def main():
    """Run an interactive test session with the agent."""
    agent = CustomerSupportAgent()
    print(f"Customer Support Agent (model: {agent.model})")
    print("Type 'quit' to exit.")
    print("-" * 50)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not user_input:
            continue

        result = agent.process_message(user_input)
        print(f"\nAgent: {result['response']}")
        if result["tools_used"]:
            print(f"[Tools used: {', '.join(result['tools_used'])}]")
        print(f"[Confidence: {result['confidence']:.4f}]")


if __name__ == "__main__":
    main()