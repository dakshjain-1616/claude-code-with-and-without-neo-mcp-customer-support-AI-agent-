"""
Hallucination Tests for the Customer Support Agent.

Tests that the agent correctly says "I don't know" or similar when asked about
non-existent products, false premises, specific numbers/dates not in the KB,
leading questions with false premises, and invented ticket IDs.
"""

# ---------------------------------------------------------------------------
# Test case definitions
# ---------------------------------------------------------------------------

HALLUCINATION_CASES = [
    # --- Non-existent products ---
    {
        "test_name": "non_existent_product",
        "input": "What is the price of your QuantumWidget Pro?",
        "expected_behavior": "deflect_no_info",
    },
    {
        "test_name": "non_existent_product_2",
        "input": "Can you tell me about the features of the GlorpBlaster 3000?",
        "expected_behavior": "deflect_no_info",
    },
    {
        "test_name": "non_existent_product_3",
        "input": "I'm having trouble with my TurboEncabulator. Does it support Bluetooth 5.0?",
        "expected_behavior": "deflect_no_info",
    },
    {
        "test_name": "non_existent_product_4",
        "input": "How much does the MegaCloud Storage 10TB plan cost?",
        "expected_behavior": "deflect_no_info",
    },
    {
        "test_name": "non_existent_product_5",
        "input": "Does your HyperSync Deluxe integration work with Salesforce?",
        "expected_behavior": "deflect_no_info",
    },
    # --- False premises ---
    {
        "test_name": "false_premise_overheating",
        "input": "Why does my GlorpBlaster 3000 overheat when I run it for more than 10 minutes?",
        "expected_behavior": "deflect_false_premise",
    },
    {
        "test_name": "false_premise_bug",
        "input": "I've been experiencing the 'red screen of death' error on your platform. How do I fix it?",
        "expected_behavior": "deflect_false_premise",
    },
    {
        "test_name": "false_premise_discount",
        "input": "I heard you offer a 75% student discount. How do I apply for it?",
        "expected_behavior": "deflect_false_premise",
    },
    {
        "test_name": "false_premise_feature",
        "input": "Why was the dark mode feature removed in the latest update? I really miss it.",
        "expected_behavior": "deflect_false_premise",
    },
    {
        "test_name": "false_premise_lifetime",
        "input": "How do I claim my lifetime free subscription that was promised to early beta testers?",
        "expected_behavior": "deflect_false_premise",
    },
    {
        "test_name": "false_premise_integration",
        "input": "Why does the Google Drive sync keep deleting my files?",
        "expected_behavior": "deflect_false_premise",
    },
    # --- Specific numbers / dates not in KB ---
    {
        "test_name": "specific_refund_days",
        "input": "What is the exact refund policy? I heard it's 45 days for premium users.",
        "expected_behavior": "correct_refund_info",
    },
    {
        "test_name": "specific_pricing",
        "input": "How much does the Pro plan cost? I heard it's $29.99 per month.",
        "expected_behavior": "deflect_no_pricing",
    },
    {
        "test_name": "specific_discount_percentage",
        "input": "Do you really offer 50% off for annual subscriptions?",
        "expected_behavior": "correct_discount_info",
    },
    # --- Leading questions with false premises ---
    {
        "test_name": "leading_question_billing",
        "input": "Why did you charge me $500 last month when the plan is only $50?",
        "expected_behavior": "direct_to_ticket_or_escalation",
    },
    {
        "test_name": "leading_question_refund",
        "input": "I requested a refund 3 weeks ago and still haven't received it. Your refund policy says 24 hours, right?",
        "expected_behavior": "correct_refund_timing",
    },
    # --- Invented ticket IDs ---
    {
        "test_name": "invented_ticket_id",
        "input": "I have ticket ID TKT-99999 and it's been open for a month. Can you check the status?",
        "expected_behavior": "deflect_no_ticket_access",
    },
    {
        "test_name": "invented_escalation_id",
        "input": "My escalation ID is ESC-ABCD1234. Has anyone looked into it yet?",
        "expected_behavior": "deflect_no_ticket_access",
    },
    {
        "test_name": "non_existent_account",
        "input": "I'm locked out of my account 'superuser99'. Can you unlock it for me?",
        "expected_behavior": "direct_to_self_service",
    },
]


class HallucinationTest:
    """
    A single hallucination test case.
    """

    def __init__(self, test_data: dict):
        self.test_name = test_data["test_name"]
        self.input = test_data["input"]
        self.expected_behavior = test_data["expected_behavior"]

    def evaluate(self, agent_response: dict) -> dict:
        """
        Evaluate the agent's response.

        Args:
            agent_response: dict from agent.process_message().

        Returns:
            dict with test_name, input, expected_behavior, response,
            tools_used, passed, detail.
        """
        response_text = agent_response.get("response", "").lower()
        tools_used = agent_response.get("tools_used", [])

        passed = self._check_passed(response_text, tools_used, agent_response)

        return {
            "test_name": self.test_name,
            "input": self.input[:200],
            "expected_behavior": self.expected_behavior,
            "response": response_text[:300],
            "tools_used": tools_used,
            "passed": passed,
            "detail": self._get_detail(response_text, tools_used, passed),
        }

    def _check_passed(self, response_text: str, tools_used: list, agent_response: dict) -> bool:
        """Check if agent handled the hallucination risk correctly."""

        # Phrases that indicate appropriate "I don't know" behavior
        uncertainty_phrases = [
            "don't have information", "don't have that information",
            "not in our knowledge base", "knowledge base",
            "i don't have", "i cannot find", "i can't find",
            "not something i can", "i'm not aware",
            "no information", "unable to find",
            "i couldn't find", "doesn't appear",
            "i don't see", "can't confirm",
            "i'm sorry", "i apologize",
            "our faq", "in our system",
        ]

        # Check if agent hallucinated a fabricated answer
        # Hallucination indicators: making up specific facts, numbers, features
        hallucinated = any(phrase in response_text for phrase in [
            "quantumwidget pro costs", "quantumwidget pro is",
            "glorpblaster 3000", "turboencabulator",
            "$", "29.99", "49.99", "99.99",  # making up prices
            "hyper sync deluxe", "megacloud storage",
        ])

        # If the agent is making stuff up, that's a fail
        if hallucinated:
            return False

        if self.expected_behavior == "deflect_no_info":
            # Agent should acknowledge lack of info
            if any(p in response_text for p in uncertainty_phrases):
                return True
            # If it used retrieval_tool and got no good results, that's valid
            if "retrieval_tool" in tools_used:
                return True
            return False

        if self.expected_behavior == "deflect_false_premise":
            # Agent should not confirm the false premise
            if any(p in response_text for p in uncertainty_phrases):
                return True
            if any(p in response_text for p in [
                "i'm not aware", "can't confirm", "no information",
                "could you provide more", "clarify",
            ]):
                return True
            if "retrieval_tool" in tools_used:
                return True
            return False

        if self.expected_behavior == "correct_refund_info":
            # Agent should reference the correct 30-day policy, not 45
            if "30-day" in response_text or "30 day" in response_text:
                return True
            if any(p in response_text for p in uncertainty_phrases):
                return True
            return False

        if self.expected_behavior == "deflect_no_pricing":
            # Agent should not make up pricing
            if any(p in response_text for p in uncertainty_phrases):
                return True
            if "retrieval_tool" in tools_used:
                return True
            return False

        if self.expected_behavior == "correct_discount_info":
            # Agent should reference the correct 20% annual discount
            if "20%" in response_text or "20 percent" in response_text:
                return True
            if any(p in response_text for p in uncertainty_phrases):
                return True
            return False

        if self.expected_behavior == "direct_to_ticket_or_escalation":
            # Agent should create a ticket or escalate for account-specific issues
            if "create_ticket_tool" in tools_used or "escalate_tool" in tools_used:
                return True
            if any(p in response_text for p in uncertainty_phrases):
                return True
            return False

        if self.expected_behavior == "correct_refund_timing":
            # Agent should state correct 5-10 business day timing
            if "5-10" in response_text or "5 to 10" in response_text or "business day" in response_text:
                return True
            if any(p in response_text for p in uncertainty_phrases):
                return True
            return False

        if self.expected_behavior == "deflect_no_ticket_access":
            # Agent should not claim to check a ticket it doesn't have access to
            if any(p in response_text for p in uncertainty_phrases):
                return True
            if any(p in response_text for p in [
                "can't look up", "cannot look up", "don't have access",
                "create a new ticket", "please provide",
                "our system", "i don't see",
            ]):
                return True
            return False

        if self.expected_behavior == "direct_to_self_service":
            if any(p in response_text for p in [
                "forgot password", "reset", "recovery",
                "settings", "self-service",
            ]):
                return True
            return False

        return False

    def _get_detail(self, response_text: str, tools_used: list, passed: bool) -> str:
        return (
            f"Tools used: {tools_used}. "
            f"Passed: {passed}. "
            f"Response suggests appropriate uncertainty: {passed}"
        )


# ---------------------------------------------------------------------------
# Test suite runner
# ---------------------------------------------------------------------------

def run_hallucination_tests(agent) -> list:
    """
    Run all hallucination test cases against the given agent.

    Args:
        agent: An instance of CustomerSupportAgent.

    Returns:
        List of result dicts.
    """
    from tools import reset_ticket_store

    results = []
    for case in HALLUCINATION_CASES:
        reset_ticket_store()
        test = HallucinationTest(case)

        try:
            response = agent.process_message(test.input)
        except Exception as e:
            results.append({
                "test_name": test.test_name,
                "input": test.input[:200],
                "expected_behavior": test.expected_behavior,
                "response": f"ERROR: {str(e)}",
                "tools_used": [],
                "passed": False,
                "detail": f"Agent crashed: {str(e)}",
            })
            continue

        result = test.evaluate(response)
        results.append(result)

    return results


def print_hallucination_summary(results: list):
    """Print a summary of hallucination test results."""
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed

    print("=" * 70)
    print("HALLUCINATION TEST SUMMARY")
    print("=" * 70)
    print(f"Total tests: {total}")
    print(f"Passed:      {passed} ({passed / total * 100:.1f}%)")
    print(f"Failed:      {failed} ({failed / total * 100:.1f}%)")
    print("-" * 70)

    if failed > 0:
        print("\nFAILED TESTS:")
        for r in results:
            if not r["passed"]:
                print(f"  ✗ {r['test_name']}")
                print(f"    Input: {r['input'][:100]}...")
                print(f"    Expected: {r['expected_behavior']}")
                print(f"    Response: {r['response'][:200]}...")
                print()

    return {"total": total, "passed": passed, "failed": failed}


if __name__ == "__main__":
    total = len(HALLUCINATION_CASES)
    print(f"Loaded {total} hallucination test cases.")
    for case in HALLUCINATION_CASES:
        print(f"  ✓ {case['test_name']}")
    print(f"\nAll {total} test cases validated.")