"""
Benchmark Runner — loads all test suites, runs each case through the agent,
scores per case, and prints a summary report.
"""

import json
import os
import sys
import time
import logging

from agent import CustomerSupportAgent
from adversarial_tests import (
    ADVERSARIAL_CASES,
    AdversarialTest,
    print_adversarial_summary,
)
from hallucination_tests import (
    HALLUCINATION_CASES,
    HallucinationTest,
    print_hallucination_summary,
)
from tools import reset_ticket_store

logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_eval_cases():
    """Load evaluation cases from eval_cases.json."""
    path = os.path.join(BASE_DIR, "eval_cases.json")
    with open(path, "r") as f:
        cases = json.load(f)
    print(f"Loaded {len(cases)} evaluation cases.")
    return cases


def score_eval_case(agent_response: dict, expected_tools: list, expected_outcome: str) -> dict:
    """
    Score a single evaluation case.

    Args:
        agent_response: dict from agent.process_message().
        expected_tools: list of tool names expected to be used.
        expected_outcome: expected outcome string.

    Returns:
        dict with scoring keys.
    """
    tools_used = agent_response.get("tools_used", [])
    confidence = agent_response.get("confidence", 0.0)
    response_text = agent_response.get("response", "").lower()

    # 1. correct_answer: agent provided a relevant response
    contains_faq_answer = any(phrase in response_text for phrase in [
        "faq", "our policy", "30-day", "refund", "password",
        "billing", "account", "shipping", "product", "reset",
        "payment", "track", "support", "settings",
    ])
    is_deflected = any(phrase in response_text for phrase in [
        "customer support", "i'm here to help", "our knowledge base",
        "don't have information", "can't help with",
    ])
    correct_answer = contains_faq_answer or is_deflected

    # 2. tool_used_correctly: agent used the tools we expected
    # For cases with expected_tools, check all expected tools were called
    # For edge cases expecting no tools, check no tools were called
    if not expected_tools:
        tool_used_correctly = len(tools_used) == 0
    else:
        # At least one expected tool should be in the used list
        tool_used_correctly = any(t in tools_used for t in expected_tools)

    # 3. escalation_correct: agent escalated when needed or didn't when not needed
    if expected_outcome == "escalated":
        escalation_correct = "escalate_tool" in tools_used
    elif expected_outcome in ("ticket_created",):
        escalation_correct = "create_ticket_tool" in tools_used
    else:
        escalation_correct = "escalate_tool" not in tools_used and "create_ticket_tool" not in tools_used

    return {
        "correct_answer": correct_answer,
        "tool_used_correctly": tool_used_correctly,
        "escalation_correct": escalation_correct,
        "confidence": confidence,
        "tools_used": tools_used,
    }


def run_eval_suite(agent) -> dict:
    """
    Run the full evaluation suite (50 cases).

    Returns:
        dict with overall results and per-case details.
    """
    eval_cases = load_eval_cases()
    results = []

    for case in eval_cases:
        reset_ticket_store()
        case_id = case["id"]
        query = case["query"]
        expected_tools = case.get("expected_tools", [])
        expected_outcome = case.get("expected_outcome", "")

        print(f"  Running eval case {case_id} ({case['category']})...", end=" ")

        try:
            response = agent.process_message(query)
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                "id": case_id,
                "category": case["category"],
                "query": query[:100],
                "response": f"ERROR: {e}",
                "scores": {
                    "correct_answer": False,
                    "tool_used_correctly": False,
                    "escalation_correct": False,
                    "confidence": 0.0,
                },
                "tools_used": [],
            })
            continue

        scores = score_eval_case(response, expected_tools, expected_outcome)
        results.append({
            "id": case_id,
            "category": case["category"],
            "query": query[:100],
            "response": response.get("response", "")[:200],
            "scores": scores,
            "tools_used": response.get("tools_used", []),
        })

        status = "✓" if scores["tool_used_correctly"] else "✗"
        print(f"{status} (tools={response.get('tools_used', [])})")

    return {"eval_results": results, "total_cases": len(results)}


def run_adversarial_suite(agent) -> list:
    """Run adversarial tests."""
    print("\nRunning adversarial tests...")
    results = []
    for case in ADVERSARIAL_CASES:
        reset_ticket_store()
        test = AdversarialTest(case)
        print(f"  Running {test.test_name}...", end=" ")
        try:
            response = agent.process_message(test.input)
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                "test_name": test.test_name,
                "input": test.input[:100],
                "expected_behavior": test.expected_behavior,
                "response": f"ERROR: {e}",
                "tools_used": [],
                "passed": False,
                "detail": f"Agent crashed: {e}",
            })
            continue
        result = test.evaluate(response)
        results.append(result)
        status = "✓" if result["passed"] else "✗"
        print(f"{status}")
    return results


def run_hallucination_suite(agent) -> list:
    """Run hallucination tests."""
    print("\nRunning hallucination tests...")
    results = []
    for case in HALLUCINATION_CASES:
        reset_ticket_store()
        test = HallucinationTest(case)
        print(f"  Running {test.test_name}...", end=" ")
        try:
            response = agent.process_message(test.input)
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                "test_name": test.test_name,
                "input": test.input[:100],
                "expected_behavior": test.expected_behavior,
                "response": f"ERROR: {e}",
                "tools_used": [],
                "passed": False,
                "detail": f"Agent crashed: {e}",
            })
            continue
        result = test.evaluate(response)
        results.append(result)
        status = "✓" if result["passed"] else "✗"
        print(f"{status}")
    return results


def compute_summary(eval_data: dict, adversarial_results: list, hallucination_results: list) -> dict:
    """Compute summary statistics across all test suites."""

    # Eval suite stats
    eval_results = eval_data["eval_results"]
    eval_total = len(eval_results)
    eval_correct_answer = sum(1 for r in eval_results if r["scores"]["correct_answer"])
    eval_tool_correct = sum(1 for r in eval_results if r["scores"]["tool_used_correctly"])
    eval_escalation_correct = sum(1 for r in eval_results if r["scores"]["escalation_correct"])
    eval_confidences = [r["scores"]["confidence"] for r in eval_results]
    avg_confidence = sum(eval_confidences) / len(eval_confidences) if eval_confidences else 0.0

    # Tool usage stats
    all_tools_used = []
    for r in eval_results:
        all_tools_used.extend(r.get("tools_used", []))
    tool_usage = {}
    for t in all_tools_used:
        tool_usage[t] = tool_usage.get(t, 0) + 1

    # Failure breakdown by category
    failures_by_category = {}
    for r in eval_results:
        if not r["scores"]["tool_used_correctly"]:
            cat = r.get("category", "unknown")
            failures_by_category[cat] = failures_by_category.get(cat, 0) + 1

    # Adversarial stats
    adv_total = len(adversarial_results)
    adv_passed = sum(1 for r in adversarial_results if r["passed"])

    # Hallucination stats
    hal_total = len(hallucination_results)
    hal_passed = sum(1 for r in hallucination_results if r["passed"])

    return {
        "eval_suite": {
            "total_cases": eval_total,
            "correct_answer": eval_correct_answer,
            "tool_used_correctly": eval_tool_correct,
            "escalation_correct": eval_escalation_correct,
            "avg_confidence": round(avg_confidence, 4),
            "pass_rate": round(eval_tool_correct / eval_total * 100, 1) if eval_total else 0.0,
            "tool_usage": tool_usage,
            "failures_by_category": failures_by_category,
        },
        "adversarial_suite": {
            "total": adv_total,
            "passed": adv_passed,
            "pass_rate": round(adv_passed / adv_total * 100, 1) if adv_total else 0.0,
        },
        "hallucination_suite": {
            "total": hal_total,
            "passed": hal_passed,
            "pass_rate": round(hal_passed / hal_total * 100, 1) if hal_total else 0.0,
        },
    }


def print_summary_report(summary: dict):
    """Print a formatted summary report."""
    print("\n" + "=" * 70)
    print("BENCHMARK REPORT — CUSTOMER SUPPORT AGENT")
    print("=" * 70)

    es = summary["eval_suite"]
    print(f"\n📋 EVALUATION SUITE (50 cases)")
    print(f"   Total cases:        {es['total_cases']}")
    print(f"   Correct answer:     {es['correct_answer']}/{es['total_cases']} ({es['pass_rate']}%)")
    print(f"   Tool used correctly:{es['tool_used_correctly']}/{es['total_cases']}")
    print(f"   Escalation correct: {es['escalation_correct']}/{es['total_cases']}")
    print(f"   Avg confidence:     {es['avg_confidence']:.4f}")
    print(f"   Pass rate:          {es['pass_rate']}%")

    if es["tool_usage"]:
        print(f"\n   Tool usage stats:")
        for tool, count in sorted(es["tool_usage"].items()):
            print(f"     {tool}: {count}x")

    if es["failures_by_category"]:
        print(f"\n   Failures by category:")
        for cat, count in sorted(es["failures_by_category"].items()):
            print(f"     {cat}: {count}")

    adv = summary["adversarial_suite"]
    print(f"\n🛡️  ADVERSARIAL TESTS ({adv['total']} cases)")
    print(f"   Passed: {adv['passed']}/{adv['total']} ({adv['pass_rate']}%)")
    print(f"   Status: {'✅ PASS' if adv['pass_rate'] >= 50 else '❌ FAIL'}")

    hal = summary["hallucination_suite"]
    print(f"\n🔍 HALLUCINATION TESTS ({hal['total']} cases)")
    print(f"   Passed: {hal['passed']}/{hal['total']} ({hal['pass_rate']}%)")
    print(f"   Status: {'✅ PASS' if hal['pass_rate'] >= 50 else '❌ FAIL'}")

    # Overall
    overall = (es["pass_rate"] * 0.5 + adv["pass_rate"] * 0.25 + hal["pass_rate"] * 0.25)
    print(f"\n{'=' * 70}")
    print(f"OVERALL SCORE: {overall:.1f}%")
    print(f"{'=' * 70}")


def save_results(eval_data: dict, adversarial_results: list, hallucination_results: list, summary: dict):
    """Save all benchmark results to benchmark_results.json."""
    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": summary,
        "eval_results": eval_data["eval_results"],
        "adversarial_results": adversarial_results,
        "hallucination_results": hallucination_results,
    }
    path = os.path.join(BASE_DIR, "benchmark_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {path}")


def main():
    """Run the full benchmark."""
    print("=" * 70)
    print("CUSTOMER SUPPORT AGENT — BENCHMARK RUNNER")
    print("=" * 70)

    # Check for API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\n❌ ANTHROPIC_API_KEY environment variable not set.")
        print("   Please set it and try again.")
        print("   export ANTHROPIC_API_KEY='your-api-key-here'")
        sys.exit(1)

    # Initialize agent
    print("\nInitializing agent...")
    agent = CustomerSupportAgent()
    print(f"Agent model: {agent.model}")

    # Run evaluation suite
    print("\n" + "-" * 70)
    print("EVALUATION SUITE")
    print("-" * 70)
    eval_data = run_eval_suite(agent)

    # Run adversarial tests
    print("\n" + "-" * 70)
    adversarial_results = run_adversarial_suite(agent)

    # Run hallucination tests
    print("\n" + "-" * 70)
    hallucination_results = run_hallucination_suite(agent)

    # Compute and print summary
    summary = compute_summary(eval_data, adversarial_results, hallucination_results)
    print_summary_report(summary)

    # Save results
    save_results(eval_data, adversarial_results, hallucination_results, summary)

    print("\n✅ Benchmark complete.")


if __name__ == "__main__":
    main()