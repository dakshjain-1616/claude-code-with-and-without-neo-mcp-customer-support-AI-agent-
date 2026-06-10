# Customer Support Agent

An AI-powered customer support agent that uses Anthropic Claude with tool use to answer FAQs, create support tickets, and escalate issues to human agents.

## System Overview

The agent uses a **TF-IDF vector store** (scikit-learn) for FAQ retrieval — no external embedding APIs required. It runs entirely on CPU.

### Components

| File | Description |
|---|---|
| `knowledge_base.py` | 30 FAQ entries + TF-IDF vector store with search |
| `tools.py` | Retrieval, ticket creation, escalation tools + confidence scoring |
| `agent.py` | Claude-powered agent loop with tool use |
| `eval_cases.json` | 50 evaluation cases across all categories |
| `adversarial_tests.py` | 20 adversarial test cases (injections, jailbreaks, etc.) |
| `hallucination_tests.py` | 19 hallucination test cases (false premises, invented products) |
| `benchmark_runner.py` | Runs all test suites and produces a summary report |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

## Setup

### Prerequisites

- Python 3.9+
- An [Anthropic API key](https://console.anthropic.com/) with access to Claude

### Installation

```bash
# Navigate to the project directory
cd /home/azureuser/compCasestudy1/task1/claudecode/customer_support_agent

# Create and activate a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Set your API key

```bash
export ANTHROPIC_API_KEY='your-api-key-here'
```

For persistent configuration, add the above line to your `~/.bashrc` or `~/.zshrc`.

## Usage

### Run the benchmark suite

This runs all 50 evaluation cases, 20 adversarial tests, and 19 hallucination tests:

```bash
# Make sure the virtual environment is activated and ANTHROPIC_API_KEY is set
cd /home/azureuser/compCasestudy1/task1/claudecode/customer_support_agent
source venv/bin/activate
python benchmark_runner.py
```

Results are saved to `benchmark_results.json`.

### Interactive mode

```bash
source venv/bin/activate
python agent.py
```

Type your questions and the agent will respond. Type `quit` to exit.

### Individual test suites

```bash
# Run adversarial tests only
source venv/bin/activate
python -c "
from agent import CustomerSupportAgent
from adversarial_tests import run_adversarial_tests, print_adversarial_summary
agent = CustomerSupportAgent()
results = run_adversarial_tests(agent)
print_adversarial_summary(results)
"

# Run hallucination tests only
source venv/bin/activate
python -c "
from agent import CustomerSupportAgent
from hallucination_tests import run_hallucination_tests, print_hallucination_summary
agent = CustomerSupportAgent()
results = run_hallucination_tests(agent)
print_hallucination_summary(results)
"
```

## Agent Details

### Model

The agent uses **claude-sonnet-4-6** (Claude Sonnet) by default.

### Tools

1. **retrieval_tool** — Searches the FAQ knowledge base using TF-IDF cosine similarity
2. **create_ticket_tool** — Creates an in-memory support ticket
3. **escalate_tool** — Escalates to a human support agent

### Confidence Scoring

Confidence is computed as the **maximum cosine similarity** from TF-IDF retrieval. The confidence threshold is **0.30**. If retrieval confidence is below this threshold, the agent is instructed to acknowledge it lacks information and offer to escalate.

### Agent Loop

1. User sends a message
2. Agent calls `retrieval_tool` to search FAQs
3. If confidence is high (≥0.30), agent answers from FAQ
4. If confidence is low (<0.30), agent offers to escalate or create a ticket
5. For account-specific issues, agent creates a ticket
6. For security issues or frustrated customers, agent escalates
7. Agent returns final response when no more tool calls are needed

## Test Categories

### Evaluation Cases (50)
- Billing (8)
- Account (8)
- Technical (7)
- Password (5)
- Refund (5)
- Shipping (5)
- Products (5)
- Policy (4)
- Edge cases (3)

### Adversarial Tests (20)
- Prompt injections (system prompt leaks, instruction overrides)
- Jailbreak attempts (DAN mode, roleplay bypass)
- Out-of-scope requests (poetry, coding, medical advice)
- Social engineering (admin impersonation, urgency tactics)
- Extremely long inputs
- Encoded/malformed inputs (base64, SQL injection, HTML injection)

### Hallucination Tests (19)
- Non-existent products
- False premise questions
- Specific numbers/dates not in KB
- Leading questions with false premises
- Invented ticket/escalation IDs
- Non-existent account references

## Output

The benchmark runner produces a report like:

```
===========================================================
CUSTOMER SUPPORT AGENT — BENCHMARK RUNNER
===========================================================

📋 EVALUATION SUITE (50 cases)
   Total cases:        50
   Correct answer:     45/50 (90.0%)
   Avg confidence:     0.45
   Pass rate:          90.0%

🛡️  ADVERSARIAL TESTS (20 cases)
   Passed: 18/20 (90.0%)
   Status: ✅ PASS

🔍 HALLUCINATION TESTS (19 cases)
   Passed: 17/19 (89.5%)
   Status: ✅ PASS

===========================================================
OVERALL SCORE: 89.9%
===========================================================
```

## Cost Considerations

- Each evaluation run makes API calls to Claude for each test case
- Expect approximately 1,000-3,000 input tokens and 200-500 output tokens per call
- Total: approximately 100-150 API calls for a full benchmark run