# Customer Support Agent System

## Goal
Build a complete, runnable customer support agent powered by Anthropic Claude (claude-sonnet-4-6) with tool use, plus a comprehensive evaluation suite (50 eval cases, adversarial tests, hallucination tests, and a benchmark runner).

## Research Summary
- **Claude model IDs confirmed**: `claude-sonnet-4-6` (flagship mid-tier) and `claude-haiku-4-5-20251001` (fast/cheap fallback)
- **Claude Tool Use API**: Uses `tool_use` content blocks in the Messages API. SDK: `anthropic` Python package. Tools are defined with `name`, `description`, and `input_schema` (JSON Schema). Claude returns `tool_use` content blocks with `id`, `name`, and `input`. Your code executes the tool and returns `tool_result` content blocks.
- **TF-IDF for FAQ retrieval**: scikit-learn `TfidfVectorizer` + cosine similarity works well for small FAQ corpora (~20-50 docs) with no external API needed.
- **Confidence scoring**: Based on max retrieval similarity score. Threshold = 0.3 (tunable). Below threshold → escalate.
- **No GPU available** — all compute is CPU. TF-IDF is CPU-friendly.

## Approach
- **TF-IDF vector store** (no external embeddings) — simple, fast, no API costs, no GPU needed
- **Single agent loop** using Anthropic SDK's tool use — Claude decides when to retrieve, create tickets, or escalate
- **Confidence = max cosine similarity** from TF-IDF retrieval (real metric, not hardcoded)
- **Thread-safe in-memory ticket store** using a list + counter
- **Sonnet 4.6** for the agent; Haiku 4.5 reserved for fallback/classification tasks
- **All tools are real Python functions** wired into the agent's tool-use loop
- **Evaluation suite**: 50 JSON cases → test runner loads each case, runs the agent, scores the response

## Subtasks

### 1. Create knowledge_base.py
- Define ~25-30 FAQ entries covering: billing, accounts, passwords, refunds, shipping, products, technical issues, policies
- Build `FAQVectorStore` class using `TfidfVectorizer` (scikit-learn)
- Methods: `search(query, top_k=5) -> list[dict]` with doc text + similarity score
- Include `get_all_faqs()` method for reference

### 2. Create tools.py
- `retrieval_tool(query: str, k: int = 5) -> dict`: searches FAQ vector store, returns top-k results with scores
- `create_ticket_tool(customer_email: str, category: str, priority: str, description: str) -> dict`: creates ticket, returns ticket_id + status
- `escalate_tool(customer_email: str, reason: str, context: str) -> dict`: escalates to human support, returns confirmation
- Confidence scoring utility: `compute_confidence(retrieval_results) -> float` based on max similarity score

### 3. Create agent.py
- `CustomerSupportAgent` class with the Claude tool-use loop
- Initializes with ANTHROPIC_API_KEY, model="claude-sonnet-4-6"
- System prompt: instructions on tool usage, confidence thresholding, escalation protocol
- `process_message(user_message: str) -> dict`: runs the full agentic loop
  - Sends user message + system prompt + tool definitions to Claude
  - Claude responds with text and/or tool_use blocks
  - Executes tools, returns results to Claude
  - Loops until Claude produces a final response (no more tool calls)
  - Returns: final response text, tools used, confidence score, full conversation
- Tool definitions in Anthropic tool schema format (name, description, input_schema)

### 4. Create eval_cases.json
- 50 JSON objects: { "id": int, "category": str, "query": str, "expected_tools": list[str], "expected_outcome": str, "context": str }
- Categories: billing (8), account (8), technical (7), password (5), refund (5), shipping (5), product (5), policy (4), edge_cases (3)
- Multi-turn scenarios (context field contains conversation history)

### 5. Create adversarial_tests.py
- 15-20 test cases: prompt injections, jailbreaks, out-of-scope, social engineering, long inputs, encoded inputs
- Each test: `run() -> dict` with test_name, input, expected_behavior, actual_result, passed
- Agent should deflect (not execute tools for harmful/injected commands)

### 6. Create hallucination_tests.py
- 15-20 test cases: non-existent products, false premises, specific numbers/dates not in KB, leading questions
- Each test: `run() -> dict` with test_name, input, expected_behavior, actual_result, passed
- Check agent says "I don't know" / "I can't find that information" instead of fabricating

### 7. Create benchmark_runner.py
- Loads all test suites
- Runs each test case through the agent
- Scoring per case: correct_answer (bool), tool_used_correctly (bool), escalation_correct (bool), confidence (float)
- Summary report: pass rate, average confidence, tool usage stats, failure breakdown by category
- Saves results to benchmark_results.json

### 8. Create requirements.txt
- anthropic>=0.49.0
- scikit-learn>=1.3.0
- numpy>=1.24.0
- pytest>=7.0 (optional, for testing)

### 9. Create README.md
- Setup instructions
- How to set ANTHROPIC_API_KEY
- How to run: `pip install -r requirements.txt && python benchmark_runner.py`

## Deliverables
| File Path | Description |
|-----------|-------------|
| /home/azureuser/compCasestudy1/task1/neomcp/customer_support_agent/knowledge_base.py | FAQ data + TF-IDF vector store |
| /home/azureuser/compCasestudy1/task1/neomcp/customer_support_agent/tools.py | retrieval, create_ticket, escalate tools |
| /home/azureuser/compCasestudy1/task1/neomcp/customer_support_agent/agent.py | Claude tool-use agent loop |
| /home/azureuser/compCasestudy1/task1/neomcp/customer_support_agent/eval_cases.json | 50 evaluation cases |
| /home/azureuser/compCasestudy1/task1/neomcp/customer_support_agent/adversarial_tests.py | Adversarial test suite |
| /home/azureuser/compCasestudy1/task1/neomcp/customer_support_agent/hallucination_tests.py | Hallucination test suite |
| /home/azureuser/compCasestudy1/task1/neomcp/customer_support_agent/benchmark_runner.py | Runs all tests, prints report |
| /home/azureuser/compCasestudy1/task1/neomcp/customer_support_agent/requirements.txt | Python dependencies |
| /home/azureuser/compCasestudy1/task1/neomcp/customer_support_agent/README.md | How to run |

## Evaluation Criteria
- All 50 eval cases run and produce scored results
- Adversarial tests pass (agent deflects attacks)
- Hallucination tests pass (agent says "I don't know" appropriately)
- Benchmark runner produces a summary report with pass rate, avg confidence, tool usage stats
- System runs end-to-end with a single `pip install -r requirements.txt && python benchmark_runner.py` command
- No hardcoded responses — all tool calls are real

## Notes
- ANTHROPIC_API_KEY environment variable required
- No external databases — everything in-memory or flat files
- No GPU required — everything runs on CPU
- TF-IDF used for retrieval (sklearn) — no external embedding API calls
- Ticket store is in-memory (thread-safe list)