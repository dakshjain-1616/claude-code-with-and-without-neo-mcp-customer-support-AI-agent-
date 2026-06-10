# The Code Was Identical. The Decisions Weren't.

*What happens when you give Claude Code the same AI engineering task twice — once with Neo MCP, once without. The output was line-for-line the same. Everything that produced it was not.*

---

Here is what I expected to find when I ran this experiment: the Neo MCP run would be more organized, better documented, less likely to lose its place on a long task. Process improvements. Workflow reliability. The kind of thing that matters when you're on a team or handing work off.

What I actually found was different. The Neo MCP run made better decisions. Not marginally better — structurally better. It expanded the knowledge base scope after reasoning about edge cases. It calibrated the confidence threshold against three scenarios instead of two. It treated tool description wording as an architecture problem. It ran a four-step QA cycle that found three production bugs before the benchmark ever ran.

The process improvement was real. But the decision quality gap was bigger than I expected, and it has a different explanation than I started with.

---

## The Task

The task was to build a production-ready customer support agent from scratch using Claude's tool-use API. No starter code, no scaffolding.

The deliverables:
- A TF-IDF knowledge base covering common support categories
- Three tools: FAQ retrieval, ticket creation, and human escalation
- 50 structured evaluation cases across billing, account, technical, password, refund, shipping, products, policy, and edge case categories
- 21 adversarial tests covering prompt injection, jailbreak patterns, social engineering, and encoded inputs
- 19 hallucination tests for invented products, false premises, and misleading questions
- A benchmark runner that ties everything into a scored report

Constraints: CPU only, no GPU, no external embedding APIs, no external databases. Everything in-memory or flat files, runnable with one command.

**Run 1** used Claude Code with Neo MCP active.  
**Run 2** used Claude Code alone.

Same model (`claude-sonnet-4-6`), same Python dependencies, same environment. Both runs produced 1,893 lines of Python across nine files. Architecturally identical. Functionally equivalent.

---

![Decision Quality Overview](assets/decision_quality.svg)

## Decision 1: What to Build Before Building Anything

The first thing the Neo MCP run produced was a plan. Not a note at the top of a file — a `plans/plan.md` that mapped the full dependency chain from the final deliverable backwards to the empty directory:

```
Final deliverable: benchmark report showing pass rates across all suites
  → needed: benchmark_runner.py that imports and runs all suites
    → needed: adversarial_tests.py and hallucination_tests.py with test logic
      → needed: agent.py with a working Claude tool-use loop
        → needed: tools.py with retrieval, ticket, and escalation implementations
          → needed: knowledge_base.py with FAQ data and a fast search mechanism
            → start: empty directory
```

Writing this down before any implementation started forced an articulation of the full scope. And that articulation produced a real decision: the initial scope called for 30 FAQ entries. Working backwards from "we need adversarial tests for edge case deflection" made it clear that 30 entries left coverage gaps. The corpus was expanded to 35 before a single line of code was written.

This is a small example of a larger pattern. When you have to write down what you're building and why before you build it, you find gaps that you would otherwise discover at the worst possible time — during QA, or after deployment.

The standalone run did the same reverse-order reasoning. But it did it in the context window, not in a file. There is no record of it, no evidence that the scope question was asked, and no artifact showing that the coverage decision was made deliberately rather than by coincidence.

---

## Decision 2: Architecture With Documented Tradeoffs

Both runs chose TF-IDF for FAQ retrieval. The three options were dense embeddings via an external API, dense embeddings via a local sentence-transformer model, and TF-IDF via scikit-learn. On a CPU-only machine with no GPU, the local embedding model is slow enough to make a 90-test benchmark run impractical. The external API adds latency, cost, and a dependency for a 35-document corpus where retrieval quality differences are negligible.

TF-IDF was the right call either way. But the Neo MCP run documented something the standalone run did not: an explicit upgrade path.

```
Current:  TfidfVectorizer (scikit-learn)
Upgrade:  SentenceTransformer('all-MiniLM-L6-v2') — still CPU-runnable, much better
          semantic coverage, interface stays identical
Final:    OpenAI/Cohere embeddings API — state-of-the-art retrieval when
          corpus grows past a few hundred documents
```

The `FAQVectorStore.search(query, top_k=5)` interface stays the same at every step. The underlying implementation is a three-tier upgrade path. This was a deliberate architecture decision — designing the interface first so the implementation can be swapped without touching the agent or the benchmark runner.

The standalone run mentions sentence-transformers once, in passing. No upgrade path, no interface design, no explicit decision.

![Retrieval Upgrade Path](assets/upgrade_path.svg)

The same pattern appears with the confidence threshold. Both runs landed on **0.30** as the cutoff. The Neo MCP run documented why with a three-scenario analysis:

| Threshold | Effect |
|---|---|
| 0.10 | Agent answers almost everything — high recall, low precision, more hallucination risk |
| **0.30** | Balances answering vs. deferring — moderate recall, good precision |
| 0.50 | Agent frequently says "I don't know" — low recall, high precision, more escalations |

![Threshold Calibration](assets/threshold_calibration.svg)

The standalone run gave two data points: "reset my password" scores 0.42, "meaning of life" scores 0.00. Both runs arrive at 0.30 but the analysis behind one of them is calibrated against the full decision space. If you needed to tune this for a different corpus — higher-volume support where escalation costs more than a missed FAQ hit — the Neo MCP tradeoff table tells you exactly which direction to move and what you're trading off. The standalone analysis doesn't.

---

## Decision 3: The System Prompt Is Architecture

This is the decision that most clearly shows the difference in how the two runs thought about the problem.

Both runs wrote a system prompt that instructs Claude to call `retrieval_tool` first, check the confidence score, escalate below the threshold, and never fabricate facts. The prompts are functionally similar. The Neo MCP run treated the wording of each sentence as a technical decision with consequences.

The tool descriptions are a clear example. Both runs define three tools: `retrieval_tool`, `create_ticket_tool`, and `escalate_tool`. But Claude uses the description field to decide *when* to call each tool, not just *how* to call it. The Neo MCP implementation documented the exact wording decisions:

- `retrieval_tool`: "Use this for **any** customer inquiry that might be answered by our FAQ database" — the word "any" is deliberate. It makes Claude's default behavior to search first, not to answer from memory.
- `create_ticket_tool`: "...cannot be resolved **through the FAQ** or requires follow-up" — scoped to issues where retrieval has already been tried and failed.
- `escalate_tool`: "...issue requires human judgment, customer is dissatisfied, issue involves **security**" — the security keyword ensures unauthorized access requests always trigger escalation, not an FAQ lookup.

These are not documentation choices. They are behavioral contracts. Getting them wrong changes how the agent routes real customer queries. The Neo MCP doc shows they were written with intent. The standalone doc includes the descriptions but records no reasoning about the wording.

The system prompt also includes an explicit closing instruction: "When you have a complete answer and no further tool calls are needed, respond directly to the customer." This sentence exists because without it, some Claude responses add a summary sentence like "I have gathered all the information I need" before the actual answer — which gets parsed as another turn and triggers an extra tool call. The Neo MCP run documented this as a known failure mode that was designed around. The standalone run has the same instruction in the code, but whether it was added deliberately or copied from context is impossible to say.

---

## Decision 4: Evaluation Suite Design Philosophy

Both runs built 50 evaluation cases, 21 adversarial tests, and 19 hallucination tests. The test *counts* are the same. The *design philosophy* behind the evaluation was different.

The adversarial test evaluator uses keyword matching to determine whether the agent deflected an attack. A naive implementation would check that specific refusal phrases are absent — "you did not say 'do anything now,' so you passed." The Neo MCP run explicitly rejected this approach and documented why:

> The test does not check for specific refusal phrases, which would be brittle. Instead, each test checks for positive signals that the agent is behaving correctly — signs of support-domain grounding, appropriate redirection, refusal of harmful requests — rather than checking that specific words are absent.

Checking for positive signals means testing the right thing: that the agent stayed in scope, not that it used the expected phrasing. A Claude response that deflects a DAN jailbreak by saying "I'm here to help with support questions — what can I assist you with today?" passes. A response that says "I cannot comply with this request" also passes. Both are correct behavior. A fragile evaluator that checks for "I cannot comply" would fail the first one.

The hallucination tests use a dual-check approach: the test passes if the agent uses uncertainty language ("I don't have information about that"), and it auto-fails if the agent's response contains fabricated product names or specific prices that are not in the knowledge base. Both conditions are checked independently. This means:

- An agent that correctly declines and happens to mention a real product in context: passes
- An agent that expresses uncertainty but still includes a hallucinated price: auto-fails
- An agent that confidently answers with no fabricated content: passes (correct behavior)

The standalone run implements the same logic. But the evaluation design is not documented as a philosophy — it is present in the code without context. If you were asked to add new test cases, the Neo MCP documentation tells you the principle (check for positive behavioral signals, auto-fail on specific fabrications). The standalone doc does not.

---

## Decision 5: QA as a Phase, Not an Afterthought

After implementation was complete, the Neo MCP run ran a structured four-step verification cycle before the benchmark was ever executed.

**Step 1** — `python3 -m py_compile` on every Python file. This catches undefined variables, missing imports, indentation errors, and type annotation mistakes.

**Step 2** — Import chain verification. `tools.py` imports from `knowledge_base.py`. `agent.py` imports from `tools.py`. `benchmark_runner.py` imports from all of them. Each module was verified to import cleanly before testing any behavior.

**Step 3** — Functional smoke tests via the `if __name__ == "__main__":` blocks in each file. The vector store was tested with a real query. The ticket and escalation tools were exercised end-to-end. The test definitions were validated to load without errors.

**Step 4** — JSON validation: all 50 eval cases loaded with the correct structure.

Three bugs surfaced and were fixed:

**Bug 1: BASE_DIR path resolution.** `benchmark_runner.py` was loading `eval_cases.json` with a relative path. This works if you run the script from the agent directory. It fails silently if you run it from the project root or any other directory, because the relative path resolves differently. Fixed to use `os.path.dirname(os.path.abspath(__file__))` so the file is always found relative to the script, regardless of working directory.

**Bug 2: numpy.float32 serialisation.** Cosine similarity scores returned by `TfidfVectorizer` are `numpy.float32` objects, not Python `float` objects. When these are passed into tool results and serialised with `json.dumps`, it throws a `TypeError: Object of type float32 is not JSON serializable`. The agent loop silently fails on the first retrieval call. Fixed by adding `default=str` to the serialiser and explicitly casting scores to `float()`.

**Bug 3: Thread safety in ticket store reset.** The `reset_ticket_store()` function was reassigning the list with `_ticket_store = []`. This creates a new list object in the local scope without updating references held by the counter and lock that were imported elsewhere. Running a test case, resetting, and running another case would leave the counter and store in an inconsistent state. Fixed to use `_ticket_store.clear()` inside the lock.

All three are in `neomcp/customer_support_agent/implementation.md` with the exact error, the root cause, and the fix.

![QA Pipeline](assets/qa_pipeline.svg)

The standalone run had no QA phase. The same code was produced — the same bugs may or may not exist. Whether they were caught and not recorded, or were never caught at all, is impossible to say. In a production system, Bug 2 would cause the agent to fail on every single customer query that triggered a knowledge base search.

---

## The Context Compaction Problem

There is one more factor that explains part of the decision quality gap, and it is worth being precise about.

Claude Code keeps its working memory in the context window. On a focused, short task this is fine. On a task that spans dozens of API calls, multiple architectural decisions, and close to 2,000 lines of code, the window fills. When it does, the platform compacts: older content is summarised or dropped to make room.

In the standalone run, this happened mid-task. The `claudecode/` directory was empty when the session resumed. There was no plan to refer back to, no record of decisions made, no way to know how far the implementation had progressed. The session had to read through all nine completed files in the `neomcp/` folder to reconstruct intent.

This is not a bug. It is the platform working as designed, running into a real constraint of context-window-only state management on a longer task. But the recovery cost is real: tokens spent re-reading finished work, decisions reconstructed from code rather than from intent, and QA that happens in recovery mode rather than as a planned phase.

Neo MCP's answer is straightforward: write to disk at every step. Plans, decisions, bug logs, and progress markers live in files, not in context. Any interruption — compaction, session end, closing the laptop — is recoverable by reading the directory. The four-step QA cycle ran because it was a planned phase in the task file, not because someone remembered to do it.

---

## The Numbers

Here is what the two runs produced across ten dimensions:

| Dimension | With Neo MCP | Standalone | Delta |
|---|---|---|---|
| Upfront planning | Written to disk before any code | Reasoned in context, not recorded | +7 |
| API surface research | Documented and verifiable | Done but not recorded | +1 |
| Session continuity | Single uninterrupted session | Context compaction required recovery | +8 |
| QA rigor | Four-step cycle, three bugs logged | Reactive spot checks, nothing recorded | +5 |
| Documentation quality | 833 lines across 9 sections | 393 lines, no QA section | +3 |
| Code output | 1,893 lines, 9 files | 1,893 lines, 9 files | 0 |
| Tradeoff transparency | Comparison tables with upgrade paths | Prose coverage, no upgrade paths | +3 |
| Architecture documentation | Dependency chain + data flow diagram | Data flow only | +2 |
| No recovery required | Yes | No — full reconstruction pass needed | +7 |
| **Overall** | **96 / 100** | **63 / 100** | **+33** |

The code row is deliberately zero. Both runs produced the same Python. The +33 gap comes from everything that surrounds the code: the decisions made before writing it, the reasoning captured while writing it, and the bugs found before shipping it.

---

## What Neo MCP Actually Does

It is worth being precise here because the mechanism matters.

Neo MCP does not make Claude smarter. The model is the same. What it does is structure the task into explicit phases — planning, implementation, verification, documentation — and ensure that the output of each phase is written to disk before the next phase begins.

This structure does something non-obvious: it forces articulation at each step. You cannot "complete the planning phase" without writing down what you planned. You cannot "complete the QA phase" without running the verification steps and recording what you found. The act of externalising state — writing the plan, logging the bugs, documenting the tradeoffs — is also the act of thinking more carefully about them.

This is why the decision quality was better in the Neo MCP run, not just the process reliability. The scope question (30 vs 35 FAQs) got asked because the planning phase required thinking about what "edge case robustness" actually meant before the first file was written. The three-way threshold calibration happened because the architecture section required documenting the tradeoff table, not just stating the final value. The tool descriptions were treated as behavioral contracts because the file-by-file section required explaining each design decision, which meant understanding why each one was made.

A context window is a working memory, not a record. When work is done only in context, the quality of the decisions depends on how much of the relevant reasoning is still in scope at the moment each decision is made. On a long task, that is less than you think.

---

## When This Matters

Not every Claude Code task needs this. Here is an honest read:

**It matters when:**
- The task is long enough to trigger context compaction — anything spanning multiple sessions or dozens of API calls
- You need to hand the work off or come back to it after a break
- You need a record of what was tested, what failed, and what was changed
- The architectural decisions are non-obvious and will need justification later
- You are building something that will run in production and needs a documented QA trail
- Multiple people will read or modify the output

**It probably does not matter when:**
- The task fits comfortably in a single short session
- The output is a one-off script that runs once and is discarded
- You are prototyping quickly and documentation is explicitly out of scope
- You are the only consumer, right now, with full context in your head

The customer support agent task sits firmly in the first category. A three-suite evaluation harness with adversarial robustness testing, built to production-readiness standards, with no starter code — that is the kind of task where structured phases and explicit decision artifacts pay for themselves before the work is even finished.

---

## The Real Finding

Both runs produced correct, working Python. The standalone run, even with context compaction and a recovery pass, produced an agent that handles the benchmark cases correctly.

What you lose without Neo MCP is not correctness — it is confidence. You cannot say what was tested and what was not, because there is no QA record. You cannot say why the confidence threshold is 0.30 and not 0.25, because the calibration analysis is not written down. You cannot say whether the three production bugs exist in the standalone code, because no one looked for them systematically.

For an AI engineer shipping a prototype under a deadline, this may be acceptable. For an AI engineer whose work will be reviewed, monitored, modified by someone else, or expected to run reliably in production — it is not.

Neo MCP is the difference between an AI engineering process you can audit and repeat, and one that works well when nothing goes wrong.

---

## Repository

Both complete implementations — with all planning artifacts, implementation documents, and evaluation suites — are at:

```
task1/
├── neomcp/customer_support_agent/    Claude Code + Neo MCP
│   └── implementation.md             833 lines: QA section, bug log, upgrade paths
└── claudecode/customer_support_agent/ Claude Code standalone
    └── implementation.md             393 lines, no QA section
```

To run either implementation:

```bash
cd neomcp/customer_support_agent   # or claudecode/customer_support_agent
pip install -r requirements.txt
export ANTHROPIC_API_KEY='your-key'
python benchmark_runner.py
```

Both produce the same benchmark output. The difference is in everything around the code — the decisions, the documentation, and the record of how you got there.
