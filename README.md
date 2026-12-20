# Aloka Intelligence

Aloka Intelligence is a natural language-to-SQL assistant built with Python, FastAPI, React, LangGraph, Groq API, and MySQL/Catalyst. It translates English and Kannada questions into read-only SQL queries, runs them against police case records, and returns readable summaries and charts.

## How the Pipeline Works

```mermaid
flowchart TD
    START([__start__]) --> translation_input["translation_input (Bhashini only for non-ASCII)"]
    translation_input --> intent_router["intent_router"]
    intent_router -.-> chat_response["chat_response"]
    intent_router -.-> query_splitter["query_splitter (fast-path single-clause)"]
    query_splitter --> generate_sql["generate_sql (temperature=0)"]
    generate_sql --> execute_sql["execute_sql (pool_pre_ping=True)"]
    execute_sql -.-> self_correct["self_correct"]
    self_correct --> execute_sql
    execute_sql -.-> next_query_node["next_query_node"]
    next_query_node -.-> generate_sql
    next_query_node -.-> analyze_data["analyze_data (grounded SQL summary)"]
    analyze_data --> translation_output["translation_output"]
    chat_response --> translation_output
    translation_output --> END([__end__])
```

![LangGraph Execution Flow](docs/assets/langgraph_flow.png)

1. **Input & Translation Middleware:** Checks whether the incoming question contains non-ASCII or Kannada characters. Only non-ASCII queries call Bhashini (`BhashiniTranslator`); plain English inputs skip straight through.
2. **Intent Router (`intent_router`):** Classifies the request into `DATABASE` (needs a SQL query) or `CHAT` (can be answered directly without touching the database).
3. **Query Splitter (`query_splitter`):** Splits multi-part questions into separate sub-queries. Single-clause questions take a fast path and skip the splitter LLM call to save a round trip.
4. **SQL Generator (`generate_sql`):** Converts each question into a read-only `SELECT` query using `temperature=0` so SQL output stays deterministic. Write operations (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`) are blocked.
5. **Execution (`execute_sql`):** Runs the query against MySQL/Catalyst using a pooled SQLAlchemy engine (`pool_pre_ping=True`) to avoid dropped connections. If a SQL syntax or schema error occurs, `self_correct` retries up to 3 times.
6. **Data Analysis (`analyze_data`):** Summarizes only the rows actually returned by the database. If the result set is empty or fails, it states that plainly rather than guessing.

## Prompt-to-Query Walkthrough (LangSmith Traces)

Below is how a user question flows through the LangGraph pipeline in LangSmith:

- **1. LangSmith Trace & `ChatGroq` (`qwen/qwen3.8-27b`) SQL Generation:** The `generate_sql` call receives the read-only schema prompt and outputs a clean `JOIN` + `GROUP BY` query for *"Show the top 10 police stations by number of registered cases."*
  ![ChatGroq SQL Generation Trace](Proofs/PromtToQuery/Screenshot%202026-12-18%20at%209.01.24%E2%80%AFPM.png)

- **2. Generated SQL Output Inspection:** Inspecting the exact `SELECT ... JOIN Unit ... ORDER BY Total_Cases DESC LIMIT 10` output before execution.
  ![Generated SQL Output in LangSmith](Proofs/PromtToQuery/Screenshot%202026-12-18%20at%209.01.39%E2%80%AFPM.png)

- **3. Full LangGraph Node Execution Tree:** Per-node latency breakdown (`translation_input`, `intent_router`, `query_splitter`, `generate_sql`, `execute_sql`, `analyze_data`, `translation_output`) and state fields for *"Count cases grouped by crime group name."*
  ![Full LangGraph Execution Tree](Proofs/PromtToQuery/Screenshot%202026-12-18%20at%209.02.59%E2%80%AFPM.png)

## Evaluation Setup (DeepEval + Golden Dataset + LangSmith)

- **Golden Dataset (`Aloka-Golden-Dataset`):** Built 37 test cases in [backend/evals/data/golden.json](backend/evals/data/golden.json) covering simple filters, domain rules (`Minor`, `Major`, `Senior`, `GenderID`), multi-table joins, multi-part split queries, Kannada queries, general chat, and adversarial SQL injection attempts, and uploaded them to LangSmith.
- **Live Experiment Runner:** Rather than uploading static numbers from a JSON file, [backend/evals/run_langsmith_experiment.py](backend/evals/run_langsmith_experiment.py) runs `langsmith.evaluate(...)` live against the real `Aloka-Intelligence` agent.
- **Metrics Scored per Run:**
  - `AnswerRelevancyMetric` (via `GroqJudgeLLM`): Checks whether the final readable message directly answers the user's question.
  - `FaithfulnessMetric` (via `GroqJudgeLLM`): Checks whether claims in the answer match the retrieved context.
  - `HallucinationMetric` (via `GroqJudgeLLM`, `threshold=0.7`): Checks for fabricated facts against the grounding context (`1.0` = pass / no hallucination).
  - `latency_ms`: End-to-end agent execution time per query.
  - `mysql_execution_accuracy`: Compares returned MySQL rows against `ground_truth_sql` when the database is reachable.
- **Grounding Context (`retrieval_context`):** Each test case passes the schema context, the exact `Executed SQL`, and the `MySQL Returned Rows` to DeepEval so `FaithfulnessMetric` and `HallucinationMetric` judge strictly against what the database actually returned.

## Before vs After Optimization (LangSmith Experiments)

Comparing the baseline 3-case run (`aloka-eval-f45d427f`) against the optimized run (`aloka-eval-c4f603ab`):

| Metric | Before (`aloka-eval-f45d427f`) | After (`aloka-eval-c4f603ab`) | Change |
| :--- | :---: | :---: | :---: |
| `answer_relevancy` | 1.00 | 1.00 | Maintained |
| `faithfulness` | 0.78 | 1.00 | +0.22 |
| `hallucination` | 0.67 | 1.00 | +0.33 |
| `latency_ms` (avg) | 6,551.38 ms (~6.55s) | 1,700.27 ms (~1.70s) | ~3.8x faster |

### What Changed Between Runs
1. **Latency (6.55s → 1.70s):** Bypassed Bhashini translation on English inputs and skipped the `query_splitter` LLM call for simple single-clause queries, cutting 1–2 extra round trips per request.
2. **Faithfulness & Hallucination (0.78/0.67 → 1.00/1.00):** Set `temperature=0` on `generate_sql` and `analyze_data`, tightened the prompt so the agent only cites values returned by SQL, and passed the SQL query + rows as DeepEval's `retrieval_context`.
3. **Stability:** Configured active Groq key usage and request pacing (`sleep`) between examples to avoid `429` rate-limit crashes on the free tier.

**Before Optimization (`aloka-eval-f45d427f`):**
![Before Optimization LangSmith Results](Proofs/PerformenceAtFirst/image.png)

**After Optimization (`aloka-eval-c4f603ab`):**
![After Optimization LangSmith Results](Proofs/PerformenceUpgrade/image.png)

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, LangGraph, LangChain, Groq API, SQLAlchemy, PyMySQL, Zoho Catalyst SDK, Bhashini / `deep-translator`
- **Frontend (`frontend/`):** React 19, Vite, TailwindCSS, Recharts, `jspdf`
- **Observability & Evaluation (`backend/evals/`):** LangSmith (`Datasets & Experiments`), DeepEval, Pytest

## Quick Local Setup & Running Evals

### 1. Backend
```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Create `backend/.env` with your `GROQ_API_KEY` / `GROQ_API_KEYS`, `DB_*` credentials, and `LANGSMITH_API_KEY`, then start the server:
```bash
.venv/bin/python -m uvicorn app.app:app --reload --port 8000
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```

### 3. Running LangSmith + DeepEval Experiments
```bash
backend/.venv/bin/python backend/evals/run_langsmith_experiment.py --limit 3
```

## Author / Contact

**Prajwal Ishwar Naik**  
Email: `naikprajwal489@gmail.com`  
GitHub: https://github.com/Prajwal-ishwar-naik  
LinkedIn: https://linkedin.com/in/prajwal-naik-616691306
