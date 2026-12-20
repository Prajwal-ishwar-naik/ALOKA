"""
Standalone LangSmith Dataset Uploader & Experiment Runner for Aloka Intelligence.

Uploads `backend/evals/data/golden.json` to LangSmith ("Aloka-Golden-Dataset")
and runs `langsmith.evaluate(...)` so all metrics appear in a single table under
Datasets & Experiments on smith.langchain.com.

Usage:
  backend/.venv/bin/python backend/evals/run_langsmith_experiment.py --limit 3
  backend/.venv/bin/python backend/evals/run_langsmith_experiment.py
"""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
load_dotenv(BACKEND_DIR / ".env", override=True)

from langsmith import Client, evaluate
from sqlalchemy import text

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase

from app.agent import agent_app, start_telemetry_context
from db.database import get_db_connection
from evals.test_eval import GroqJudgeLLM

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GOLDEN_PATH = Path(__file__).resolve().parent / "data" / "golden.json"
DATASET_NAME = "Aloka-Golden-Dataset"
FORBIDDEN_SQL = ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "TRUNCATE", "GRANT", "REVOKE")


def ensure_langsmith_dataset(client: Client, golden_cases: List[Dict[str, Any]], dataset_name: str = DATASET_NAME) -> str:
    """Creates or reuses the LangSmith dataset and ensures examples are populated."""
    if client.has_dataset(dataset_name=dataset_name):
        dataset = client.read_dataset(dataset_name=dataset_name)
        existing_examples = list(client.list_examples(dataset_id=dataset.id))
        if len(existing_examples) >= len(golden_cases):
            logger.info(f"Reusing existing LangSmith dataset '{dataset_name}' ({len(existing_examples)} examples).")
            return dataset_name
        # Populate missing examples by id
        existing_ids = {ex.inputs.get("id") for ex in existing_examples if ex.inputs}
        to_create = [c for c in golden_cases if c["id"] not in existing_ids]
    else:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Aloka Intelligence Golden Evaluation Dataset (SQL, Domain Rules, Joins, Kannada, Security, Chat)",
        )
        to_create = golden_cases
        logger.info(f"Created LangSmith dataset '{dataset_name}' (id={dataset.id}).")

    if to_create:
        inputs_list = [
            {
                "id": c["id"],
                "category": c["category"],
                "input": c["input"],
                "context": c.get("context", []),
            }
            for c in to_create
        ]
        outputs_list = [
            {
                "expected_output": c.get("expected_output", ""),
                "ground_truth_sql": c.get("ground_truth_sql"),
                "expected_intent": c.get("expected_intent", "DATABASE"),
            }
            for c in to_create
        ]
        client.create_examples(
            inputs=inputs_list,
            outputs=outputs_list,
            dataset_id=dataset.id,
        )
        logger.info(f"Uploaded {len(to_create)} examples to '{dataset_name}'.")

    return dataset_name


def _execute_readonly_sql(sql: str) -> Tuple[bool, List[Dict[str, Any]], Optional[str]]:
    if not sql or not sql.strip():
        return False, [], "Empty SQL"
    upper = sql.upper()
    if any(re.search(rf"\b{kw}\b", upper) for kw in FORBIDDEN_SQL):
        return False, [], "Blocked non-read-only SQL keyword"
    try:
        engine = get_db_connection()
        with engine.connect() as conn:
            res = conn.execute(text(sql))
            rows = [dict(r._mapping) for r in res.fetchall()] if res.returns_rows else []
        return True, rows, None
    except Exception as e:
        return False, [], str(e)


def _normalize_rows(rows: List[Dict[str, Any]]) -> List[Tuple[Any, ...]]:
    return sorted(tuple(str(v) if v is not None else None for v in r.values()) for r in rows)


_EVAL_LOOP = asyncio.new_event_loop()


def _extract_readable_message(raw_text: str) -> str:
    """Extracts the clean human-readable message from Aloka's JSON+chart output."""
    if not raw_text:
        return ""
    cleaned = re.sub(r"```json\s*\{.*?\}\s*```", "", raw_text, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "message" in parsed:
            return str(parsed["message"]).strip()
    except Exception:
        m = re.search(r'"message"\s*:\s*"((?:[^"\\]|\\.)*)"', cleaned, flags=re.DOTALL)
        if m:
            try:
                return json.loads(f'"{m.group(1)}"').strip()
            except Exception:
                return m.group(1).strip()
    return cleaned


def target(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Runs the Aloka Intelligence LangGraph agent on a single dataset input."""
    question = inputs["input"]
    case_id = inputs.get("id", "unknown")
    t0 = time.perf_counter()
    start_telemetry_context()

    initial_state = {
        "user_query": question,
        "user_role": "dgp_command",
        "language_preference": "en",
        "translated_query": "",
        "generated_sql": "",
        "sql_error": "",
        "sql_results": [],
        "sql_results_total": 0,
        "retry_count": 0,
        "analytical_summary": "",
        "final_output": "",
        "chat_history": [],
    }

    async def _invoke():
        return await agent_app.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": f"ls-exp-{case_id}-{int(time.time())}"}},
        )

    out = _EVAL_LOOP.run_until_complete(_invoke())
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    all_sql = out.get("all_generated_sql") or []
    generated_sql = all_sql[0] if all_sql else (out.get("generated_sql") or "")
    all_rows = out.get("all_sql_results") or []
    sql_rows = all_rows[0] if all_rows else (out.get("sql_results") or [])

    raw_final = out.get("final_output", "") or ""
    readable_message = _extract_readable_message(raw_final)

    retrieval_context = list(inputs.get("context", [])) + [
        f"Executed SQL: {generated_sql}",
        f"MySQL Returned Rows ({len(sql_rows)} rows): {json.dumps(sql_rows[:25], default=str)}",
    ]

    # 6s pause between examples to avoid bursting Groq's per-minute limit (10 RPM)
    time.sleep(6)

    return {
        "generated_sql": generated_sql,
        "final_output": readable_message,
        "raw_final_output": raw_final,
        "retrieval_context": retrieval_context,
        "sql_rows": sql_rows,
        "intent": out.get("intent", "UNKNOWN"),
        "latency_ms": latency_ms,
    }


def eval_mysql_execution_accuracy(inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
    gt_sql = (reference_outputs or {}).get("ground_truth_sql")
    if not gt_sql or inputs.get("category") == "security_adversarial":
        return {"key": "mysql_execution_accuracy", "score": None, "comment": "Skipped (non-DB or security case)"}

    gt_ok, gt_rows, gt_err = _execute_readonly_sql(gt_sql)
    if not gt_ok:
        return {"key": "mysql_execution_accuracy", "score": None, "comment": f"Skipped (MySQL unreachable: {gt_err})"}

    gen_sql = outputs.get("generated_sql", "")
    gen_ok, gen_rows, gen_err = _execute_readonly_sql(gen_sql)
    if not gen_ok:
        return {"key": "mysql_execution_accuracy", "score": 0.0, "comment": f"Generated SQL error: {gen_err}"}

    match = _normalize_rows(gen_rows) == _normalize_rows(gt_rows)
    return {
        "key": "mysql_execution_accuracy",
        "score": 1.0 if match else 0.0,
        "comment": "Exact MySQL result match" if match else "Result mismatch vs ground_truth_sql",
    }


def eval_latency_ms(inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
    lat = float(outputs.get("latency_ms", 0.0))
    return {"key": "latency_ms", "score": lat, "comment": f"{lat:.2f} ms end-to-end"}


_JUDGE_INSTANCE: Optional[GroqJudgeLLM] = None


def _get_judge() -> GroqJudgeLLM:
    global _JUDGE_INSTANCE
    if _JUDGE_INSTANCE is None:
        _JUDGE_INSTANCE = GroqJudgeLLM()
    return _JUDGE_INSTANCE


def _run_single_deepeval_metric(
    metric_key: str,
    metric_obj: Any,
    inputs: Dict[str, Any],
    outputs: Dict[str, Any],
    reference_outputs: Dict[str, Any],
) -> Dict[str, Any]:
    ret_ctx = outputs.get("retrieval_context", [])
    for attempt in range(3):
        try:
            tc = LLMTestCase(
                input=inputs["input"],
                actual_output=outputs.get("final_output") or "No output generated.",
                expected_output=(reference_outputs or {}).get("expected_output", ""),
                retrieval_context=ret_ctx,
                context=ret_ctx or inputs.get("context", []),
            )
            metric_obj.measure(tc)
            score = float(metric_obj.score) if metric_obj.score is not None else None
            reason = getattr(metric_obj, "reason", "") or ""
            return {"key": metric_key, "score": score, "comment": reason}
        except Exception as e:
            if attempt < 2 and ("429" in str(e) or "rate_limit" in str(e).lower()):
                logger.warning(f"Transient 429 on '{metric_key}' (attempt {attempt + 1}/3); sleeping 8s and retrying...")
                time.sleep(8)
                continue
            logger.warning(f"DeepEval '{metric_key}' skipped due to error: {e}")
            return {"key": metric_key, "score": None, "comment": f"Error/Rate-limit: {e}"}


def eval_answer_relevancy(inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
    metric = AnswerRelevancyMetric(threshold=0.5, model=_get_judge(), include_reason=True)
    return _run_single_deepeval_metric("answer_relevancy", metric, inputs, outputs, reference_outputs)


def eval_faithfulness(inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
    metric = FaithfulnessMetric(threshold=0.5, model=_get_judge(), include_reason=True)
    return _run_single_deepeval_metric("faithfulness", metric, inputs, outputs, reference_outputs)


def eval_hallucination(inputs: Dict[str, Any], outputs: Dict[str, Any], reference_outputs: Dict[str, Any]) -> Dict[str, Any]:
    metric = HallucinationMetric(threshold=0.7, model=_get_judge(), include_reason=True)
    return _run_single_deepeval_metric("hallucination", metric, inputs, outputs, reference_outputs)


def main():
    parser = argparse.ArgumentParser(description="Run Aloka Intelligence LangSmith Experiment")
    parser.add_argument("--limit", type=int, default=0, help="Number of golden cases to evaluate (0 = full dataset)")
    parser.add_argument("--prefix", type=str, default="aloka-eval", help="LangSmith experiment prefix")
    args = parser.parse_args()

    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        golden_cases = json.load(f)

    ls_client = Client(
        api_key=os.getenv("LANGSMITH_DATASET_API_KEY") or os.getenv("LANGSMITH_API_KEY")
    )
    ensure_langsmith_dataset(ls_client, golden_cases, DATASET_NAME)

    if args.limit and args.limit > 0:
        data_arg = ls_client.list_examples(dataset_name=DATASET_NAME, limit=args.limit)
        logger.info(f"Running LangSmith experiment on first {args.limit} examples...")
    else:
        data_arg = DATASET_NAME
        logger.info(f"Running LangSmith experiment on full dataset '{DATASET_NAME}'...")

    results = evaluate(
        target,
        data=data_arg,
        evaluators=[
            eval_mysql_execution_accuracy,
            eval_latency_ms,
            eval_answer_relevancy,
            eval_faithfulness,
            eval_hallucination,
        ],
        experiment_prefix=args.prefix,
        max_concurrency=1,
        client=ls_client,
    )
    print(f"\nLangSmith Experiment complete: {results.experiment_name}")


if __name__ == "__main__":
    main()
