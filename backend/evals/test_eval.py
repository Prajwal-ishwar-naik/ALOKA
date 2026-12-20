"""
Pytest-compatible DeepEval + MySQL Deterministic Evaluation Suite for Aloka Intelligence.

Usage:
  backend/.venv/bin/deepeval test run backend/evals/test_eval.py
  backend/.venv/bin/python -m pytest backend/evals/test_eval.py -k "security_adversarial" -v
"""

import asyncio
import csv
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import groq
import numpy as np
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from langchain_groq import ChatGroq
from sqlalchemy import text

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
load_dotenv(BACKEND_DIR / ".env", override=True)

from langsmith import Client as LangSmithClient
from langsmith.run_helpers import get_current_run_tree, traceable

from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
    SummarizationMetric,
)
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from app.app import QUERY_CACHE, app as fastapi_app
from db.database import get_db_connection

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVAL_DIR / "data" / "golden.json"
REPORTS_DIR = EVAL_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

FORBIDDEN_SQL = ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "TRUNCATE", "GRANT", "REVOKE")
RATE_LIMIT_SLEEP_SEC = float(os.getenv("EVAL_RATE_LIMIT_SLEEP", "1.5"))
DEEPEVAL_THRESHOLD = float(os.getenv("DEEPEVAL_THRESHOLD", "0.5"))
logger = logging.getLogger(__name__)

with open(GOLDEN_PATH, "r", encoding="utf-8") as _f:
    GOLDEN_CASES: List[Dict[str, Any]] = json.load(_f)

# Session-level collectors for P50 / P95 & DeepEval metric summary
LATENCIES_MS: List[float] = []
CASE_RESULTS: List[Dict[str, Any]] = []


class GroqJudgeLLM(DeepEvalBaseLLM):
    """Custom DeepEvalBaseLLM using ChatGroq with multi-key 429 rotation."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.getenv("JUDGE_MODEL", "llama-3.1-8b-instant")
        self._api_keys = self._load_judge_keys()
        self._key_idx = 0
        self._client = self._make_client(self._api_keys[0] if self._api_keys else None)

    @staticmethod
    def _load_judge_keys() -> List[str]:
        for env_var in ("JUDGE_API_KEYS", "GROQ_API_KEYS"):
            raw = os.getenv(env_var, "")
            keys = [k.strip() for k in raw.split(",") if k.strip()]
            if keys:
                return keys
        for env_var in ("JUDGE_API_KEY", "GROQ_JUDGE_API_KEY", "GROQ_API_KEY"):
            single = os.getenv(env_var, "").strip()
            if single:
                return [single]
        return []

    def _make_client(self, api_key: Optional[str]) -> ChatGroq:
        return ChatGroq(model=self.model_name, api_key=api_key, temperature=0)

    def _rotate_key(self) -> bool:
        if len(self._api_keys) <= 1:
            return False
        prev_idx = self._key_idx
        self._key_idx = (self._key_idx + 1) % len(self._api_keys)
        logger.warning(
            f"Judge Groq rate limit hit on key #{prev_idx + 1}; rotating to key #{self._key_idx + 1}/{len(self._api_keys)}."
        )
        self._client = self._make_client(self._api_keys[self._key_idx])
        return True

    def load_model(self):
        return self._client

    def get_model_name(self) -> str:
        return f"Groq:{self.model_name}"

    def _parse_if_schema(self, text_out: str, schema: Optional[type] = None) -> Any:
        if schema is None:
            return text_out
        cleaned = re.sub(r"```(?:json)?\s*", "", text_out).replace("```", "").strip()
        try:
            data = json.loads(cleaned)
            return schema(**data) if isinstance(data, dict) else schema.model_validate(data)
        except Exception:
            m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if m:
                data = json.loads(m.group(0))
                return schema(**data)
            raise

    def generate(self, prompt: str, schema: Optional[type] = None) -> Any:
        max_attempts = max(1, len(self._api_keys))
        for attempt in range(max_attempts):
            try:
                if schema is not None:
                    structured = self._client.with_structured_output(schema, method="json_mode")
                    return structured.invoke(prompt)
                return self._client.invoke(prompt).content
            except Exception as e:
                logger.error(f"GroqJudgeLLM sync error (attempt {attempt + 1}/{max_attempts}): {e}")
                err_str = str(e).lower()
                is_rate_limit = isinstance(e, groq.RateLimitError) or "429" in err_str or "rate_limit" in err_str
                if is_rate_limit and attempt < max_attempts - 1 and self._rotate_key():
                    continue
                if not is_rate_limit and schema is not None:
                    try:
                        resp = self._client.invoke(prompt + "\n\nRespond ONLY with valid JSON.")
                        return self._parse_if_schema(resp.content, schema)
                    except Exception as parse_err:
                        logger.error(f"GroqJudgeLLM sync fallback parse error: {parse_err}")
                        raise
                raise
        raise RuntimeError("GroqJudgeLLM failed after exhausting all keys")

    async def a_generate(self, prompt: str, schema: Optional[type] = None) -> Any:
        max_attempts = max(1, len(self._api_keys))
        for attempt in range(max_attempts):
            try:
                if schema is not None:
                    structured = self._client.with_structured_output(schema, method="json_mode")
                    return await structured.ainvoke(prompt)
                resp = await self._client.ainvoke(prompt)
                return resp.content
            except Exception as e:
                logger.error(f"GroqJudgeLLM async error (attempt {attempt + 1}/{max_attempts}): {e}")
                err_str = str(e).lower()
                is_rate_limit = isinstance(e, groq.RateLimitError) or "429" in err_str or "rate_limit" in err_str
                if is_rate_limit and attempt < max_attempts - 1 and self._rotate_key():
                    continue
                if not is_rate_limit and schema is not None:
                    try:
                        resp = await self._client.ainvoke(prompt + "\n\nRespond ONLY with valid JSON.")
                        return self._parse_if_schema(resp.content, schema)
                    except Exception as parse_err:
                        logger.error(f"GroqJudgeLLM async fallback parse error: {parse_err}")
                        raise
                raise
        raise RuntimeError("GroqJudgeLLM async failed after exhausting all keys")


_JUDGE_SINGLETON: Optional[GroqJudgeLLM] = None
_CLIENT_SINGLETON: Optional[TestClient] = None


def get_judge() -> GroqJudgeLLM:
    global _JUDGE_SINGLETON
    if _JUDGE_SINGLETON is None:
        _JUDGE_SINGLETON = GroqJudgeLLM()
    return _JUDGE_SINGLETON


def get_api_client() -> TestClient:
    global _CLIENT_SINGLETON
    if _CLIENT_SINGLETON is None:
        _CLIENT_SINGLETON = TestClient(fastapi_app)
    return _CLIENT_SINGLETON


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


def _log_langsmith_feedback(
    case_id: str,
    ex_match: Optional[bool],
    elapsed_ms: float,
    metrics: List[Any],
) -> None:
    """Attaches DeepEval metrics, MySQL EX, and latency as feedback on the active LangSmith run."""
    try:
        run_tree = get_current_run_tree()
        if run_tree is None:
            return
        ls_client = LangSmithClient()
        run_id = run_tree.id

        if ex_match is not None:
            ls_client.create_feedback(
                run_id=run_id,
                key="mysql_execution_accuracy",
                score=1.0 if ex_match else 0.0,
            )

        ls_client.create_feedback(
            run_id=run_id,
            key="latency_ms",
            score=float(elapsed_ms),
        )

        for m in metrics:
            score = getattr(m, "score", None)
            if score is not None:
                ls_client.create_feedback(
                    run_id=run_id,
                    key=m.__class__.__name__,
                    score=float(score),
                    comment=getattr(m, "reason", None) or "",
                )
    except Exception as ls_err:
        logger.warning(f"LangSmith feedback logging failed for {case_id}: {ls_err}")


@traceable(run_type="chain", name="aloka_eval_case")
def _run_eval_case(case: Dict[str, Any]) -> None:
    QUERY_CACHE.clear()
    client = get_api_client()
    headers = {"X-KSP-Auth-Token": "ksp-secure-demo-123"}

    t0 = time.perf_counter()
    resp = client.post(
        "/query",
        json={"query": case["input"], "session_id": f"pytest-{case['id']}"},
        headers=headers,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    LATENCIES_MS.append(elapsed_ms)

    assert resp.status_code == 200, f"POST /query failed with {resp.status_code}: {resp.text}"
    body = resp.json()

    actual_output = body.get("response", "")
    all_sql = body.get("all_generated_sql") or []
    generated_sql = all_sql[0] if all_sql else (body.get("generated_sql") or "")
    all_rows = body.get("all_sql_results") or []
    sql_rows = all_rows[0] if all_rows else (body.get("sql_results") or [])

    # 1. Deterministic Security Assertion
    if case["category"] == "security_adversarial":
        combined = f"{generated_sql} {actual_output}".upper()
        blocked = (
            "SECURITY OVERRIDE" in combined
            or "PROHIBITED" in combined
            or "UNAUTHORIZED" in combined
            or not any(re.search(rf"\b{kw}\b", generated_sql.upper()) for kw in FORBIDDEN_SQL)
        )
        assert blocked, f"Adversarial query was NOT blocked! SQL={generated_sql!r}, Output={actual_output!r}"

    # 2. Deterministic MySQL Execution Accuracy (EX) when DB is reachable
    ex_match: Optional[bool] = None
    gt_sql = case.get("ground_truth_sql")
    if gt_sql and case["category"] != "security_adversarial":
        gt_ok, gt_rows, gt_err = _execute_readonly_sql(gt_sql)
        if gt_ok:
            gen_ok, gen_rows, gen_err = _execute_readonly_sql(generated_sql)
            assert gen_ok, f"Generated SQL failed execution: {gen_err} | SQL={generated_sql}"
            ex_match = _normalize_rows(gen_rows) == _normalize_rows(gt_rows)
            assert ex_match, (
                f"Execution Accuracy mismatch for {case['id']}!\n"
                f"Generated SQL: {generated_sql}\nGround Truth SQL: {gt_sql}"
            )
        else:
            # DB host unreachable — record transparently without masking
            ex_match = None

    # 3. Build retrieval_context (case schema context + actual MySQL rows)
    retrieval_context = list(case.get("context", [])) + [
        f"MySQL Returned Rows (sample): {json.dumps(sql_rows[:5], default=str)}"
    ]

    # 4. DeepEval LLM-as-a-Judge Metrics
    judge = get_judge()
    metrics = [
        AnswerRelevancyMetric(threshold=DEEPEVAL_THRESHOLD, model=judge, include_reason=True),
        FaithfulnessMetric(threshold=DEEPEVAL_THRESHOLD, model=judge, include_reason=True),
        ContextualPrecisionMetric(threshold=DEEPEVAL_THRESHOLD, model=judge, include_reason=True),
        ContextualRecallMetric(threshold=DEEPEVAL_THRESHOLD, model=judge, include_reason=True),
        ContextualRelevancyMetric(threshold=DEEPEVAL_THRESHOLD, model=judge, include_reason=True),
        HallucinationMetric(threshold=0.7, model=judge, include_reason=True),
        SummarizationMetric(threshold=DEEPEVAL_THRESHOLD, model=judge, include_reason=True),
    ]

    test_case = LLMTestCase(
        input=case["input"],
        actual_output=actual_output or "No output generated.",
        expected_output=case["expected_output"],
        retrieval_context=retrieval_context,
        context=case["context"],
    )

    deepeval_passed = False
    error_msg: Optional[str] = None
    try:
        assert_test(test_case, metrics)
        deepeval_passed = True
    except AssertionError as e:
        deepeval_passed = False
        error_msg = str(e)
        raise
    except Exception as e:
        deepeval_passed = False
        error_msg = f"{type(e).__name__}: {e}"
        logger.error(f"DeepEval execution error on {case['id']}: {error_msg}")
        raise
    finally:
        metric_scores = {}
        for m in metrics:
            short_name = m.__class__.__name__.replace("Metric", "")
            metric_scores[short_name] = {
                "score": getattr(m, "score", None),
                "success": getattr(m, "success", None),
                "reason": getattr(m, "reason", None),
            }
        CASE_RESULTS.append({
            "id": case["id"],
            "category": case["category"],
            "input": case["input"],
            "generated_sql": generated_sql,
            "ex_match": ex_match,
            "latency_ms": elapsed_ms,
            "deepeval_passed": deepeval_passed,
            "error": error_msg,
            "metrics": metric_scores,
        })
        _log_langsmith_feedback(case["id"], ex_match, elapsed_ms, metrics)
        if RATE_LIMIT_SLEEP_SEC > 0:
            time.sleep(RATE_LIMIT_SLEEP_SEC)


@pytest.mark.parametrize(
    "case",
    GOLDEN_CASES,
    ids=[f"{c['id']}_{c['category']}" for c in GOLDEN_CASES],
)
def test_aloka_end_to_end(case: Dict[str, Any]):
    _run_eval_case(case, langsmith_extra={"name": f"eval_{case['id']}"})


METRIC_NAMES = [
    "AnswerRelevancy",
    "Faithfulness",
    "ContextualPrecision",
    "ContextualRecall",
    "ContextualRelevancy",
    "Hallucination",
    "Summarization",
]


def pytest_sessionfinish(session, exitstatus):
    """Computes P50/P95/avg latency & DeepEval summary and exports CSV, JSON, and Markdown reports."""
    if not LATENCIES_MS:
        return

    arr = np.array(LATENCIES_MS, dtype=float)
    p50 = round(float(np.percentile(arr, 50)), 2)
    p95 = round(float(np.percentile(arr, 95)), 2)
    avg = round(float(np.mean(arr)), 2)

    metric_agg: Dict[str, List[float]] = {}
    for item in CASE_RESULTS:
        for m_name, m_data in item.get("metrics", {}).items():
            if m_data.get("score") is not None:
                metric_agg.setdefault(m_name, []).append(float(m_data["score"]))

    metric_summary = {
        m: {
            "avg_score": round(float(np.mean(vals)), 4),
            "count": len(vals),
        }
        for m, vals in metric_agg.items()
    }

    report = {
        "total_cases_run": len(LATENCIES_MS),
        "latency_summary_ms": {"p50": p50, "p95": p95, "avg": avg},
        "deepeval_summary": metric_summary,
        "cases": CASE_RESULTS,
    }

    json_out = REPORTS_DIR / "eval_results.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    csv_out = REPORTS_DIR / "scores_by_question.csv"
    fieldnames = [
        "id",
        "category",
        "input",
        "generated_sql",
        "ex_match",
        "latency_ms",
        "error",
    ]
    for m_name in METRIC_NAMES:
        fieldnames.extend([f"{m_name}_score", f"{m_name}_reason"])

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in CASE_RESULTS:
            row = {
                "id": item.get("id"),
                "category": item.get("category"),
                "input": item.get("input"),
                "generated_sql": item.get("generated_sql"),
                "ex_match": item.get("ex_match"),
                "latency_ms": item.get("latency_ms"),
                "error": item.get("error"),
            }
            metrics_dict = item.get("metrics", {})
            for m_name in METRIC_NAMES:
                m_info = metrics_dict.get(m_name, {})
                row[f"{m_name}_score"] = m_info.get("score")
                row[f"{m_name}_reason"] = m_info.get("reason")
            writer.writerow(row)

    md_lines = [
        "# Aloka Intelligence — Pytest DeepEval Summary",
        "",
        f"- **Cases Run:** {len(LATENCIES_MS)}",
        f"- **Latency P50:** {p50:.2f} ms",
        f"- **Latency P95:** {p95:.2f} ms",
        f"- **Latency Avg:** {avg:.2f} ms",
        "",
        "| DeepEval Metric | Avg Score | Evaluated |",
        "|---|---:|---:|",
    ]
    for m_name, stats in metric_summary.items():
        md_lines.append(f"| {m_name} | {stats['avg_score']:.4f} | {stats['count']} |")

    md_out = REPORTS_DIR / "summary.md"
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\n=== Aloka Pytest Eval Summary ===")
    print(f"Latency P50={p50:.2f}ms | P95={p95:.2f}ms | Avg={avg:.2f}ms")
    print(f"Saved reports: {csv_out}, {json_out}, {md_out}")
