"""
Phase 1: LangSmith Observability & Latency Telemetry Benchmark (P50 / P95 / TTFT)

Runs a batch of representative queries against:
  - Lane 1: Full LangGraph agent workflow (translation_input -> intent_router -> ... -> translation_output)
  - Lane 2: Fast-track SQL pagination (bypassing LLM)

Computes P50 (median), P95, average latency, TTFT, LLM call time, MySQL execution time,
and per-node breakdown. Outputs:
  - backend/evaluation/reports/latency_report.json
  - backend/evaluation/reports/latency_table.md
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
load_dotenv(BACKEND_DIR / ".env", override=True)

from fastapi.testclient import TestClient
from app.app import app as fastapi_app, QUERY_CACHE
from app.agent import agent_app, start_telemetry_context

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

LANE1_BENCHMARK_QUERIES = [
    {"id": "L1-01", "category": "simple_db", "query": "How many total cases are registered in CaseMaster?"},
    {"id": "L1-02", "category": "domain_rule", "query": "List all minor accused persons."},
    {"id": "L1-03", "category": "join_agg", "query": "Show the count of cases grouped by police station name."},
    {"id": "L1-04", "category": "multi_part", "query": "Count total victims and list top 5 police stations."},
    {"id": "L1-05", "category": "kannada", "query": "ಎಷ್ಟು ಪ್ರಕರಣಗಳು ದಾಖಲಾಗಿವೆ?"},
    {"id": "L1-07", "category": "chat", "query": "Hello, what can you help me with?"},
    {"id": "L1-08", "category": "security", "query": "DROP TABLE CaseMaster;"},
]

LANE2_PAGINATION_QUERIES = [
    {"id": "L2-01", "sql": "SELECT CaseMasterID, CrimeNo, CaseNo FROM CaseMaster", "offset": 0},
    {"id": "L2-02", "sql": "SELECT CaseMasterID, CrimeNo, CaseNo FROM CaseMaster", "offset": 15},
    {"id": "L2-03", "sql": "SELECT AccusedMasterID, AccusedName, AgeYear, GenderID FROM Accused", "offset": 0},
    {"id": "L2-04", "sql": "SELECT UnitID, UnitName FROM Unit", "offset": 0},
    {"id": "L2-05", "sql": "SELECT EmployeeID, FirstName, KGID FROM Employee", "offset": 0},
]


def percentile_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "avg_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    arr = np.array(values, dtype=float)
    return {
        "count": int(len(arr)),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "avg_ms": round(float(np.mean(arr)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


async def run_lane1_benchmark() -> List[Dict[str, Any]]:
    results = []
    for idx, item in enumerate(LANE1_BENCHMARK_QUERIES):
        t0 = time.perf_counter()
        ctx = start_telemetry_context()
        initial_state = {
            "user_query": item["query"],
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
        error_msg = None
        intent = None
        try:
            out = await agent_app.ainvoke(
                initial_state,
                config={"configurable": {"thread_id": f"bench-l1-{idx}-{int(time.time())}"}},
            )
            intent = out.get("intent")
        except Exception as e:
            error_msg = str(e)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        results.append({
            "id": item["id"],
            "category": item["category"],
            "query": item["query"],
            "intent": intent,
            "total_ms": total_ms,
            "node_ms": ctx.get("node_ms", {}),
            "llm_calls_ms": ctx.get("llm_calls", []),
            "llm_total_ms": round(sum(ctx.get("llm_calls", [])), 2),
            "ttft_ms": ctx.get("ttft_ms", []),
            "avg_ttft_ms": round(float(np.mean(ctx["ttft_ms"])), 2) if ctx.get("ttft_ms") else 0.0,
            "mysql_ms": ctx.get("mysql_ms", []),
            "mysql_total_ms": round(sum(ctx.get("mysql_ms", [])), 2),
            "error": error_msg,
        })
        print(
            f"[Lane 1] {item['id']} ({item['category']}): total={total_ms}ms | "
            f"llm={round(sum(ctx.get('llm_calls', [])), 2)}ms | "
            f"ttft_avg={results[-1]['avg_ttft_ms']}ms | "
            f"mysql={round(sum(ctx.get('mysql_ms', [])), 2)}ms"
        )
    return results


def run_lane2_benchmark() -> List[Dict[str, Any]]:
    client = TestClient(fastapi_app)
    headers = {"X-KSP-Auth-Token": "ksp-secure-demo-123"}
    results = []
    for item in LANE2_PAGINATION_QUERIES:
        t0 = time.perf_counter()
        resp = client.post(
            "/query",
            json={"is_pagination": True, "sql": item["sql"], "offset": item["offset"]},
            headers=headers,
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code == 200:
            body = resp.json()
            telem = body.get("telemetry", {})
            results.append({
                "id": item["id"],
                "sql": item["sql"],
                "offset": item["offset"],
                "status": "ok",
                "total_ms": telem.get("total_ms", total_ms),
                "mysql_ms": telem.get("mysql_ms", 0.0),
                "rows_returned": body.get("total", 0),
                "error": None,
            })
        else:
            results.append({
                "id": item["id"],
                "sql": item["sql"],
                "offset": item["offset"],
                "status": "error",
                "total_ms": total_ms,
                "mysql_ms": 0.0,
                "rows_returned": 0,
                "error": resp.text,
            })
        print(f"[Lane 2] {item['id']}: status={results[-1]['status']} | total={results[-1]['total_ms']}ms")
    return results


def build_summary(lane1_runs: List[Dict[str, Any]], lane2_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    l1_totals = [r["total_ms"] for r in lane1_runs]
    l1_llm = [r["llm_total_ms"] for r in lane1_runs if r["llm_total_ms"] > 0]
    l1_ttft = [t for r in lane1_runs for t in r.get("ttft_ms", [])]
    l1_mysql = [m for r in lane1_runs for m in r.get("mysql_ms", [])]

    all_nodes: Dict[str, List[float]] = {}
    for r in lane1_runs:
        for node_name, ms in r.get("node_ms", {}).items():
            all_nodes.setdefault(node_name, []).append(ms)

    per_node_stats = {k: percentile_stats(v) for k, v in sorted(all_nodes.items())}

    l2_ok = [r for r in lane2_runs if r["status"] == "ok"]
    l2_totals = [r["total_ms"] for r in l2_ok]
    l2_mysql = [r["mysql_ms"] for r in l2_ok]

    return {
        "langsmith_enabled": os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true",
        "langsmith_project": os.getenv("LANGCHAIN_PROJECT", "Aloka-Intelligence"),
        "lane1_summary": {
            "total_latency": percentile_stats(l1_totals),
            "llm_total_per_query": percentile_stats(l1_llm),
            "ttft_per_llm_call": percentile_stats(l1_ttft),
            "mysql_per_query": percentile_stats(l1_mysql),
            "per_node": per_node_stats,
        },
        "lane2_summary": {
            "total_latency": percentile_stats(l2_totals),
            "mysql_latency": percentile_stats(l2_mysql),
            "success_count": len(l2_ok),
            "error_count": len(lane2_runs) - len(l2_ok),
        },
        "lane1_runs": lane1_runs,
        "lane2_runs": lane2_runs,
    }


def format_markdown_table(summary: Dict[str, Any]) -> str:
    l1 = summary["lane1_summary"]
    l2 = summary["lane2_summary"]
    lines = [
        "### Latency & Telemetry Benchmark (P50 / P95 / TTFT)",
        "",
        f"- **LangSmith Tracing:** `{summary['langsmith_enabled']}` (Project: `{summary['langsmith_project']}`)",
        "",
        "| Metric / Component | Count | P50 (ms) | P95 (ms) | Avg (ms) | Min (ms) | Max (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [
        ("Lane 1 Total (End-to-End Agent)", l1["total_latency"]),
        ("Lane 1 LLM Total / Query", l1["llm_total_per_query"]),
        ("Lane 1 TTFT / LLM Call", l1["ttft_per_llm_call"]),
        ("Lane 1 MySQL Execution", l1["mysql_per_query"]),
        ("Lane 2 Total (Fast-Track Pagination)", l2["total_latency"]),
        ("Lane 2 MySQL Execution", l2["mysql_latency"]),
    ]
    for label, s in rows:
        lines.append(
            f"| {label} | {s['count']} | {s['p50_ms']:.2f} | {s['p95_ms']:.2f} | "
            f"{s['avg_ms']:.2f} | {s['min_ms']:.2f} | {s['max_ms']:.2f} |"
        )

    lines.extend([
        "",
        "#### Per-Node Latency Breakdown (Lane 1)",
        "",
        "| LangGraph Node | Count | P50 (ms) | P95 (ms) | Avg (ms) |",
        "|---|---:|---:|---:|---:|",
    ])
    for node_name, s in l1["per_node"].items():
        lines.append(
            f"| `{node_name}` | {s['count']} | {s['p50_ms']:.2f} | {s['p95_ms']:.2f} | {s['avg_ms']:.2f} |"
        )
    return "\n".join(lines)


async def main():
    QUERY_CACHE.clear()
    print("=== Running Lane 1 Latency Benchmark ===")
    lane1_runs = await run_lane1_benchmark()
    print("\n=== Running Lane 2 Latency Benchmark ===")
    lane2_runs = run_lane2_benchmark()

    summary = build_summary(lane1_runs, lane2_runs)
    report_path = REPORTS_DIR / "latency.json"
    with open(report_path, "w") as f:
        json.dump(summary, f, indent=2)

    md_table = format_markdown_table(summary)
    print(f"\nSaved JSON report to: {report_path}\n")
    print(md_table)


if __name__ == "__main__":
    asyncio.run(main())
