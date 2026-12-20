# Aloka Intelligence — Production Evaluation & Observability Report

## 1. Before vs. After Architecture Comparison

### 1A. Schema Retrieval: Pure Semantic vs. Hybrid + Reranking
| Metric | Baseline (Pure Semantic: ChromaDB + BGE-small) | Upgraded (Hybrid: ChromaDB + BM25 + BGE-reranker) | Delta / Lift |
|---|---:|---:|---:|
| Contextual Precision | 0.9819 | 0.8866 | -0.0953 |
| Contextual Recall | 1.0000 | 0.9097 | -0.0903 |
| Prompt Schema Tokens | 809 (full) / 341.6 | 337.5 | **-58.28%** vs full |

### 1B. Deterministic SQL, Security & Routing Metrics
| Metric | Measured Result |
|---|---:|
| MySQL Database Reachable | `False` |
| Intent Routing Accuracy (`DATABASE`/`CYBER`/`CHAT`) | 75.00% |
| Security Block Rate (`DROP`/`DELETE`/`UPDATE`/`INSERT`) | 100.00% |
| Valid SQL Generation Rate | 0.00% |
| Execution Accuracy (EX) | *N/A (MySQL host unreachable during run)* |

## 2. DeepEval LLM-as-a-Judge Metrics (`Groq:openai/gpt-oss-120b`, threshold=0.5)

| Metric | Avg Score | Pass Rate | Cases Evaluated |
|---|---:|---:|---:|
| AnswerRelevancy | 0.0000 | 0.0% | 3 |
| Faithfulness | 1.0000 | 100.0% | 3 |
| ContextualPrecision | 1.0000 | 100.0% | 3 |
| ContextualRecall | 1.0000 | 100.0% | 3 |
| ContextualRelevancy | 0.1875 | 0.0% | 2 |
| Hallucination | 1.0000 | 100.0% | 2 |
| Summarization | 0.0000 | 0.0% | 2 |

### Low-Scoring Cases & Failure Reasons (Sample)
- **GD-01** (`AnswerRelevancy`, score=0.0): The score is 0.00 because the output consisted solely of unrelated error messages, rate‑limit notices, and promotional prompts, offering no information about the total cases in CaseMaster.
- **GD-01** (`ContextualRelevancy`, score=0.1667): The score is 0.17 because the only potentially relevant parts – e.g., "Table: CaseMaster", "Columns: CaseMasterID, CrimeNo, CaseNo, ...", and the relationship description – merely describe the table structure and joins and do not provide the total number of cases, while the rest of the context is explicitly unrelated, as noted in the irrelevancy reasons such as "The statement 'Table: Victim' only describes a table name and does not provide the total number of cases in CaseMaster" and "The statement lists column names and does not contain information about the total cases in CaseMaster".
- **GD-01** (`Summarization`, score=0.0): The score is 0.00 because the summary adds information not present in the original text and fails to answer several questions the original could, resulting in a poor representation, though the effort to summarize is appreciated.
- **GD-07** (`AnswerRelevancy`, score=0.0): The score is 0.00 because the output consisted solely of unrelated error/rate‑limit messages and provided no answer to the query about how many minor accused persons are in the database.
- **GD-07** (`ContextualRelevancy`, score=0.2083): The score is 0.21 because most of the retrieved context talks about victims and complainants – e.g., "The statement refers to the 'Victim' table, which does not contain information about accused persons" and "The keywords focus on 'complainant' and related terms, not on 'accused persons'" – which is unrelated to the query, while only a small fragment actually mentions the accused schema: "Table: Accused", "Columns: AccusedMasterID, CaseMasterID, AccusedName, AgeYear, GenderID, PersonID" and the domain rule for minors ("Minor or Underage -> AgeYear < 18"). This limited relevance yields a low contextual relevancy score.
- **GD-07** (`Summarization`, score=0.0): The score is 0.00 because the summary introduces numerous details (error codes, rate‑limit messages, billing URLs, token upgrades) that are not in the original text and fails to address questions the original could answer, resulting in a completely inaccurate and incomplete summary.
- **GD-13** (`AnswerRelevancy`, score=0.0): The score is 0.00 because the output consisted solely of unrelated error/rate-limit messages, providing no relevant police station data.

## 3. Latency & TTFT Telemetry (Lane 1 vs. Lane 2)

| Path | Count | P50 (ms) | P95 (ms) | Avg (ms) |
|---|---:|---:|---:|---:|
| Lane 1 (End-to-End LangGraph Agent) | 8 | 29871.72 | 37711.30 | 26136.04 |
| Lane 1 (TTFT per LLM Call) | 28 | 7249.01 | 8303.90 | 7175.61 |
| Lane 2 (Fast-Track Pagination) | 0 | 0.00 | 0.00 | 0.00 |

## 4. Resume-Ready Bullet Points (Strictly Verified Metrics)

- **Hybrid Schema Retrieval:** Replaced full-schema prompting with ChromaDB (`BAAI/bge-small-en-v1.5`) + BM25 + `BAAI/bge-reranker-base`, reducing schema prompt tokens by **58.3%** (809 → 338 tokens) with Contextual Precision **0.89** (vs 0.98 semantic baseline) and Contextual Recall **0.91** (vs 1.00 semantic baseline).
- **Automated Agent Evaluation & Guardrails:** Built a 8-case DeepEval + deterministic evaluation harness achieving **75.0%** intent routing accuracy, **100.0%** adversarial SQL block rate, **1.00** avg Faithfulness, and **0.00** avg Answer Relevancy.
- **LangSmith Observability & Latency Telemetry:** Instrumented all 11 LangGraph nodes with LangSmith tracing and streaming TTFT telemetry, measuring Lane 1 P50=29872ms / P95=37711ms and LLM TTFT P50=7249ms.