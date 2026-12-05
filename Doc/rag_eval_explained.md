# rag_eval.py Explained

This script runs the retrieval-and-judging evaluation loop for the MedQuAD pipeline.

It does four main jobs:

- loads a test set of QA questions and expected answers
- uses a hybrid query engine to retrieve candidate contexts
- runs multiple judges to score answer quality and retrieval quality
- writes MLflow traces and summary metrics for analysis

---

## 1) Imports and module setup

```python
from __future__ import annotations
```

- Enables modern type hints without some forward-reference issues.

```python
import json
import os
from dataclasses import dataclass
from pathlib import Path
```

- `json` reads and writes JSON payloads for test data and evaluation traces.
- `os` reads environment settings.
- `Path` handles local file paths cleanly.
- `dataclass` defines the evaluation configuration object.

```python
import mlflow
```

- MLflow is the tracking backend for evaluation runs.
- It stores experiments, models, traces, and scores.

```python
from dotenv import load_dotenv
```

- Loads values from `.env` so the evaluation is configurable without hard-coded local settings.

```python
from llama_index.core import VectorStoreIndex
```

- `VectorStoreIndex` is the type for the shared retrieval index imported from the other script.

```python
from mlflow.genai import scorer
from mlflow.genai.judges import make_judge
```

- Provides the MLflow Generative AI judge utilities.
- These are used to create automated evaluators for answer quality.

```python
from rag_index import index as rag_index
```

- Imports the shared Qdrant + Ollama retrieval index from the index module.
- This keeps the retrieval layer consistent across the entire evaluation workflow.

---

## 2) Judge instructions

```python
NO_CONTRADICTION_INSTRUCTIONS = (
    "The user asked the question in {{ inputs }}. A trusted reference answer is in {{ expectations }} "
    "under 'expected_response'. The candidate answer is the 'answer' field in {{ outputs }}. "
    "Is the candidate answer free of any claim that contradicts or is materially inconsistent with the reference answer? "
    "Answer yes if every claim in the candidate is consistent with the reference. "
    "Answer no if at least one claim is contradicted by the reference or would mislead the user. "
    "Do not penalize omissions, brevity, or stylistic differences."
)
```

- Defines a prompt for a judge that checks factual consistency.
- It tells the model to compare the generated answer against the expected reference answer.
- Output is judged as `true` or `false` based on contradiction risk.

```python
COVERAGE_INSTRUCTIONS = (
    "The user asked the question in {{ inputs }}. A trusted reference answer is in {{ expectations }} "
    "under 'expected_response'. The candidate answer is the 'answer' field in {{ outputs }}. "
    "Does the candidate answer cover the key points of the reference answer needed to answer the question? "
    "Answer yes if the essential facts are present in substance, even if worded differently or more briefly. "
    "Answer no if an essential point is missing or replaced by unrelated content."
)
```

- Defines a second judge that checks whether the answer covers the necessary facts.
- This is a content-coverage test, not just a contradiction check.

These prompts are the core of the judge-based evaluation logic.

---

## 3) Evaluation configuration

```python
@dataclass(frozen=True)
class EvalConfig:
```

- Stores environment-driven evaluation settings.
- Keeps the script’s runtime state in one typed container.

```python
    tracking_uri: str
    experiment: str
    testset_path: Path
    results_path: Path
    top_k: int
    sparse_top_k: int
    jev_model: str
    llm_judge_model: str
    band_low: float
    band_high: float
    limit: int | None
```

These determine where results are stored and how retrieval is evaluated:

- `tracking_uri`: MLflow backend endpoint
- `experiment`: experiment name in MLflow
- `testset_path`: source JSONL dataset
- `results_path`: per-trace output file
- `top_k`: dense retrieval top-k neighbors
- `sparse_top_k`: sparse retrieval candidate count
- `jev_model`: judge backend model identity
- `llm_judge_model`: LLM judge model name
- `band_low` and `band_high`: uncertainty band for routing logic
- `limit`: optional cap on number of rows evaluated

```python
    @classmethod
    def from_env(cls) -> "EvalConfig":
```

- Creates config values from `.env` variables and defaults.

```python
        limit = os.getenv("EVAL_LIMIT")
```

- Reads an optional limit for the test run.
- If nothing is set, `limit` stays `None`.

```python
tracking_uri = (os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),)
experiment = (os.getenv("MLFLOW_EXPERIMENT", "jev-rag-medquad"),)
testset_path = (Path(os.getenv("TESTSET_PATH", "src/data/testset.jsonl")),)
results_path = (Path(os.getenv("RESULTS_PATH", "src/data/eval_results.jsonl")),)
top_k = (int(os.getenv("TOP_K", "5")),)
sparse_top_k = (int(os.getenv("SPARSE_TOP_K", "20")),)
jev_model = (f"gateway:/{os.getenv('JEV_GATEWAY_ENDPOINT', 'jev-decision-model')}",)
llm_judge_model = (f"ollama:/{os.getenv('OLLAMA_JUDGE_MODEL', 'granite4.2:latest')}",)
band_low = (float(os.getenv("JEV_BAND_LOW", "0.2")),)
band_high = (float(os.getenv("JEV_BAND_HIGH", "0.8")),)
limit = (int(limit) if limit else None,)
```

- Pulls all runtime configuration from env variables with reasonable defaults.
- Keeps the evaluation stack flexible across local and remote services.

---

## 4) Hybrid retrieval query engine

```python
class HybridRag:
    def __init__(self, index: VectorStoreIndex, top_k: int, sparse_top_k: int) -> None:
        self.engine = index.as_query_engine(
            vector_store_query_mode="hybrid",
            similarity_top_k=top_k,
            sparse_top_k=sparse_top_k,
        )
```

- Creates a LlamaIndex query engine that uses hybrid retrieval.
- `vector_store_query_mode="hybrid"` combines dense vector retrieval and sparse search.
- `similarity_top_k` sets how many dense matches are considered.
- `sparse_top_k` sets the sparse retrieval candidate count.

```python
    def answer(self, question: str) -> dict:
        response = self.engine.query(question)
```

- Sends a question to the retrieval engine and gets a response plus source nodes.

```python
        sources = [
            {
                "context_id": n.node.metadata.get("context_id"),
                "score": round(float(n.score or 0.0), 4),
            }
            for n in response.source_nodes
        ]
```

- Extracts the retrieved context IDs and similarity scores from the returned source nodes.
- Each source becomes a lightweight record for later retrieval metrics.

```python
        return {
            "answer": str(response).strip(),
            "context_ids": [s["context_id"] for s in sources],
            "sources": sources,
        }
```

- Returns a plain dict containing:
  - the final answer string
  - a list of retrieved context IDs
  - raw source metadata and scores

This output is later used as the prediction function for MLflow evaluation.

---

## 5) Judges for correctness and retrieval quality

```python
class Judges:
    def __init__(self, jev_model: str, llm_model: str) -> None:
        self.jev_model = jev_model
        self.llm_model = llm_model
```

- Holds the judge instance configuration for both the Jev model and the text-based LLM judge.

```python
    def build(self) -> list:
        return [
            make_judge(...),
            make_judge(...),
            make_judge(...),
            make_judge(...),
            self.retrieval_hit,
            self.retrieval_rank,
        ]
```

- Builds a list of per-example scorers:
  - Jev contradiction judge
  - Jev coverage judge
  - LLM contradiction judge
  - LLM coverage judge
  - retrieval hit check
  - retrieval rank check

```python
    @staticmethod
    @scorer
    def retrieval_hit(outputs: dict, expectations: dict) -> bool:
        return expectations["expected_context_id"] in outputs["context_ids"]
```

- Checks whether the expected gold context appears in the retrieved context IDs.
- This is a binary retrieval hit metric.

```python
    @staticmethod
    @scorer
    def retrieval_rank(outputs: dict, expectations: dict) -> int:
        ids = outputs["context_ids"]
        cid = expectations["expected_context_id"]
        return ids.index(cid) + 1 if cid in ids else 0
```

- Returns the rank of the gold context if it is found.
- If missing, returns `0` to represent a miss.

These scorers turn the raw retrieval response into measurable evaluation outputs.

---

## 6) Loading and reshaping the test set

```python
class Testset:
    def __init__(self, path: Path, limit: int | None) -> None:
        self.path = path
        self.limit = limit
```

- Wraps the JSONL test file and optional row cap.

```python
    def load(self) -> list[dict]:
        rows = [json.loads(line) for line in self.path.open(encoding="utf-8")]
        return rows[: self.limit] if self.limit else rows
```

- Reads all JSON lines from the test set file.
- If `limit` is set, it truncates the evaluation to the first N examples.

```python
    @staticmethod
    def to_eval_data(rows: list[dict]) -> list[dict]:
        return [
            {
                "inputs": {"question": r["question"]},
                "expectations": {
                    "expected_response": r["answer"],
                    "expected_context_id": r["context_id"],
                },
            }
            for r in rows
        ]
```

- Converts each test row into the exact structure MLflow expects for evaluation.
- `inputs` contains the user question.
- `expectations` contains the expected answer and the expected context identifier.

This contract is essential for the judge scoring logic.

---

## 7) Analyzer extracts metrics from MLflow traces

```python
class Analyzer:
    PAIRS = (
        ("jev_no_contradiction", "llm_no_contradiction"),
        ("jev_coverage", "llm_coverage"),
    )
```

- Defines the comparison pairs used when checking judge agreement.
- The analyzer compares Jev verdicts against the text judge verdicts.

```python
    def __init__(self, config: EvalConfig, rows: list[dict]) -> None:
        self.config = config
        self.by_question = {r["question"]: r["id"] for r in rows}
```

- Builds a question-to-ID lookup so trace records can be matched back to source questions.

```python
    @staticmethod
    def _question(trace) -> str:
        try:
            return json.loads(trace.data.request)["question"]
        except Exception:
            return str(trace.data.request)
```

- Extracts the question from a trace payload.
- If parsing fails, it falls back to the raw request string.

```python
    def _record(self, trace) -> dict:
```

- Converts an MLflow trace into a flattened record with fields such as:
  - question ID
  - trace ID
  - judge verdicts
  - probability values
  - rationales

This is the data later used to produce summary metrics and HTML reports.

---

## 8) Running the evaluation

```python
class RagEvaluation:
    def __init__(self, config: EvalConfig) -> None:
        self.config = config
```

- Encapsulates the full evaluation execution.

```python
    def run(self) -> None:
        mlflow.set_tracking_uri(self.config.tracking_uri)
        mlflow.set_experiment(self.config.experiment)
        mlflow.llama_index.autolog()
```

- Connects to the configured MLflow server.
- Enables autologging for LlamaIndex so traces and model metadata are stored automatically.

```python
        rows = Testset(self.config.testset_path, self.config.limit).load()
        rag = HybridRag(rag_index, self.config.top_k, self.config.sparse_top_k)
```

- Loads the test rows and creates the hybrid RAG query engine.

```python
        def predict_fn(question: str) -> dict:
            return rag.answer(question)
```

- Wraps the retrieval engine as a prediction function fit for MLflow evaluation.

```python
        with mlflow.start_run(run_name="hybrid-rag-jev-eval") as run:
```

- Starts a fresh MLflow run to capture evaluation state and traces.

```python
mlflow.log_params({...})
```

- Logs the run parameters such as `top_k`, `sparse_top_k`, and sample size.

```python
            model_info = mlflow.llama_index.log_model(...)
```

- Saves the query index model metadata to MLflow and captures the model ID.

```python
            result = mlflow.genai.evaluate(
                data=Testset.to_eval_data(rows),
                predict_fn=predict_fn,
                scorers=Judges(...).build(),
                model_id=model_info.model_id,
            )
```

- Runs the actual evaluation pipeline.
- Every question is sent to the retrieval engine, the answer is scored, and each judge returns a verdict.

```python
            extra = Analyzer(self.config, rows).run(run.info.run_id)
            mlflow.log_metrics(extra)
```

- Pulls trace-level scores back out of MLflow and stores aggregate metrics as log metrics.

```python
        print(json.dumps({**result.metrics, **extra}, indent=2))
        print(f"per-example results -> {self.config.results_path}")
```

- Prints the summary metrics and reveals where the per-trace record file was written.

---

## 9) Script entry point

```python
if __name__ == "__main__":
    RagEvaluation(EvalConfig.from_env()).run()
```

- Runs the evaluation when the script is invoked directly.
- It reads all configuration from `.env` and executes the full judge-backed evaluation cycle.

---

## 10) Why this script matters

This is the evaluation engine for the whole MedQuAD RAG project.

It merges together:

- retrieval quality
- answer correctness
- judge agreement
- MLflow trace capture

The result is a measurable assessment of whether the hybrid retriever and answer generation stack are actually producing high-quality medical QA responses.
