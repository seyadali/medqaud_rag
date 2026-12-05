from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import mlflow
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex
from mlflow.genai import scorer
from mlflow.genai.judges import make_judge

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.rag_index import index as rag_index

NO_CONTRADICTION_INSTRUCTIONS = (
    "The user asked the question in {{ inputs }}. A trusted reference answer is in {{ expectations }} "
    "under 'expected_response'. The candidate answer is the 'answer' field in {{ outputs }}. "
    "Is the candidate answer free of any claim that contradicts or is materially inconsistent with the reference answer? "
    "Answer yes if every claim in the candidate is consistent with the reference. "
    "Answer no if at least one claim is contradicted by the reference or would mislead the user. "
    "Do not penalize omissions, brevity, or stylistic differences."
)

COVERAGE_INSTRUCTIONS = (
    "The user asked the question in {{ inputs }}. A trusted reference answer is in {{ expectations }} "
    "under 'expected_response'. The candidate answer is the 'answer' field in {{ outputs }}. "
    "Does the candidate answer cover the key points of the reference answer needed to answer the question? "
    "Answer yes if the essential facts are present in substance, even if worded differently or more briefly. "
    "Answer no if an essential point is missing or replaced by unrelated content."
)


@dataclass(frozen=True)
class EvalConfig:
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

    @classmethod
    def from_env(cls) -> "EvalConfig":
        load_dotenv()
        limit = os.getenv("EVAL_LIMIT")
        return cls(
            tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
            experiment=os.getenv("MLFLOW_EXPERIMENT", "jev-rag-medquad"),
            testset_path=Path(os.getenv("TESTSET_PATH", "src/data/testset.jsonl")),
            results_path=Path(os.getenv("RESULTS_PATH", "src/data/eval_results.jsonl")),
            top_k=int(os.getenv("TOP_K", "5")),
            sparse_top_k=int(os.getenv("SPARSE_TOP_K", "20")),
            jev_model=f"gateway:/{os.getenv('JEV_GATEWAY_ENDPOINT', 'jev-decision-model')}",
            llm_judge_model=f"ollama:/{os.getenv('OLLAMA_JUDGE_MODEL', 'tinyllama')}",
            band_low=float(os.getenv("JEV_BAND_LOW", "0.2")),
            band_high=float(os.getenv("JEV_BAND_HIGH", "0.8")),
            limit=int(limit) if limit else None,
        )


class HybridRag:
    def __init__(self, index: VectorStoreIndex, top_k: int, sparse_top_k: int) -> None:
        self.engine = index.as_query_engine(
            vector_store_query_mode="hybrid",
            similarity_top_k=top_k,
            sparse_top_k=sparse_top_k,
        )

    def answer(self, question: str) -> dict:
        response = self.engine.query(question)
        sources = [
            {
                "context_id": n.node.metadata.get("context_id"),
                "score": round(float(n.score or 0.0), 4),
            }
            for n in response.source_nodes
        ]
        return {
            "answer": str(response).strip(),
            "context_ids": [s["context_id"] for s in sources],
            "sources": sources,
        }


class Judges:
    def __init__(self, jev_model: str, llm_model: str) -> None:
        self.jev_model = jev_model
        self.llm_model = llm_model

    def build(self) -> list:
        return [
            make_judge(
                name="jev_no_contradiction",
                model=self.jev_model,
                instructions=NO_CONTRADICTION_INSTRUCTIONS,
                feedback_value_type=bool,
            ),
            make_judge(
                name="jev_coverage",
                model=self.jev_model,
                instructions=COVERAGE_INSTRUCTIONS,
                feedback_value_type=bool,
            ),
            make_judge(
                name="llm_no_contradiction",
                model=self.llm_model,
                instructions=NO_CONTRADICTION_INSTRUCTIONS,
                feedback_value_type=bool,
            ),
            make_judge(
                name="llm_coverage",
                model=self.llm_model,
                instructions=COVERAGE_INSTRUCTIONS,
                feedback_value_type=bool,
            ),
            self.retrieval_hit,
            self.retrieval_rank,
        ]

    @staticmethod
    @scorer
    def retrieval_hit(outputs: dict, expectations: dict) -> bool:
        return expectations["expected_context_id"] in outputs["context_ids"]

    @staticmethod
    @scorer
    def retrieval_rank(outputs: dict, expectations: dict) -> int:
        ids = outputs["context_ids"]
        cid = expectations["expected_context_id"]
        return ids.index(cid) + 1 if cid in ids else 0


class Testset:
    def __init__(self, path: Path, limit: int | None) -> None:
        self.path = path
        self.limit = limit

    def load(self) -> list[dict]:
        rows = [json.loads(line) for line in self.path.open(encoding="utf-8")]
        return rows[: self.limit] if self.limit else rows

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


class Analyzer:
    PAIRS = (
        ("jev_no_contradiction", "llm_no_contradiction"),
        ("jev_coverage", "llm_coverage"),
    )

    def __init__(self, config: EvalConfig, rows: list[dict]) -> None:
        self.config = config
        self.by_question = {r["question"]: r["id"] for r in rows}

    @staticmethod
    def _question(trace) -> str:
        try:
            return json.loads(trace.data.request)["question"]
        except Exception:
            return str(trace.data.request)

    def _record(self, trace) -> dict:
        rec = {
            "id": self.by_question.get(self._question(trace)),
            "trace_id": trace.info.trace_id,
        }
        for a in trace.info.assessments:
            if not hasattr(a, "value") or a.name not in {
                n for pair in self.PAIRS for n in pair
            } | {"retrieval_hit", "retrieval_rank"}:
                continue
            rec[a.name] = a.value
            if a.metadata and "typesafe.probability" in a.metadata:
                rec[f"{a.name}_prob"] = float(a.metadata["typesafe.probability"])
            if getattr(a, "rationale", None):
                rec[f"{a.name}_rationale"] = a.rationale
        return rec

    def run(self, run_id: str) -> dict:
        traces = mlflow.search_traces(
            run_id=run_id, return_type="list", max_results=1000
        )
        records = [self._record(t) for t in traces]
        metrics: dict[str, float] = {}
        for jev, llm in self.PAIRS:
            scored = [r for r in records if jev in r and llm in r]
            if not scored:
                continue
            agree = sum(r[jev] == r[llm] for r in scored)
            band = [
                r
                for r in scored
                if f"{jev}_prob" in r
                and self.config.band_low <= r[f"{jev}_prob"] <= self.config.band_high
            ]
            routed_agree = sum(
                (r[llm] if r in band else r[jev]) == r[llm] for r in scored
            )
            metrics[f"{jev}/agreement_with_llm"] = agree / len(scored)
            metrics[f"{jev}/uncertain_fraction"] = len(band) / len(scored)
            metrics[f"{jev}/agreement_after_routing"] = routed_agree / len(scored)
        self.config.results_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config.results_path.open("w", encoding="utf-8") as fh:
            for r in sorted(records, key=lambda x: x["id"] or ""):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return metrics


class RagEvaluation:
    def __init__(self, config: EvalConfig) -> None:
        self.config = config

    def run(self) -> None:
        mlflow.set_tracking_uri(self.config.tracking_uri)
        mlflow.set_experiment(self.config.experiment)
        mlflow.llama_index.autolog()

        rows = Testset(self.config.testset_path, self.config.limit).load()
        rag = HybridRag(rag_index, self.config.top_k, self.config.sparse_top_k)

        def predict_fn(question: str) -> dict:
            return rag.answer(question)

        with mlflow.start_run(run_name="hybrid-rag-jev-eval") as run:
            mlflow.log_params(
                {
                    "top_k": self.config.top_k,
                    "sparse_top_k": self.config.sparse_top_k,
                    "n_examples": len(rows),
                }
            )
            model_path = (REPO_ROOT / "data" / "rag_index.py").resolve()
            model_info = mlflow.llama_index.log_model(
                str(model_path),
                name="rag_index",
                engine_type="query",
                input_example=rows[0]["question"],
            )
            result = mlflow.genai.evaluate(
                data=Testset.to_eval_data(rows),
                predict_fn=predict_fn,
                scorers=Judges(
                    self.config.jev_model, self.config.llm_judge_model
                ).build(),
                model_id=model_info.model_id,
            )
            extra = Analyzer(self.config, rows).run(run.info.run_id)
            mlflow.log_metrics(extra)

        print(json.dumps({**result.metrics, **extra}, indent=2))
        print(f"per-example results -> {self.config.results_path}")


if __name__ == "__main__":
    RagEvaluation(EvalConfig.from_env()).run()
