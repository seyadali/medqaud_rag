# AGENTS.md

This repository is a small Python RAG project for MedQuAD-style medical question answering. The implementation is script-first rather than package-first: data processing, vector indexing, and evaluation live as standalone Python entry points.

## Project map

- [Readme.md](Readme.md): existing project landing file; keep this file minimal and link to the scripts below rather than duplicating their details.
- [data/create_test_set.py](data/create_test_set.py): builds a JSONL QA test set from a Hugging Face dataset, deduplicates by context hash, and samples unique contexts.
- [data/qdrant_ingestion.py](data/qdrant_ingestion.py): loads dataset contexts, deduplicates them, and ingests them into a Qdrant collection using LlamaIndex + Ollama embeddings.
- [data/rag_index.py](data/rag_index.py): configures the RAG index for Qdrant + Ollama and exposes the shared `index` object.
- [observability/rag_eval.py](observability/rag_eval.py): runs retrieval and judge-based evaluation with MLflow.
- [observability/eval_report_generator.py](observability/eval_report_generator.py): renders the evaluation summary HTML report.
- [enviroment.yml](enviroment.yml): environment definition; this repo appears to rely on a conda-style environment and local services, but the file is still a placeholder and should not be treated as complete project documentation.

## Working conventions

- Prefer script-oriented changes over new package structure unless the task truly requires it.
- Most settings are driven by environment variables loaded with `python-dotenv` via `load_dotenv()`; keep local values in a repo-root `.env` file instead of hard-coding them into scripts.
- The dataset defaults are medical QA oriented and use the MedQuAD grouped QA dataset (`pavanmantha/MedQuAD_Context_GroupedQA` by default).
- The main runtime dependencies are: `datasets`, `python-dotenv`, `llama-index`, `qdrant-client`, `mlflow`, and local service endpoints for Qdrant and Ollama.
- Configuration objects are dataclass-based and expose `from_env()` constructors; follow that pattern when adding new settings.

## Typical workflow

1. Create or refresh a testset:
   - `python data/create_test_set.py`
2. Ingest unique contexts into Qdrant:
   - `python data/qdrant_ingestion.py`
3. Build the RAG index used by queries/evaluation:
   - `python data/rag_index.py`
4. Run the evaluation pipeline:
   - `python observability/rag_eval.py`
5. Build the HTML report from evaluation output:
   - `python observability/eval_report_generator.py`

## Required runtime assumptions

- Qdrant must be running at `QDRANT_URL` (default: `http://localhost:6333`).
- Ollama must be running at `OLLAMA_BASE_URL` (default: `http://localhost:11434`) with the chosen embedding and LLM models pulled locally.
- MLflow tracking is used by the evaluation flow; set `MLFLOW_TRACKING_URI` and the experiment name in the environment if you are not using the default local endpoint.
- The index and evaluation code assume the collection name is `medquad_contexts` unless overridden in the environment.

## Repo-specific pitfalls

- This project does not currently look like a packaged Python module. Import paths are intentionally simple and script-based, so be careful when adding cross-directory imports.
- The evaluation script imports the shared index from `data/rag_index.py` by module name; if you run scripts from a different working directory, you may need to set `PYTHONPATH=.` or invoke them from the repository root so the model modules resolve correctly.
- Several scripts deduplicate contexts by hashing the raw text (`context_id` via SHA1). Keep that behavior in mind when changing record schema or IDs.
- The data pipeline is sensitive to empty or malformed `question_answer_pairs`; the ingestion/testset builders skip records that do not contain usable question/answer pairs.

## Editing guidance for AI agents

- Keep changes aligned with the existing dataclass + `from_env()` configuration style instead of introducing a new config system.
- If you add new environment settings, document them in the relevant script and keep defaults minimal and explicit.
- Prefer small, focused changes that preserve the script-first architecture; avoid creating an unnecessary package wrapper unless the repo clearly grows beyond this pattern.
- When modifying evaluation logic, keep the MLflow trace structure and `expected_context_id`/`expected_response` contract consistent with the existing Judge scorers.
- When touching the dataset pipeline, preserve deduplication and sampling semantics so the test set remains representative and deterministic under a fixed seed.

## Recommended next improvement

If this codebase grows, create a dedicated "development setup" document or a lightweight Makefile that wraps the common commands above. That is a better long-term home for run instructions than embedding them in each script or creating multiple overlapping instruction files.
