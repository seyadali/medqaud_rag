---
name: medquad-rag-workflow
description: 'MedQuAD RAG pipeline workflow: create a test set, ingest unique contexts into Qdrant, build the query index, run MLflow evaluation, and render the HTML report. Use for dataset refreshes, retrieval quality checks, and evaluation/reporting in this repository.'
argument-hint: 'What should this workflow produce?'
user-invocable: true
disable-model-invocation: false
---

# MedQuAD RAG Workflow

## When to Use
- Refresh or rebuild the QA test set from the MedQuAD dataset.
- Load new unique contexts into the Qdrant vector store.
- Validate the shared index used by retrieval and evaluation.
- Run a full RAG evaluation pass with MLflow and produce the HTML summary report.

## Project Conventions
- This repo is script-first, not package-first; keep changes aligned with the existing standalone Python entry points.
- Most settings are environment-driven through `python-dotenv` and a repo-root `.env` file.
- The default dataset is `pavanmantha/MedQuAD_Context_GroupedQA` and the default collection is `medquad_contexts`.
- Qdrant and Ollama are expected to be running locally before the workflow starts.
- Prefer running commands from the repository root so imports resolve consistently.

## Procedure

1. Confirm local dependencies are running.
   - Qdrant at `QDRANT_URL` (default `http://localhost:6333`)
   - Ollama at `OLLAMA_BASE_URL` (default `http://localhost:11434`)
   - Optional MLflow tracking endpoint configured via `MLFLOW_TRACKING_URI`

2. Create or refresh the evaluation test set.
   - Run: `python data/create_test_set.py`
   - This deduplicates by context hash, keeps unique contexts, and writes a JSONL testset file.

3. Ingest the source contexts into Qdrant.
   - Run: `python data/qdrant_ingestion.py`
   - Use `RECREATE_COLLECTION=true` when you want a clean rebuild.
   - The script deduplicates contexts before insertion.

4. Build the shared retrieval index.
   - Run: `python data/rag_index.py`
   - This configures the LlamaIndex settings for the Qdrant collection and exposes the shared `index` object.

5. Run the evaluation pipeline.
   - Run: `python observability/rag_eval.py`
   - This loads the test set, queries the hybrid RAG engine, scores retrieval and judge outputs, and logs traces to MLflow.

6. Generate the HTML results summary.
   - Run: `python observability/eval_report_generator.py`
   - This renders a visual report from the saved evaluation output.

## Decision Points
- If a collection should be rebuilt from scratch, set `RECREATE_COLLECTION=true` before ingestion.
- Use `TESTSET_SIZE` and `TESTSET_SEED` to control sample size and reproducibility for the QA set.
- If scripts fail due to import resolution, run them from the repo root or set `PYTHONPATH=.`.
- If a custom endpoint or collection name is needed, override the appropriate environment variables rather than hard-coding values.

## Completion Checklist
- The test set file exists and contains unique question-answer records.
- The Qdrant collection has the expected unique context count.
- The shared RAG index loads without import or configuration errors.
- MLflow evaluation completes and produces traces/results.
- The HTML report is written successfully and reflects the latest run.

## Quality Bar
- Keep the script-first architecture intact; do not introduce a package layer unless the project truly outgrows it.
- Preserve deduplication and sampling semantics so the dataset remains deterministic under a fixed seed.
- Keep the evaluation contract consistent with the existing `expected_context_id` and `expected_response` fields.
- Prefer small, targeted changes over broad refactors.
