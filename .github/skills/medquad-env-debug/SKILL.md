---
name: medquad-env-debug
description: 'Diagnose MedQuAD environment and local-service issues: confirm Qdrant and Ollama are reachable, validate model names, check dotenv settings, and isolate import-path or environment-variable problems before rerunning the pipeline. Use when the dataset or retrieval flow fails because the local environment is not configured correctly.'
argument-hint: 'What environment problem should I diagnose?'
user-invocable: true
disable-model-invocation: false
---

# MedQuAD Environment Debugging

## When to Use
- Scripts fail because Qdrant or Ollama is offline or misconfigured.
- Model names or endpoint URLs do not match the local services.
- Imports fail because the command is being run from the wrong directory.
- Environment variables are missing or set incorrectly for dataset, collection, or MLflow settings.

## Local System Assumptions
- Qdrant should be available at `QDRANT_URL` (default `http://localhost:6333`).
- Ollama should be available at `OLLAMA_BASE_URL` (default `http://localhost:11434`).
- Model names must exist locally in Ollama before embedding or LLM calls are made.
- MLflow tracking should be reachable when evaluation runs are attempted.

## Debugging Procedure

1. Check the environment source.
   - Confirm the repo-root `.env` file exists and contains the expected values.
   - Prefer environment variables over hard-coded paths or service URLs.
   - Validate that `python-dotenv` is actually being loaded via `load_dotenv()` in the scripts.

2. Check service reachability.
   - Verify Qdrant responds at `QDRANT_URL`.
   - Verify Ollama responds at `OLLAMA_BASE_URL`.
   - If either service is unavailable, fix the local service before continuing.

3. Validate model configuration.
   - Confirm the embedding model is installed in Ollama and matches `OLLAMA_EMBED_MODEL`.
   - Confirm the LLM judge or chat model matches `OLLAMA_LLM_MODEL` and/or `OLLAMA_JUDGE_MODEL`.
   - Confirm collection names and sparse model settings are valid for the vector store.

4. Validate execution context.
   - Run scripts from the repository root or set `PYTHONPATH=.`.
   - Check for import failures such as missing module resolution between `data/`, `observability/`, and the root workspace.

5. Confirm config values for the pipeline.
   - `HF_DATASET`, `HF_SPLIT`, `TESTSET_PATH`, `QDRANT_COLLECTION`, `MLFLOW_TRACKING_URI`
   - Re-check values for the active run before assuming the code is broken.

6. Re-run the smallest failing step.
   - Start with the dataset builder, then ingestion, then the index builder, then evaluation.
   - This isolates environment issues from logic issues.

## Decision Points
- If the service is offline, fix the local service before changing Python code.
- If the model name is wrong, correct the environment variable instead of patching the application logic.
- If imports fail, prefer a repo-root execution fix rather than introducing package wrappers.
- If a script runs with one shell environment but not another, verify the active `.env` and Python interpreter before editing files.

## Completion Checklist
- Qdrant and Ollama endpoints are reachable.
- Required environment variables are populated correctly.
- Model names are installed and valid for the active run.
- The script runs from a valid working directory with the expected import path.
- The pipeline proceeds to the next stage without environment-related errors.

## Quality Bar
- Do not treat environment failures as application bugs until the service and config are verified.
- Keep the fix focused on the actual failing layer: service, interpreter, `.env`, or working directory.
- Prefer small configuration corrections over broad code changes.
- Preserve the repo’s script-first and environment-driven conventions.
