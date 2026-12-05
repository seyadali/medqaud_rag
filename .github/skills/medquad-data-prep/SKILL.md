---
name: medquad-data-prep
description: 'Prepare the MedQuAD dataset for retrieval evaluation: refresh the JSONL test set, deduplicate by context hash, validate the dataset shape, and check local Qdrant/Ollama prerequisites before ingestion. Use for test-set generation, context dedupe, and dataset troubleshooting in this repository.'
argument-hint: 'What dataset or environment issue should I prepare or validate?'
user-invocable: true
disable-model-invocation: false
---

# MedQuAD Data Preparation

## When to Use
- Refresh the evaluation test set from the source dataset.
- Check whether the dataset is valid before ingestion or indexing.
- Fix issues caused by malformed question/answer pairs or duplicate contexts.
- Validate the local environment required for dataset ingestion.

## Core Rules
- Keep the repo script-first and prefer small, targeted changes.
- Use environment variables via `python-dotenv` instead of hard-coding values.
- Run commands from the repository root so imports resolve correctly.
- Preserve the deduplication behavior using the SHA1-derived `context_id`.

## Procedure

1. Verify the local prerequisites.
   - Qdrant should be available at `QDRANT_URL` (default `http://localhost:6333`)
   - Ollama should be available at `OLLAMA_BASE_URL` (default `http://localhost:11434`)
   - If the dataset is remote, confirm the Hugging Face dataset is reachable as configured

2. Review the dataset shape.
   - Confirm the source rows have `context` and `question_answer_pairs` fields.
   - Skip empty contexts and malformed `question_answer_pairs` entries.
   - Keep only valid question-answer pairs with both a question and answer.

3. Refresh the JSONL test set.
   - Run: `python data/create_test_set.py`
   - This samples unique contexts deterministically based on `TESTSET_SEED` and the configured `TESTSET_SIZE`.

4. Validate the generated data.
   - Confirm the output file has one JSON object per line.
   - Confirm each record contains `id`, `context_id`, `question`, `answer`, and `context`.
   - Ensure duplicate contexts are not repeated within the sample.

5. Prepare for ingestion.
   - Run: `python data/qdrant_ingestion.py`
   - If you want a clean reset, set `RECREATE_COLLECTION=true` before ingesting.
   - Check the output count against the number of unique contexts created in the dataset.

## Decision Points
- If the test set is too small or not representative, change `TESTSET_SIZE` or `TESTSET_SEED` rather than adjusting the sampling logic.
- If data rows are malformed, fix the upstream record parsing rather than broadening the acceptance rules.
- If imports fail, prefer repo-root execution or `PYTHONPATH=.` over creating package wrappers.
- If collection inserts fail, validate the Qdrant endpoint and the embedding model name before modifying ingestion code.

## Completion Checklist
- The testset file exists and contains only valid Q/A rows.
- All sampled records belong to unique contexts.
- The dataset is ready for Qdrant ingestion without malformed payloads.
- The collection count matches the expected number of unique contexts.
- Any environment issue is diagnosed before attempting to run the wider RAG workflow.

## Quality Bar
- Do not change the dataset deduplication semantics unless the change is explicitly required and documented.
- Preserve deterministic sampling under a fixed seed.
- Keep the configuration in `from_env()` style and avoid hard-coded secrets or local paths.
- Do not broaden the data parser beyond the project’s MedQuAD expectations unless the task clearly requires it.
