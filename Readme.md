# MedQuAD RAG

This project builds a retrieval-augmented generation pipeline for MedQuAD-style medical QA using:

- Hugging Face datasets
- Qdrant vector search
- Ollama embeddings and LLMs
- LlamaIndex orchestration
- MLflow evaluation and reporting

## Quick start

1. Install the project dependencies with uv:

   ```bash
   uv sync
   ```

   If you are using a fresh environment, this is the standard setup command from the repo root.

2. Make sure the required local services are running:

   - Qdrant at `QDRANT_URL` (default: `http://localhost:6333`)
   - Ollama at `OLLAMA_BASE_URL` (default: `http://localhost:11434`)

3. Run the normal workflow:

   ```bash
   python data/create_test_set.py
   python data/qdrant_ingestion.py
   python data/rag_index.py
   python observability/rag_eval.py
   python observability/eval_report_generator.py
   ```

## Repo layout

- `data/create_test_set.py` – creates a deterministic QA test set and deduplicates by context hash
- `data/qdrant_ingestion.py` – ingests unique contexts into Qdrant
- `data/rag_index.py` – configures the LlamaIndex query index
- `observability/rag_eval.py` – runs retrieval and judge-based evaluation in MLflow
- `observability/eval_report_generator.py` – renders the HTML summary report

## Code walkthroughs

- [Doc/create_testset.md](Doc/create_testset.md) – explanation of the test-set builder
- [Doc/qdrant_ingestion_explained.md](Doc/qdrant_ingestion_explained.md) – step-by-step explanation of the ingestion pipeline
- [Doc/rag_index_explained.md](Doc/rag_index_explained.md) – explanation of the shared retrieval index configuration
- [Doc/rag_eval_explained.md](Doc/rag_eval_explained.md) – explanation of evaluation logic and judge scoring
- [Doc/eval_report_generator_explained.md](Doc/eval_report_generator_explained.md) – explanation of the HTML dashboard generator

## Environment configuration

Most settings are controlled through environment variables loaded by `python-dotenv` from a repo-root `.env` file. Common variables include:

- `HF_DATASET`
- `HF_SPLIT`
- `TESTSET_SIZE`
- `TESTSET_SEED`
- `TESTSET_PATH`
- `QDRANT_URL`
- `QDRANT_COLLECTION`
- `OLLAMA_BASE_URL`
- `OLLAMA_EMBED_MODEL`
- `OLLAMA_LLM_MODEL`
- `MLFLOW_TRACKING_URI`

## Reference

https://blog.devops.dev/evaluating-medical-rag-with-qdrant-jev-and-mlflow-a-production-ready-setup-091a80fb1540