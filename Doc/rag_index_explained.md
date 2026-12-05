# rag_index.py Explained

This document explains how the shared retrieval index is configured and built for the MedQuAD RAG pipeline.

The script does two things:

- reads model and connection settings from environment variables
- creates a LlamaIndex `VectorStoreIndex` backed by Qdrant and Ollama

That shared index is then reused by the evaluation script so every run uses the same retrieval stack.

---

## 1) Imports and setup

```python
from __future__ import annotations
```

- Enables forward references in type hints.
- Keeps dataclass annotations like `"IndexConfig"` and `"IndexFactory"` cleaner in Python 3.11+.

```python
import os
```

- Reads environment values such as Qdrant URL, collection name, and Ollama model names.

```python
from dataclasses import dataclass
```

- Gives us a structured configuration object with named fields.

```python
import mlflow
```

- MLflow is used to register the model object in the tracking server.
- The script creates a model artifact for downstream evaluation and retrieval workflows.

```python
from dotenv import load_dotenv
```

- Loads `.env` values before constructing the config.
- Keeps local settings outside the repo code.

```python
from llama_index.core import Settings, VectorStoreIndex
```

- `Settings` is the global LlamaIndex configuration object.
- `VectorStoreIndex` creates the vector store index used for retrieval.

```python
from llama_index.embeddings.ollama import OllamaEmbedding
```

- Connects LlamaIndex to Ollama embeddings.
- This is how text chunks are converted into vectors before insertion into Qdrant.

```python
from llama_index.llms.ollama import Ollama
```

- Connects the project to the local Ollama LLM endpoint.
- This is used for query-time generation and model configuration.

```python
from llama_index.vector_stores.qdrant import QdrantVectorStore
```

- Adapts Qdrant as a backend for LlamaIndex vector storage.
- Enables hybrid search and sparse retrieval with the vector store.

```python
from qdrant_client import QdrantClient
```

- Talks directly to the Qdrant service.
- Used to create the storage client that the vector store wraps.

---

## 2) Configuration dataclass

```python
@dataclass(frozen=True)
class IndexConfig:
```

- Defines the index settings in one place.
- `frozen=True` prevents accidental mutation after configuration creation.

```python
    qdrant_url: str
    qdrant_api_key: str | None
    collection: str
    ollama_base_url: str
    embed_model: str
    llm_model: str
    thinking: str | None
    temperature: float
    request_timeout: float
    sparse_model: str
```

These values control the actual retrieval stack:

- `qdrant_url`: where the Qdrant service is running
- `qdrant_api_key`: optional private key for secured Qdrant access
- `collection`: the Qdrant collection to query
- `ollama_base_url`: the Ollama endpoint
- `embed_model`: the embedding model used to encode document text
- `llm_model`: the LLM used for answer generation
- `thinking`: optional thinking mode toggle for the model
- `temperature`: response randomness
- `request_timeout`: LLM request timeout in seconds
- `sparse_model`: the sparse retrieval model used for hybrid search

```python
    @classmethod
    def from_env(cls) -> "IndexConfig":
```

- Builds the config from environment variables.
- This makes the project easy to run in different local or production environments.

```python
        load_dotenv()
```

- Loads variables defined in the repo-root `.env` file.
- Keeps secrets and local settings out of the tracked source.

```python
        return cls(
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
            collection=os.getenv("QDRANT_COLLECTION", "medquad_contexts"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            embed_model=os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma-2:latest"),
            llm_model=os.getenv("OLLAMA_LLM_MODEL", "granite4.2:latest"),
            thinking=os.getenv("OLLAMA_THINKING", "").strip().lower() or None,
            temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.0")),
            request_timeout=float(os.getenv("OLLAMA_REQUEST_TIMEOUT", "300")),
            sparse_model=os.getenv("SPARSE_MODEL", "Qdrant/bm25"),
        )
```

- Reads all defaults with sensible local values.
- If the environment does not define them, the script still runs against the usual local services.

---

## 3) IndexFactory builds the runtime retrieval stack

```python
class IndexFactory:
    def __init__(self, config: IndexConfig) -> None:
        self.config = config
```

- Encapsulates the logic for creating the shared index.
- Keeps model configuration separate from the actual storage layer.

```python
    def configure_settings(self) -> None:
```

- Configures the global LlamaIndex runtime.
- This is the place where the embedding model and LLM are registered.

```python
        Settings.embed_model = OllamaEmbedding(
            model_name=self.config.embed_model, base_url=self.config.ollama_base_url
        )
```

- Creates an Ollama embedding model bound to the configured base URL.
- Every document or query embedding uses this same model.

```python
        llm_kwargs = dict(
            model=self.config.llm_model,
            base_url=self.config.ollama_base_url,
            temperature=self.config.temperature,
            request_timeout=self.config.request_timeout,
        )
```

- Builds the keyword arguments for the Ollama LLM client.
- This sets the model, URL, temperature, and request timeout.

```python
        if self.config.thinking:
            llm_kwargs["thinking"] = self.config.thinking
```

- Adds the optional `thinking` mode if the environment provided one.
- This allows model-specific runtime tuning without changing core logic.

```python
        Settings.llm = Ollama(**llm_kwargs)
```

- Registers the configured LLM as the default model for LlamaIndex.
- This is the model the query engine can use during answer generation.

---

## 4) Building the vector index

```python
    def build(self) -> VectorStoreIndex:
        self.configure_settings()
```

- First configures the embedding model and LLM.
- Without this, the vector store would not know how to embed text or generate answers.

```python
client = QdrantClient(url=self.config.qdrant_url, api_key=self.config.qdrant_api_key)
```

- Opens a connection to the Qdrant service.
- The client is the bridge between LlamaIndex and the database.

```python
        store = QdrantVectorStore(
            client=client,
            collection_name=self.config.collection,
            enable_hybrid=True,
            fastembed_sparse_model=self.config.sparse_model,
        )
```

- Creates a Qdrant-backed vector store for LlamaIndex.
- `enable_hybrid=True` enables hybrid retrieval, combining dense semantic search and sparse lexical search.
- `fastembed_sparse_model` selects the sparse retrieval model used for lexical scoring.

```python
        return VectorStoreIndex.from_vector_store(vector_store=store)
```

- Creates the final LlamaIndex vector index using the configured Qdrant collection.
- This object is what the query engine later uses to retrieve context passages.

---

## 5) Shared module-level object

```python
index = IndexFactory(IndexConfig.from_env()).build()
```

- Builds the index immediately when the module is imported.
- This is the central retrieval object reused by the evaluation workflow.

```python
mlflow.models.set_model(index)
```

- Registers the model with MLflow.
- This helps trace the RAG index as a model artifact in the evaluation environment.

---

## 6) Why this matters

This script is the shared initialization layer for the entire MedQuAD retrieval pipeline:

- it points to the correct Qdrant collection
- it chooses the embedding model and LLM
- it enables hybrid retrieval
- it creates an index object that other scripts can import and reuse

That makes the code modular: ingestion writes the data, this script defines the retrieval layer, and the evaluator consumes that shared index.
