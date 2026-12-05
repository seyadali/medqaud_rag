# qdrant_ingestion.py Explained

This document explains the code in `data/qdrant_ingestion.py` line by line.

The script loads the MedQuAD dataset, removes duplicate contexts, converts each unique context into a LlamaIndex text node, and inserts those nodes into a Qdrant vector database using Ollama embeddings.

---

## 1) Imports

```python
from __future__ import annotations
```

- Enables postponed evaluation of type annotations.
- Helps make type hints cleaner and avoids some issues with forward references in Python 3.11+.

```python
import os
```

- Lets the script read environment variables such as dataset names, Qdrant URLs, and model names.

```python
import uuid
```

- Used to generate stable UUIDs for each document node.

```python
from dataclasses import dataclass
```

- Allows the creation of a structured config object using the `@dataclass` decorator.

```python
from datasets import load_dataset
```

- Imports the Hugging Face `datasets` helper.
- Used to load the source dataset from the configured dataset name.

```python
from dotenv import load_dotenv
```

- Loads environment variables from a `.env` file stored in the repo root.
- Keeps local configuration out of the source code.

```python
from llama_index.core import StorageContext, VectorStoreIndex
```

- Imports the LlamaIndex storage and index classes.
- `StorageContext` manages where the data is stored.
- `VectorStoreIndex` builds the vector index.

```python
from llama_index.core.schema import TextNode
```

- Imports LlamaIndex’s `TextNode`, which is the text object stored in the index.
- Each unique context becomes a `TextNode` before insertion.

```python
from llama_index.embeddings.ollama import OllamaEmbedding
```

- Connects LlamaIndex to Ollama’s embedding API.
- Used to generate vector embeddings for each context.

```python
from llama_index.vector_stores.qdrant import QdrantVectorStore
```

- Lets LlamaIndex talk to Qdrant as the vector database backend.

```python
from qdrant_client import QdrantClient
```

- Enables direct interaction with Qdrant using the Qdrant Python client.
- Used for collection inspection and deletion logic.

```python
from create_test_set import TestsetBuilder
```

- Reuses the hashing helper defined in the dataset builder file.
- Ensures both scripts deduplicate using the same `context_id` logic.

---

## 2) UUID namespace

```python
NODE_NAMESPACE = uuid.UUID("6f2b9d4e-8a1c-4c7e-9f3a-2d5e7b1c0a44")
```

- Defines a fixed UUID namespace for deterministic node IDs.
- This means the same context always maps to the same generated node ID.
- It helps maintain consistency across runs.

---

## 3) Configuration dataclass

```python
@dataclass(frozen=True)
class IngestConfig:
```

- Defines a configuration object for the ingestion pipeline.
- `frozen=True` means the configuration cannot be modified after creation.

```python
    dataset: str
    split: str
    qdrant_url: str
    qdrant_api_key: str | None
    collection: str
    ollama_base_url: str
    embed_model: str
    sparse_model: str
    embed_batch_size: int
    insert_batch_size: int
    recreate: bool
```

These fields describe the required runtime settings:

- `dataset`: source dataset name
- `split`: dataset split to use
- `qdrant_url`: Qdrant endpoint
- `qdrant_api_key`: optional API key
- `collection`: target collection name
- `ollama_base_url`: Ollama server URL
- `embed_model`: embedding model name for Ollama
- `sparse_model`: sparse retrieval model
- `embed_batch_size`: batch size for embeddings
- `insert_batch_size`: batch size for vector insertions
- `recreate`: whether to delete the collection before ingesting

```python
    @classmethod
    def from_env(cls) -> "IngestConfig":
```

- Creates a new `IngestConfig` from environment variables.

```python
        load_dotenv()
```

- Reads values from the `.env` file so the script does not require hard-coded local settings.

```python
        return cls(
```

- Instantiates the dataclass with values pulled from the environment.

```python
dataset = (os.getenv("HF_DATASET", "pavanmantha/MedQuAD_Context_GroupedQA"),)
```

- Reads the dataset name from `HF_DATASET`.
- Defaults to the MedQuAD grouped QA dataset if not set.

```python
split = (os.getenv("HF_SPLIT", "train"),)
```

- Reads the split name from `HF_SPLIT`.
- Defaults to the `train` split.

```python
qdrant_url = (os.getenv("QDRANT_URL", "http://localhost:6333"),)
```

- Uses the Qdrant URL from the environment or falls back to localhost.

```python
qdrant_api_key = (os.getenv("QDRANT_API_KEY") or None,)
```

- Reads an optional API key.
- If it is missing or blank, it becomes `None`.

```python
collection = (os.getenv("QDRANT_COLLECTION", "medquad_contexts"),)
```

- Sets the Qdrant collection name.
- Defaults to `medquad_contexts`.

```python
ollama_base_url = (os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),)
```

- Sets the Ollama server URL.
- Default is usually `http://localhost:11434`.

```python
embed_model = (os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma-2:latest"),)
```

- Uses the configured Ollama embedding model.
- Defaults to `embeddinggemma-2:latest`.

```python
sparse_model = (os.getenv("SPARSE_MODEL", "Qdrant/bm25"),)
```

- Configures the sparse retrieval model used for hybrid search.
- Default is Qdrant’s BM25 model.

```python
embed_batch_size = (int(os.getenv("EMBED_BATCH_SIZE", "16")),)
```

- Reads batch size for embedding generation and converts it to an integer.
- Default is 16.

```python
insert_batch_size = (int(os.getenv("INSERT_BATCH_SIZE", "64")),)
```

- Reads batch size for insert operations into Qdrant.
- Default is 64.

```python
recreate = (os.getenv("RECREATE_COLLECTION", "false").lower() == "true",)
```

- Reads the boolean flag controlling whether the collection should be deleted and rebuilt.
- Converts a string like `"true"` to Python `True`.

---

## 4) ContextIngestor class

```python
class ContextIngestor:
```

- Encapsulates the logic for connecting to Qdrant and uploading the contexts.

```python
    def __init__(self, config: IngestConfig) -> None:
        self.config = config
```

- Stores the configuration in the instance.

```python
        self.client = QdrantClient(url=config.qdrant_url, api_key=config.qdrant_api_key)
```

- Creates the Qdrant client.
- It connects to the configured endpoint and uses the optional API key if present.

```python
        self.embed_model = OllamaEmbedding(
            model_name=config.embed_model,
            base_url=config.ollama_base_url,
            embed_batch_size=config.embed_batch_size,
        )
```

- Instantiates the Ollama embedding model.
- This is the component used later to turn text into vectors.

```python
        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=config.collection,
            enable_hybrid=True,
            fastembed_sparse_model=config.sparse_model,
            batch_size=config.insert_batch_size,
        )
```

- Creates the vector store wrapper for Qdrant.
- `enable_hybrid=True` enables a hybrid search setup combining dense and sparse retrieval methods.
- `fastembed_sparse_model` is the sparse retrieval model used by the vector store.
- `batch_size` controls how many inserts are processed in one batch.

---

## 5) Node ID generation

```python
    @staticmethod
    def node_id(context_id: str) -> str:
```

- Defines a method to generate a stable node ID from a context hash.

```python
        return str(uuid.uuid5(NODE_NAMESPACE, context_id))
```

- Uses UUID version 5 to create a deterministic ID from the namespace and the context hash.
- This ensures the same context always gets the same node ID.

---

## 6) Load the dataset into TextNode objects

```python
    def load_nodes(self) -> list[TextNode]:
```

- Reads the dataset and converts each unique context into a `TextNode` list.

```python
        dataset = load_dataset(self.config.dataset, split=self.config.split)
```

- Loads the dataset defined in the config and the chosen split.

```python
        seen: set[str] = set()
```

- Creates a set to track already-seen context hashes.
- This prevents duplicate contexts from being inserted multiple times.

```python
        nodes: list[TextNode] = []
```

- Initializes an empty list to hold the `TextNode` objects.

```python
        for row in dataset:
```

- Iterates over every row in the dataset.

```python
            context = (row.get("context") or "").strip()
```

- Extracts the `context` field.
- Uses `.strip()` to remove extra whitespace.
- If the field is missing, it becomes an empty string.

```python
            if not context:
                continue
```

- Skips rows with blank or missing context text.

```python
            cid = TestsetBuilder.context_id(context)
```

- Computes a short SHA-1 hash for the text using the same logic as the dataset-builder script.
- This becomes the deduplication key.

```python
            if cid in seen:
                continue
```

- If this context has already been processed, skip it.

```python
            seen.add(cid)
```

- Marks this context as already handled.

```python
            nodes.append(
                TextNode(
```

- Adds a new `TextNode` for this unique context.

```python
id_ = (self.node_id(cid),)
```

- Sets a stable UUID-based node ID.

```python
text = (context,)
```

- Stores the raw context text as the node content.

```python
metadata = ({"context_id": cid, "source": self.config.dataset},)
```

- Adds metadata to the node:
  - `context_id`: the deduplication hash
  - `source`: the dataset name

```python
excluded_embed_metadata_keys = (["context_id", "source"],)
```

- Ensures those metadata fields are not added to the vector embedding.
- This keeps the embedding focused on the document text rather than metadata.

```python
excluded_llm_metadata_keys = (["source"],)
```

- Prevents the `source` metadata from being exposed to the LLM during later retrieval tasks.
- Keeps the metadata more selective.

```python
                )
            )
```

- Closes the `TextNode` and the `append()` call.

```python
        return nodes
```

- Returns the deduplicated list of `TextNode` objects.

---

## 7) Collection preparation

```python
    def prepare_collection(self) -> None:
```

- Ensures the collection is ready for ingestion.

```python
if self.config.recreate and self.client.collection_exists(self.config.collection):
    self.client.delete_collection(self.config.collection)
```

- If `RECREATE_COLLECTION=true`, then:
  - checks whether the collection exists
  - deletes it before inserting new documents

This lets the script rebuild the vector collection from scratch.

---

## 8) Count existing collection points

```python
    def existing_count(self) -> int:
```

- Returns the current number of stored vectors in the collection.

```python
        if not self.client.collection_exists(self.config.collection):
            return 0
```

- If the collection does not exist, return 0.

```python
        return self.client.count(self.config.collection, exact=True).count
```

- Otherwise, count the number of points in the collection exactly.

---

## 9) Ingest nodes

```python
    def ingest(self, nodes: list[TextNode]) -> None:
```

- Performs the insertion of all nodes into Qdrant.

```python
        storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
```

- Creates a storage context connected to the Qdrant vector store.
- This is the bridge between the index and the vector database backend.

```python
        VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            embed_model=self.embed_model,
            insert_batch_size=self.config.insert_batch_size,
            show_progress=True,
        )
```

- Creates the vector index using the nodes and storage context.
- `nodes=nodes` provides the context data to index.
- `storage_context` tells LlamaIndex to store the index in Qdrant.
- `embed_model` provides the embedding generation model.
- `insert_batch_size` controls insertion batch size.
- `show_progress=True` prints progress while indexing.

---

## 10) Main run method

```python
    def run(self) -> None:
```

- Runs the full ingestion workflow.

```python
        self.prepare_collection()
```

- Deletes and resets the collection if configured.

```python
        nodes = self.load_nodes()
```

- Builds the deduplicated list of context nodes.

```python
        before = self.existing_count()
```

- Measures how many vectors were already in the collection before insertion.

```python
        print(
            f"{len(nodes)} unique contexts | collection '{self.config.collection}' has {before} points"
        )
```

- Prints a summary line with:
  - number of unique contexts
  - target collection name
  - previous point count

```python
        self.ingest(nodes)
```

- Inserts the nodes into the vector store.

```python
        print(
            f"done | collection now has {self.existing_count()} points | dense={self.config.embed_model} sparse={self.config.sparse_model}"
        )
```

- Prints a final summary showing:
  - the collection size after ingestion
  - the dense embedding model used
  - the sparse model used

---

## 11) Entry point

```python
if __name__ == "__main__":
    ContextIngestor(IngestConfig.from_env()).run()
```

- Ensures the script runs only when called directly.
- Reads environment config using `IngestConfig.from_env()`.
- Creates a `ContextIngestor` and calls `run()` to perform ingestion.

---

## High-level summary

This file is the ingestion step for the RAG pipeline:

1. It loads the raw dataset.
2. It removes duplicate contexts using a hash.
3. It converts each unique context into a `TextNode`.
4. It stores metadata and excludes some metadata fields from embeddings.
5. It connects to Qdrant and inserts those vectors.
6. It optionally recreates the collection first for a fresh dataset load.

This is the step that fills the vector database with medical context so later retrieval queries can find relevant information.
