from __future__ import annotations

import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.create_test_set import TestsetBuilder

NODE_NAMESPACE = uuid.UUID("6f2b9d4e-8a1c-4c7e-9f3a-2d5e7b1c0a44")


@dataclass(frozen=True)
class IngestConfig:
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

    @classmethod
    def from_env(cls) -> "IngestConfig":
        load_dotenv()
        return cls(
            dataset=os.getenv("HF_DATASET", "pavanmantha/MedQuAD_Context_GroupedQA"),
            split=os.getenv("HF_SPLIT", "train"),
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
            collection=os.getenv("QDRANT_COLLECTION", "medquad_contexts"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            sparse_model=os.getenv("SPARSE_MODEL", "Qdrant/bm25"),
            embed_batch_size=int(os.getenv("EMBED_BATCH_SIZE", "16")),
            insert_batch_size=int(os.getenv("INSERT_BATCH_SIZE", "64")),
            recreate=os.getenv("RECREATE_COLLECTION", "false").lower() == "true",
        )


class ContextIngestor:
    def __init__(self, config: IngestConfig) -> None:
        self.config = config
        self.client = QdrantClient(url=config.qdrant_url, api_key=config.qdrant_api_key)
        self.embed_model = OllamaEmbedding(
            model_name=config.embed_model,
            base_url=config.ollama_base_url,
            embed_batch_size=config.embed_batch_size,
        )
        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=config.collection,
            enable_hybrid=True,
            fastembed_sparse_model=config.sparse_model,
            batch_size=config.insert_batch_size,
        )

    @staticmethod
    def node_id(context_id: str) -> str:
        return str(uuid.uuid5(NODE_NAMESPACE, context_id))

    def load_nodes(self) -> list[TextNode]:
        dataset = load_dataset(self.config.dataset, split=self.config.split)
        seen: set[str] = set()
        nodes: list[TextNode] = []
        for row in dataset:
            context = (row.get("context") or "").strip()
            if not context:
                continue
            cid = TestsetBuilder.context_id(context)
            if cid in seen:
                continue
            seen.add(cid)
            nodes.append(
                TextNode(
                    id_=self.node_id(cid),
                    text=context,
                    metadata={"context_id": cid, "source": self.config.dataset},
                    excluded_embed_metadata_keys=["context_id", "source"],
                    excluded_llm_metadata_keys=["source"],
                )
            )
        return nodes

    def prepare_collection(self) -> None:
        if self.config.recreate and self.client.collection_exists(
            self.config.collection
        ):
            self.client.delete_collection(self.config.collection)

    def existing_count(self) -> int:
        if not self.client.collection_exists(self.config.collection):
            return 0
        return self.client.count(self.config.collection, exact=True).count

    def ingest(self, nodes: list[TextNode]) -> None:
        storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
        VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            embed_model=self.embed_model,
            insert_batch_size=self.config.insert_batch_size,
            show_progress=True,
        )

    def run(self) -> None:
        self.prepare_collection()
        nodes = self.load_nodes()
        before = self.existing_count()
        print(
            f"{len(nodes)} unique contexts | collection '{self.config.collection}' has {before} points"
        )
        self.ingest(nodes)
        print(
            f"done | collection now has {self.existing_count()} points | dense={self.config.embed_model} sparse={self.config.sparse_model}"
        )


if __name__ == "__main__":
    ContextIngestor(IngestConfig.from_env()).run()
