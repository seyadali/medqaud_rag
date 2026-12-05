from __future__ import annotations

import os
from dataclasses import dataclass

import mlflow
from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient


@dataclass(frozen=True)
class IndexConfig:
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

    @classmethod
    def from_env(cls) -> "IndexConfig":
        load_dotenv()
        return cls(
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
            collection=os.getenv("QDRANT_COLLECTION", "medquad_contexts"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            llm_model=os.getenv("OLLAMA_LLM_MODEL", "tinyllama"),
            thinking=os.getenv("OLLAMA_THINKING", "").strip().lower() or None,
            temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.0")),
            request_timeout=float(os.getenv("OLLAMA_REQUEST_TIMEOUT", "300")),
            sparse_model=os.getenv("SPARSE_MODEL", "Qdrant/bm25"),
        )


class IndexFactory:
    def __init__(self, config: IndexConfig) -> None:
        self.config = config

    def configure_settings(self) -> None:
        Settings.embed_model = OllamaEmbedding(
            model_name=self.config.embed_model, base_url=self.config.ollama_base_url
        )
        llm_kwargs = dict(
            model=self.config.llm_model,
            base_url=self.config.ollama_base_url,
            temperature=self.config.temperature,
            request_timeout=self.config.request_timeout,
        )
        if self.config.thinking:
            llm_kwargs["thinking"] = self.config.thinking
        Settings.llm = Ollama(**llm_kwargs)

    def build(self) -> VectorStoreIndex:
        self.configure_settings()
        client = QdrantClient(
            url=self.config.qdrant_url, api_key=self.config.qdrant_api_key
        )
        store = QdrantVectorStore(
            client=client,
            collection_name=self.config.collection,
            enable_hybrid=True,
            fastembed_sparse_model=self.config.sparse_model,
        )
        return VectorStoreIndex.from_vector_store(vector_store=store)


index = IndexFactory(IndexConfig.from_env()).build()
mlflow.models.set_model(index)
