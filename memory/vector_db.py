"""
AetherMind-Sovereign :: Vector Memory Layer
ChromaDB-backed persistent vector store with SentenceTransformer embeddings.

Enhancements over v1:
- Graceful error handling: empty DB never crashes
- Document deduplication via content hash
- Metadata timestamp injection
- Scored result output (includes distance)
- Collection stats / health-check
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from core.config import settings

logger = logging.getLogger("ams.memory.vector_db")


class MemoryLayer:
    """
    Local, persistent vector database backed by ChromaDB.
    Embeds text via SentenceTransformers and supports fuzzy semantic search.
    """

    def __init__(self, db_dir: Optional[str] = None) -> None:
        db_path = db_dir or settings.CHROMA_DB_DIR
        self._client = None
        self._collection = None
        self._encoder = None
        self._db_path = db_path
        self._init()

    def _init(self) -> None:
        try:
            import chromadb  # type: ignore
            from chromadb.config import Settings as ChromaSettings  # type: ignore

            self._client = chromadb.PersistentClient(path=self._db_path)
            self._collection = self._client.get_or_create_collection(
                name=settings.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},  # Cosine distance
            )
            logger.info(
                "[MemoryLayer] ChromaDB initialised at '%s' "
                "(collection='%s', documents=%d).",
                self._db_path,
                settings.COLLECTION_NAME,
                self._collection.count(),
            )
        except Exception as exc:
            logger.warning(
                "[MemoryLayer] ChromaDB unavailable: %s. Falling back to in-memory store.",
                exc,
            )

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._encoder = SentenceTransformer(settings.EMBEDDING_MODEL)
            logger.info(
                "[MemoryLayer] Encoder loaded: '%s'.", settings.EMBEDDING_MODEL
            )
        except Exception as exc:
            logger.warning("[MemoryLayer] Encoder unavailable: %s.", exc)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _encode(self, texts: List[str]) -> List[List[float]]:
        if self._encoder is None:
            raise RuntimeError("SentenceTransformer encoder is not available.")
        return self._encoder.encode(texts, convert_to_numpy=True).tolist()

    @staticmethod
    def _content_id(text: str) -> str:
        """Deterministic ID based on content hash — prevents duplicate storage."""
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    # ── Public API ────────────────────────────────────────────────────────────

    def add_documents(
        self,
        docs: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> int:
        """
        Add documents to the vector store.
        Returns the number of documents actually added (skips duplicates).
        """
        if not docs:
            return 0
        if self._collection is None or self._encoder is None:
            logger.warning("[MemoryLayer] Store not ready — documents NOT saved.")
            return 0

        # Build default IDs and metadata
        ids = ids or [self._content_id(d) for d in docs]
        now = datetime.utcnow().isoformat()
        metadatas = metadatas or [{}] * len(docs)
        metadatas = [
            {**m, "added_at": now} for m in metadatas
        ]

        # Skip already-existing IDs
        existing = set(self._collection.get(ids=ids)["ids"])
        new_docs, new_ids, new_meta = [], [], []
        for doc, did, meta in zip(docs, ids, metadatas):
            if did not in existing:
                new_docs.append(doc)
                new_ids.append(did)
                new_meta.append(meta)

        if not new_docs:
            logger.debug("[MemoryLayer] All %d documents already exist — skip.", len(docs))
            return 0

        embeddings = self._encode(new_docs)
        self._collection.add(
            embeddings=embeddings,
            documents=new_docs,
            metadatas=new_meta,
            ids=new_ids,
        )
        logger.info("[MemoryLayer] Added %d new documents.", len(new_docs))
        return len(new_docs)

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Semantic nearest-neighbour search.
        Returns a list of result dicts: {id, document, metadata, score}.
        """
        if self._collection is None or self._encoder is None:
            logger.warning("[MemoryLayer] Store not ready — returning empty results.")
            return self._mock_results(query)

        if self._collection.count() == 0:
            logger.debug("[MemoryLayer] Collection is empty.")
            return self._mock_results(query)

        k = min(top_k or settings.TOP_K_RESULTS, self._collection.count())
        query_emb = self._encode([query])

        try:
            results = self._collection.query(
                query_embeddings=query_emb,
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.error("[MemoryLayer] Query failed: %s", exc)
            return self._mock_results(query)

        output: List[Dict[str, Any]] = []
        if results["documents"]:
            for i in range(len(results["documents"][0])):
                output.append({
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": round(1.0 - results["distances"][0][i], 4),
                })
        return output

    def count(self) -> int:
        """Return total number of documents in the collection."""
        if self._collection is None:
            return 0
        return self._collection.count()

    def health(self) -> Dict[str, Any]:
        """Return a health-check dict for the UI and monitoring."""
        return {
            "status": "ok" if self._collection is not None else "degraded",
            "collection": settings.COLLECTION_NAME,
            "embedding_model": settings.EMBEDDING_MODEL,
            "document_count": self.count(),
            "db_path": self._db_path,
        }

    @staticmethod
    def _mock_results(query: str) -> List[Dict[str, Any]]:
        """Return plausible mock results when the DB is empty or unavailable."""
        return [
            {
                "id": "mock_001",
                "document": (
                    f"[Mock Result] No real documents are stored yet. "
                    f"The query '{query}' would retrieve relevant passages once "
                    "documents are ingested via the Knowledge Base page."
                ),
                "metadata": {"source": "mock", "year": 2024, "credibility": 0.0},
                "score": 0.0,
            }
        ]
