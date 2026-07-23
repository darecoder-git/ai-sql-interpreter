"""
Stateless service for retrieving relevant schema information using vector search.
Single responsibility: Find schema documents relevant to a user question.
"""

import logging
import time
import chromadb
import ollama
from typing import List, Dict, Any
from backend.config import (
    RERANKER_ENABLED,
    RERANKER_MODEL,
    RERANKER_CANDIDATE_MULTIPLIER,
)
from backend.services.cache_service import CacheService
from backend.services.reranker_service import RerankerService
from backend.monitoring.metrics import get_metrics

logger = logging.getLogger(__name__)
_cache = CacheService(ttl_seconds=3600)


class RetrievalService:
    """Stateless service for schema retrieval via vector similarity."""
    
    @staticmethod
    def retrieve_schema(
        question: str,
        persist_dir: str = "./chroma",
        collection_name: str = "schema_metadata",
        embed_model: str = "nomic-embed-text",
        n_results: int = 5,
        reranker_enabled: bool = RERANKER_ENABLED,
        reranker_model: str = RERANKER_MODEL,
        reranker_candidate_multiplier: int = RERANKER_CANDIDATE_MULTIPLIER,
        use_cache: bool = True
    ) -> str:
        """
        Retrieve relevant schema documents for a question.
        
        Args:
            question: User question to find relevant schema for
            persist_dir: Path to Chroma vector store
            collection_name: Name of the collection to query
            n_results: Number of results to return
            use_cache: Whether to use cache
            
        Returns:
            Concatenated schema documents as a single string
        """
        start_time = time.time()
        cache_key = (
            f"{question}:{n_results}:rerank={reranker_enabled}:"
            f"rerank_model={reranker_model}:cand_mult={reranker_candidate_multiplier}"
        )
        
        # Check cache first
        if use_cache:
            cached = _cache.get(cache_key, cache_type="retrieval")
            if cached is not None:
                logger.info(f"Retrieved schema from cache for question", extra={
                    "duration_ms": (time.time() - start_time) * 1000,
                    "cache_hit": True
                })
                return cached
        
        try:
            logger.debug(f"Retrieving schema for question", extra={"question": question[:100]})
            
            client = chromadb.PersistentClient(path=persist_dir)
            collection = client.get_collection(name=collection_name)

            query_embedding = ollama.embeddings(
                model=embed_model,
                prompt=question
            )["embedding"]

            candidate_count = n_results
            if reranker_enabled:
                candidate_count = max(n_results, n_results * max(1, reranker_candidate_multiplier))
            
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=candidate_count
            )
            
            documents = results.get("documents", [[]])[0]

            if reranker_enabled and documents:
                documents = RerankerService.rerank_documents(
                    query=question,
                    documents=documents,
                    top_n=n_results,
                    model_name=reranker_model,
                )
            else:
                documents = documents[:n_results]

            schema_text = "\n".join(documents) if documents else ""
            
            # Cache the result
            if use_cache:
                _cache.set(cache_key, schema_text, cache_type="retrieval")
            
            duration = time.time() - start_time
            get_metrics().record_operation(
                "retrieve_schema",
                duration,
                success=True,
                result_count=len(documents)
            )
            
            logger.info(f"Schema retrieved successfully", extra={
                "duration_ms": duration * 1000,
                "result_count": len(documents)
            })
            
            return schema_text
        
        except Exception as e:
            duration = time.time() - start_time
            get_metrics().record_operation(
                "retrieve_schema",
                duration,
                success=False,
                error=str(e)
            )
            logger.error(f"Schema retrieval failed", extra={
                "error": str(e),
                "duration_ms": duration * 1000
            })
            raise RuntimeError(f"Schema retrieval failed: {str(e)}")
