"""Optional Hugging Face reranker for retrieval result reordering."""

import logging
import time
from typing import List

from backend.monitoring.metrics import get_metrics

logger = logging.getLogger(__name__)


class RerankerService:
    """Lazy-loaded cross-encoder reranker with graceful fallback."""

    _model = None
    _model_name = None
    _load_error = None

    @classmethod
    def _get_model(cls, model_name: str):
        """Load CrossEncoder only once and cache the instance."""
        if cls._model is not None and cls._model_name == model_name:
            return cls._model

        try:
            from sentence_transformers import CrossEncoder

            cls._model = CrossEncoder(model_name)
            cls._model_name = model_name
            cls._load_error = None
            logger.info("Reranker model loaded", extra={"model_name": model_name})
            return cls._model
        except Exception as e:
            cls._model = None
            cls._model_name = None
            cls._load_error = str(e)
            logger.warning(
                "Reranker unavailable, falling back to vector ranking only",
                extra={"model_name": model_name, "error": str(e)},
            )
            return None

    @classmethod
    def rerank_documents(
        cls,
        query: str,
        documents: List[str],
        top_n: int,
        model_name: str,
    ) -> List[str]:
        """Reorder candidate documents by cross-encoder relevance score."""
        if not documents:
            return []

        start_time = time.time()
        model = cls._get_model(model_name)

        if model is None:
            return documents[:top_n]

        try:
            pairs = [[query, doc] for doc in documents]
            scores = model.predict(pairs)
            ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
            reranked_docs = [doc for doc, _ in ranked[:top_n]]

            duration = time.time() - start_time
            get_metrics().record_operation(
                "rerank_documents",
                duration,
                success=True,
                result_count=len(reranked_docs),
            )

            logger.info(
                "Documents reranked successfully",
                extra={
                    "duration_ms": duration * 1000,
                    "input_count": len(documents),
                    "output_count": len(reranked_docs),
                    "model_name": model_name,
                },
            )
            return reranked_docs
        except Exception as e:
            duration = time.time() - start_time
            get_metrics().record_operation(
                "rerank_documents",
                duration,
                success=False,
                error=str(e),
            )
            logger.warning(
                "Reranking failed, using vector ranking fallback",
                extra={"error": str(e), "model_name": model_name},
            )
            return documents[:top_n]
