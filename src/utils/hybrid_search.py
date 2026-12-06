"""
Hybrid Search Module (BM25 + ChromaDB Vector RAG)
Combines keyword precision for exact financial identifiers (tickers, dates, 
accounting standards) with dense semantic retrieval for conceptual context 
using Reciprocal Rank Fusion (RRF).
"""

import logging
from typing import List, Dict, Any, Optional
import chromadb
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

class HybridSearchRetriever:
    def __init__(self, chroma_collection: chromadb.Collection, k_rrf: int = 60):
        """
        Initializes the Hybrid Search Retriever.
        
        Args:
            chroma_collection: Active ChromaDB collection instance.
            k_rrf: Smoothing constant for Reciprocal Rank Fusion (default 60).
        """
        self.collection = chroma_collection
        self.k_rrf = k_rrf
        self._corpus: List[str] = []
        self._ids: List[str] = []
        self._bm25: Optional[BM25Okapi] = None
        
        # Load existing documents from Chroma collection if any exist
        self._sync_from_chroma()

    def _sync_from_chroma(self) -> None:
        """Synchronizes internal BM25 corpus with documents currently stored in ChromaDB."""
        try:
            results = self.collection.get(include=["documents", "metadatas"])
            if results and results["documents"]:
                self._ids = results["ids"]
                self._corpus = results["documents"]
                tokenized_corpus = [doc.lower().split() for doc in self._corpus]
                self._bm25 = BM25Okapi(tokenized_corpus)
                logger.info(f"Initialized BM25 index with {len(self._corpus)} documents from ChromaDB.")
            else:
                self._corpus = []
                self._ids = []
                self._bm25 = None
                logger.info("ChromaDB collection is empty. BM25 index initialized empty.")
        except Exception as e:
            logger.error(f"Failed to sync documents from ChromaDB for BM25: {e}")
            self._corpus = []
            self._ids = []
            self._bm25 = None

    def refresh_index(self) -> None:
        """Refreshes the BM25 index after new SEC filings or documents are added to ChromaDB."""
        self._sync_from_chroma()

    def _get_bm25_ranking(self, query: str, top_k: int) -> List[tuple]:
        """Performs sparse keyword search and returns list of (doc_id, score, rank)."""
        if not self._bm25 or not self._corpus:
            return []
        
        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)
        
        # Sort indices by score descending
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        # Return tuples of (doc_id, score, rank_1_based)
        return [(self._ids[idx], scores[idx], rank + 1) for rank, idx in enumerate(ranked_indices)]

    def _get_vector_ranking(self, query: str, top_k: int) -> List[tuple]:
        """Performs dense vector search via ChromaDB and returns list of (doc_id, score, rank)."""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=min(top_k, max(1, self.collection.count()))
            )
            
            if not results or not results["ids"] or not results["ids"][0]:
                return []
            
            doc_ids = results["ids"][0]
            # ChromaDB returns distances (lower is closer for L2/Cosine depending on config). 
            # We convert rank position into RRF ranks.
            return [(doc_id, 0.0, rank + 1) for rank, doc_id in enumerate(doc_ids)]
        except Exception as e:
            logger.error(f"Vector search failed in ChromaDB: {e}")
            return []

    def search(self, query: str, top_k: int = 5, weight_dense: float = 0.5) -> List[Dict[str, Any]]:
        """
        Executes hybrid search combining BM25 and Vector Search using Reciprocal Rank Fusion (RRF).
        
        Args:
            query: Search query string (e.g., 'AAPL Q3 10-Q revenue breakdown').
            top_k: Number of final top results to return.
            weight_dense: Balance factor between vector and keyword scores.
            
        Returns:
            List of dictionaries containing document text, metadata, and fused RRF score.
        ```
        """
        # Fetch rankings from both retrievers (pulling a slightly larger pool for robust fusion)
        fetch_k = top_k * 2
        bm25_results = self._get_bm25_ranking(query, fetch_k)
        vector_results = self._get_vector_ranking(query, fetch_k)
        
        rrf_scores: Dict[str, float] = {}
        doc_ranks: Dict[str, Dict[str, Any]] = {}

        # 1. Accumulate Reciprocal Rank Fusion scores for BM25 (Sparse)
        for doc_id, _, rank in bm25_results:
            score_contribution = (1.0 - weight_dense) * (1.0 / (self.k_rrf + rank))
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + score_contribution

        # 2. Accumulate Reciprocal Rank Fusion scores for Vector (Dense)
        for doc_id, _, rank in vector_results:
            score_contribution = weight_dense * (1.0 / (self.k_rrf + rank))
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + score_contribution

        # Sort documents by final combined RRF score descending
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        if not sorted_docs:
            return []

        # Retrieve full document details and metadata for the top fused IDs
        top_ids = [doc_id for doc_id, _ in sorted_docs]
        fetch_details = self.collection.get(ids=top_ids, include=["documents", "metadatas"])
        
        details_map = {}
        if fetch_details and fetch_details["ids"]:
            for i, doc_id in enumerate(fetch_details["ids"]):
                details_map[doc_id] = {
                    "document": fetch_details["documents"][i],
                    "metadata": fetch_details["metadatas"][i] if fetch_details["metadatas"] else {}
                }

        # Assemble final ranked output
        final_results = []
        for doc_id, rrf_score in sorted_docs:
            if doc_id in details_map:
                final_results.append({
                    "id": doc_id,
                    "score": rrf_score,
                    "document": details_map[doc_id]["document"],
                    "metadata": details_map[doc_id]["metadata"]
                })

        return final_results
