import os
import chromadb
from chromadb.utils import embedding_functions
from src.utils.hybrid_search import HybridSearchRetriever

class FinancialRAGStore:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="sec_filings_and_news",
            embedding_function=self.embedding_fn
        )
        # Initialize the hybrid search retriever over the collection
        self.hybrid_retriever = HybridSearchRetriever(self.collection)

    def ingest_document(self, doc_id: str, text: str, metadata: dict):
        """Ingests SEC filing text or earnings transcripts into the vector store and refreshes BM25 index."""
        self.collection.upsert(
            ids=[doc_id],
            documents=[text],
            metadatas=[metadata]
        )
        # Refresh BM25 sparse index when new data is ingested
        self.hybrid_retriever.refresh_index()

    def query_context(self, query: str, ticker: str, n_results: int = 3) -> list[str]:
        """
        Retrieves relevant document snippets for a given ticker and query 
        using Hybrid Search (BM25 + Dense Vectors with RRF).
        """
        try:
            # Enhance query with ticker to ensure keyword match hits the correct company documents
            search_query = f"{ticker} {query}"
            
            # Execute hybrid search
            results = self.hybrid_retriever.search(query=search_query, top_k=n_results)
            
            if not results:
                return [f"No custom vector documents found for {ticker}. Proceeding with general analysis."]
            
            # Filter or prioritize results matching the requested ticker in metadata
            matched_documents = []
            for res in results:
                meta = res.get("metadata", {})
                # If metadata explicitly specifies a ticker, prioritize matching ones
                if not meta.get("ticker") or meta.get("ticker", "").upper() == ticker.upper():
                    matched_documents.append(res["document"])
            
            # Fallback to top hybrid results if metadata strict filter leaves nothing
            if not matched_documents:
                matched_documents = [res["document"] for res in results]

            return matched_documents[:n_results]
            
        except Exception as e:
            # Fallback if hybrid search encounters issues
            return [f"No custom vector documents found for {ticker}. Proceeding with general analysis. Error: {str(e)}"][cite: 3]