from src.utils.rag import FinancialRAGStore

# Initialize store
rag = FinancialRAGStore()

# Ingest a sample SEC filing snippet for AAPL
rag.ingest_document(
    doc_id="aapl_10k_2025_item7",
    text="Apple Inc. (AAPL) reported net sales of $383.3 billion for fiscal 2025. Operating cash flows reached $110.5 billion, driven by strong iPhone revenue and robust services growth. Gross margins stood at 44.1%.",
    metadata={"ticker": "AAPL", "section": "Item 7", "year": "2025"}
)

# Ingest a sample snippet for NVDA
rag.ingest_document(
    doc_id="nvda_10k_2025_item7",
    text="NVIDIA Corporation (NVDA) experienced unprecedented demand for data center GPUs. Gross margins improved to 75.3% due to high-performance AI infrastructure adoption. Primary supply chain risks involve foundry concentration and advanced packaging capacity.",
    metadata={"ticker": "NVDA", "section": "Item 7", "year": "2025"}
)

print("Sample financial documents ingested successfully!")
