import os
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from domain.ports import VectorStorePort

class LangchainChromaAdapter(VectorStorePort):
    def __init__(self, path: str = "./chroma_db"):
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=os.getenv("GEMINI_API_KEY")
        )
        
        # Koleksi 1: Aturan Semantik & Relasi Graph (BUKAN DDL mentah)
        self.semantic_store = Chroma(
            collection_name="semantic_layer",
            persist_directory=path,
            embedding_function=embeddings
        )
        
        # Koleksi 2: Memori Kueri Historis (Few-Shot Examples)
        self.history_store = Chroma(
            collection_name="sql_history",
            persist_directory=path,
            embedding_function=embeddings
        )

    def get_relevant_context(self, question: str) -> dict:
        """Menarik aturan semantik dan riwayat kueri, bukan skema fisik."""
        
        # 1. Menarik Aturan Semantik (Partisi, Edge Relasi, Aturan Bisnis)
        semantic_docs = self.semantic_store.similarity_search(question, k=3)
        semantic_context = "\n- ".join([doc.page_content for doc in semantic_docs])
        
        # 2. Menarik Contoh Kueri Historis (Few-Shot)
        history_docs = self.history_store.similarity_search(question, k=2)
        few_shot_context = "\n- ".join([doc.page_content for doc in history_docs])
        
        # Mengembalikan dictionary yang akan disuntikkan ke System Prompt LangGraph
        return {
            "semantic_rules": semantic_context if semantic_context else "Tidak ada aturan semantik spesifik.",
            "few_shot": few_shot_context if few_shot_context else "Belum ada referensi kueri historis."
        }