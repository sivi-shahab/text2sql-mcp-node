# frameworks/setup_db.py
import os
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
import sqlite3

def setup_semantic_layer():
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=os.getenv("GEMINI_API_KEY")
    )
    
    docs = [
        # --- KONSEP 2: ABSTRAKSI PARTISI UNTUK EFISIENSI TOKEN ---
        # Menghindari ledakan token dengan tidak memuat DDL setiap partisi tahunan.
        Document(
            page_content=(
                "Tabel transaksi utama dipartisi secara fisik per tahun untuk optimasi latensi. "
                "Nama partisi direntang dari tahun 2005 hingga 2026 dengan format: "
                "`scmolstp_partisi_2005` hingga `scmolstp_partisi_2026`. "
                "Terdapat juga partisi penampung bernama `scmolstp_default`. "
                "ATURAN: Jika pengguna menanyakan data spesifik pada suatu tahun (misal: 2020), "
                "jangan kueri tabel induk, melainkan kueri langsung ke `scmolstp_partisi_2020` untuk menghemat resource (PostgreSQL Query Profiling)."
            ),
            metadata={"domain": "optimization", "table_group": "scmolstp"}
        ),
        
        # --- KONSEP 3: GRAPH-BASED RAG UNTUK MULTI-TABLE JOIN ---
        # Mendefinisikan Edge/Relasi secara eksplisit layaknya Knowledge Graph
        Document(
            page_content=(
                "RELATIONSHIP EDGE (1:N): Tabel `db_operasional.orders` berelasi dengan tabel `db_operasional.customers`. "
                "Kunci Penghubung (Join Key): `orders.customer_id = customers.id`. "
                "ATURAN BISNIS: Untuk menghitung 'Revenue per Region', lakukan INNER JOIN antara kedua tabel tersebut "
                "dan agregasikan berdasarkan `customers.region`."
            ),
            metadata={"domain": "relations", "edge": "orders_to_customers"}
        )
    ]
    
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name="semantic_layer",
        persist_directory="./chroma_db"
    )
    print("Lapisan Semantik (Abstraksi Partisi & Graph RAG) berhasil diinisialisasi!")
    
def setup_db():
    conn = sqlite3.connect("ecommerce.db")
    cursor = conn.cursor()
    
    # Buat tabel customers
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT,
            city TEXT
        )
    """)
    # Buat tabel orders (dengan foreign key)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            product_category TEXT,
            revenue REAL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        )
    """)
    
    # (Insert data dummy Anda di sini...)
    conn.commit()
    conn.close()

def setup_rag():
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=os.getenv("GEMINI_API_KEY")
    )
    
    # INI KUNCINYA: Dokumen RAG harus menjelaskan relasi eksplisit antar-tabel
    docs = [
        Document(
            page_content="Tabel 'customers' menyimpan data pelanggan. Kolom: customer_id (PK), name, city.", 
            metadata={"table": "customers"}
        ),
        Document(
            page_content="Tabel 'orders' menyimpan data transaksi. Kolom: order_id (PK), customer_id (FK ke customers.customer_id), product_category, revenue.", 
            metadata={"table": "orders"}
        ),
        Document(
            page_content="Aturan bisnis: Untuk mendapatkan pendapatan per kota pelanggan, lakukan JOIN antara tabel orders dan customers menggunakan customer_id.", 
            metadata={"type": "business_rule"}
        )
    ]
    
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name="schema_context",
        persist_directory="./chroma_db"
    )
    print("Database Multi-Table dan ChromaDB disiapkan!")

if __name__ == "__main__":
    setup_semantic_layer()
