import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from domain.ports import LLMPort
from typing import List, Dict, Any
from pydantic import BaseModel, Field

# Skema Paksaan untuk Gemini (DB-GPT Style)
class VisualizationInsight(BaseModel):
    narrative: str = Field(description="Narasi analitik bisnis 2-3 kalimat yang mendalam.")
    chart_type: str = Field(description="Pilih SATU: 'bar', 'line', 'pie', 'scatter', atau 'table' (jika data tidak cocok digrafikkan).")
    x_column: str = Field(description="Nama kolom untuk sumbu X (kategori/waktu). Kosongkan jika 'table'.")
    y_column: str = Field(description="Nama kolom untuk sumbu Y (numerik/metrik). Kosongkan jika 'table'.")
    chart_title: str = Field(description="Judul grafik yang representatif.")

class LangchainGeminiAdapter(LLMPort):
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0,
            google_api_key=os.getenv("GEMINI_API_KEY")
        )

    def generate_sql(self, question: str, schema_context: str) -> str:
        prompt = PromptTemplate.from_template(
            "Konteks Skema Database:\n{schema_context}\n\n"
            "Pertanyaan Pengguna: '{question}'\n\n"
            "Tugas: Hasilkan SATU query SQL valid (SQLite) untuk menjawab pertanyaan tersebut.\n"
            "HANYA berikan output teks query SQL mentah tanpa format markdown atau block ```sql."
        )
        chain = prompt | self.llm | StrOutputParser()
        response = chain.invoke({"schema_context": schema_context, "question": question})
        return response.strip().replace("```sql", "").replace("```", "")

    def generate_insight(self, question: str, query_data: List[Dict[str, Any]]) -> dict:
        if not query_data:
            return {"narrative": "Data kosong.", "chart_type": "table"}

        # Optimasi Token: Hanya kirim 5 baris pertama ke LLM agar tidak membebani context window
        sample_data = query_data[:5]
        columns = list(query_data[0].keys()) if query_data else []
        
        prompt = PromptTemplate.from_template(
            "Anda adalah Data Analyst senior.\n"
            "Pertanyaan Pengguna: {question}\n"
            "Kolom Tersedia: {columns}\n"
            "Sampel Data (5 baris pertama): {sample_data}\n\n"
            "Tugas:\n"
            "1. Tulis narasi analitik yang tajam.\n"
            "2. Tentukan visualisasi grafik terbaik (bar, line, pie, scatter) berdasarkan tipe kolom.\n"
            "3. Tentukan nama kolom X dan Y dengan tepat dari daftar kolom yang tersedia."
        )
        
        # Memaksa Gemini mengembalikan format JSON yang sesuai dengan Pydantic
        structured_llm = self.llm.with_structured_output(VisualizationInsight)
        chain = prompt | structured_llm
        
        result = chain.invoke({
            "question": question, 
            "columns": columns, 
            "sample_data": sample_data
        })
        
        return result.model_dump()
