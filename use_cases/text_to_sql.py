import json
from domain.ports import LLMPort, VectorStorePort, DatabasePort
from typing import Dict, Any

class TextToSQLUseCase:
    def __init__(self, llm_gateway: LLMPort, vector_store_gateway: VectorStorePort, db_gateway: DatabasePort):
        self.llm_gateway = llm_gateway
        self.vector_store_gateway = vector_store_gateway
        self.db_gateway = db_gateway

    async def execute(self, question: str) -> Dict[str, Any]:
        # 1. RAG Retrieval
        context = self.vector_store_gateway.get_relevant_context(question)
        
        # 2. Text-to-SQL Generation
        sql_query = self.llm_gateway.generate_sql(question, context)
        
        # 3. Eksekusi Kueri via MCP
        raw_db_response = await self.db_gateway.execute_query(sql_query)
        db_result = json.loads(raw_db_response)
        
        if "error" in db_result:
            return {
                "sql": sql_query,
                "data": [],
                "insight": f"Gagal dieksekusi: {db_result['error']}"
            }
            
        data = db_result.get("data", [])
        
        # 4. Insight Generation
        insight = self.llm_gateway.generate_insight(question, data)
        
        return {
            "sql": sql_query,
            "data": data,
            "insight": insight
        }
