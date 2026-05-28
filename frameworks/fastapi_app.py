import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from adapters.langchain_gemini_adapter import LangchainGeminiAdapter
from adapters.langchain_chroma_adapter import LangchainChromaAdapter
from adapters.mcp_client_adapter import MCPClientAdapter
from use_cases.text_to_sql import TextToSQLUseCase

app = FastAPI()

# --- DEPENDENCY INJECTION ---
llm_service = LangchainGeminiAdapter()
rag_service = LangchainChromaAdapter()
mcp_db_service = MCPClientAdapter(server_script="frameworks/mcp_server.py")

text_to_sql_pipeline = TextToSQLUseCase(
    llm_gateway=llm_service,
    vector_store_gateway=rag_service,
    db_gateway=mcp_db_service
)
# ----------------------------

class QueryRequest(BaseModel):
    question: str

@app.post("/api/analyze")
async def process_data_request(request: QueryRequest):
    try:
        result = await text_to_sql_pipeline.execute(request.question)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
