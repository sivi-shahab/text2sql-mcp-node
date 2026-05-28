# use_cases/agentic_sql.py
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from adapters.langchain_gemini_adapter import LangchainGeminiAdapter
from adapters.langchain_chroma_adapter import EnhancedChromaAdapter
# Asumsikan MCP tool di-wrap ke dalam format LangChain Tool di adapter
from adapters.mcp_client_adapter import mcp_get_tables_tool, mcp_get_schema_tool, mcp_execute_sql_tool 

# State LangGraph mempertahankan memori percakapan dan pemanggilan alat
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    context_injected: bool

class AgenticTextToSQLUseCase:
    def __init__(self):
        self.llm = LangchainGeminiAdapter().llm
        self.rag = EnhancedChromaAdapter()
        
        # Binding tools MCP ke model Gemini
        self.tools = [mcp_get_tables_tool, mcp_get_schema_tool, mcp_execute_sql_tool]
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        
        # Node 1: Injeksi Semantik (Graph & Aturan Partisi)
        workflow.add_node("inject_semantics", self._inject_semantics)
        
        # Node 2: Penalaran LLM (Bisa memanggil get_tables, get_schema, execute_sql)
        workflow.add_node("reasoning", self._reason)
        
        # Node 3: Eksekutor Alat
        workflow.add_node("tool_executor", self._execute_tools)
        
        # NODE BARU: Penghasil Insight & Visualisasi
        workflow.add_node("data_analyst", self._generate_visual_insight)
        # Alur Logika (Edges)
        workflow.set_entry_point("inject_semantics")
        workflow.add_edge("inject_semantics", "reasoning")
        
        # Setelah tool selesai, kita periksa apakah data sudah didapat
        workflow.add_conditional_edges(
            "tool_executor",
            self._check_data_ready,
            {
                "analyze": "data_analyst", 
                "continue_reasoning": "reasoning"
            }
        )
        workflow.add_edge("data_analyst", END)
        return workflow.compile()

    def _inject_semantics(self, state: AgentState):
        """Node 1: Membangun prompt dasar dengan aturan dari ChromaDB."""
        if state.get("context_injected"):
            return state
            
        last_msg = state["messages"][-1].content
        
        # Memanggil adapter RAG yang baru diupdate
        rag_context = self.rag.get_relevant_context(last_msg)
        
        sys_msg = SystemMessage(content=f"""
        Anda adalah Agen AI Text-to-SQL tingkat Enterprise.
        
        ATURAN SEMANTIK & RELASI (GRAPH-RAG):
        {rag_context["semantic_rules"]}
        
        CONTOH KUERI HISTORIS (FEW-SHOT):
        {rag_context["few_shot"]}
        
        PROSEDUR KERJA WAJIB:
        1. Panggil `get_database_tables` untuk melihat daftar tabel.
        2. Panggil `get_table_schema` HANYA untuk tabel yang relevan.
        3. Rumuskan SQL federasi dan panggil `execute_federated_sql`.
        """)
        
        return {"messages": [sys_msg], "context_injected": True}

    def _reason(self, state: AgentState):
        """LLM memutuskan langkah selanjutnya (Memanggil alat atau memberikan jawaban)."""
        response = self.llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def _should_continue(self, state: AgentState):
        """Router: Memeriksa apakah response LLM berisi Tool Calls."""
        last_msg = state["messages"][-1]
        if last_msg.tool_calls:
            return "continue"
        return "end"

    def _execute_tools(self, state: AgentState):
        """Menjalankan fungsi MCP yang diminta LLM."""
        last_msg = state["messages"][-1]
        tool_responses = []
        
        for tool_call in last_msg.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            
            # Map nama tool ke fungsi aslinya
            tool_func = {t.name: t for t in self.tools}[tool_name]
            result = tool_func.invoke(tool_args)
            
            tool_responses.append(ToolMessage(
                tool_call_id=tool_call["id"],
                name=tool_name,
                content=str(result)
            ))
            
        return {"messages": tool_responses}
    
    def _generate_visual_insight(self, state: AgentState):
        """Node khusus untuk menghasilkan konfigurasi DB-GPT Style."""
        # Ambil data mentah dari hasil eksekusi MCP sebelumnya
        raw_data = state.get("extracted_data", [])
        user_question = state["messages"][0].content
        
        # Panggil adapter LLM untuk merumuskan JSON Visualisasi
        analysis_result = self.llm_adapter.generate_insight(user_question, raw_data)
        
        return {"insight_config": analysis_result}
