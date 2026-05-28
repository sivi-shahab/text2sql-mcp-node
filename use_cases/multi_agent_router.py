from typing import TypedDict, Dict, Any
from langgraph.graph import StateGraph, END
from domain.ports import LLMPort, VectorStorePort, DatabasePort

# 1. Definisikan State (Kondisi memori yang mengalir antar node)
class AgentState(TypedDict):
    question: str
    domain: str
    sql_query: str
    data: list
    insight: str
    error: str

class MultiAgentTextToSQLUseCase:
    def __init__(self, llm_gateway: LLMPort, vector_gateway: VectorStorePort, db_gateway: DatabasePort):
        self.llm = llm_gateway
        self.rag = vector_gateway
        self.db = db_gateway
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        
        # Node 1: Router Semantik
        workflow.add_node("router", self._node_router)
        # Node 2: Agen Spesialis Keuangan
        workflow.add_node("finance_agent", self._node_finance)
        # Node 3: Agen Spesialis HRD
        workflow.add_node("hr_agent", self._node_hr)

        # Definisikan Alur (Edges)
        workflow.set_entry_point("router")
        
        # Conditional Edge: Router memutuskan agen mana yang dipanggil
        workflow.add_conditional_edges(
            "router",
            lambda state: state["domain"],
            {
                "FINANCE": "finance_agent",
                "HRD": "hr_agent",
                "UNKNOWN": END
            }
        )
        
        workflow.add_edge("finance_agent", END)
        workflow.add_edge("hr_agent", END)
        
        return workflow.compile()

    # --- Node Implementations ---
    def _node_router(self, state: AgentState):
        """Menganalisis niat pertanyaan dan merutekan."""
        question = state["question"].lower()
        if any(word in question for word in ["revenue", "sales", "keuangan", "harga"]):
            return {"domain": "FINANCE"}
        elif any(word in question for word in ["pegawai", "karyawan", "gaji", "cuti"]):
            return {"domain": "HRD"}
        return {"domain": "UNKNOWN", "error": "Pertanyaan di luar jangkauan domain."}

    def _node_finance(self, state: AgentState):
        """Agen khusus menangani data keuangan."""
        # Agen ini hanya menarik RAG koleksi Finance (abstraksi)
        context = self.rag.get_relevant_context(state["question"])
        sql = self.llm.generate_sql(state["question"], context["schema"])
        return {"sql_query": sql}

    def _node_hr(self, state: AgentState):
        """Agen khusus menangani data SDM."""
        # Logika serupa dengan Finance, namun terisolasi
        return {"sql_query": "SELECT * FROM employees"} # Contoh

    async def execute(self, question: str) -> Dict[str, Any]:
        # Jalankan LangGraph Workflow
        initial_state = {"question": question, "domain": "", "sql_query": "", "data": [], "insight": "", "error": ""}
        final_state = await self.graph.ainvoke(initial_state)
        
        # Eksekusi SQL via MCP dan hasilkan Insight (mirip dengan kode sebelumnya)
        if final_state.get("sql_query") and not final_state.get("error"):
            # ... panggil db_gateway dan llm insight di sini ...
            pass
            
        return final_state
