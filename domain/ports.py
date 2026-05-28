from abc import ABC, abstractmethod
from typing import List, Dict, Any

class LLMPort(ABC):
    @abstractmethod
    def generate_sql(self, question: str, schema_context: str) -> str:
        pass
        
    @abstractmethod
    def generate_insight(self, question: str, query_data: List[Dict[str, Any]]) -> str:
        pass

class VectorStorePort(ABC):
    @abstractmethod
    def get_relevant_context(self, question: str) -> str:
        pass

class DatabasePort(ABC):
    @abstractmethod
    async def execute_query(self, sql_query: str) -> str:
        pass
