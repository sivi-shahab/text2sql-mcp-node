from domain.ports import DatabasePort
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

class MCPClientAdapter(DatabasePort):
    def __init__(self, server_script: str = "frameworks/mcp_server.py"):
        self.server_script = server_script

    async def execute_query(self, sql_query: str) -> str:
        server_params = StdioServerParameters(command="python", args=[self.server_script])
        
        async with AsyncExitStack() as stack:
            stdio_transport = await stack.enter_async_context(stdio_client(server_params))
            stdio, write = stdio_transport
            
            session = await stack.enter_async_context(ClientSession(stdio, write))
            await session.initialize()
            
            result = await session.call_tool("execute_sql", arguments={"query": sql_query})
            return result.content[0].text if isinstance(result.content, list) else result.content.text
