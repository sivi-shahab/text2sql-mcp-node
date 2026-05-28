import json
import duckdb
from fastmcp import FastMCP

mcp = FastMCP("Federated_Execution_Server")

# Inisialisasi DuckDB sebagai Federated Engine
# Di produksi nyata, ini bisa diganti dengan Apache DataFusion atau Trino
engine = duckdb.connect(database=':memory:')

# Memasang (Mounting) berbagai sumber data ke dalam satu engine
engine.execute("INSTALL sqlite;")
engine.execute("LOAD sqlite;")
engine.execute("ATTACH 'ecommerce.db' AS db_operasional (TYPE sqlite);")
# Contoh memuat data analitik (misal arsip data partisi tahun 2005-2026)
# engine.execute("ATTACH 's3://bucket/data_historical.parquet' AS db_arsip;")

@mcp.tool()
def execute_federated_sql(query: str) -> str:
    """
    Mengeksekusi SQL federasi (Read-Only).
    Agen AI sekarang bisa melakukan JOIN lintas pangkalan data, misal:
    SELECT a.*, b.* FROM db_operasional.orders a JOIN db_arsip.old_orders b ON a.id = b.id
    """
    forbidden_keywords = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "COPY", "WRITE"]
    if any(keyword in query.upper() for keyword in forbidden_keywords):
        return json.dumps({"error": "Akses Ditolak: Hanya operasi SELECT yang diizinkan."})
        
    try:
        # Eksekusi kueri melalui mesin terfederasi
        result = engine.execute(query).df()
        
        # Konversi Pandas DataFrame ke list of dictionaries (JSON Serializable)
        rows = result.to_dict(orient="records")
        return json.dumps({"status": "success", "data": rows})
    except Exception as e:
        return json.dumps({"error": str(e)})

if __name__ == "__main__":
    mcp.run(transport="stdio")
