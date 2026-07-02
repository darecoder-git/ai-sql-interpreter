"""
DuckDB client for database connections.
"""
import duckdb

class DuckDBClient:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.connection = None
    
    def connect(self):
        """Establish connection to DuckDB."""
        self.connection = duckdb.connect(self.db_path)
        return self.connection
    
    def execute_query(self, query: str):
        """Execute a SQL query."""
        if not self.connection:
            self.connect()
        return self.connection.execute(query).fetchall()
    
    def close(self):
        """Close the database connection."""
        if self.connection:
            self.connection.close()
