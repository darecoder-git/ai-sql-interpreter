"""
SQL validation module.
"""
import re

class SQLValidator:
    """Validates generated SQL queries."""
    
    ALLOWED_KEYWORDS = {"SELECT", "FROM", "WHERE", "JOIN", "GROUP BY", "ORDER BY", "LIMIT"}
    DANGEROUS_KEYWORDS = {"DROP", "DELETE", "TRUNCATE", "ALTER", "INSERT", "UPDATE"}
    
    @staticmethod
    def is_safe(query: str) -> bool:
        """Check if SQL query is safe."""
        query_upper = query.upper()
        
        # Check for dangerous keywords
        for keyword in SQLValidator.DANGEROUS_KEYWORDS:
            if keyword in query_upper:
                return False
        
        return True
    
    @staticmethod
    def validate_syntax(query: str) -> tuple[bool, str]:
        """Validate basic SQL syntax."""
        if not query.strip():
            return False, "Empty query"
        
        if not query.strip().upper().startswith("SELECT"):
            return False, "Only SELECT queries are allowed"
        
        if not SQLValidator.is_safe(query):
            return False, "Query contains dangerous SQL keywords"
        
        return True, "Valid"
