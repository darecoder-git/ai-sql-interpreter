"""
Ingestion script for chunking schema information.
"""

def chunk_schema(schema_info: str, chunk_size: int = 500):
    """Split schema information into manageable chunks."""
    chunks = []
    words = schema_info.split()
    
    current_chunk = []
    current_size = 0
    
    for word in words:
        if current_size + len(word) > chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = [word]
            current_size = len(word)
        else:
            current_chunk.append(word)
            current_size += len(word) + 1
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks
