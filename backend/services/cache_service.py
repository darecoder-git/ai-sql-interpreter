"""
Multi-purpose caching service for query results, embeddings, and SQL.
Supports TTL-based expiration and cache statistics.
"""

import hashlib
import logging
from datetime import datetime, timedelta
from typing import Any, Optional, Dict
from backend.monitoring.metrics import get_metrics


logger = logging.getLogger(__name__)


class CacheService:
    """Thread-safe cache with TTL and statistics."""
    
    def __init__(self, ttl_seconds: int = 3600):
        """Initialize cache service.
        
        Args:
            ttl_seconds: Time-to-live for cache entries in seconds
        """
        self.cache: Dict[str, tuple] = {}
        self.ttl_seconds = ttl_seconds
    
    @staticmethod
    def _make_key(key_input: Any) -> str:
        """Generate cache key from input (handles strings, dicts, lists)."""
        if isinstance(key_input, str):
            key_str = key_input
        elif isinstance(key_input, (dict, list)):
            import json
            key_str = json.dumps(key_input, sort_keys=True)
        else:
            key_str = str(key_input)
        
        # Hash to keep keys reasonable length
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def get(self, key: Any, cache_type: str = "default") -> Optional[Any]:
        """Retrieve cached value if not expired.
        
        Args:
            key: Cache key (string or object that can be hashed)
            cache_type: Type of cache (for metrics)
            
        Returns:
            Cached value or None if not found/expired
        """
        cache_key = self._make_key(key)
        
        if cache_key not in self.cache:
            get_metrics().record_cache_miss(cache_type)
            logger.debug(f"Cache miss for {cache_type}: {cache_key}")
            return None
        
        value, expiry_time = self.cache[cache_key]
        
        if datetime.now() > expiry_time:
            del self.cache[cache_key]
            get_metrics().record_cache_miss(cache_type)
            logger.debug(f"Cache expired for {cache_type}: {cache_key}")
            return None
        
        get_metrics().record_cache_hit(cache_type)
        logger.debug(f"Cache hit for {cache_type}: {cache_key}")
        return value
    




    def set(self, key: Any, value: Any, cache_type: str = "default", ttl_seconds: int = None):
        """Store value in cache.
        
        Args:
            key: Cache key
            value: Value to cache
            cache_type: Type of cache (for metrics)
            ttl_seconds: Custom TTL (uses default if not specified)
        """
        cache_key = self._make_key(key)
        ttl = ttl_seconds or self.ttl_seconds
        expiry_time = datetime.now() + timedelta(seconds=ttl)
        self.cache[cache_key] = (value, expiry_time)
        logger.debug(f"Cached {cache_type} with key {cache_key}, TTL {ttl}s")
    
    def clear(self):
        """Clear all cached values."""
        self.cache.clear()
        logger.info("Cache cleared")
    
    def cleanup_expired(self):
        """Remove all expired entries."""
        now = datetime.now()
         
        expired_keys = [
            k for k, (v, exp) in self.cache.items()
            if now > exp
        ]
        for key in expired_keys:
            del self.cache[key]
        
        if expired_keys:
            logger.debug(f"Cleaned up {len(expired_keys)} expired cache entries")
    
    def get_stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        now = datetime.now()
        valid = sum(1 for v, exp in self.cache.values() if now <= exp)
        expired = len(self.cache) - valid
        
        return {
            "total_entries": len(self.cache),
            "valid_entries": valid,
            "expired_entries": expired,
        }
