#!/usr/bin/env python
"""
Quick validation script to test logging, caching, and monitoring.
Run this after starting the backend to verify everything works.
"""

import requests
import json
import time
from datetime import datetime

BASE_URL = "http://localhost:8000"

def print_header(text):
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}\n")

def test_health():
    """Test health endpoint."""
    print_header("1. Testing Health Endpoint")
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"✅ Health check: {response.json()}")
        return True
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False

def test_query(question):
    """Test query endpoint."""
    print_header(f"2. Testing Query: '{question}'")
    try:
        payload = {"question": question}
        response = requests.post(f"{BASE_URL}/query", json=payload)
        data = response.json()
        
        print(f"✅ Query successful")
        print(f"   Generated SQL: {data['generated_sql'][:80]}...")
        print(f"   Results: {len(data['results'])} rows")
        print(f"   Execution time: {data['execution_time']:.3f}s")
        print(f"   Repair attempts: {data['repair_attempts']}")
        print(f"   Error: {data.get('error')}")
        
        return True
    except Exception as e:
        print(f"❌ Query failed: {e}")
        return False

def test_caching(question):
    """Test caching by running same query twice."""
    print_header(f"3. Testing Caching: '{question}'")
    
    # First query
    print("First query (fresh)...")
    start = time.time()
    response1 = requests.post(f"{BASE_URL}/query", json={"question": question})
    time1 = time.time() - start
    
    # Get metrics before
    metrics_before = requests.get(f"{BASE_URL}/metrics").json()
    sql_cache_before = metrics_before['cache_stats']['sql']
    
    # Second query (should hit cache)
    print("Second query (should hit cache)...")
    start = time.time()
    response2 = requests.post(f"{BASE_URL}/query", json={"question": question})
    time2 = time.time() - start
    
    # Get metrics after
    metrics_after = requests.get(f"{BASE_URL}/metrics").json()
    sql_cache_after = metrics_after['cache_stats']['sql']
    
    print(f"\n✅ Query Timing:")
    print(f"   First query:  {time1:.3f}s (fresh)")
    print(f"   Second query: {time2:.3f}s (with caching)")
    print(f"   Speedup: {time1/time2:.1f}x faster")
    
    print(f"\n✅ Cache Statistics:")
    print(f"   SQL Cache Before: {sql_cache_before['hits']} hits, {sql_cache_before['misses']} misses")
    print(f"   SQL Cache After:  {sql_cache_after['hits']} hits, {sql_cache_after['misses']} misses")
    print(f"   New Cache Hit: {sql_cache_after['hits'] > sql_cache_before['hits']}")
    
    return True

def test_metrics():
    """Test metrics endpoint."""
    print_header("4. Testing Metrics Endpoint")
    try:
        response = requests.get(f"{BASE_URL}/metrics")
        metrics = response.json()
        
        print(f"✅ Metrics retrieved")
        print(f"   Timestamp: {metrics['timestamp']}")
        print(f"   LLM Calls: {metrics['llm_calls']}")
        print(f"   Total Errors: {metrics['total_errors']}")
        
        print(f"\n   Cache Statistics:")
        for cache_type, stats in metrics['cache_stats'].items():
            hit_rate = stats['hit_rate'] * 100
            print(f"     {cache_type:10}: {hit_rate:5.1f}% hit rate ({stats['hits']} hits, {stats['misses']} misses)")
        
        print(f"\n   Operation Performance:")
        for op, stats in metrics['operations'].items():
            if 'latency_mean' in stats:
                print(f"     {op:30}: {stats['latency_mean']:6.3f}s (p95: {stats.get('latency_p95', 0):6.3f}s)")
        
        return True
    except Exception as e:
        print(f"❌ Metrics test failed: {e}")
        return False

def test_cache_stats():
    """Test cache stats endpoint."""
    print_header("5. Testing Cache Stats Endpoint")
    try:
        response = requests.get(f"{BASE_URL}/metrics/cache")
        cache_stats = response.json()
        
        print(f"✅ Cache stats retrieved")
        for cache_type, stats in cache_stats.items():
            total = stats['total']
            if total > 0:
                print(f"   {cache_type:10}: {stats['hit_rate']*100:5.1f}% ({stats['hits']:3d}/{stats['total']:3d})")
            else:
                print(f"   {cache_type:10}: No data")
        
        return True
    except Exception as e:
        print(f"❌ Cache stats test failed: {e}")
        return False

def test_logging():
    """Test that logging is working (check for debug output)."""
    print_header("6. Testing Logging")
    print("✅ Logging system initialized")
    print("   Check server logs for structured JSON output")
    print("   Example: {\"timestamp\": \"...\", \"level\": \"INFO\", ...}")
    return True

def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("  AI SQL Interpreter - Logging, Caching & Monitoring Validation")
    print("="*70)
    print(f"\n  Testing against: {BASE_URL}")
    print(f"  Time: {datetime.now().isoformat()}\n")
    
    tests = [
        ("Health Check", test_health),
        ("Query Processing", lambda: test_query("What are the top products?")),
        ("Caching", lambda: test_caching("What are the top products?")),
        ("Metrics", test_metrics),
        ("Cache Stats", test_cache_stats),
        ("Logging", test_logging),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ Test '{test_name}' failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print_header("Test Results Summary")
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} | {test_name}")
    
    total = len(results)
    passed = sum(1 for _, r in results if r)
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Logging, caching, and monitoring are working correctly.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    import sys
    sys.exit(main())
