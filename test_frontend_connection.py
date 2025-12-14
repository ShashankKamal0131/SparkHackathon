#!/usr/bin/env python3
"""
Quick test script to verify backend is running and frontend can connect
"""

import requests
import json
import time
import sys

API_BASE = "http://localhost:8000"

def test_health():
    """Test health endpoint."""
    try:
        response = requests.get(f"{API_BASE}/health", timeout=5)
        if response.status_code == 200:
            print("✓ Health check passed")
            print(f"  Status: {response.json().get('status')}")
            return True
        else:
            print(f"✗ Health check failed: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("✗ Cannot connect to backend. Is the server running?")
        print(f"  Try: python -m src.api.server")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_ingest_sample():
    """Test ingesting a sample document."""
    sample_doc = {
        "id": "test_permit_001",
        "text": "New commercial building permit for EV charging station installation at 123 Main St. Includes 10 Level 2 chargers with 50kW capacity.",
        "metadata": {
            "contractor": "Test Contractor",
            "zone": "CBD",
            "permit_type": "Commercial Building",
            "project_value": 100000
        }
    }
    
    try:
        response = requests.post(
            f"{API_BASE}/ingest",
            json={"documents": [sample_doc]},
            timeout=10
        )
        if response.status_code == 200:
            result = response.json()
            print("✓ Sample ingestion successful")
            print(f"  Success: {result.get('success_count')}")
            print(f"  Failed: {result.get('failed_count')}")
            return True
        else:
            print(f"✗ Ingestion failed: {response.status_code}")
            print(f"  Response: {response.text}")
            return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_query():
    """Test query endpoint."""
    try:
        response = requests.post(
            f"{API_BASE}/query",
            json={
                "query": "EV charging stations",
                "top_k": 5,
                "use_graph": True
            },
            timeout=10
        )
        if response.status_code == 200:
            result = response.json()
            print("✓ Query successful")
            print(f"  Results: {result.get('total_results')}")
            print(f"  Context length: {len(result.get('context', ''))}")
            return True
        else:
            print(f"✗ Query failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_stats():
    """Test stats endpoint."""
    try:
        response = requests.get(f"{API_BASE}/stats", timeout=5)
        if response.status_code == 200:
            stats = response.json()
            print("✓ Stats endpoint working")
            print(f"  Documents: {stats.get('ingestion_stats', {}).get('documents_processed', 0)}")
            print(f"  Graph nodes: {stats.get('graph_stats', {}).get('node_count', 0)}")
            return True
        else:
            print(f"✗ Stats failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def main():
    print("=" * 60)
    print("CivicNeural Austin - Connection Test")
    print("=" * 60)
    print()
    
    # Wait a bit for server to start
    print("Waiting for backend server...")
    for i in range(10):
        if test_health():
            break
        time.sleep(1)
    else:
        print("\n✗ Backend server not responding. Please start it first:")
        print("  python -m src.api.server")
        sys.exit(1)
    
    print()
    print("Testing endpoints...")
    print()
    
    results = []
    results.append(("Health", test_health()))
    results.append(("Ingest", test_ingest_sample()))
    results.append(("Query", test_query()))
    results.append(("Stats", test_stats()))
    
    print()
    print("=" * 60)
    print("Test Results:")
    print("=" * 60)
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {name:15} {status}")
    
    all_passed = all(r[1] for r in results)
    print()
    if all_passed:
        print("✓ All tests passed! Frontend should work correctly.")
        print("\nNext steps:")
        print("  1. Start frontend: cd frontend && npm run dev")
        print("  2. Open http://localhost:3000 in your browser")
    else:
        print("✗ Some tests failed. Check backend logs for errors.")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())