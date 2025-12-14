#!/bin/bash
# Quick start script for CivicNeural Austin Demo

set -e

echo "=========================================="
echo "CivicNeural Austin - Demo Startup"
echo "=========================================="

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Error: Virtual environment not found. Please run ./deploy.sh first."
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

# Set Python path
export PYTHONPATH=/home/asus/Desktop/civicneural

# Check if data is ingested
if [ ! -f "data/graph/knowledge_graph.pkl" ] || [ ! -f "data/processed/permits_full.json" ]; then
    echo "Data not found. Running data ingestion..."
    python -m src.orchestrator --mode data --austin_limit 2000 --synthetic 5000
    python -m src.orchestrator --mode ingest
fi

echo ""
echo "Starting API server..."
echo "API will be available at: http://localhost:8000"
echo "API docs: http://localhost:8000/docs"
echo ""
echo "In another terminal, start the frontend:"
echo "  cd frontend && npm run dev"
echo ""
echo "Press Ctrl+C to stop the server"
echo "=========================================="

# Start API server
python -m src.api.server
