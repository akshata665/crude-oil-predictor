#!/bin/bash
# run.sh — Start the application

set -e

# Activate virtual environment
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
else
    echo "❌ Virtual environment not found. Run: bash install.sh first"
    exit 1
fi

# Check data file
if [ ! -f "data/DCOILBRENTEU.csv" ]; then
    echo "❌ data/DCOILBRENTEU.csv not found!"
    echo "   Please copy your CSV file to the data/ folder."
    exit 1
fi

echo "============================================"
echo "  🛢️  Crude Oil Predictor — Starting"
echo "  Model: TimesFM 2.5"
echo "  URL:   http://localhost:8000"
echo "============================================"
echo ""

uvicorn app:app --host 0.0.0.0 --port 8000 --reload
