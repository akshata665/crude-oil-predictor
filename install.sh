#!/bin/bash
# install.sh — Run this ONCE to set up the environment

set -e
echo "============================================"
echo "  Crude Oil Predictor — Setup"
echo "============================================"

# Check Python
python_version=$(python3 --version 2>&1)
echo "Python: $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip --quiet

# Install requirements
echo "Installing requirements..."
pip install -r requirements.txt --quiet

# Install TimesFM 2.5 (must be from git)
echo ""
echo "Installing TimesFM 2.5 from GitHub..."
if [ -d "timesfm" ]; then
    echo "  timesfm repo already exists, updating..."
    cd timesfm && git pull && cd ..
else
    git clone https://github.com/google-research/timesfm.git
fi
cd timesfm
pip install -e . --quiet
cd ..

echo ""
echo "============================================"
echo "  ✅ Installation complete!"
echo ""
echo "  NEXT STEPS:"
echo "  1. Copy DCOILBRENTEU.csv into the data/ folder"
echo "  2. Run: bash run.sh"
echo "  3. Open: http://localhost:8000"
echo "============================================"
