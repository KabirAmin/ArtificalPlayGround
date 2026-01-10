#!/bin/bash

# Neural Network AI - Setup and Initialization Script

set -e

echo "=========================================="
echo "Neural Network AI - Setup Script"
echo "=========================================="
echo ""

# Check Python version
echo "✓ Checking Python version..."
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "  Python: $python_version"

# Check if in git repo
if [ ! -d .git ]; then
    echo ""
    echo "Initializing git repository..."
    git init
fi

# Configure git
echo ""
echo "Configuring git..."
git config user.email "kabirakmin@example.com"
git config user.name "Kabir Amin"

# Create virtual environment if it doesn't exist
if [ ! -d venv ]; then
    echo ""
    echo "✓ Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
echo ""
echo "✓ Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "✓ Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install requirements
echo ""
echo "✓ Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo ""
echo "✓ Creating directories..."
mkdir -p data
mkdir -p models
mkdir -p logs
mkdir -p notebooks

# Run tests
echo ""
echo "✓ Running tests..."
pytest tests/ -v --tb=short || echo "⚠ Some tests failed (continue anyway)"

# Add files to git
echo ""
echo "✓ Adding files to git..."
git add .

# Check for initial commit
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
    echo ""
    echo "✓ Creating initial commit..."
    git commit -m "Initial commit: Neural Network AI Framework

- Advanced CNN architecture with residual connections
- Lightweight CNN for efficient inference
- Comprehensive training pipeline
- Flask REST API for inference
- Unit tests and documentation" || echo "Note: No changes to commit"
else
    echo "Repository already has commits"
fi

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Train a model: python train.py --epochs 50"
echo "3. Run inference: python inference.py path/to/image.jpg"
echo "4. Start API: python api_server.py"
echo ""
echo "For more info, see README.md and SETUP.md"
echo ""
