#!/bin/bash

# Navigate to project directory
cd /workspaces/ArtificalPlayGround/neural-network-ai

# Configure git
git config --global user.email "kabirakmin@example.com"
git config --global user.name "Kabir Amin"

# Add all files
git add .

# Create initial commit
git commit -m "Initial commit: Neural Network AI Framework

- Advanced CNN architecture with residual connections
- Lightweight CNN for efficient inference
- Comprehensive training pipeline with validation
- Flask REST API for model inference
- Data loading and preprocessing utilities
- Visualization tools for analysis
- Unit tests for model components
- Documentation and training scripts"

# Display git log
git log --oneline -n 5
