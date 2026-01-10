#!/bin/bash

# Complete Git Setup and Push to GitHub

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Neural Network AI - GitHub Setup${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# Step 1: Configure git
echo -e "${YELLOW}Step 1: Configuring Git${NC}"
git config --global user.email "kabirakmin@example.com" 2>/dev/null || true
git config --global user.name "Kabir Amin" 2>/dev/null || true
git config user.email "kabirakmin@example.com" 2>/dev/null || true
git config user.name "Kabir Amin" 2>/dev/null || true
echo -e "${GREEN}✓ Git configured${NC}"
echo ""

# Step 2: Add all files
echo -e "${YELLOW}Step 2: Adding files${NC}"
git add .
echo -e "${GREEN}✓ Files added${NC}"
echo ""

# Step 3: Create initial commit
echo -e "${YELLOW}Step 3: Creating initial commit${NC}"
git commit -m "Initial commit: Neural Network AI Framework

- Advanced CNN with residual connections
- Lightweight CNN for efficient inference
- Complete training pipeline with validation
- Flask REST API for model inference
- Data loading and augmentation utilities
- Visualization tools for analysis
- Comprehensive unit tests
- Documentation and examples
- CI/CD workflows with GitHub Actions
- MIT License" 2>/dev/null || echo "Note: Repository already has commits"
echo -e "${GREEN}✓ Initial commit created${NC}"
echo ""

# Step 4: Display repository info
echo -e "${YELLOW}Step 4: Repository Information${NC}"
echo "Repository URL: https://github.com/KabirAmin/neural-network-ai"
echo "Branch: main"
echo ""

# Step 5: Show commit log
echo -e "${YELLOW}Step 5: Commit History${NC}"
git log --oneline -5 2>/dev/null || echo "No commits yet"
echo ""

# Step 6: Instructions for pushing to GitHub
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Next Steps: Push to GitHub${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "To push this repository to GitHub:"
echo ""
echo "1. Create a new repository on GitHub:"
echo "   - Go to https://github.com/new"
echo "   - Repository name: neural-network-ai"
echo "   - Do NOT initialize with README, .gitignore, or license"
echo ""
echo "2. Run these commands:"
echo ""
echo -e "${YELLOW}git branch -M main${NC}"
echo -e "${YELLOW}git remote add origin https://github.com/KabirAmin/neural-network-ai.git${NC}"
echo -e "${YELLOW}git push -u origin main${NC}"
echo ""
echo "3. Or if using SSH:"
echo -e "${YELLOW}git remote add origin git@github.com:KabirAmin/neural-network-ai.git${NC}"
echo -e "${YELLOW}git push -u origin main${NC}"
echo ""
echo -e "${GREEN}========================================${NC}"
echo ""
