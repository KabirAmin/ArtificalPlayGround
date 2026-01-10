# Contributing Guide

## Getting Started

1. Fork the repository
2. Create a new branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Commit your changes (`git commit -m 'Add amazing feature'`)
5. Push to the branch (`git push origin feature/amazing-feature`)
6. Open a Pull Request

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/neural-network-ai.git
cd neural-network-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies with dev tools
pip install -r requirements.txt
pip install pytest pytest-cov flake8 black

# Run tests
pytest tests/ -v
```

## Code Style

- Follow PEP 8
- Use type hints where possible
- Document functions and classes with docstrings
- Keep lines under 100 characters

## Testing

- Write tests for new features
- Ensure all tests pass before submitting PR
- Aim for > 80% code coverage

```bash
pytest tests/ --cov=src --cov-report=html
```

## Commit Messages

Use clear, descriptive commit messages:
- ✨ feat: Add new feature
- 🐛 fix: Fix bug
- 📚 docs: Documentation changes
- 🎨 style: Code style changes
- ♻️ refactor: Code refactoring
- ✅ test: Add tests
- ⚡ perf: Performance improvements

## Pull Request Process

1. Update README.md with any new features
2. Update SETUP.md with installation/usage changes
3. Ensure tests pass
4. Update version in `src/__init__.py`
5. Request review from maintainers

## Reporting Issues

Include:
- Python version
- PyTorch version
- Operating system
- Complete error message
- Minimal reproducible example

## Feature Ideas

- [ ] Model quantization for mobile deployment
- [ ] ONNX export support
- [ ] Ensemble methods
- [ ] Attention mechanisms
- [ ] Vision Transformers
- [ ] Real-time training dashboard
- [ ] Model explanation tools (Grad-CAM)
- [ ] Multi-GPU training
- [ ] Distributed training support

Thank you for contributing!
