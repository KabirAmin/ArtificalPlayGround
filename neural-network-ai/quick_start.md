# Quick Start Guide

Get up and running with the Neural Network AI project in 5 minutes!

## 1️⃣ Clone & Install

```bash
git clone https://github.com/KabirAmin/neural-network-ai.git
cd neural-network-ai
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2️⃣ Train a Model

```bash
python train.py
```

This trains an Advanced CNN on CIFAR-10 and saves the best model to `models/advanced_cnn_best.pt`.

**Training should take ~10-30 minutes depending on your hardware.**

## 3️⃣ Evaluate Your Model

```bash
python evaluate.py
```

View detailed performance metrics including:
- Overall accuracy
- Per-class accuracy
- Confusion matrix
- Classification report

## 4️⃣ Run the API Server

```bash
python api_server.py
```

The API will be available at `http://localhost:5000`

### Test the API:
```bash
curl -X POST http://localhost:5000/api/info
```

## 5️⃣ Make Predictions

```bash
python inference.py --image-path path/to/image.jpg
```

Or test the API:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "..."}'
```

## 📊 Benchmark Models

Compare model efficiency:

```bash
# Advanced model (more accurate)
python benchmark.py --architecture advanced

# Lightweight model (faster)
python benchmark.py --architecture lightweight
```

## 🎯 Choose Your Model

| Model | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| **Advanced** | Slower | Higher | Production, accuracy critical |
| **Lightweight** | Faster | Lower | Edge devices, real-time systems |

## 💡 Common Commands

```bash
# Train lightweight model for faster training
python train.py --model lightweight --epochs 20

# Custom batch size
python train.py --batch-size 64

# Disable GPU
python train.py --device cpu

# Evaluate with custom output
python evaluate.py --output results/eval.json

# API on custom port
python api_server.py --port 8000
```

## 🐛 Troubleshooting

**CUDA out of memory?**
```bash
python train.py --batch-size 16  # Reduce batch size
```

**Installation issues?**
```bash
pip install --upgrade torch torchvision
```

**No GPU available?**
```bash
python train.py --device cpu
```

## 📚 Learn More

- Full documentation: [README.md](README.md)
- Advanced features: [FEATURES.md](FEATURES.md)
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md)

## ✅ What's Next?

1. ✅ Run training
2. ✅ Evaluate performance
3. ✅ Deploy API
4. ✅ Make predictions
5. 🚀 Customize and extend!

Happy training! 🎉
