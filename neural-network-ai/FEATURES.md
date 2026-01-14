# Advanced Features & Usage Guide

## 🚀 New Features

### 1. Comprehensive Model Evaluation (`evaluate.py`)

Evaluate trained models with detailed performance metrics:

```bash
python evaluate.py --model-path models/advanced_cnn_best.pt --dataset cifar10
```

**Features:**
- Per-class accuracy analysis
- Confusion matrix generation
- Classification report with precision/recall/f1-score
- Probability distributions
- JSON export for further analysis

**Options:**
```bash
python evaluate.py \
  --model-path models/advanced_cnn_best.pt \
  --architecture advanced \
  --dataset cifar10 \
  --batch-size 32 \
  --device cuda \
  --output evaluation_results.json
```

### 2. Performance Benchmarking (`benchmark.py`)

Measure model performance characteristics:

```bash
python benchmark.py --architecture advanced --batch-size 32
```

**Metrics:**
- Inference speed (mean, std, min, max)
- Throughput (samples/sec)
- Memory usage (GPU only)
- Parameter count
- Model size

**Compare architectures:**
```bash
# Benchmark Advanced CNN
python benchmark.py --architecture advanced --device cuda

# Benchmark Lightweight CNN
python benchmark.py --architecture lightweight --device cuda
```

### 3. Interactive Examples (`examples.py`)

Run interactive examples demonstrating key features:

```bash
python examples.py
```

### 4. Advanced Configuration System (`config.ini`)

Customize training and model parameters without code changes:

```ini
[model]
architecture=advanced
channels=64
depth=5

[training]
batch_size=32
learning_rate=0.001
epochs=50

[data]
dataset=cifar10
train_split=0.8
```

## 📊 Complete Workflow Example

### 1. Setup
```bash
pip install -r requirements.txt
python setup.sh
```

### 2. Train Models
```bash
# Train advanced model
python train.py --epochs 50 --batch-size 32 --learning-rate 0.001

# Train lightweight model
python train.py --model lightweight --epochs 30
```

### 3. Evaluate Performance
```bash
# Comprehensive evaluation
python evaluate.py --model-path models/advanced_cnn_best.pt

# Export results
python evaluate.py --output results/evaluation_report.json
```

### 4. Benchmark Efficiency
```bash
# Compare model efficiency
python benchmark.py --architecture advanced
python benchmark.py --architecture lightweight
```

### 5. Deploy API
```bash
python api_server.py --port 5000
```

### 6. Make Predictions
```bash
python inference.py --image-path path/to/image.jpg --model-path models/advanced_cnn_best.pt
```

## 🎯 Key Use Cases

### Computer Vision Tasks
- Image classification (CIFAR-10, MNIST)
- Multi-class prediction with confidence scores
- Batch processing

### Model Comparison
- Train multiple architectures
- Evaluate and compare metrics
- Benchmark performance characteristics

### Production Deployment
- REST API for inference
- Batch prediction support
- Model versioning and checkpointing

### Research & Development
- Experiment tracking
- Hyperparameter tuning
- Visualization of training dynamics

## 📈 Performance Insights

The framework provides multiple ways to evaluate model quality:

1. **Training Metrics**: Loss curves, accuracy evolution
2. **Test Set Metrics**: Overall accuracy, per-class performance
3. **Inference Metrics**: Speed, throughput, latency
4. **Memory Metrics**: Model size, peak memory usage
5. **Confidence Metrics**: Prediction probabilities, confusion matrix

## 🔧 Configuration Customization

Edit `config.ini` to customize:
- Model architecture and depth
- Training parameters and learning rate schedule
- Data loading and augmentation
- API settings

## 📚 Additional Resources

- [README.md](README.md) - Main documentation
- [SETUP.md](SETUP.md) - Installation guide
- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - Project overview
- [CONTRIBUTING.md](CONTRIBUTING.md) - Contributing guidelines

## 🤝 Support

For issues, questions, or suggestions, please refer to the project repository.
