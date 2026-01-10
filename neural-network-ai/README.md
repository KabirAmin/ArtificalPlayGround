# Neural Network AI Project

A sophisticated deep learning framework for image classification with advanced architecture, comprehensive training pipeline, and REST API for inference.

## Features

### 🧠 Advanced Neural Network Architecture
- **Advanced CNN**: ResNet-inspired architecture with residual connections for deep learning
- **Lightweight CNN**: Efficient model optimized for speed and memory usage
- Batch normalization and dropout for regularization
- Customizable architecture with varying depths and channels

### 📚 Comprehensive Training Pipeline
- Multi-epoch training with validation
- Advanced optimizers (Adam) with learning rate scheduling
- Gradient clipping for stability
- Per-class accuracy tracking
- Automatic best model checkpointing
- Training history logging

### 🌐 REST API Server
- Flask-based API for model inference
- Batch prediction support
- Model information endpoints
- CORS support for cross-origin requests

### 📊 Data Handling
- Support for CIFAR-10 and MNIST datasets
- Data augmentation (random crops, flips, rotations)
- Automatic data normalization
- Train/validation/test split

### 🎨 Visualization Tools
- Training loss and accuracy curves
- Confusion matrix visualization
- Sample prediction visualization
- Class distribution analysis

### ✅ Testing
- Unit tests for model components
- Parameter count validation
- Forward pass verification
- Gradient flow testing

## Project Structure

```
neural-network-ai/
├── src/
│   ├── __init__.py
│   ├── model.py          # Neural network architectures
│   ├── dataset.py        # Data loading and preprocessing
│   ├── trainer.py        # Training loop and validation
│   ├── api.py            # Flask REST API
│   └── visualization.py  # Plotting utilities
├── data/                 # Dataset directory
├── models/               # Trained model checkpoints
├── notebooks/            # Jupyter notebooks
├── tests/                # Unit tests
├── train.py              # Training script
├── inference.py          # Inference script
├── api_server.py         # API server runner
├── requirements.txt      # Python dependencies
├── .gitignore
└── README.md
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (optional, for GPU support)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/KabirAmin/neural-network-ai.git
cd neural-network-ai
```

2. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training a Model

Basic training with default settings:
```bash
python train.py
```

Advanced training with custom parameters:
```bash
python train.py \
    --dataset cifar10 \
    --model lightweight \
    --batch-size 256 \
    --epochs 150 \
    --learning-rate 1e-3 \
    --dropout 0.3 \
    --augment
```

**Parameters:**
- `--dataset`: Choose between 'cifar10' or 'mnist'
- `--model`: Choose between 'advanced' or 'lightweight'
- `--batch-size`: Batch size for training
- `--epochs`: Number of training epochs
- `--learning-rate`: Initial learning rate
- `--weight-decay`: L2 regularization weight
- `--dropout`: Dropout probability
- `--device`: 'cuda' or 'cpu'
- `--augment`: Enable data augmentation

### Running Inference

Single image prediction:
```bash
python inference.py path/to/image.jpg \
    --model-path models/best_model.pth \
    --model lightweight
```

### Starting the API Server

```bash
python api_server.py
```

The server will start on `http://localhost:5000`

#### API Endpoints

**Health Check**
```bash
GET /health
```

**Single Prediction**
```bash
POST /predict
Content-Type: application/json

{
    "image": "base64_encoded_image_string"
}
```

**Batch Prediction**
```bash
POST /batch_predict
Content-Type: application/json

{
    "images": ["image1_base64", "image2_base64", ...]
}
```

**Get Classes**
```bash
GET /classes
```

**Model Information**
```bash
GET /model_info
```

### Running Tests

```bash
pytest tests/ -v
```

## Model Architecture

### Advanced CNN
```
Input (32x32x3)
  ↓
Conv(64) + BN + ReLU + MaxPool
  ↓
ResidualBlocks (64 → 64)
  ↓
ResidualBlocks (64 → 128) + Stride 2
  ↓
ResidualBlocks (128 → 256) + Stride 2
  ↓
ResidualBlocks (256 → 512) + Stride 2
  ↓
Global Average Pooling
  ↓
FC(512 → 256) + BN + ReLU
  ↓
FC(256 → 128) + ReLU
  ↓
FC(128 → num_classes)
  ↓
Output
```

### Lightweight CNN
```
Input (32x32x3)
  ↓
Conv(32) + BN + ReLU + MaxPool
  ↓
Conv(64) + BN + ReLU + MaxPool
  ↓
Conv(128) + BN + ReLU + MaxPool
  ↓
Conv(256) + BN + ReLU + MaxPool
  ↓
Flatten
  ↓
FC(256*2*2 → 256) + BN + ReLU
  ↓
FC(256 → 128) + ReLU
  ↓
FC(128 → num_classes)
  ↓
Output
```

## Results

Typical performance on CIFAR-10 with Lightweight model:
- **Training Accuracy**: ~95%
- **Validation Accuracy**: ~85%
- **Test Accuracy**: ~84%

With Advanced model:
- **Training Accuracy**: ~98%
- **Validation Accuracy**: ~88%
- **Test Accuracy**: ~87%

## Key Features

### Regularization Techniques
- **Batch Normalization**: Stabilizes training and allows higher learning rates
- **Dropout**: Prevents overfitting during training
- **Data Augmentation**: Increases effective dataset size
- **Weight Decay (L2)**: Adds regularization penalty to loss function
- **Gradient Clipping**: Prevents exploding gradients

### Training Optimization
- **Learning Rate Scheduling**: Reduces learning rate when validation performance plateaus
- **Best Model Checkpointing**: Saves model with highest validation accuracy
- **Early Stopping**: Can be implemented via scheduler
- **Batch Processing**: Efficient GPU utilization

### API Features
- **Base64 Image Encoding**: Easy image transmission over HTTP
- **Batch Processing**: Predict on multiple images simultaneously
- **CORS Support**: Frontend integration friendly
- **Error Handling**: Comprehensive error messages

## Performance Optimization

### For Training
1. Use GPU acceleration (`--device cuda`)
2. Increase batch size if memory allows
3. Enable data augmentation (`--augment`)
4. Use lightweight model for faster iteration

### For Inference
1. Use lightweight model for production
2. Batch predictions when possible
3. Cache model in memory
4. Use model quantization (future enhancement)

## Future Enhancements

- [ ] Model quantization for faster inference
- [ ] ONNX export for cross-platform deployment
- [ ] Web UI for easy interaction
- [ ] Model ensemble support
- [ ] Custom dataset loading
- [ ] Attention mechanisms
- [ ] Vision Transformers
- [ ] Data validation and preprocessing pipeline

## License

MIT License - see LICENSE file for details

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Citation

If you use this project in your research, please cite:
```
@software{neural_network_ai_2024,
  title={Neural Network AI Framework for Image Classification},
  author={Amir Kabir},
  year={2024},
  url={https://github.com/KabirAmin/neural-network-ai}
}
```

## Contact

For questions and feedback, please open an issue on GitHub or contact the maintainer.
