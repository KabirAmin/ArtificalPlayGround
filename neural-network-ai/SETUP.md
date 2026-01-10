# Setup and Deployment Guide

## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/KabirAmin/neural-network-ai.git
cd neural-network-ai
```

### 2. Install Dependencies
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Train a Model
```bash
# Basic training (CIFAR-10)
python train.py --epochs 50 --batch-size 128

# Advanced training with custom settings
python train.py --dataset cifar10 --model advanced --epochs 150 --batch-size 256 --learning-rate 1e-3 --augment
```

### 4. Run Inference
```bash
# Single image prediction
python inference.py path/to/image.jpg

# Start API server
python api_server.py
```

## Detailed Installation

### System Requirements
- Python 3.8 or higher
- pip or conda
- 4GB RAM minimum (8GB+ recommended for GPU)
- NVIDIA GPU with CUDA 11.0+ (optional but recommended)

### Step-by-Step Installation

#### 1. Clone Repository
```bash
git clone https://github.com/KabirAmin/neural-network-ai.git
cd neural-network-ai
```

#### 2. Create Virtual Environment
```bash
# Using venv (recommended)
python -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate

# On Windows:
venv\Scripts\activate

# Or using conda:
conda create -n neural-net python=3.10
conda activate neural-net
```

#### 3. Upgrade pip
```bash
pip install --upgrade pip setuptools wheel
```

#### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 5. Verify Installation
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Training Models

### Basic Training
```bash
python train.py
```

This will:
- Download CIFAR-10 dataset
- Train a lightweight CNN for 100 epochs
- Save best model to `models/best_model.pth`
- Log training history to `models/training_history.json`

### Training with Custom Parameters

#### Example 1: Advanced Model with Full Augmentation
```bash
python train.py \
    --model advanced \
    --dataset cifar10 \
    --epochs 200 \
    --batch-size 256 \
    --learning-rate 5e-4 \
    --dropout 0.3 \
    --augment
```

#### Example 2: Lightweight Model for Quick Testing
```bash
python train.py \
    --model lightweight \
    --epochs 20 \
    --batch-size 64 \
    --learning-rate 1e-3
```

#### Example 3: MNIST Dataset
```bash
python train.py \
    --dataset mnist \
    --model lightweight \
    --epochs 50 \
    --batch-size 128
```

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| --dataset | cifar10 | Dataset: 'cifar10' or 'mnist' |
| --model | lightweight | Model: 'advanced' or 'lightweight' |
| --batch-size | 128 | Training batch size |
| --epochs | 100 | Number of training epochs |
| --learning-rate | 1e-3 | Initial learning rate |
| --weight-decay | 1e-4 | L2 regularization weight |
| --dropout | 0.2 | Dropout probability |
| --data-dir | data | Directory for datasets |
| --model-dir | models | Directory for model checkpoints |
| --device | cuda | Device: 'cuda' or 'cpu' |
| --augment | True | Enable data augmentation |

## Running Inference

### Single Image Inference
```bash
python inference.py path/to/image.jpg --model lightweight
```

### Batch Inference via API

Start the API server:
```bash
python api_server.py --port 5000 --model-type lightweight
```

#### Example Python Client
```python
import requests
import base64
from PIL import Image

# Load and encode image
img = Image.open('path/to/image.jpg')
buffered = io.BytesIO()
img.save(buffered, format="JPEG")
img_str = base64.b64encode(buffered.getvalue()).decode()

# Make prediction
response = requests.post('http://localhost:5000/predict', json={'image': img_str})
print(response.json())
```

#### Example cURL
```bash
# Single prediction
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"image": "base64_encoded_image"}'

# Get classes
curl http://localhost:5000/classes

# Get model info
curl http://localhost:5000/model_info
```

## Testing

Run all tests:
```bash
pytest tests/ -v
```

Run specific test file:
```bash
pytest tests/test_model.py -v
```

Run with coverage:
```bash
pytest tests/ --cov=src --cov-report=html
```

## Deployment Options

### 1. Local Deployment
```bash
python api_server.py --host 0.0.0.0 --port 5000
```

### 2. Docker Deployment

Create `Dockerfile`:
```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5000

CMD ["python", "api_server.py", "--host", "0.0.0.0", "--port", "5000"]
```

Build and run:
```bash
docker build -t neural-network-ai .
docker run -p 5000:5000 neural-network-ai
```

### 3. Production Deployment with Gunicorn
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 "src.api:create_app()"
```

### 4. Kubernetes Deployment
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: neural-network-ai
spec:
  replicas: 3
  selector:
    matchLabels:
      app: neural-network-ai
  template:
    metadata:
      labels:
        app: neural-network-ai
    spec:
      containers:
      - name: api
        image: neural-network-ai:latest
        ports:
        - containerPort: 5000
        resources:
          requests:
            memory: "2Gi"
            cpu: "1"
```

## Troubleshooting

### CUDA Issues
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Run on CPU if CUDA issues occur
python train.py --device cpu
```

### Out of Memory
```bash
# Reduce batch size
python train.py --batch-size 64

# Use lightweight model
python train.py --model lightweight
```

### Slow Data Loading
```bash
# Disable data augmentation for faster loading
python train.py --no-augment

# Reduce number of workers
# Modify dataset.py: num_workers=0
```

### Model Not Found
```bash
# Ensure model exists in models/best_model.pth
# If not, train a model first:
python train.py --epochs 20
```

## Performance Monitoring

### Training Metrics
Monitor these metrics during training:
- **Training Loss**: Should decrease steadily
- **Validation Loss**: Should decrease initially, then plateau
- **Training Accuracy**: Should increase steadily
- **Validation Accuracy**: Target > 85% for CIFAR-10

### Hardware Usage
Monitor with system tools:
```bash
# GPU usage (NVIDIA)
nvidia-smi -l 1

# CPU usage
top

# Memory usage
free -h
```

## Advanced Configuration

### Custom Learning Rate Schedule
Modify `src/trainer.py`:
```python
# Replace ReduceLROnPlateau with CosineAnnealingLR
self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-7)
```

### Custom Model Architecture
Extend `src/model.py`:
```python
class CustomCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CustomCNN, self).__init__()
        # Your architecture here
        pass
```

### Custom Dataset
Modify `src/dataset.py`:
```python
def load_custom_dataset(data_dir, batch_size=32):
    # Your dataset loading logic
    pass
```

## Project Maintenance

### Updating Dependencies
```bash
pip install --upgrade -r requirements.txt
```

### Cleaning Up
```bash
# Remove cache files
find . -type d -name __pycache__ -exec rm -r {} +

# Remove model checkpoints (caution!)
rm -rf models/*.pth

# Remove downloaded datasets (caution!)
rm -rf data/raw
```

## Resources

- [PyTorch Documentation](https://pytorch.org/docs)
- [Flask Documentation](https://flask.palletsprojects.com)
- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [ResNet Paper](https://arxiv.org/abs/1512.03385)

## Support

For issues and questions:
1. Check existing GitHub issues
2. Create a new issue with detailed information
3. Include error messages and system information
