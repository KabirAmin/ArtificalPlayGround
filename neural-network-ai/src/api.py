"""
Flask API for model inference
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import numpy as np
from PIL import Image
import io
import base64
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from model import create_model
from dataset import get_transforms


app = Flask(__name__)
CORS(app)

# Global variables
model = None
device = None
class_names = None


def load_model(model_path, model_type='lightweight', num_classes=10):
    """Load model from checkpoint"""
    global model, device
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_model(model_type=model_type, num_classes=num_classes, device=device)
    
    if Path(model_path).exists():
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Model loaded from {model_path}")
    
    model.eval()
    return model


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'device': str(device)})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Make predictions on uploaded image
    
    Expected JSON:
    {
        'image': base64_encoded_image_string,
        'image_format': 'jpeg' or 'png' (optional, default: 'jpeg')
    }
    """
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Decode base64 image
        image_data = base64.b64decode(data['image'])
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        
        # Resize to 32x32 for CIFAR-10
        image = image.resize((32, 32))
        
        # Apply transforms
        _, test_transform = get_transforms()
        image_tensor = test_transform(image).unsqueeze(0).to(device)
        
        # Make prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        result = {
            'predicted_class': int(predicted.item()),
            'class_name': class_names[predicted.item()] if class_names else str(predicted.item()),
            'confidence': float(confidence.item()),
            'probabilities': {
                str(i): float(prob) 
                for i, prob in enumerate(probabilities[0].cpu().numpy())
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """
    Make predictions on multiple images
    
    Expected JSON:
    {
        'images': [list of base64_encoded_image_strings]
    }
    """
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        
        if 'images' not in data:
            return jsonify({'error': 'No images provided'}), 400
        
        images_data = data['images']
        _, test_transform = get_transforms()
        results = []
        
        for image_data_b64 in images_data:
            try:
                image_data = base64.b64decode(image_data_b64)
                image = Image.open(io.BytesIO(image_data)).convert('RGB')
                image = image.resize((32, 32))
                image_tensor = test_transform(image).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    outputs = model(image_tensor)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(probabilities, 1)
                
                results.append({
                    'predicted_class': int(predicted.item()),
                    'class_name': class_names[predicted.item()] if class_names else str(predicted.item()),
                    'confidence': float(confidence.item())
                })
            except Exception as e:
                results.append({'error': str(e)})
        
        return jsonify({'predictions': results})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/classes', methods=['GET'])
def get_classes():
    """Get available classes"""
    return jsonify({'classes': class_names if class_names else []})


@app.route('/model_info', methods=['GET'])
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    param_count = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return jsonify({
        'total_parameters': param_count,
        'trainable_parameters': trainable_params,
        'device': str(device),
        'model_type': model.__class__.__name__
    })


def create_app(model_path='models/best_model.pth', model_type='lightweight', 
               num_classes=10, classes=None):
    """Create and configure Flask app"""
    global class_names
    class_names = classes
    load_model(model_path, model_type=model_type, num_classes=num_classes)
    return app


if __name__ == '__main__':
    # Load model and set class names
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    model_path = 'models/best_model.pth'
    load_model(model_path, model_type='lightweight', num_classes=10)
    
    # Run server
    app.run(host='0.0.0.0', port=5000, debug=True)
