"""
Script to run inference on trained model
"""

import torch
import argparse
from pathlib import Path
from PIL import Image
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from model import create_model
from dataset import get_transforms


def main():
    parser = argparse.ArgumentParser(description='Run inference on image')
    parser.add_argument('image_path', type=str, help='Path to image file')
    parser.add_argument('--model-path', type=str, default='models/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--model', type=str, default='lightweight',
                       choices=['advanced', 'lightweight'],
                       help='Model architecture')
    parser.add_argument('--classes', nargs='+', 
                       default=['airplane', 'automobile', 'bird', 'cat', 'deer', 
                               'dog', 'frog', 'horse', 'ship', 'truck'],
                       help='Class names')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    # Load image
    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        return
    
    image = Image.open(image_path).convert('RGB')
    print(f"Loaded image: {image_path}")
    print(f"Original size: {image.size}")
    
    # Preprocess image
    image = image.resize((32, 32))
    _, test_transform = get_transforms()
    image_tensor = test_transform(image).unsqueeze(0).to(device)
    
    # Load model
    num_classes = len(args.classes)
    model = create_model(model_type=args.model, num_classes=num_classes, device=device)
    
    if Path(args.model_path).exists():
        checkpoint = torch.load(args.model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Model loaded from {args.model_path}")
    else:
        print(f"Model not found: {args.model_path}")
        return
    
    model.eval()
    
    # Inference
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    # Print results
    print(f"\nPredictions:")
    print(f"Predicted class: {args.classes[predicted.item()]}")
    print(f"Confidence: {confidence.item():.4f}")
    
    print(f"\nClass probabilities:")
    for i, (class_name, prob) in enumerate(zip(args.classes, probabilities[0].cpu().numpy())):
        print(f"  {class_name}: {prob:.4f}")


if __name__ == '__main__':
    main()
