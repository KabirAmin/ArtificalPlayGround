"""
Run the Flask API server
"""

import torch
from pathlib import Path
import sys
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from api import create_app


def main():
    parser = argparse.ArgumentParser(description='Run AI inference API server')
    parser.add_argument('--model-path', type=str, default='models/best_model.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--model-type', type=str, default='lightweight',
                       choices=['advanced', 'lightweight'],
                       help='Type of model architecture')
    parser.add_argument('--num-classes', type=int, default=10,
                       help='Number of output classes')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host address')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port number')
    parser.add_argument('--debug', action='store_true',
                       help='Run in debug mode')
    
    args = parser.parse_args()
    
    # Define class names
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    # Create app
    app = create_app(
        model_path=args.model_path,
        model_type=args.model_type,
        num_classes=args.num_classes,
        classes=class_names
    )
    
    # Run server
    print(f"Starting API server on {args.host}:{args.port}")
    print(f"Model: {args.model_type}")
    print(f"Model path: {args.model_path}")
    print(f"Number of classes: {args.num_classes}")
    
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == '__main__':
    main()
