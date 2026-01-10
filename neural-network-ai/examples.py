"""
Example notebook runner for interactive exploration
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from model import create_model
from dataset import get_data_loader, get_transforms
from trainer import Trainer
from visualization import plot_training_history, plot_sample_predictions


def interactive_training_example():
    """
    Interactive example showing how to train and evaluate a model
    """
    
    print("=" * 60)
    print("Neural Network AI - Interactive Training Example")
    print("=" * 60)
    
    # 1. Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n1. Device: {device}")
    
    # 2. Load data
    print("\n2. Loading CIFAR-10 dataset...")
    train_loader, val_loader, test_loader, class_names = get_data_loader(
        dataset_name='cifar10',
        batch_size=128,
        augment=True
    )
    print(f"   Classes: {class_names}")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")
    
    # 3. Visualize sample batch
    print("\n3. Visualizing sample batch...")
    images, labels = next(iter(train_loader))
    _, test_transform = get_transforms()
    
    # 4. Create model
    print("\n4. Creating lightweight CNN...")
    model = create_model(
        model_type='lightweight',
        num_classes=len(class_names),
        dropout_rate=0.2,
        device=device
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
    
    # 5. Setup trainer
    print("\n5. Setting up trainer...")
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=1e-3,
        weight_decay=1e-4
    )
    
    # 6. Mini training session (5 epochs for demo)
    print("\n6. Starting mini training session (5 epochs)...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=5,
        save_dir='models'
    )
    
    # 7. Test the model
    print("\n7. Testing model...")
    test_accuracy = trainer.test(test_loader)
    
    print("\n" + "=" * 60)
    print(f"Final Test Accuracy: {test_accuracy:.2f}%")
    print("=" * 60)
    
    return trainer, test_loader, class_names


def visualization_example():
    """
    Example of visualization capabilities
    """
    
    print("\nGenerating visualization...")
    
    try:
        # Try to plot training history if available
        plot_training_history('models/training_history.json', 
                             save_path='models/training_curves.png')
        print("✓ Training curves plotted")
    except:
        print("✗ Could not generate training curves (no history file)")


def inference_example():
    """
    Example of running inference
    """
    
    print("\nRunning inference example...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = create_model(model_type='lightweight', num_classes=10, device=device)
    
    try:
        checkpoint = torch.load('models/best_model.pth', map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("✓ Model loaded successfully")
    except:
        print("✗ Model not found, please train first")
        return
    
    # Create dummy batch
    dummy_batch = torch.randn(4, 3, 32, 32).to(device)
    
    model.eval()
    with torch.no_grad():
        outputs = model(dummy_batch)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
    
    print(f"✓ Inference successful on batch of 4 images")
    print(f"  Output shape: {outputs.shape}")
    print(f"  Probabilities shape: {probabilities.shape}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run examples')
    parser.add_argument('--training', action='store_true', 
                       help='Run training example')
    parser.add_argument('--visualization', action='store_true',
                       help='Run visualization example')
    parser.add_argument('--inference', action='store_true',
                       help='Run inference example')
    parser.add_argument('--all', action='store_true',
                       help='Run all examples')
    
    args = parser.parse_args()
    
    if args.all or args.training:
        interactive_training_example()
    
    if args.all or args.visualization:
        visualization_example()
    
    if args.all or args.inference:
        inference_example()
    
    if not any(vars(args).values()):
        print("Please specify an example to run:")
        print("  python examples.py --training      # Run training example")
        print("  python examples.py --visualization # Run visualization example")
        print("  python examples.py --inference     # Run inference example")
        print("  python examples.py --all           # Run all examples")
