"""
Main training script
"""

import torch
import argparse
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from model import create_model
from dataset import get_data_loader
from trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description='Train CNN model')
    parser.add_argument('--dataset', type=str, default='cifar10', 
                       choices=['cifar10', 'mnist'],
                       help='Dataset to use')
    parser.add_argument('--model', type=str, default='lightweight',
                       choices=['advanced', 'lightweight'],
                       help='Model architecture')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--learning-rate', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--dropout', type=float, default=0.2,
                       help='Dropout rate')
    parser.add_argument('--data-dir', type=str, default='data',
                       help='Data directory')
    parser.add_argument('--model-dir', type=str, default='models',
                       help='Model save directory')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    parser.add_argument('--augment', action='store_true', default=True,
                       help='Use data augmentation')
    parser.add_argument('--no-augment', action='store_false', dest='augment',
                       help='Disable data augmentation')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    # Load data
    print(f"\nLoading {args.dataset.upper()} dataset...")
    train_loader, val_loader, test_loader, class_names = get_data_loader(
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        augment=args.augment,
        data_dir=args.data_dir
    )
    print(f"Classes: {class_names}")
    
    # Create model
    print(f"\nCreating {args.model} model...")
    num_classes = len(class_names)
    model = create_model(
        model_type=args.model,
        num_classes=num_classes,
        dropout_rate=args.dropout,
        device=device
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Train
    print(f"\nStarting training for {args.epochs} epochs...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        save_dir=args.model_dir
    )
    
    # Load best model and test
    print("\nLoading best model and testing...")
    best_model_path = Path(args.model_dir) / 'best_model.pth'
    trainer.load_checkpoint(best_model_path)
    test_acc = trainer.test(test_loader)
    
    print(f"\nFinal test accuracy: {test_acc:.2f}%")


if __name__ == '__main__':
    main()
