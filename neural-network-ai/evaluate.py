#!/usr/bin/env python3
"""
Comprehensive model evaluation script.
Evaluates trained models on test datasets with detailed metrics.
"""

import torch
import torch.nn as nn
from pathlib import Path
import json
from datetime import datetime
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc,
)
import numpy as np
from src.model import AdvancedCNN, LightweightCNN
from src.dataset import create_dataloaders


def load_model(model_path, architecture="advanced"):
    """Load a trained model from checkpoint."""
    if architecture == "advanced":
        model = AdvancedCNN()
    else:
        model = LightweightCNN()

    checkpoint = torch.load(model_path, map_location=torch.device("cpu"))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def evaluate_model(model, test_loader, device="cpu"):
    """
    Evaluate model on test set and return comprehensive metrics.
    
    Args:
        model: PyTorch model
        test_loader: DataLoader for test set
        device: Device to run evaluation on
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Calculate metrics
    accuracy = np.mean(all_preds == all_labels)
    avg_loss = total_loss / len(test_loader)

    # Classification report
    class_report = classification_report(
        all_labels, all_preds, output_dict=True, zero_division=0
    )

    # Confusion matrix
    conf_matrix = confusion_matrix(all_labels, all_preds)

    # Per-class accuracy
    per_class_acc = conf_matrix.diagonal() / conf_matrix.sum(axis=1)

    metrics = {
        "overall_accuracy": float(accuracy),
        "average_loss": float(avg_loss),
        "per_class_accuracy": {
            str(i): float(acc) for i, acc in enumerate(per_class_acc)
        },
        "classification_report": class_report,
        "confusion_matrix": conf_matrix.tolist(),
        "predictions": all_preds.tolist(),
        "ground_truth": all_labels.tolist(),
        "probabilities": all_probs.tolist(),
    }

    return metrics


def save_evaluation_report(metrics, output_path):
    """Save evaluation metrics to JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
    }

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"✓ Evaluation report saved to {output_path}")


def print_evaluation_summary(metrics):
    """Print formatted evaluation summary."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION SUMMARY")
    print("=" * 60)

    print(f"\nOverall Accuracy: {metrics['overall_accuracy']:.4f}")
    print(f"Average Loss: {metrics['average_loss']:.4f}")

    print("\nPer-Class Accuracy:")
    for class_idx, acc in metrics["per_class_accuracy"].items():
        print(f"  Class {class_idx}: {acc:.4f}")

    print("\nClassification Report:")
    print(
        json.dumps(metrics["classification_report"], indent=2, default=str)
    )

    print("\nConfusion Matrix:")
    conf_matrix = np.array(metrics["confusion_matrix"])
    print(conf_matrix)
    print("=" * 60 + "\n")


def main():
    """Main evaluation function."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate trained neural network models"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/advanced_cnn_best.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--architecture",
        type=str,
        choices=["advanced", "lightweight"],
        default="advanced",
        help="Model architecture",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["mnist", "cifar10"],
        default="cifar10",
        help="Dataset to evaluate on",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for evaluation"
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run evaluation on",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results.json",
        help="Output path for evaluation report",
    )

    args = parser.parse_args()

    print(f"Loading model from {args.model_path}...")
    if not Path(args.model_path).exists():
        print(f"Error: Model not found at {args.model_path}")
        return

    model = load_model(args.model_path, args.architecture)
    print(f"✓ Model loaded")

    print(f"Creating {args.dataset.upper()} test set...")
    _, _, test_loader = create_dataloaders(
        dataset_name=args.dataset, batch_size=args.batch_size
    )
    print(f"✓ Test set created ({len(test_loader)} batches)")

    print("Evaluating model...")
    metrics = evaluate_model(model, test_loader, device=args.device)
    print("✓ Evaluation complete")

    print_evaluation_summary(metrics)
    save_evaluation_report(metrics, args.output)


if __name__ == "__main__":
    main()
