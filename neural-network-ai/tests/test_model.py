"""
Unit tests for neural network components
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from model import AdvancedCNN, LightweightCNN, create_model
from dataset import get_data_loader


class TestModelCreation:
    
    def test_advanced_model_creation(self):
        model = AdvancedCNN(num_classes=10)
        assert model is not None
        assert isinstance(model, nn.Module)
    
    def test_lightweight_model_creation(self):
        model = LightweightCNN(num_classes=10)
        assert model is not None
        assert isinstance(model, nn.Module)
    
    def test_model_factory(self):
        model = create_model(model_type='advanced', num_classes=10)
        assert model is not None
    
    def test_model_to_device(self):
        device = torch.device('cpu')
        model = create_model(model_type='lightweight', num_classes=10, device=device)
        
        # Check if model is on correct device
        for param in model.parameters():
            assert param.device.type == device.type


class TestModelForward:
    
    @pytest.mark.parametrize("model_type", ['advanced', 'lightweight'])
    def test_forward_pass(self, model_type):
        device = torch.device('cpu')
        model = create_model(model_type=model_type, num_classes=10, device=device)
        
        # Create dummy input
        batch_size = 4
        x = torch.randn(batch_size, 3, 32, 32).to(device)
        
        # Forward pass
        output = model(x)
        
        # Check output shape
        assert output.shape == (batch_size, 10)
    
    def test_model_gradient_flow(self):
        device = torch.device('cpu')
        model = create_model(model_type='lightweight', num_classes=10, device=device)
        
        x = torch.randn(4, 3, 32, 32, requires_grad=True, device=device)
        output = model(x)
        loss = output.sum()
        loss.backward()
        
        # Check if gradients are computed
        for param in model.parameters():
            if param.requires_grad:
                assert param.grad is not None


class TestDataLoading:
    
    @pytest.mark.parametrize("dataset_name", ['mnist'])
    def test_dataset_loading(self, dataset_name):
        train_loader, val_loader, test_loader, class_names = get_data_loader(
            dataset_name=dataset_name,
            batch_size=32
        )
        
        assert train_loader is not None
        assert val_loader is not None
        assert test_loader is not None
        assert len(class_names) > 0
    
    def test_batch_loading(self):
        train_loader, _, _, _ = get_data_loader(
            dataset_name='mnist',
            batch_size=32
        )
        
        # Get first batch
        images, labels = next(iter(train_loader))
        
        # Check shapes
        assert images.shape[0] == 32
        assert images.shape[1] == 1  # MNIST is grayscale
        assert labels.shape[0] == 32


class TestModelParameters:
    
    def test_parameter_count(self):
        model = create_model(model_type='lightweight', num_classes=10)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        assert total_params > 0
        assert trainable_params > 0
        assert trainable_params <= total_params


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
