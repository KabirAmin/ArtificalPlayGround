"""
Dataset handling and data loading utilities
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10, MNIST
import numpy as np
from pathlib import Path


class CustomImageDataset(Dataset):
    """Custom dataset for image classification"""
    
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(image_size=32, augment=True):
    """Get data transforms with optional augmentation"""
    
    if augment:
        train_transform = transforms.Compose([
            transforms.RandomCrop(image_size, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465],  # CIFAR-10 means
                std=[0.2023, 0.1994, 0.2010]    # CIFAR-10 stds
            )
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2023, 0.1994, 0.2010]
            )
        ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        )
    ])
    
    return train_transform, test_transform


def load_cifar10(data_dir='data', batch_size=32, augment=True):
    """Load CIFAR-10 dataset"""
    
    train_transform, test_transform = get_transforms(image_size=32, augment=augment)
    
    train_dataset = CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
    test_dataset = CIFAR10(root=data_dir, train=False, download=True, transform=test_transform)
    
    # Split training data into train and validation
    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    return train_loader, val_loader, test_loader, class_names


def load_mnist(data_dir='data', batch_size=32, augment=True):
    """Load MNIST dataset"""
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.1307], std=[0.3081])
    ])
    
    train_dataset = MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = MNIST(root=data_dir, train=False, download=True, transform=transform)
    
    # Split training data
    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    class_names = [str(i) for i in range(10)]
    
    return train_loader, val_loader, test_loader, class_names


def get_data_loader(dataset_name='cifar10', batch_size=32, augment=True, data_dir='data'):
    """
    Get data loader for specified dataset
    
    Args:
        dataset_name: 'cifar10' or 'mnist'
        batch_size: batch size for training
        augment: whether to apply data augmentation
        data_dir: directory to store data
    
    Returns:
        train_loader, val_loader, test_loader, class_names
    """
    if dataset_name.lower() == 'cifar10':
        return load_cifar10(data_dir=data_dir, batch_size=batch_size, augment=augment)
    elif dataset_name.lower() == 'mnist':
        return load_mnist(data_dir=data_dir, batch_size=batch_size, augment=augment)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
