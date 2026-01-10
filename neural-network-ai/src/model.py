"""
Deep Neural Network Architecture for Image Classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Convolutional block with batch normalization and dropout"""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dropout_rate=0.2):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, 
                             stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(p=dropout_rate)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class ResidualBlock(nn.Module):
    """Residual block with skip connection"""
    
    def __init__(self, in_channels, out_channels, stride=1, dropout_rate=0.2):
        super(ResidualBlock, self).__init__()
        self.conv1 = ConvBlock(in_channels, out_channels, stride=stride, dropout_rate=dropout_rate)
        self.conv2 = ConvBlock(out_channels, out_channels, stride=1, dropout_rate=dropout_rate)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        out += self.shortcut(residual)
        return F.relu(out)


class AdvancedCNN(nn.Module):
    """Advanced Convolutional Neural Network with residual connections"""
    
    def __init__(self, num_classes=10, dropout_rate=0.2):
        super(AdvancedCNN, self).__init__()
        
        # Initial convolutional layer
        self.conv1 = ConvBlock(3, 64, kernel_size=7, stride=2, padding=3, dropout_rate=dropout_rate)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, num_blocks=2, stride=1, dropout_rate=dropout_rate)
        self.layer2 = self._make_layer(64, 128, num_blocks=2, stride=2, dropout_rate=dropout_rate)
        self.layer3 = self._make_layer(128, 256, num_blocks=2, stride=2, dropout_rate=dropout_rate)
        self.layer4 = self._make_layer(256, 512, num_blocks=2, stride=2, dropout_rate=dropout_rate)
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers
        self.fc1 = nn.Linear(512, 256)
        self.bn_fc = nn.BatchNorm1d(256)
        self.dropout_fc = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
        # Initialize weights
        self._init_weights()
    
    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1, dropout_rate=0.2):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride=stride, dropout_rate=dropout_rate))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1, dropout_rate=dropout_rate))
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Initial convolution and pooling
        x = self.conv1(x)
        x = self.maxpool(x)
        
        # Residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global average pooling
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.fc1(x)
        x = self.bn_fc(x)
        x = F.relu(x)
        x = self.dropout_fc(x)
        
        x = self.fc2(x)
        x = F.relu(x)
        x = self.dropout_fc(x)
        
        x = self.fc3(x)
        return x


class LightweightCNN(nn.Module):
    """Lightweight CNN for faster training and inference"""
    
    def __init__(self, num_classes=10, dropout_rate=0.2):
        super(LightweightCNN, self).__init__()
        
        self.features = nn.Sequential(
            ConvBlock(3, 32, kernel_size=3, stride=1, padding=1, dropout_rate=dropout_rate),
            nn.MaxPool2d(2, 2),
            
            ConvBlock(32, 64, kernel_size=3, stride=1, padding=1, dropout_rate=dropout_rate),
            nn.MaxPool2d(2, 2),
            
            ConvBlock(64, 128, kernel_size=3, stride=1, padding=1, dropout_rate=dropout_rate),
            nn.MaxPool2d(2, 2),
            
            ConvBlock(128, 256, kernel_size=3, stride=1, padding=1, dropout_rate=dropout_rate),
            nn.MaxPool2d(2, 2),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(256 * 2 * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def create_model(model_type='advanced', num_classes=10, dropout_rate=0.2, device='cpu'):
    """
    Factory function to create model
    
    Args:
        model_type: 'advanced' or 'lightweight'
        num_classes: number of output classes
        dropout_rate: dropout probability
        device: device to move model to
    
    Returns:
        model: initialized neural network model
    """
    if model_type == 'advanced':
        model = AdvancedCNN(num_classes=num_classes, dropout_rate=dropout_rate)
    elif model_type == 'lightweight':
        model = LightweightCNN(num_classes=num_classes, dropout_rate=dropout_rate)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model = model.to(device)
    return model
