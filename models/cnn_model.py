"""
Base CNN architecture with dropout for CIFAR-10 classification.
Supports both standard inference and Monte Carlo Dropout.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CIFAR10CNN(nn.Module):
    """
    Convolutional Neural Network for CIFAR-10 with dropout layers.
    
    Architecture:
    - 3 Conv blocks with BatchNorm and MaxPool
    - 2 Fully connected layers with dropout
    - Designed for uncertainty quantification via MC Dropout
    """
    
    def __init__(self, num_classes=10, dropout_rate=0.3):
        super(CIFAR10CNN, self).__init__()
        self.dropout_rate = dropout_rate
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout_conv = nn.Dropout2d(p=dropout_rate * 0.5)
        
        # Fully connected layers
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.dropout_fc1 = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(512, 256)
        self.dropout_fc2 = nn.Dropout(p=dropout_rate)
        self.fc3 = nn.Linear(256, num_classes)
        
    def forward(self, x, mc_dropout=False):
        """
        Forward pass with optional MC Dropout.
        
        Args:
            x: Input tensor [batch_size, 3, 32, 32]
            mc_dropout: If True, keep dropout active during inference
        
        Returns:
            logits: Output logits [batch_size, num_classes]
        """
        # Conv block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Conv block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Conv block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool(x)
        
        if mc_dropout or self.training:
            x = self.dropout_conv(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC layers
        x = F.relu(self.fc1(x))
        if mc_dropout or self.training:
            x = self.dropout_fc1(x)
        
        x = F.relu(self.fc2(x))
        if mc_dropout or self.training:
            x = self.dropout_fc2(x)
        
        x = self.fc3(x)
        return x
    
    def enable_dropout(self):
        """Enable dropout layers for MC Dropout inference."""
        for module in self.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d)):
                module.train()
