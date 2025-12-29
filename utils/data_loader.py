"""
Data loading utilities for CIFAR-10 with synthetic noise injection.
Supports various corruption types for robustness evaluation.
Works without torchvision dependency.
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pickle
import os
import urllib.request
import tarfile


def download_cifar10(root='./data'):
    """Download CIFAR-10 dataset manually."""
    url = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
    filename = 'cifar-10-python.tar.gz'
    
    os.makedirs(root, exist_ok=True)
    filepath = os.path.join(root, filename)
    data_dir = os.path.join(root, 'cifar-10-batches-py')
    
    # Check if data already exists
    if os.path.exists(data_dir):
        print(f'✓ CIFAR-10 data found at {data_dir}')
        return data_dir
    
    # Try to download if not exists
    if not os.path.exists(filepath):
        try:
            print(f'Downloading CIFAR-10 from {url}...')
            urllib.request.urlretrieve(url, filepath)
            print('✓ Download completed')
        except Exception as e:
            print(f'✗ Download failed: {e}')
            print('Please download CIFAR-10 manually on login node using:')
            print(f'  wget {url} -O {filepath}')
            print(f'  tar -xzf {filepath} -C {root}')
            raise RuntimeError(f"Cannot download CIFAR-10: {e}")
    
    # Extract if archive exists
    if os.path.exists(filepath):
        print('Extracting...')
        try:
            with tarfile.open(filepath, 'r:gz') as tar:
                tar.extractall(root)
            print('✓ Extraction completed')
        except Exception as e:
            print(f'✗ Extraction failed: {e}')
            raise RuntimeError(f"Cannot extract CIFAR-10: {e}")
    
    if not os.path.exists(data_dir):
        raise RuntimeError(f"CIFAR-10 data not found at {data_dir}")
    
    return data_dir


def load_cifar10_batch(file):
    """Load a single CIFAR-10 batch file."""
    with open(file, 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    
    data = batch[b'data']
    labels = batch[b'labels']
    
    # Reshape data from (10000, 3072) to (10000, 3, 32, 32)
    data = data.reshape(-1, 3, 32, 32)
    
    return data, labels


class NoisyCIFAR10(Dataset):
    """
    CIFAR-10 dataset with synthetic noise injection.
    
    Supports:
    - Gaussian noise on images
    - Label corruption (random flips)
    - Clean data for comparison
    """
    
    def __init__(self, root='./data', train=True, download=True, 
                 noise_type='gaussian', noise_level=0.0, label_noise=0.0,
                 transform=None):
        """
        Args:
            root: Root directory for dataset
            train: If True, use training set
            download: If True, download dataset
            noise_type: Type of noise ('gaussian', 'salt_pepper', 'blur')
            noise_level: Intensity of image noise (0.0 to 1.0)
            label_noise: Probability of label corruption (0.0 to 1.0)
            transform: Additional transforms to apply
        """
        self.root = root
        self.train = train
        self.noise_type = noise_type
        self.noise_level = noise_level
        self.label_noise = label_noise
        self.transform = transform
        
        # Download and load data
        if download:
            data_dir = download_cifar10(root)
        else:
            data_dir = os.path.join(root, 'cifar-10-batches-py')
        
        if train:
            # Load training batches
            self.data = []
            self.labels = []
            for i in range(1, 6):
                batch_file = os.path.join(data_dir, f'data_batch_{i}')
                batch_data, batch_labels = load_cifar10_batch(batch_file)
                self.data.append(batch_data)
                self.labels.extend(batch_labels)
            
            self.data = np.concatenate(self.data, axis=0)
        else:
            # Load test batch
            test_file = os.path.join(data_dir, 'test_batch')
            self.data, self.labels = load_cifar10_batch(test_file)
        
        self.data = self.data.astype(np.float32)
        self.labels = np.array(self.labels)
        
        # Generate corrupted labels if needed
        if label_noise > 0:
            self.corrupted_labels = self._corrupt_labels()
        else:
            self.corrupted_labels = None
    
    def _corrupt_labels(self):
        """Randomly flip labels with probability label_noise."""
        labels = self.labels.copy()
        n_corrupt = int(len(labels) * self.label_noise)
        corrupt_idx = np.random.choice(len(labels), n_corrupt, replace=False)
        
        for idx in corrupt_idx:
            # Flip to random different class
            original = labels[idx]
            labels[idx] = np.random.choice([i for i in range(10) if i != original])
        
        return labels
    
    def _add_noise(self, image):
        """Add synthetic noise to image."""
        if self.noise_level == 0:
            return image
        
        # Image is already numpy array [3, 32, 32] in range [0, 255]
        image = image.astype(np.float32)
        
        if self.noise_type == 'gaussian':
            noise = np.random.normal(0, self.noise_level * 255, image.shape)
            image = np.clip(image + noise, 0, 255)
        
        elif self.noise_type == 'salt_pepper':
            mask = np.random.random(image.shape)
            image[mask < self.noise_level / 2] = 0
            image[mask > 1 - self.noise_level / 2] = 255
        
        elif self.noise_type == 'blur':
            # Simple blur approximation
            for c in range(3):
                kernel = np.ones((3, 3)) / 9
                # Simple convolution approximation
                padded = np.pad(image[c], 1, mode='edge')
                for i in range(32):
                    for j in range(32):
                        image[c, i, j] = np.sum(padded[i:i+3, j:j+3] * kernel)
        
        return image.astype(np.uint8)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        image = self.data[idx]  # [3, 32, 32] uint8
        label = self.labels[idx]
        
        # Add image noise
        if self.noise_level > 0:
            image = self._add_noise(image)
        
        # Use corrupted label if available
        if self.corrupted_labels is not None:
            label = int(self.corrupted_labels[idx])
        
        # Convert to tensor and normalize
        image = torch.from_numpy(image).float() / 255.0
        
        # Apply CIFAR-10 normalization
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
        std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
        image = (image - mean) / std
        
        return image, label


def get_cifar10_loaders(batch_size=128, noise_level=0.0, label_noise=0.0, 
                        noise_type='gaussian', num_workers=2, distributed=False):
    """
    Get CIFAR-10 train and test dataloaders with optional noise.
    
    Args:
        batch_size: Batch size for dataloaders
        noise_level: Image noise intensity (0.0 to 1.0)
        label_noise: Label corruption probability (0.0 to 1.0)
        noise_type: Type of image noise
        num_workers: Number of dataloader workers
        distributed: Whether to use distributed sampling
    
    Returns:
        train_loader, test_loader, clean_test_loader
    """
    
    # Training set with noise
    train_dataset = NoisyCIFAR10(
        train=True, 
        noise_type=noise_type,
        noise_level=noise_level,
        label_noise=label_noise
    )
    
    # Test set with noise
    test_dataset = NoisyCIFAR10(
        train=False,
        noise_type=noise_type,
        noise_level=noise_level,
        label_noise=0.0  # Don't corrupt test labels
    )
    
    # Clean test set for comparison
    clean_test_dataset = NoisyCIFAR10(
        train=False,
        noise_type=noise_type,
        noise_level=0.0,
        label_noise=0.0
    )
    
    # Setup samplers for distributed training
    train_sampler = None
    if distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=(train_sampler is None), 
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )
    
    clean_test_loader = DataLoader(
        clean_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )
    
    return train_loader, test_loader, clean_test_loader


def get_ood_loader(dataset_name='SVHN', batch_size=128, num_workers=2):
    """
    Get out-of-distribution dataset loader for OOD detection evaluation.
    Uses simple random data as OOD since we don't have torchvision.
    
    Args:
        dataset_name: Name of OOD dataset (ignored, uses random data)
        batch_size: Batch size
        num_workers: Number of workers
    
    Returns:
        DataLoader for OOD dataset
    """
    
    class RandomOODDataset(Dataset):
        """Simple random dataset as OOD substitute."""
        def __init__(self, size=10000):
            self.size = size
        
        def __len__(self):
            return self.size
        
        def __getitem__(self, idx):
            # Generate random image [3, 32, 32]
            image = torch.randn(3, 32, 32)
            label = np.random.randint(0, 10)  # Random label
            return image, label
    
    dataset = RandomOODDataset()
    
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, 
                     num_workers=num_workers, pin_memory=True)
