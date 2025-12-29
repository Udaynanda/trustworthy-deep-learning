"""
GPU-optimized training script with distributed training support for HPRC.
Supports multi-GPU training and faster data loading.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import argparse
import os
import time
from tqdm import tqdm
import numpy as np

from models.cnn_model import CIFAR10CNN
from utils.data_loader import get_cifar10_loaders


def setup_distributed():
    """Initialize distributed training."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        gpu = int(os.environ['LOCAL_RANK'])
    else:
        print('Not using distributed mode')
        return False, 0, 1, 0
    
    torch.cuda.set_device(gpu)
    dist.init_process_group(backend='nccl', init_method='env://')
    dist.barrier()
    
    return True, rank, world_size, gpu


def train_epoch_fast(model, train_loader, criterion, optimizer, device, rank=0):
    """Optimized training epoch with mixed precision."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Use automatic mixed precision for faster training
    scaler = torch.cuda.amp.GradScaler()
    
    if rank == 0:
        pbar = tqdm(train_loader, desc='Training')
    else:
        pbar = train_loader
    
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        # Mixed precision forward pass
        with torch.cuda.amp.autocast():
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        
        # Mixed precision backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        if rank == 0 and hasattr(pbar, 'set_postfix'):
            pbar.set_postfix({
                'loss': running_loss / (pbar.n + 1),
                'acc': 100. * correct / total
            })
    
    return running_loss / len(train_loader), 100. * correct / total


def validate_fast(model, val_loader, criterion, device, rank=0):
    """Optimized validation with mixed precision."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        if rank == 0:
            pbar = tqdm(val_loader, desc='Validation')
        else:
            pbar = val_loader
            
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(val_loader), 100. * correct / total


def train_model_distributed(model, train_loader, test_loader, epochs, device, 
                          save_path, lr=0.001, rank=0, world_size=1):
    """
    Distributed training with optimizations.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_acc = 0.0
    start_time = time.time()
    
    for epoch in range(epochs):
        if rank == 0:
            print(f'\nEpoch {epoch + 1}/{epochs}')
        
        # Set epoch for distributed sampler
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        
        train_loss, train_acc = train_epoch_fast(model, train_loader, criterion, 
                                               optimizer, device, rank)
        test_loss, test_acc = validate_fast(model, test_loader, criterion, device, rank)
        scheduler.step()
        
        if rank == 0:
            print(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%')
            print(f'Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%')
            
            # Save best model
            if test_acc > best_acc:
                best_acc = test_acc
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                # Save the underlying model (not DDP wrapper)
                model_to_save = model.module if hasattr(model, 'module') else model
                torch.save(model_to_save.state_dict(), save_path)
                print(f'Model saved to {save_path} (Best Acc: {best_acc:.2f}%)')
    
    if rank == 0:
        total_time = time.time() - start_time
        print(f'\nTraining completed in {total_time:.2f}s')
        print(f'Average time per epoch: {total_time/epochs:.2f}s')
    
    return best_acc


def main():
    parser = argparse.ArgumentParser(description='GPU-optimized CIFAR-10 training')
    parser.add_argument('--model', type=str, default='baseline', 
                       choices=['baseline', 'ensemble'],
                       help='Model type to train')
    parser.add_argument('--n_models', type=int, default=5,
                       help='Number of ensemble members')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=512,
                       help='Batch size (will be divided by world_size)')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout rate')
    parser.add_argument('--noise_level', type=float, default=0.0,
                       help='Image noise level (0.0 to 1.0)')
    parser.add_argument('--label_noise', type=float, default=0.0,
                       help='Label noise probability (0.0 to 1.0)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Setup distributed training
    distributed, rank, world_size, gpu = setup_distributed()
    
    if distributed:
        device = torch.device(f'cuda:{gpu}')
        print(f'Rank {rank}/{world_size} using GPU {gpu}')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'Using device: {device}')
    
    # Set random seeds
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed + rank)
    
    # Adjust batch size for distributed training
    batch_size = args.batch_size // world_size if distributed else args.batch_size
    
    # Load data with optimized settings
    if rank == 0:
        print('Loading CIFAR-10 dataset...')
    
    train_loader, test_loader, _ = get_cifar10_loaders(
        batch_size=batch_size,
        noise_level=args.noise_level,
        label_noise=args.label_noise,
        num_workers=8,  # More workers for faster loading
        distributed=distributed
    )
    
    if args.model == 'baseline':
        if rank == 0:
            print('\nTraining baseline model...')
        
        model = CIFAR10CNN(dropout_rate=args.dropout).to(device)
        
        # Wrap model for distributed training
        if distributed:
            model = DDP(model, device_ids=[gpu])
        
        save_path = 'checkpoints/baseline_model.pth'
        
        best_acc = train_model_distributed(model, train_loader, test_loader, 
                                         args.epochs, device, save_path, args.lr,
                                         rank, world_size)
        
        if rank == 0:
            print(f'\nBaseline training complete. Best accuracy: {best_acc:.2f}%')
    
    elif args.model == 'ensemble':
        if rank == 0:
            print(f'\nTraining ensemble of {args.n_models} models...')
        
        accuracies = []
        
        for i in range(args.n_models):
            if rank == 0:
                print(f'\n{"="*60}')
                print(f'Training Ensemble Member {i + 1}/{args.n_models}')
                print(f'{"="*60}')
            
            # Different seed for each model
            torch.manual_seed(args.seed + i + rank * 1000)
            np.random.seed(args.seed + i + rank * 1000)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(args.seed + i + rank * 1000)
            
            model = CIFAR10CNN(dropout_rate=args.dropout).to(device)
            
            # Wrap model for distributed training
            if distributed:
                model = DDP(model, device_ids=[gpu])
            
            save_path = f'checkpoints/ensemble_model_{i}.pth'
            
            best_acc = train_model_distributed(model, train_loader, test_loader,
                                             args.epochs, device, save_path, args.lr,
                                             rank, world_size)
            accuracies.append(best_acc)
        
        if rank == 0:
            print(f'\n{"="*60}')
            print('Ensemble training complete!')
            print(f'Individual accuracies: {[f"{acc:.2f}%" for acc in accuracies]}')
            print(f'Mean accuracy: {np.mean(accuracies):.2f}%')
            print(f'Std accuracy: {np.std(accuracies):.2f}%')
    
    # Cleanup distributed training
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()