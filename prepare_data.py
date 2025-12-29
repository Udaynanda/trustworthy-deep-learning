#!/usr/bin/env python3
"""
Data preparation script for Grace HPRC.
Run this on the login node to download CIFAR-10 before submitting jobs.
"""

import os
import urllib.request
import tarfile

def download_cifar10(root='./data'):
    """Download CIFAR-10 dataset on login node."""
    url = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
    filename = 'cifar-10-python.tar.gz'
    
    os.makedirs(root, exist_ok=True)
    filepath = os.path.join(root, filename)
    data_dir = os.path.join(root, 'cifar-10-batches-py')
    
    # Check if data already exists
    if os.path.exists(data_dir):
        print(f'✓ CIFAR-10 data already exists at {data_dir}')
        return data_dir
    
    # Download
    if not os.path.exists(filepath):
        print(f'Downloading CIFAR-10 from {url}...')
        try:
            urllib.request.urlretrieve(url, filepath)
            print('✓ Download completed')
        except Exception as e:
            print(f'✗ Download failed: {e}')
            print('Please check your internet connection and try again.')
            return None
    
    # Extract
    print('Extracting...')
    try:
        with tarfile.open(filepath, 'r:gz') as tar:
            tar.extractall(root)
        print('✓ Extraction completed')
        
        # Clean up archive
        os.remove(filepath)
        print('✓ Archive cleaned up')
        
    except Exception as e:
        print(f'✗ Extraction failed: {e}')
        return None
    
    if os.path.exists(data_dir):
        print(f'✓ CIFAR-10 ready at {data_dir}')
        return data_dir
    else:
        print('✗ Something went wrong - data directory not found')
        return None

def main():
    print('='*60)
    print('CIFAR-10 Data Preparation for Grace HPRC')
    print('='*60)
    
    # Download CIFAR-10
    data_dir = download_cifar10()
    
    if data_dir:
        # Verify data integrity
        expected_files = [
            'data_batch_1', 'data_batch_2', 'data_batch_3', 
            'data_batch_4', 'data_batch_5', 'test_batch', 'batches.meta'
        ]
        
        missing_files = []
        for file in expected_files:
            if not os.path.exists(os.path.join(data_dir, file)):
                missing_files.append(file)
        
        if missing_files:
            print(f'✗ Missing files: {missing_files}')
            return False
        else:
            print('✓ All CIFAR-10 files verified')
            print('\nData preparation complete!')
            print('You can now submit your SLURM job.')
            return True
    else:
        print('✗ Data preparation failed')
        return False

if __name__ == '__main__':
    success = main()
    exit(0 if success else 1)