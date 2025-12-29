#!/bin/bash
# Setup script for TAMU HPRC Grace cluster

echo "Setting up uncertainty quantification project..."

# Create directories
mkdir -p logs checkpoints results data

# Load modules
module purge
module load GCC/11.3.0 OpenMPI/4.1.4 PyTorch/1.12.1-CUDA-11.7.0

# Download CIFAR-10 data
echo "Downloading CIFAR-10..."
python3 prepare_data.py

# Make scripts executable
chmod +x scripts/*.slurm

echo "Setup complete. Run: sbatch scripts/run_uncertainty_analysis.slurm"