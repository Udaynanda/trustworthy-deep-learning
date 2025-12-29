#!/bin/bash
#SBATCH --job-name=uncertainty_analysis
#SBATCH --output=logs/uncertainty_%j.out
#SBATCH --error=logs/uncertainty_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=64G

# Exit on any error
set -e

# Load basic modules
module purge
module load GCC/11.3.0 OpenMPI/4.1.4

# Try to load PyTorch if available, otherwise use system Python
if module load PyTorch/1.12.1-CUDA-11.7.0 2>/dev/null; then
    echo "✓ Loaded PyTorch module"
else
    echo " Using system Python with basic modules"
fi

# Create directories
mkdir -p logs checkpoints results

# Prepare data (should already be done on login node, but check)
echo "Checking CIFAR-10 data availability..."
if [ ! -d "data/cifar-10-batches-py" ]; then
    echo "✗ CIFAR-10 data not found!"
    echo "Please run on login node first:"
    echo "  python3 prepare_data.py"
    exit 1
else
    echo "✓ CIFAR-10 data found"
fi

# Test Python imports
echo "Testing Python imports..."
python3 -c "import torch; print(f'✓ PyTorch {torch.__version__} available')" || {
    echo "✗ PyTorch import failed"
    exit 1
}

python3 -c "import numpy; print('✓ NumPy available')" || {
    echo "✗ NumPy import failed"
    exit 1
}

# Set up distributed training environment
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NTASKS
export OMP_NUM_THREADS=8

echo "======================================================================="
echo "UNCERTAINTY-AWARE NEURAL NETWORKS"
echo "======================================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo "Master node: $MASTER_ADDR"
echo "World size: $WORLD_SIZE"
echo "Using $SLURM_NNODES nodes with $SLURM_NTASKS total tasks"

# ===== STEP 1: FAST DISTRIBUTED TRAINING =====
echo ""
echo "STEP 1: Training baseline model with distributed training..."
echo "Starting at: $(date)"

if srun python3 train.py \
    --model baseline \
    --epochs 40 \
    --batch_size 1024 \
    --lr 0.001 \
    --dropout 0.3 \
    --noise_level 0.1 \
    --label_noise 0.05 \
    --seed 42; then
    echo "✓ Baseline training completed at: $(date)"
    ls -la checkpoints/baseline_model.pth || echo "⚠ Baseline model file not found"
else
    echo "✗ Baseline training FAILED at: $(date)"
    exit 1
fi

# ===== STEP 2: TRAIN ENSEMBLE (FAST VERSION) =====
echo ""
echo "STEP 2: Training ensemble (3 models for speed)..."
echo "Starting at: $(date)"

if srun python3 train.py \
    --model ensemble \
    --n_models 3 \
    --epochs 35 \
    --batch_size 1024 \
    --lr 0.001 \
    --dropout 0.3 \
    --noise_level 0.1 \
    --label_noise 0.05 \
    --seed 42; then
    echo "✓ Ensemble training completed at: $(date)"
    ls -la checkpoints/ensemble_model_*.pth || echo "⚠ Ensemble model files not found"
else
    echo "✗ Ensemble training FAILED at: $(date)"
    exit 1
fi

# ===== STEP 3: COMPREHENSIVE EVALUATION =====
echo ""
echo "STEP 3: Running comprehensive evaluation..."
echo "Starting at: $(date)"

# Switch to single GPU for evaluation
export CUDA_VISIBLE_DEVICES=0

# Evaluate MC Dropout
echo "Evaluating MC Dropout (30 samples)..."
if python3 evaluate.py \
    --method mc_dropout \
    --model_path checkpoints/baseline_model.pth \
    --n_samples 30 \
    --batch_size 512; then
    echo "✓ MC Dropout evaluation completed"
else
    echo "✗ MC Dropout evaluation FAILED"
    exit 1
fi

# Evaluate Deep Ensemble
echo "Evaluating Deep Ensemble..."
if python3 evaluate.py \
    --method ensemble \
    --n_models 3 \
    --batch_size 512; then
    echo "✓ Deep Ensemble evaluation completed"
else
    echo "✗ Deep Ensemble evaluation FAILED"
    exit 1
fi

# ===== STEP 4: VALIDATE KEY METRICS =====
echo ""
echo "STEP 4: Validating uncertainty quantification metrics..."

if python3 validate_metrics.py \
    --baseline checkpoints/baseline_model.pth \
    --n_ensemble 3; then
    echo "✓ Metrics validation completed"
else
    echo "✗ Metrics validation FAILED"
    exit 1
fi

# ===== STEP 5: COMPREHENSIVE ANALYSIS =====
echo ""
echo "STEP 5: Running comprehensive analysis..."

if python3 analyze_results.py \
    --baseline checkpoints/baseline_model.pth \
    --n_ensemble 3 \
    --batch_size 512; then
    echo "✓ Comprehensive analysis completed"
else
    echo "✗ Comprehensive analysis FAILED"
    exit 1
fi

echo ""
echo "======================================================================="
echo "✓ ANALYSIS COMPLETE!"
echo "======================================================================="
echo "End time: $(date)"
echo ""
echo "Generated files:"
ls -la checkpoints/ || echo "No checkpoints found"
ls -la results/ || echo "No results found"
echo ""
echo "======================================================================="