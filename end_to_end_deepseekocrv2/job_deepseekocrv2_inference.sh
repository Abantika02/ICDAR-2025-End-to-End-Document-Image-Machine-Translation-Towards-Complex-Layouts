#!/bin/bash -l
#
# SLURM Job Script for Optuna Hyperparameter Optimization of FixMatch Model
#
# ===============================
# SLURM Directives
# ===============================
#SBATCH --account=iwi5
#SBATCH --gres=gpu:v100:1               # Request 1 NVIDIA A100 GPU
#SBATCH --partition=v100              # Specify the GPU partition
#SBATCH --time=19:00:00                 # Maximum runtime of 24 hours
#SBATCH --export=NONE                   # Do not export current environment variables
#SBATCH --job-name=data         # Job name
#SBATCH --output=/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/logs/deepseekocrv2_inference_end_to_end_v2.out      # Standard output log file (%j expands to job ID)
#SBATCH --error=/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/logs/deepseekocrv2_inference_end_to_end_v2.err       # Standard error log file (%j expands to job ID)

# ===============================
# Environment Configuration
# ===============================

# Set HTTP and HTTPS proxies if required (uncomment and modify if needed)
export HTTP_PROXY=http://proxy:80
export HTTPS_PROXY=http://proxy:80

# Unset SLURM_EXPORT_ENV to prevent SLURM from exporting environment variables
unset SLURM_EXPORT_ENV

# Load the necessary modules
module load python/3.12-conda        # Load Python Anaconda module

# Activate the Conda environment
conda activate /home/woody/iwi5/iwi5294h/software/private/conda/envs/ocr_env  # Replace with your Conda environment path

# ===============================

# SET MODEL CACHE DIRECTORY (IMPORTANT!)

# ===============================

export HF_HOME=/home/vault/iwi5/iwi5294h/models/deepseek-ocr2
export TRANSFORMERS_CACHE=/home/vault/iwi5/iwi5294h/models/deepseek-ocr2
export HF_DATASETS_CACHE=/home/vault/iwi5/iwi5294h/models/deepseek-ocr2

mkdir -p temp_output
# ===============================
# Navigate to Script Directory
# ===============================
cd /home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/  # Replace with your script directory path

# ===============================

# Job Info

# ===============================

echo "============================================================"
echo "DeepSeek-OCR-2: Two-Pass Pipeline"
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start: $(date)"
echo "============================================================"
echo ""
echo "Python: $(which python3)"
echo "Conda: $CONDA_PREFIX"
echo "Model cache: $HF_HOME"
echo ""
echo "=== GPU INFO ==="
nvidia-smi
echo ""

# ===============================

# Run Pipeline

# ===============================

echo "=== STARTING TWO-PASS PIPELINE ==="
python3 -u deepseekocrv2_inference.py

echo ""
echo "============================================================"
echo "End: $(date)"
echo "============================================================"