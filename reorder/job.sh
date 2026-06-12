#!/bin/bash -l
#
# SLURM Job Script for Chunked Finetuning of TrOCR on 25% of Data
#
# ===============================
# SLURM Directives
# ===============================
#SBATCH --account=iwi5
#SBATCH --gres=gpu:v100:1               # Request 1 NVIDIA V100 GPU
#SBATCH --partition=v100                # Specify the GPU partition
#SBATCH --time=24:00:00                 # Maximum runtime of 24 hours
#SBATCH --export=NONE                   # Do not export current environment variables
#SBATCH --job-name=inference  # Job name
#SBATCH --output=/home/hpc/iwi5/iwi5294h/Abantika/reorder/logs/trocr_reordered.out  # Standard output log file
#SBATCH --error=/home/hpc/iwi5/iwi5294h/Abantika/reorder/logs/trocr_reordered.err   # Standard error log file

# ===============================
# Environment Configuration
# ===============================

# Set the CUDA memory allocation configuration to help avoid fragmentation issues.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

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
# Navigate to Script Directory
# ===============================
cd /home/hpc/iwi5/iwi5294h/Abantika/reorder/TrOCR  # Replace with your script directory path

# ===============================
# Execute the Python Training Script
# ===============================
python3 reordered.py
